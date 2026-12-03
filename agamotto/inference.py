"""Offline road-mask inference using a frozen validation selection report."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from .data.catalog import TILE_SIZE
from .data.dataset import IMAGENET_MEAN, IMAGENET_STD, normalize_rgb
from .model import ENCODER_WEIGHTS, build_model
from .tiling import DEFAULT_OVERLAP, stitch_probabilities


class RoadPredictor:
    """One selected checkpoint and probability threshold, reused across uploads."""

    def __init__(self, model, architecture: str, threshold: float, epoch: int,
                 checkpoint_path: Path, device: torch.device) -> None:
        self.architecture = architecture
        self.threshold = threshold
        self.epoch = epoch
        self.checkpoint_path = checkpoint_path
        self.device = device
        self._amp = device.type == "cuda"
        self._memory_format = torch.channels_last if self._amp else torch.contiguous_format
        self._model = model.to(device, memory_format=self._memory_format).eval()

    @torch.inference_mode()
    def predict_probabilities(self, image: np.ndarray) -> np.ndarray:
        """Return a 512 x 512 float32 road probability map for an RGB uint8 tile."""
        if not isinstance(image, np.ndarray) or image.shape != (TILE_SIZE, TILE_SIZE, 3):
            raise ValueError(f"Expected a {TILE_SIZE} x {TILE_SIZE} RGB image with three channels.")
        if image.dtype != np.uint8:
            raise ValueError("Expected RGB image pixels as uint8 values from 0 to 255.")
        batch = torch.from_numpy(normalize_rgb(image)).unsqueeze(0)
        batch = batch.to(self.device, memory_format=self._memory_format)
        with torch.autocast(device_type=self.device.type, enabled=self._amp):
            logits = self._model(batch)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 1, TILE_SIZE, TILE_SIZE):
            raise ValueError("The selected model must output one 512 x 512 road-logit map per tile.")
        if not torch.isfinite(logits).all().item():
            raise ValueError("The selected model produced non-finite road logits; check its checkpoint.")
        return logits.float().sigmoid()[0, 0].cpu().numpy()

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Return the original 512 x 512 boolean road mask at the checkpoint's threshold."""
        return self.predict_probabilities(image) >= self.threshold

    def predict_image_probabilities(self, image: np.ndarray, *, overlap: int = DEFAULT_OVERLAP) -> np.ndarray:
        """Average overlapping road probabilities at the input dimensions."""
        return stitch_probabilities(image, self.predict_probabilities, overlap=overlap)

    def predict_image(self, image: np.ndarray, *, overlap: int = DEFAULT_OVERLAP) -> np.ndarray:
        """Average overlapping predictions, then threshold once at the input dimensions."""
        return self.predict_image_probabilities(image, overlap=overlap) >= self.threshold


def _load_report(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as stream:
            report = json.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Model selection report not found: {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read the model selection report: {path}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("winner"), dict):
        raise ValueError("The model selection report must contain a 'winner' object.")
    if report.get("format_version", 1) != 1:
        raise ValueError("Unsupported model selection report format; expected format_version 1.")
    return report


def _check_metadata(checkpoint: dict, report: dict, architecture: str, epoch: int) -> None:
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("The selected checkpoint is missing its training configuration.")
    if checkpoint.get("format_version", 1) != 1:
        raise ValueError("Unsupported checkpoint format; expected format_version 1.")
    config = checkpoint["config"]
    if config.get("architecture") != architecture:
        raise ValueError("The checkpoint architecture does not match the model selection report.")
    if checkpoint.get("epoch") != epoch:
        raise ValueError("The checkpoint epoch does not match the model selection report.")
    if "manifest_sha256" in report and config.get("manifest_sha256") != report["manifest_sha256"]:
        raise ValueError("The checkpoint dataset manifest does not match the model selection report.")
    if config.get("tile_size", TILE_SIZE) != TILE_SIZE:
        raise ValueError(f"The checkpoint was not configured for {TILE_SIZE} x {TILE_SIZE} tiles.")
    if "normalization" in config:
        normalization = config["normalization"]
        try:
            mean = np.asarray(normalization["mean"], dtype=np.float32)
            std = np.asarray(normalization["std"], dtype=np.float32)
            matches = (mean.shape == std.shape == (3,)
                       and np.allclose(mean, IMAGENET_MEAN, rtol=0, atol=1e-6)
                       and np.allclose(std, IMAGENET_STD, rtol=0, atol=1e-6))
        except (KeyError, TypeError, ValueError):
            matches = False
        if not matches:
            raise ValueError("The checkpoint normalization does not match the ImageNet training loader.")
    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("The selected checkpoint is missing its model_state_dict weights.")


def load_predictor(report_path: Path, device: str = "auto") -> RoadPredictor:
    """Load the validation winner offline; relative checkpoint paths use the report's folder.

    This does not run selection or change the saved probability threshold. Training
    configuration can retain its original scoring threshold of 0.5; inference uses
    the calibrated threshold stored in the selection report's winner instead.
    """
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Choose inference device 'auto', 'cpu', or 'cuda'.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use device='cpu' or 'auto'.")
    device_name = "cuda" if device == "auto" and torch.cuda.is_available() else device
    if device_name == "auto":
        device_name = "cpu"
    resolved_device = torch.device(device_name)
    path = Path(report_path).expanduser().resolve()
    report = _load_report(path)
    winner = report["winner"]
    architecture = winner.get("architecture")
    if not isinstance(architecture, str) or architecture not in ENCODER_WEIGHTS:
        raise ValueError(f"Unsupported selected architecture {architecture!r}; choose from {tuple(ENCODER_WEIGHTS)}.")
    threshold = winner.get("threshold")
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not 0 < threshold < 1):
        raise ValueError("The selected probability threshold must be a finite number strictly between 0 and 1.")
    epoch = winner.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError("The model selection report must identify a positive checkpoint epoch.")
    checkpoint_name = winner.get("checkpoint")
    if not isinstance(checkpoint_name, str) or not checkpoint_name.strip():
        raise ValueError("The model selection report must identify a checkpoint file.")
    checkpoint_path = Path(checkpoint_name).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = path.parent / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Selected checkpoint not found: {checkpoint_path}. "
            "Copy the trained checkpoint locally and update winner.checkpoint in the selection report."
        )
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Unable to load the selected checkpoint weights: {checkpoint_path}") from exc
    _check_metadata(checkpoint, report, architecture, epoch)
    try:
        model = build_model(architecture, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (KeyError, RuntimeError, ValueError) as exc:
        raise ValueError("The selected checkpoint weights do not match its declared architecture.") from exc
    return RoadPredictor(model, architecture, float(threshold), epoch, checkpoint_path, resolved_device)
