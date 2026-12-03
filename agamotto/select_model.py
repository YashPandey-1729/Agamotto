"""Compare saved checkpoints and probability thresholds on validation tiles."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import RoadTileDataset
from .data.splits import write_manifest
from .metrics import road_scores
from .model import build_model
from .train import move_batch

DEFAULT_THRESHOLDS = tuple(step / 20 for step in range(1, 20))


@torch.inference_mode()
def evaluate_thresholds(model, loader, device: torch.device, thresholds: tuple[float, ...]) -> list[dict]:
    """Average road IoU/F1 over tiles, reusing each batch's logits across thresholds."""
    model.eval()
    amp = device.type == "cuda"
    totals = torch.zeros(len(thresholds), 2, device=device)
    finite = torch.ones((), device=device, dtype=torch.bool)
    for batch in loader:
        images, masks = move_batch(batch, device, amp)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
        finite.logical_and_(torch.isfinite(logits).all())
        for index, threshold in enumerate(thresholds):
            iou, f1 = road_scores(logits, masks, threshold)
            totals[index].add_(torch.stack((iou.sum(), f1.sum())))
    if not finite.item():
        raise ValueError("Checkpoint produced non-finite validation logits")
    averages = (totals / len(loader.dataset)).tolist()
    return [
        {"threshold": threshold, "road_iou": iou, "road_f1": f1}
        for threshold, (iou, f1) in zip(thresholds, averages)
    ]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_checkpoints(run: Path, top_k: int) -> list[dict]:
    epochs = _read_json(run / "history.json")["epochs"]
    if not epochs:
        raise ValueError(f"No completed epochs in {run}")
    if not top_k:
        return epochs
    ranked = sorted(epochs, key=lambda row: (-row["validation"]["road_iou"], row["epoch"]))
    return ranked[:top_k]


def _score_checkpoint(
    path: Path,
    record: dict,
    config: dict,
    loader: DataLoader,
    device: torch.device,
    thresholds: tuple[float, ...],
    training_seconds: float,
) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    architecture = config["architecture"]
    saved_config = checkpoint["config"]
    if (
        checkpoint["epoch"] != record["epoch"]
        or saved_config["architecture"] != architecture
        or saved_config["manifest_sha256"] != config["manifest_sha256"]
    ):
        raise ValueError(f"Checkpoint metadata does not match the run: {path}")

    model = build_model(architecture, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    memory_format = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    model.to(device, memory_format=memory_format)
    scores = evaluate_thresholds(model, loader, device, thresholds)
    best = max(scores, key=lambda row: (row["road_iou"], row["road_f1"], -abs(row["threshold"] - 0.5)))
    fixed_score = next(row for row in scores if row["threshold"] == 0.5)
    return {
        "architecture": architecture,
        "checkpoint": str(path.resolve()),
        "epoch": record["epoch"],
        "training_seconds": training_seconds,
        **best,
        "fixed_0_5": fixed_score,
        "threshold_scores": scores,
    }


def compare_runs(args: argparse.Namespace) -> dict:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this Python environment")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    dataset = RoadTileDataset(args.data_root, args.manifest, "validation")
    loader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=device.type == "cuda")
    thresholds = tuple(sorted({0.5, *args.thresholds}))
    candidates = []
    skipped_runs = []
    for run in args.runs:
        config = _read_json(run / "config.json")
        if config["manifest_sha256"] != manifest_hash or config["validation_tiles"] != len(dataset):
            raise ValueError(f"Run uses a different validation split: {run}")
        training_seconds = _read_json(run / "summary.json")["seconds"]
        if not math.isfinite(training_seconds) or training_seconds <= 0:
            raise ValueError(f"Run has an invalid training duration: {run}")
        if args.max_training_seconds is not None and training_seconds > args.max_training_seconds:
            skipped_runs.append({"run": str(run.resolve()), "training_seconds": training_seconds})
            print(f"Skipping {run}: {training_seconds:.1f}s exceeds the training budget", flush=True)
            continue

        for record in _candidate_checkpoints(run, args.top_k):
            path = run / record["checkpoint"]
            scored = _score_checkpoint(path, record, config, loader, device, thresholds, training_seconds)
            candidates.append(scored)
            print(
                f"{run.name} epoch {scored['epoch']}: IoU={scored['road_iou']:.4f} at p={scored['threshold']:.2f} "
                f"(0.5 IoU={scored['fixed_0_5']['road_iou']:.4f})",
                flush=True,
            )
    if not candidates:
        raise ValueError("No eligible checkpoints within the training budget")
    winner = max(candidates, key=lambda row: (row["road_iou"], row["road_f1"], -row["training_seconds"]))
    return {
        "format_version": 1,
        "manifest_sha256": manifest_hash,
        "validation_tiles": len(dataset),
        "device": device.type,
        "max_training_seconds": args.max_training_seconds,
        "skipped_runs": skipped_runs,
        "candidates": candidates,
        "winner": winner,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="completed training output directories")
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/model-selection.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=3, help="epochs per run by recorded IoU (0 = all)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--max-training-seconds", type=float, help="exclude runs above this training duration")
    args = parser.parse_args()
    if args.batch_size < 1 or args.top_k < 0:
        parser.error("batch-size must be positive and top-k must be nonnegative")
    if not all(0 < threshold < 1 for threshold in args.thresholds):
        parser.error("thresholds must be in (0, 1)")
    if args.max_training_seconds is not None and (
        not math.isfinite(args.max_training_seconds) or args.max_training_seconds <= 0
    ):
        parser.error("max-training-seconds must be finite and positive")
    if args.output.exists():
        parser.error(f"choose a fresh --output path; {args.output} already exists")
    try:
        report = compare_runs(args)
        # Keep reports portable when the checkpoints live next to the report.
        output_parent = args.output.resolve().parent
        for candidate in [*report["candidates"], report["winner"]]:
            checkpoint = Path(candidate["checkpoint"])
            if checkpoint.is_relative_to(output_parent):
                candidate["checkpoint"] = checkpoint.relative_to(output_parent).as_posix()
        write_manifest(args.output, report)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    winner = report["winner"]
    print(f"Selected {winner['architecture']} epoch {winner['epoch']} at p={winner['threshold']:.2f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
