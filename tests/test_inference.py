import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-train.txt for inference tests") from exc

from agamotto.data.dataset import IMAGENET_MEAN, IMAGENET_STD, normalize_rgb
from agamotto.inference import load_predictor


class TinyRoadModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Conv2d(3, 1, 1)
        self.last_image = None
        self.used_inference_mode = False

    def forward(self, image):
        self.last_image = image.detach().cpu().clone()
        self.used_inference_mode = torch.is_inference_mode_enabled()
        return self.head(image)


class InferenceTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.checkpoint_path = self.root / "checkpoints/epoch_008.pt"
        self.checkpoint_path.parent.mkdir()
        self.report_path = self.root / "road-model-selection.json"
        self.model = TinyRoadModel()
        with torch.no_grad():
            self.model.head.weight.zero_()
            self.model.head.bias.fill_(math.log(0.3 / 0.7))
        self.checkpoint = {
            "format_version": 1, "epoch": 8,
            "config": {"architecture": "unet_mobilenet_v3_large", "manifest_sha256": "same-split",
                       "tile_size": 512, "threshold": 0.5,
                       "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()}},
            "model_state_dict": self.model.state_dict(),
        }
        self.report = {
            "format_version": 1, "manifest_sha256": "same-split", "validation_tiles": 85,
            "winner": {"architecture": "unet_mobilenet_v3_large", "epoch": 8,
                       "checkpoint": "checkpoints/epoch_008.pt", "threshold": 0.25,
                       "road_iou": 0.4897, "road_f1": 0.6423},
        }
        self.write_files()

    def write_files(self):
        torch.save(self.checkpoint, self.checkpoint_path)
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")

    def load(self):
        with patch("agamotto.inference.build_model", return_value=self.model) as factory:
            predictor = load_predictor(self.report_path, device="cpu")
        factory.assert_called_once_with("unet_mobilenet_v3_large", pretrained=False)
        return predictor

    def test_real_report_format_frozen_threshold_normalization_and_offline_weights(self):
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        image[:100, :, 0] = 255
        with patch("torch.hub.download_url_to_file", side_effect=AssertionError("No downloads")), \
             patch("agamotto.inference.torch.load", wraps=torch.load) as loader:
            predictor = self.load()
            with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
                probabilities = predictor.predict_probabilities(image)
            forward.assert_called_once()
            with patch.object(predictor, "predict_probabilities", return_value=probabilities) as predict_probabilities:
                mask = predictor.predict(image)
            predict_probabilities.assert_called_once()
        loader.assert_called_once_with(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.assertEqual(predictor.architecture, "unet_mobilenet_v3_large")
        self.assertEqual(predictor.threshold, 0.25)
        self.assertEqual(predictor.epoch, 8)
        self.assertEqual(probabilities.shape, (512, 512))
        self.assertEqual(probabilities.dtype, np.float32)
        np.testing.assert_allclose(probabilities, 0.3)
        self.assertEqual(mask.shape, (512, 512))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertTrue(mask.all())  # Every probability is 0.3: saved 0.25, not training's 0.5.
        self.assertFalse(self.model.training)
        self.assertTrue(self.model.used_inference_mode)
        torch.testing.assert_close(self.model.last_image, torch.from_numpy(normalize_rgb(image)).unsqueeze(0))

    def test_legacy_absolute_checkpoint_path_and_auto_cpu(self):
        self.report["winner"]["checkpoint"] = str(self.checkpoint_path)
        self.write_files()
        with patch("agamotto.inference.torch.cuda.is_available", return_value=False), \
             patch("agamotto.inference.build_model", return_value=self.model):
            predictor = load_predictor(self.report_path)
        self.assertEqual(predictor.device.type, "cpu")
        self.assertEqual(predictor.checkpoint_path, self.checkpoint_path)

    def test_metadata_mismatches_are_rejected_before_building_the_model(self):
        for field, value, message in (("architecture", "unet_resnet18", "architecture"),
                                      ("manifest_sha256", "another-split", "manifest"),
                                      ("tile_size", 256, "512")):
            original = self.checkpoint["config"][field]
            self.checkpoint["config"][field] = value
            self.write_files()
            with self.subTest(field=field), patch("agamotto.inference.build_model") as factory:
                with self.assertRaisesRegex(ValueError, message):
                    load_predictor(self.report_path, "cpu")
                factory.assert_not_called()
            self.checkpoint["config"][field] = original
        self.checkpoint["epoch"] = 7
        self.write_files()
        with self.assertRaisesRegex(ValueError, "epoch"):
            load_predictor(self.report_path, "cpu")

    def test_invalid_thresholds_and_architecture_and_normalization_have_helpful_errors(self):
        for threshold in (0, 1, float("nan"), float("inf"), "0.25", True):
            self.report["winner"]["threshold"] = threshold
            self.write_files()
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                load_predictor(self.report_path, "cpu")
        self.report["winner"]["threshold"] = 0.25
        self.report["winner"]["architecture"] = "unknown"
        self.write_files()
        with self.assertRaisesRegex(ValueError, "architecture"):
            load_predictor(self.report_path, "cpu")
        self.report["winner"]["architecture"] = "unet_mobilenet_v3_large"
        self.checkpoint["config"]["normalization"]["mean"] = [0, 0, 0]
        self.write_files()
        with self.assertRaisesRegex(ValueError, "normalization"):
            load_predictor(self.report_path, "cpu")

    def test_invalid_inputs_and_nonfinite_or_wrong_shape_logits_are_rejected(self):
        predictor = self.load()
        for image in (np.zeros((256, 256, 3), np.uint8), np.zeros((512, 512), np.uint8),
                      np.zeros((512, 512, 4), np.uint8), np.zeros((512, 512, 3), np.float32)):
            with self.subTest(shape=image.shape, dtype=image.dtype), self.assertRaises(ValueError):
                predictor.predict(image)
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        with patch.object(self.model, "forward", return_value=torch.full((1, 1, 512, 512), float("nan"))):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                predictor.predict(image)
        with patch.object(self.model, "forward", return_value=torch.zeros(1, 1, 256, 256)):
            with self.assertRaisesRegex(ValueError, "output"):
                predictor.predict(image)

    def test_missing_reports_and_checkpoints_and_incompatible_weights(self):
        with self.assertRaisesRegex(FileNotFoundError, "report not found"):
            load_predictor(self.root / "missing.json", "cpu")
        self.report["winner"]["checkpoint"] = "missing.pt"
        self.write_files()
        with self.assertRaisesRegex(FileNotFoundError, "Selected checkpoint not found"):
            load_predictor(self.report_path, "cpu")
        self.report["winner"]["checkpoint"] = "checkpoints/epoch_008.pt"
        self.checkpoint["model_state_dict"] = {}
        self.write_files()
        with patch("agamotto.inference.build_model", return_value=self.model):
            with self.assertRaisesRegex(ValueError, "weights do not match"):
                load_predictor(self.report_path, "cpu")


if __name__ == "__main__":
    unittest.main()
