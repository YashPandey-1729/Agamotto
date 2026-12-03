import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-train.txt for model selection tests") from exc

from agamotto.data.splits import MANIFEST_VERSION
from agamotto.select_model import compare_runs, evaluate_thresholds


class CountingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        return images[:, :1]


class ModelSelectionTest(unittest.TestCase):
    def test_threshold_sweep_reuses_logits_and_weights_each_tile_equally(self):
        logits = torch.tensor([[[[2.0, 0.2, -2.0]]], [[[2.0, -0.2, -2.0]]], [[[-2.0, -2.0, -2.0]]]])
        masks = torch.tensor([[[[1.0, 0.0, 0.0]]], [[[1.0, 1.0, 0.0]]], [[[0.0, 0.0, 0.0]]]])
        rows = [{"image": logit, "mask": mask} for logit, mask in zip(logits, masks)]
        loader = torch.utils.data.DataLoader(rows, batch_size=2)
        model = CountingModel()

        first, second = evaluate_thresholds(model, loader, torch.device("cpu"), (0.5, 0.6))

        self.assertEqual(model.calls, 2)
        self.assertAlmostEqual(first["road_iou"], 2 / 3, places=6)
        self.assertAlmostEqual(first["road_f1"], 7 / 9, places=6)
        self.assertAlmostEqual(second["road_iou"], 5 / 6, places=6)
        self.assertAlmostEqual(second["road_f1"], 8 / 9, places=6)

    def test_comparison_skips_over_budget_run_and_checks_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            Image.new("RGB", (512, 512)).save(root / "images/tile.png")
            Image.new("L", (512, 512)).save(root / "masks/tile.png")
            manifest = root / "split.json"
            manifest.write_text(json.dumps({"version": MANIFEST_VERSION, "tiles": [
                {"tile_id": "tile", "image": "images/tile.png", "mask": "masks/tile.png", "split": "validation"},
                {"tile_id": "hidden", "image": "images/missing.png", "mask": "masks/missing.png", "split": "holdout"},
            ]}), encoding="utf-8")
            fast, slow = root / "fast", root / "slow"
            config = {
                "architecture": "unet_resnet18",
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "validation_tiles": 1,
            }
            for run, seconds in ((fast, 2.0), (slow, 20.0)):
                run.mkdir()
                (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
                (run / "summary.json").write_text(json.dumps({"seconds": seconds}), encoding="utf-8")
            checkpoint = fast / "epoch_001.pt"
            torch.save({"config": config, "epoch": 1, "model_state_dict": {}}, checkpoint)
            (fast / "history.json").write_text(json.dumps({"epochs": [
                {"epoch": 1, "validation": {"road_iou": 1.0}, "checkpoint": checkpoint.name},
            ]}), encoding="utf-8")
            args = argparse.Namespace(
                runs=[slow, fast], data_root=root, manifest=manifest, device="cpu", batch_size=1,
                thresholds=[0.4, 0.6], top_k=1, max_training_seconds=3.0,
            )

            with patch("agamotto.select_model.build_model", side_effect=lambda *_, **__: CountingModel()) as build:
                report = compare_runs(args)
                build.assert_called_once_with("unet_resnet18", pretrained=False)

            self.assertEqual(report["winner"]["threshold"], 0.5)
            self.assertEqual(report["winner"]["road_iou"], 1.0)
            self.assertEqual(report["winner"]["checkpoint"], str(checkpoint.resolve()))
            self.assertEqual(report["skipped_runs"], [{"run": str(slow.resolve()), "training_seconds": 20.0}])

            config["manifest_sha256"] = "another-dataset"
            (fast / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different validation split"):
                compare_runs(args)
