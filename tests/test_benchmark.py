import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from agamotto.benchmark import run


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_reads_only_requested_tiles_and_keeps_warmups_out_of_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            for n, name in enumerate(("west", "east")):
                Image.new("RGB", (512, 512), (n, 0, 0)).save(root / "images" / f"{name}.png")

            manifest = root / "split.json"
            manifest.write_text(json.dumps({
                "version": 1,
                "tiles": [
                    {"tile_id": name, "image": f"images/{name}.png", "mask": f"masks/{name}.png", "split": split}
                    for name, split in (("west", "validation"), ("east", "validation"), ("reserved", "holdout"))
                ],
            }), encoding="utf-8")
            selection = root / "selection.json"
            selection.write_text(json.dumps({
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            }), encoding="utf-8")

            args = argparse.Namespace(
                threads=1, selection=selection, device="cpu", manifest=manifest, data_root=root,
                split="validation", limit=None, seed=42, warmup=3,
            )
            with patch("agamotto.benchmark.load_predictor") as load, patch("agamotto.benchmark.torch.set_num_threads"):
                predictor = load.return_value
                predictor.device = torch.device("cpu")
                predictor.architecture = "test_architecture"
                predictor.checkpoint_path = root / "checkpoint.pt"
                predictor.epoch = 1
                predictor.threshold = 0.45
                report = run(args)

            load.assert_called_once_with(selection, device="cpu")
            self.assertEqual(predictor.predict.call_count, 5)
            self.assertEqual(report["tiles"], 2)
            self.assertEqual(report["warmup_calls"], 3)
            self.assertEqual({row["tile_id"] for row in report["per_tile"]}, {"east", "west"})
            self.assertEqual(report["threshold"], 0.45)
            self.assertEqual(
                report["warm_inference_ms"]["max"],
                max(row["warm_inference_ms"] for row in report["per_tile"]),
            )
