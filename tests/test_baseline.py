import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-train.txt for baseline tests") from exc

from agamotto.losses import BCEDiceLoss
from agamotto.model import BASELINE_ARCHITECTURE
from agamotto.train import run, validate


class BaselineTrainingTest(unittest.TestCase):
    def test_validation_uses_tile_mean_with_an_uneven_last_batch(self):
        tiles = [
            {"image": torch.full((1, 2, 2), logit), "mask": torch.ones(1, 2, 2)}
            for logit in (10.0, 10.0, -10.0)
        ]
        loader = torch.utils.data.DataLoader(tiles, batch_size=2)
        metrics = validate(torch.nn.Identity(), loader, BCEDiceLoss(), torch.device("cpu"), 0.5)

        self.assertAlmostEqual(metrics["road_iou"], 2 / 3)
        self.assertAlmostEqual(metrics["road_f1"], 2 / 3)

    def test_run_only_loads_train_and_validation_and_saves_each_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            mask = np.zeros((512, 512), dtype=np.uint8)
            mask[:, 100:120] = 255
            image = np.repeat(mask[..., None], 3, axis=2)
            rows = []
            for split in ("train", "validation", "holdout"):
                row = {
                    "tile_id": split,
                    "image": f"images/{split}.png",
                    "mask": f"masks/{split}.png",
                    "split": split,
                }
                rows.append(row)
                if split != "holdout":
                    Image.fromarray(image).save(root / row["image"])
                    Image.fromarray(mask).save(root / row["mask"])
            manifest = root / "split.json"
            manifest.write_text(json.dumps({"version": 1, "tiles": rows}), encoding="utf-8")
            output = root / "baseline"
            args = argparse.Namespace(
                data_root=root, manifest=manifest, output=output, epochs=2, batch_size=1,
                workers=0, lr=0.001, seed=42, threshold=0.5, device="cpu",
            )
            with patch("agamotto.train.build_model", return_value=torch.nn.Conv2d(3, 1, 1)) as model:
                summary = run(args)
            model.assert_called_once_with(BASELINE_ARCHITECTURE, pretrained=True)

            history = json.loads((output / "history.json").read_text(encoding="utf-8"))["epochs"]
            self.assertEqual([row["epoch"] for row in history], [1, 2])
            self.assertTrue(all((output / row["checkpoint"]).is_file() for row in history))
            self.assertEqual(summary["best"], max(history, key=lambda row: row["validation"]["road_iou"]))

            checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["epoch"], summary["best"]["epoch"])
            self.assertEqual(checkpoint["config"]["train_tiles"], 1)
            self.assertEqual(checkpoint["config"]["validation_tiles"], 1)
            self.assertIn("model_state_dict", checkpoint)
            with self.assertRaisesRegex(ValueError, "Output already exists"):
                run(args)
