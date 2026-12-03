import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from agamotto.data import RoadTileDataset
from agamotto.data.grouping import EdgeSettings, fingerprint_image, infer_groups
from agamotto.data.splits import DEFAULT_RATIOS, MANIFEST_VERSION, SPLITS, assign_splits, write_manifest


class GroupSplitTest(unittest.TestCase):
    def test_connects_neighboring_tiles_and_identical_images(self):
        rng = np.random.default_rng(5)
        west, center, south, unrelated = rng.integers(0, 256, (4, 512, 512, 3), dtype=np.uint8)
        center[:, 0] = west[:, -1]
        south[0, :] = center[-1, :]
        images = {"west": west, "center": center, "south": south, "copy": west, "other": unrelated}

        fingerprints = {tile_id: fingerprint_image(image) for tile_id, image in images.items()}
        groups = infer_groups(fingerprints, EdgeSettings())

        self.assertEqual(groups.duplicate_tiles, 1)
        self.assertEqual(len(groups.seams), 2)
        self.assertEqual(len({groups.by_tile[key] for key in ("west", "center", "south", "copy")}), 1)
        self.assertNotEqual(groups.by_tile["other"], groups.by_tile["west"])

    def test_assignments_are_reproducible_and_groups_stay_intact(self):
        groups = {f"tile_{index:02}": str(index // 2) for index in range(40)}
        assignments = assign_splits(groups, 42, DEFAULT_RATIOS)

        reversed_groups = dict(reversed(list(groups.items())))
        self.assertEqual(assignments, assign_splits(reversed_groups, 42, DEFAULT_RATIOS))
        self.assertEqual(set(assignments), set(groups))
        self.assertEqual(set(assignments.values()), set(SPLITS))
        splits_by_group = defaultdict(set)
        for tile_id, split in assignments.items():
            splits_by_group[groups[tile_id]].add(split)
        self.assertTrue(all(len(splits) == 1 for splits in splits_by_group.values()))


class RoadTileDatasetTest(unittest.TestCase):
    def test_train_augmentation_preserves_alignment_and_binary_threshold(self):
        road = np.zeros((512, 512), dtype=bool)
        road[3:10, 40:56] = True
        rgb = np.repeat((road.astype(np.uint8) * 255)[..., None], 3, axis=2)
        gray = np.where(road, 128, 127).astype(np.uint8)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            Image.fromarray(rgb).save(root / "images/tile.png")
            Image.fromarray(gray).save(root / "masks/tile.png")
            manifest = root / "split.json"
            row = {
                "tile_id": "tile",
                "image": "images/tile.png",
                "mask": "masks/tile.png",
                "split": "train",
            }
            write_manifest(manifest, {"version": MANIFEST_VERSION, "tiles": [row]})

            dataset = RoadTileDataset(root, manifest, "train")
            with patch("agamotto.data.dataset.random.randrange", side_effect=[1, 1]):
                sample = dataset[0]

        expected = np.flip(np.rot90(road), axis=1)
        self.assertEqual(sample["tile_id"], "tile")
        self.assertEqual(sample["image"].shape, (3, 512, 512))
        self.assertEqual(sample["mask"].shape, (1, 512, 512))
        for key in ("image", "mask"):
            self.assertEqual(sample[key].dtype, np.float32)
            self.assertTrue(sample[key].flags.c_contiguous)
        np.testing.assert_array_equal(sample["image"][0] > 0, expected)
        np.testing.assert_array_equal(sample["mask"][0], expected.astype(np.float32))
