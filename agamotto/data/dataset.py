"""Lazy, map-style data loading for road segmentation training."""

import json
import random
from pathlib import Path
from typing import TypedDict

import numpy as np

from .catalog import TilePair, read_pair, resolve_data_root
from .splits import MANIFEST_VERSION, SPLITS

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RoadSample(TypedDict):
    tile_id: str
    image: np.ndarray
    mask: np.ndarray


def normalize_rgb(image: np.ndarray) -> np.ndarray:
    """Convert HWC uint8 RGB to contiguous CHW float32 with ImageNet normalization."""
    scaled = image.astype(np.float32) / 255.0
    scaled -= IMAGENET_MEAN
    scaled /= IMAGENET_STD
    return np.ascontiguousarray(scaled.transpose(2, 0, 1))


def _augment_pair(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    turns = random.randrange(4)
    image, mask = np.rot90(image, turns), np.rot90(mask, turns)
    if random.randrange(2):
        image, mask = np.flip(image, axis=1), np.flip(mask, axis=1)
    return image, mask


class RoadTileDataset:
    """Map-style dataset compatible with the default PyTorch DataLoader collator."""

    def __init__(
        self,
        data_root: str | Path,
        manifest_path: str | Path,
        split: str,
        *,
        augment: bool | None = None,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}. Choose from {SPLITS}.")

        self.root = resolve_data_root(data_root)
        with Path(manifest_path).open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("version") != MANIFEST_VERSION:
            raise ValueError("Unsupported split manifest version. Regenerate it with the data CLI.")

        self.pairs = [
            TilePair(row["tile_id"], row["image"], row["mask"])
            for row in manifest["tiles"]
            if row["split"] == split
        ]
        if not self.pairs:
            raise ValueError(f"Split {split!r} has no tiles")
        self.augment = split == "train" if augment is None else augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> RoadSample:
        pair = self.pairs[index]
        image, mask = read_pair(self.root, pair)
        if self.augment:
            image, mask = _augment_pair(image, mask)
        return {
            "tile_id": pair.tile_id,
            "image": normalize_rgb(image),
            "mask": mask[None, ...].astype(np.float32, order="C"),
        }
