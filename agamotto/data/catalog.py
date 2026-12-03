"""Discover and decode the image–mask pairs supplied for ML-M1."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

TILE_SIZE = 512
MASK_THRESHOLD = 128
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MASK_EXTENSIONS = {".png"}


@dataclass(frozen=True)
class TilePair:
    tile_id: str
    image: str
    mask: str


def resolve_data_root(path: str | Path) -> Path:
    root = Path(path).resolve()
    # The supplied archive has an extra ML-M1_road_tiles directory.
    for candidate in (root, root / "ML-M1_road_tiles"):
        if (candidate / "images").is_dir() and (candidate / "masks").is_dir():
            return candidate
    raise ValueError(f"Expected images/ and masks/ under {root}")


def _index_directory(directory: Path, extensions: set[str]) -> dict[str, str]:
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in files:
                raise ValueError(f"Duplicate tile ID {path.stem!r} in {directory}")
            files[path.stem] = f"{directory.name}/{path.name}"
    return files


def discover_pairs(root: Path) -> list[TilePair]:
    images = _index_directory(root / "images", IMAGE_EXTENSIONS)
    masks = _index_directory(root / "masks", MASK_EXTENSIONS)
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        raise ValueError(
            f"Unpaired tiles: {len(missing_masks)} missing masks {missing_masks[:5]}, "
            f"{len(missing_images)} missing images {missing_images[:5]}"
        )
    if not images:
        raise ValueError(f"No image–mask pairs found under {root}")
    return [TilePair(tile_id, images[tile_id], masks[tile_id]) for tile_id in sorted(images)]


def _read_tile(path: Path, formats: set[str], modes: set[str]) -> np.ndarray:
    try:
        with Image.open(path) as tile:
            if tile.format not in formats or tile.mode not in modes:
                raise ValueError(f"expected {sorted(formats)} in mode {sorted(modes)}")
            if tile.size != (TILE_SIZE, TILE_SIZE):
                raise ValueError(f"expected {TILE_SIZE} × {TILE_SIZE}, found {tile.size}")
            return np.asarray(tile.convert("L") if tile.mode == "1" else tile)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid tile {path}: {exc}") from exc


def read_pair(root: Path, pair: TilePair) -> tuple[np.ndarray, np.ndarray]:
    """Return an RGB uint8 array and an aligned boolean road mask."""
    image = _read_tile(root / pair.image, {"JPEG", "PNG"}, {"RGB"})
    mask = _read_tile(root / pair.mask, {"PNG"}, {"1", "L"})
    return image, mask >= MASK_THRESHOLD
