"""Match flood masks to tiles and show the flooded share of predicted roads."""

from pathlib import PurePath

import numpy as np

from .data.catalog import MASK_THRESHOLD, TILE_SIZE
from .demo import _decode


def decode_flood_mask(
    content: bytes, *, expected_size: tuple[int, int] = (TILE_SIZE, TILE_SIZE), allow_jpeg: bool = False,
) -> np.ndarray:
    """Decode a mask matching the aerial image, with opaque white pixels marking water."""
    formats = {"PNG", "JPEG"} if allow_jpeg else {"PNG"}
    description = "black-and-white PNG or JPG flood mask" if allow_jpeg else "black-and-white PNG flood mask"
    mask = _decode(
        content, formats, {"1", "L", "LA", "P", "RGB", "RGBA"},
        description, convert_mode="RGBA", expected_size=expected_size,
    )
    return (mask >= MASK_THRESHOLD).all(axis=2)


def flood_overlay(
    image: np.ndarray, roads: np.ndarray, water: np.ndarray,
) -> tuple[np.ndarray, float | None]:
    """Overlay dry roads in green and submerged roads in red; return the dry fraction."""
    if image.shape != (*roads.shape, 3) or water.shape != roads.shape or roads.ndim != 2:
        raise ValueError("The aerial tile, road mask, and flood mask must have matching dimensions.")

    usable = roads & ~water
    submerged = roads & water
    overlay = image.copy()
    overlay[usable] = 0.25 * image[usable] + 0.75 * np.array([0, 230, 70])
    overlay[submerged] = 0.25 * image[submerged] + 0.75 * np.array([255, 35, 45])

    total_roads = np.count_nonzero(roads)
    return overlay, np.count_nonzero(usable) / total_roads if total_roads else None


def match_flood_masks(
    tile_names: list[str], flood_names: list[str],
) -> tuple[dict[int, int], list[str]]:
    """Match one tile directly or batch inputs by stem and the optional _flood suffix."""
    if len(tile_names) == len(flood_names) == 1:
        return {0: 0}, []

    tile_stems = [PurePath(name).stem.casefold() for name in tile_names]
    candidates: dict[int, list[int]] = {}
    warnings = []
    for mask_index, name in enumerate(flood_names):
        stem = PurePath(name).stem.casefold()
        matches = [i for i, tile in enumerate(tile_stems) if stem in (tile, f"{tile}_flood")]
        if len(matches) > 1:
            warnings.append(f"Flood mask '{name}' matches multiple tiles. Use distinct tile and mask names.")
        elif not matches:
            warnings.append(f"Flood mask '{name}' has no matching aerial tile.")
        else:
            candidates.setdefault(matches[0], []).append(mask_index)

    pairs = {}
    for tile_index, masks in candidates.items():
        if len(masks) == 1:
            pairs[tile_index] = masks[0]
        else:
            warnings.append(f"Tile '{tile_names[tile_index]}' has multiple flood masks. Upload only one.")
    return pairs, warnings
