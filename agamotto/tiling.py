"""Run tile-sized inference and average road probabilities on the input grid."""

from collections.abc import Callable
from operator import index

import numpy as np

from .data.catalog import TILE_SIZE


DEFAULT_OVERLAP = 64


def _tile_starts(length: int, stride: int) -> tuple[int, ...]:
    last = max(0, length - TILE_SIZE)
    # Flush the final tile to the edge so it has as much real context as possible.
    return (*range(0, last, stride), last)


def _tile_probabilities(image: np.ndarray, predict_tile: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    height, width = image.shape[:2]
    if (height, width) != (TILE_SIZE, TILE_SIZE):
        padding = ((0, TILE_SIZE - height), (0, TILE_SIZE - width), (0, 0))
        image = np.pad(image, padding, mode="edge")
    scores = np.asarray(predict_tile(image), dtype=np.float32)
    if scores.shape != (TILE_SIZE, TILE_SIZE):
        raise ValueError(f"Expected a {TILE_SIZE} x {TILE_SIZE} probability map for each tile.")
    if not 0 <= scores.min() <= scores.max() <= 1:
        raise ValueError("Tile probabilities must be finite and between 0 and 1.")
    return scores[:height, :width]


def stitch_probabilities(
    image: np.ndarray, predict_tile_probabilities: Callable[[np.ndarray], np.ndarray],
    *, overlap: int = DEFAULT_OVERLAP,
) -> np.ndarray:
    """Return native-size probabilities with equal weight for each overlapping tile.

    Each model call receives a 512 x 512 RGB tile. Edge padding is only needed
    when an image dimension is shorter than the model's tile size.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or not image.size or image.dtype != np.uint8):
        raise ValueError("Expected a non-empty RGB image with uint8 pixels.")
    try:
        overlap = index(overlap)
    except TypeError as exc:
        raise ValueError("The tile overlap must be an integer number of pixels.") from exc
    if not 1 <= overlap < TILE_SIZE:
        raise ValueError(f"The tile overlap must be between 1 and {TILE_SIZE - 1} pixels.")

    height, width = image.shape[:2]
    if height <= TILE_SIZE and width <= TILE_SIZE:
        return _tile_probabilities(image, predict_tile_probabilities)

    stride = TILE_SIZE - overlap
    # Stream model outputs. Only the sum and visit count stay on the full image grid.
    total = np.zeros((height, width), dtype=np.float32)
    visits = np.zeros((height, width), dtype=np.uint32)
    for top in _tile_starts(height, stride):
        for left in _tile_starts(width, stride):
            window = (slice(top, top + TILE_SIZE), slice(left, left + TILE_SIZE))
            total[window] += _tile_probabilities(image[window], predict_tile_probabilities)
            visits[window] += 1

    np.divide(total, visits, out=total)
    return total
