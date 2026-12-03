"""Infer groups from exact image duplicates and likely neighboring tile edges."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

EDGE_SAMPLES = 64
EDGE_BATCH_SIZE = 128


@dataclass(frozen=True)
class EdgeSettings:
    max_rmse: float = 12.0
    max_neighbor_ratio: float = 0.55
    min_contrast: float = 5.0


@dataclass(frozen=True)
class TileFingerprint:
    digest: bytes
    north: np.ndarray
    east: np.ndarray
    south: np.ndarray
    west: np.ndarray


@dataclass(frozen=True)
class MatchedSeam:
    tile_id: str
    neighbor_id: str
    direction: str
    edge_rmse: float


@dataclass(frozen=True)
class InferredGroups:
    by_tile: dict[str, str]
    seams: list[MatchedSeam]
    duplicate_tiles: int


def fingerprint_image(image: np.ndarray) -> TileFingerprint:
    def sample(edge: np.ndarray) -> np.ndarray:
        return edge.reshape(EDGE_SAMPLES, -1, 3).mean(axis=1).ravel()

    return TileFingerprint(
        digest=sha256(image.tobytes()).digest(),
        north=sample(image[0, :]),
        east=sample(image[:, -1]),
        south=sample(image[-1, :]),
        west=sample(image[:, 0]),
    )


def _closest_edges(
    source: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the two closest edges per tile, with bounded matrix memory."""
    neighbors = np.empty(len(source), dtype=np.intp)
    closest = np.empty(len(source))
    second = np.empty(len(source))
    target_norms = np.einsum("ij,ij->i", target, target)

    for start in range(0, len(source), EDGE_BATCH_SIZE):
        block = source[start : start + EDGE_BATCH_SIZE]
        indexes = slice(start, start + len(block))
        block_norms = np.einsum("ij,ij->i", block, block)
        squared = block_norms[:, None] + target_norms - 2 * (block @ target.T)
        rows = np.arange(len(block))
        squared[rows, start + rows] = np.inf
        neighbors[indexes] = nearest = squared.argmin(axis=1)
        closest[indexes] = squared[rows, nearest]
        squared[rows, nearest] = np.inf
        second[indexes] = squared.min(axis=1)

    dimensions = source.shape[1]
    return (
        neighbors,
        np.sqrt(np.maximum(closest, 0) / dimensions),
        np.sqrt(np.maximum(second, 0) / dimensions),
    )


def _match_edges(
    tile_ids: list[str],
    source: np.ndarray,
    target: np.ndarray,
    direction: str,
    settings: EdgeSettings,
) -> list[MatchedSeam]:
    neighbors, closest, next_closest = _closest_edges(source, target)
    reverse, _, reverse_next = _closest_edges(target, source)
    source_contrast = source.reshape(len(source), EDGE_SAMPLES, 3).std(axis=1).mean(axis=1)
    target_contrast = target.reshape(len(target), EDGE_SAMPLES, 3).std(axis=1).mean(axis=1)
    rows = np.arange(len(source))

    matched = (
        (reverse[neighbors] == rows)
        & (closest <= settings.max_rmse)
        & (closest < settings.max_neighbor_ratio * next_closest)
        & (closest < settings.max_neighbor_ratio * reverse_next[neighbors])
        & (source_contrast >= settings.min_contrast)
        & (target_contrast[neighbors] >= settings.min_contrast)
    )
    return [
        MatchedSeam(tile_ids[i], tile_ids[neighbors[i]], direction, round(float(closest[i]), 3))
        for i in np.flatnonzero(matched)
    ]


def infer_groups(
    fingerprints: dict[str, TileFingerprint], settings: EdgeSettings
) -> InferredGroups:
    """Keep connected seams and duplicate images together in the split."""
    tile_ids = sorted(fingerprints)
    parent = dict(zip(tile_ids, tile_ids))

    def root(tile_id: str) -> str:
        while parent[tile_id] != tile_id:
            parent[tile_id] = parent[parent[tile_id]]
            tile_id = parent[tile_id]
        return tile_id

    def join(first: str, second: str) -> None:
        left, right = sorted((root(first), root(second)))
        parent[right] = left

    representatives: dict[bytes, str] = {}
    for tile_id in tile_ids:
        digest = fingerprints[tile_id].digest
        first = representatives.setdefault(digest, tile_id)
        join(first, tile_id)

    unique_ids = list(representatives.values())
    seams = []
    if len(unique_ids) > 1:
        for side, opposite in (("east", "west"), ("south", "north")):
            source = np.stack([getattr(fingerprints[tile_id], side) for tile_id in unique_ids])
            target = np.stack([getattr(fingerprints[tile_id], opposite) for tile_id in unique_ids])
            seams.extend(_match_edges(unique_ids, source, target, side, settings))
        for seam in seams:
            join(seam.tile_id, seam.neighbor_id)

    return InferredGroups(
        by_tile={tile_id: root(tile_id) for tile_id in tile_ids},
        seams=seams,
        duplicate_tiles=len(tile_ids) - len(unique_ids),
    )
