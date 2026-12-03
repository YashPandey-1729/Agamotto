"""Propose short, probability-supported links between predicted road ends."""

from collections import Counter
from dataclasses import dataclass
from math import hypot

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.draw import line
from skimage.morphology import skeletonize

Pixel = tuple[int, int]

# Distances are in native tile pixels. Cap lateral drift independently of the
# angle test so long diagonals cannot hop between close, parallel roads.
MAX_BRIDGE_DISTANCE = 12.0
MAX_LATERAL_OFFSET = 1.5
MIN_ALIGNMENT = 0.866  # Approximately 30 degrees.
TANGENT_STEPS = 8
MIN_TANGENT_LENGTH = 4.0
MIN_TANGENT_STRAIGHTNESS = 0.8
MIN_PROBABILITY_RATIO = 0.40
MEAN_PROBABILITY_RATIO = 0.72

_NEIGHBORS = tuple((dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)
_FOOTPRINT = ((0, 0), *_NEIGHBORS)
_CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)
_DEGREE = _CONNECTIVITY.copy()
_DEGREE[1, 1] = 0


@dataclass(frozen=True)
class Bridge:
    start: Pixel
    end: Pixel
    pixels: tuple[Pixel, ...]
    mean_probability: float


@dataclass(frozen=True)
class RepairResult:
    added: np.ndarray
    bridges: tuple[Bridge, ...]


@dataclass(frozen=True)
class _Endpoint:
    point: Pixel
    outward: np.ndarray
    component: int


def _endpoints(original: np.ndarray, labels: np.ndarray) -> list[_Endpoint]:
    skeleton = skeletonize(original.copy(order="C"))
    degree = ndimage.convolve(skeleton.astype(np.uint8), _DEGREE, mode="constant")
    padded = np.pad(skeleton, 1)
    height, width = skeleton.shape
    endpoints = []

    for r, c in np.argwhere(skeleton & (degree == 1)).tolist():
        if not (0 < r < height - 1 and 0 < c < width - 1):
            continue
        point = (r, c)
        previous, current = None, point
        traced_length = 0.0
        for _ in range(TANGENT_STEPS):
            row, col = current
            onward = [
                (row + dr, col + dc) for dr, dc in _NEIGHBORS
                if (row + dr, col + dc) != previous and padded[row + dr + 1, col + dc + 1]
            ]
            if len(onward) != 1:
                break
            previous, current = current, onward[0]
            traced_length += hypot(row - current[0], col - current[1])

        direction = np.subtract(point, current, dtype=float)
        length = np.linalg.norm(direction)
        if length >= max(MIN_TANGENT_LENGTH, MIN_TANGENT_STRAIGHTNESS * traced_length):
            endpoints.append(_Endpoint(point, direction / length, int(labels[point])))
    return endpoints


def _bridge(
    start: _Endpoint,
    end: _Endpoint,
    padded_labels: np.ndarray,
    probabilities: np.ndarray,
    blocked: np.ndarray | None,
    threshold: float,
) -> Bridge | None:
    if start.component == end.component:
        return None

    displacement = np.subtract(end.point, start.point, dtype=float)
    distance = np.linalg.norm(displacement)
    for direction, chord in ((start.outward, displacement), (end.outward, -displacement)):
        if np.dot(direction, chord) < MIN_ALIGNMENT * distance:
            return None
        if abs(direction[0] * chord[1] - direction[1] * chord[0]) > MAX_LATERAL_OFFSET:
            return None

    rows, columns = line(*start.point, *end.point)
    if blocked is not None and np.any(blocked[rows, columns]):
        return None
    along = padded_labels[rows + 1, columns + 1]
    missing = np.flatnonzero(along == 0)
    if not missing.size:
        return None
    first, last = missing[0], missing[-1]
    if (
        missing.size != last - first + 1
        or not np.all(along[:first] == start.component)
        or not np.all(along[last + 1:] == end.component)
    ):
        return None

    rows, columns = rows[missing], columns[missing]
    scores = probabilities[rows, columns]
    mean = float(scores.mean())
    if scores.min() < max(0.08, MIN_PROBABILITY_RATIO * threshold):
        return None
    if mean < max(0.12, MEAN_PROBABILITY_RATIO * threshold):
        return None

    # A new pixel is connected to any original foreground in its 3x3 neighborhood.
    neighbors = padded_labels[rows[:, None, None] + np.arange(3)[None, :, None],
                              columns[:, None, None] + np.arange(3)[None, None, :]]
    if not np.isin(neighbors, (0, start.component, end.component)).all():
        return None

    return Bridge(start.point, end.point, tuple(zip(rows.tolist(), columns.tolist())), mean)


def _non_overlapping(bridges: list[Bridge]) -> list[Bridge]:
    """Exclude bridges whose added pixels could touch another proposed bridge."""
    owners: dict[Pixel, int] = {}
    conflicts = set()
    for index, bridge in enumerate(bridges):
        for row, col in bridge.pixels:
            for dr, dc in _FOOTPRINT:
                owner = owners.get((row + dr, col + dc))
                if owner is not None and owner != index:
                    conflicts.update((index, owner))
            owners.setdefault((row, col), index)
    return [bridge for index, bridge in enumerate(bridges) if index not in conflicts]


def repair_gaps(
    original: np.ndarray,
    probabilities: np.ndarray,
    *,
    water: np.ndarray | None = None,
    threshold: float = 0.25,
) -> RepairResult:
    """Return only proposed new pixels and their bridges; leave the input mask intact.

    The optional water mask excludes the entire line and its one-pixel halo.
    Without a water mask, geometric and probability gates still apply.
    """
    original = np.asarray(original, dtype=bool)
    probabilities = np.asarray(probabilities)
    if original.ndim != 2 or probabilities.shape != original.shape:
        raise ValueError("The original mask and probabilities must be matching 2-D arrays.")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Road probabilities must be finite values between 0 and 1.")
    if not 0 < threshold < 1:
        raise ValueError("The road probability threshold must lie between 0 and 1.")

    added = np.zeros_like(original)
    blocked = None
    if water is not None:
        water = np.asarray(water, dtype=bool)
        if water.shape != original.shape:
            raise ValueError("The water mask must match the original road mask.")
        blocked = ndimage.binary_dilation(water, structure=_CONNECTIVITY)

    labels, component_count = ndimage.label(original, structure=_CONNECTIVITY)
    if component_count < 2:
        return RepairResult(added, ())
    endpoints = _endpoints(original, labels)
    if len(endpoints) < 2:
        return RepairResult(added, ())

    padded_labels = np.pad(labels, 1)
    pairs = cKDTree([endpoint.point for endpoint in endpoints]).query_pairs(
        MAX_BRIDGE_DISTANCE, output_type="ndarray",
    )
    candidates = []
    for i, j in pairs:
        bridge = _bridge(endpoints[i], endpoints[j], padded_labels, probabilities, blocked, threshold)
        if bridge is not None:
            candidates.append(bridge)

    counts = Counter(point for bridge in candidates for point in (bridge.start, bridge.end))
    unique = [bridge for bridge in candidates if counts[bridge.start] == counts[bridge.end] == 1]
    ordered = sorted(_non_overlapping(unique), key=lambda link: (-link.mean_probability, link.start, link.end))

    parent = list(range(component_count + 1))

    def root(component: int) -> int:
        while parent[component] != component:
            parent[component] = parent[parent[component]]
            component = parent[component]
        return component

    accepted = []
    for bridge in ordered:
        a, b = root(int(labels[bridge.start])), root(int(labels[bridge.end]))
        if a != b:
            parent[b] = a
            rows, columns = zip(*bridge.pixels)
            added[rows, columns] = True
            accepted.append(bridge)
    return RepairResult(added, tuple(accepted))
