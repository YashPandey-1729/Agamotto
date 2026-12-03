"""Route between image coordinates on a predicted road centerline."""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, hypot, isfinite
from operator import index

import numpy as np
from skimage.morphology import skeletonize


Point = tuple[int, int]
_NEIGHBORS = tuple(
    (dx, dy, hypot(dx, dy))
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if dx or dy
)


@dataclass(frozen=True)
class RoadGraph:
    """An implicit weighted pixel graph, with foreground centerline pixels as nodes."""

    centerline: np.ndarray
    water: np.ndarray | None = None


@dataclass(frozen=True)
class RoadRoute:
    """Ordered (x, y) pixel coordinates after snapping, and their length in pixels."""

    points: tuple[Point, ...]
    length: float

    @property
    def start(self) -> Point:
        return self.points[0]

    @property
    def end(self) -> Point:
        return self.points[-1]


def build_road_graph(roads: np.ndarray, water: np.ndarray | None = None) -> RoadGraph:
    """Skeletonize predicted roads after removing flooded pixels."""
    dry = np.array(roads, dtype=bool, copy=True)
    if dry.ndim != 2 or not dry.size:
        raise ValueError("The road mask must be a non-empty two-dimensional image.")
    if water is not None:
        water = np.array(water, dtype=bool, copy=True)
        if water.shape != dry.shape:
            raise ValueError("The flood mask must match the road mask dimensions.")
        dry &= ~water
    return RoadGraph(skeletonize(dry), water)


def _snap(graph: RoadGraph, point: Point, radius: float, label: str) -> Point:
    try:
        x, y = point
        x, y = index(x), index(y)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Choose the {label} point on the image.") from exc
    height, width = graph.centerline.shape
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Choose the {label} point on the image.")
    if graph.water is not None and graph.water[y, x]:
        raise ValueError(f"The {label} point is flooded. Choose a dry point near a road.")

    reach = ceil(radius)
    left, top = max(0, x - reach), max(0, y - reach)
    right, bottom = min(width, x + reach + 1), min(height, y + reach + 1)
    rows, cols = np.nonzero(graph.centerline[top:bottom, left:right])
    if rows.size:
        distances = (cols + left - x) ** 2 + (rows + top - y) ** 2
        nearest = int(distances.argmin())  # Row-major order resolves equal distances consistently.
        if distances[nearest] <= radius * radius:
            return int(cols[nearest]) + left, int(rows[nearest]) + top
    raise ValueError(f"No usable road is close to the {label} point.")


def find_route(graph: RoadGraph, start: Point, end: Point, snap_radius: float = 24.0) -> RoadRoute:
    """Find a shortest route on dry predicted roads with Euclidean edge weights."""
    if not isfinite(snap_radius) or snap_radius < 0:
        raise ValueError("The snapping radius must be finite and non-negative.")
    if not np.any(graph.centerline):
        raise ValueError("No usable roads were found in this image.")
    start = _snap(graph, start, snap_radius, "start")
    end = _snap(graph, end, snap_radius, "end")
    centerline, water = graph.centerline, graph.water
    height, width = centerline.shape
    distances = {start: 0.0}
    previous: dict[Point, Point] = {}
    queue = [(hypot(start[0] - end[0], start[1] - end[1]), 0.0, start)]
    while queue:
        _, distance, point = heappop(queue)
        if distance > distances[point]:
            continue
        if point == end:
            points = [end]
            while points[-1] != start:
                points.append(previous[points[-1]])
            return RoadRoute(tuple(reversed(points)), distance)
        x, y = point
        for dx, dy, weight in _NEIGHBORS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height and centerline[ny, nx]):
                continue
            if water is not None and dx and dy and (water[y, nx] or water[ny, x]):
                continue  # Avoid cutting across a flooded corner between two dry pixels.
            neighbor = (nx, ny)
            proposed = distance + weight
            if proposed < distances.get(neighbor, float("inf")):
                distances[neighbor] = proposed
                previous[neighbor] = point
                priority = proposed + hypot(nx - end[0], ny - end[1])
                heappush(queue, (priority, proposed, neighbor))

    raise ValueError("No connected route was found between the selected points.")
