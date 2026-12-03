"""Compare predicted road masks for aligned before and after photos."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoadChange:
    lost: np.ndarray
    gained: np.ndarray
    unchanged: np.ndarray

    @property
    def lost_fraction(self) -> float | None:
        lost = np.count_nonzero(self.lost)
        before = lost + np.count_nonzero(self.unchanged)
        return lost / before if before else None


def compare_road_masks(before: np.ndarray, after: np.ndarray) -> RoadChange:
    """Classify pixels as lost, gained, or detected in both road masks."""
    if before.ndim != 2 or before.shape != after.shape or before.size == 0:
        raise ValueError("The before and after road masks must have matching image dimensions.")
    if before.dtype != np.bool_ or after.dtype != np.bool_:
        raise ValueError("Road masks must contain boolean predictions.")
    return RoadChange(lost=before & ~after, gained=after & ~before, unchanged=before & after)


def change_overlay(image: np.ndarray, change: RoadChange) -> np.ndarray:
    """Highlight lost detections in red and gained detections in cyan."""
    if image.shape != (*change.lost.shape, 3):
        raise ValueError("The after photo and road masks must have matching image dimensions.")
    overlay = image.copy()
    overlay[change.lost] = 0.25 * image[change.lost] + 0.75 * np.array([255, 35, 45])
    overlay[change.gained] = 0.25 * image[change.gained] + 0.75 * np.array([10, 220, 235])
    return overlay
