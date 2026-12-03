"""Per-tile road IoU and F1, excluding background from the scores."""

import torch


def road_scores(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    """Return one IoU and F1 per tile. Empty truth + empty prediction scores 1."""
    if not 0 < threshold < 1:
        raise ValueError("Probability threshold must lie strictly between 0 and 1")
    if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Expected matching (batch, 1, height, width) logits and masks")
    predicted = logits.float().sigmoid().flatten(1) >= threshold
    truth = target.flatten(1) >= 0.5
    intersection = (predicted & truth).sum(1).float()
    union = (predicted | truth).sum(1).float()
    size_sum = predicted.sum(1) + truth.sum(1)
    iou = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
    f1 = torch.where(size_sum > 0, 2 * intersection / size_sum.clamp_min(1), 1.0)
    return iou, f1
