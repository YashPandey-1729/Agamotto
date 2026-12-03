"""Numerically stable binary cross-entropy plus soft road Dice loss."""

import torch
from torch import nn
from torch.nn import functional as F


class BCEDiceLoss(nn.Module):
    """BCEWithLogits + mean per-tile soft Dice loss, with equal weights."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError("Expected matching (batch, 1, height, width) logits and masks")
        # Float32 reductions avoid half-precision overflow on 512 x 512 masks.
        logits, target = logits.float(), target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probability = logits.sigmoid().flatten(1)
        truth = target.flatten(1)
        intersection = (probability * truth).sum(1)
        dice = (2 * intersection + 1.0) / (probability.sum(1) + truth.sum(1) + 1.0)
        return bce + (1 - dice).mean()
