"""Water segmentation metrics and masked loss helpers (ignoring -1 labels)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def confusion_counts(
    preds: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    ignore_value: int = -1,
) -> tuple[int, int, int, int]:
    """Compute (tp, fp, fn, valid_pixels) for binary water masks, ignoring ignore_value."""
    if isinstance(preds, torch.Tensor):
        preds_np = preds.detach().cpu().numpy()
    else:
        preds_np = np.asarray(preds)
    if isinstance(targets, torch.Tensor):
        targets_np = targets.detach().cpu().numpy()
    else:
        targets_np = np.asarray(targets)

    valid = targets_np != ignore_value
    p = preds_np[valid].astype(bool)
    t = targets_np[valid] == 1

    tp = int(np.logical_and(p, t).sum())
    fp = int(np.logical_and(p, np.logical_not(t)).sum())
    fn = int(np.logical_and(np.logical_not(p), t).sum())
    return tp, fp, fn, int(valid.sum())


def metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute water IoU, precision, recall, and F1 from confusion counts."""
    iou_denom = tp + fp + fn
    prec_denom = tp + fp
    rec_denom = tp + fn

    iou = tp / iou_denom if iou_denom > 0 else 0.0
    precision = tp / prec_denom if prec_denom > 0 else 0.0
    recall = tp / rec_denom if rec_denom > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compute_water_metrics(
    preds: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    ignore_value: int = -1,
) -> dict[str, float]:
    """Compute water IoU, precision, recall, and F1 while ignoring ignore_value."""
    tp, fp, fn, _ = confusion_counts(preds, targets, ignore_value=ignore_value)
    return metrics_from_counts(tp, fp, fn)


class MaskedBCEDiceLoss(nn.Module):
    """BCE + Dice loss for binary segmentation that ignores pixels with label == -1."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute masked BCE + Dice loss.

        logits: (B, 1, H, W) raw logits
        targets: (B, H, W) or (B, 1, H, W) with values in {-1, 0, 1}
        """
        if targets.ndim == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits.squeeze(1)

        valid = targets != -1
        if not torch.any(valid):
            return logits.sum() * 0.0

        valid_logits = logits[valid]
        valid_targets = targets[valid].float()

        bce = F.binary_cross_entropy_with_logits(valid_logits, valid_targets)

        probs = torch.sigmoid(logits) * valid.float()
        t_clean = torch.where(valid, targets.float(), torch.zeros_like(targets, dtype=torch.float32))
        inter = (probs * t_clean).sum()
        denom = probs.sum() + t_clean.sum()
        dice_loss = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)

        return self.bce_weight * bce + self.dice_weight * dice_loss
