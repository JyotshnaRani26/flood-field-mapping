"""Unit tests for -1 ignore mask handling and water segmentation metrics."""

import numpy as np
import torch

from src.metrics import MaskedBCEDiceLoss, compute_water_metrics, confusion_counts, metrics_from_counts


def test_ignore_minus_one_in_metrics() -> None:
    targets = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [0, 1, -1],
    ])
    # Predictions on -1 pixels are deliberately wrong/arbitrary and must be ignored
    preds = np.array([
        [1, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
    ])
    tp, fp, fn, valid = confusion_counts(preds, targets, ignore_value=-1)
    assert valid == 6
    assert (tp, fp, fn) == (2, 1, 1)

    m = compute_water_metrics(preds, targets, ignore_value=-1)
    assert np.isclose(m["iou"], 2 / 4)
    assert np.isclose(m["precision"], 2 / 3)
    assert np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["f1"], 2 / 3)


def test_all_ignored_returns_zero_metrics() -> None:
    targets = np.full((4, 4), -1, dtype=np.int64)
    preds = np.ones((4, 4), dtype=np.int64)
    tp, fp, fn, valid = confusion_counts(preds, targets)
    assert (tp, fp, fn, valid) == (0, 0, 0, 0)
    assert metrics_from_counts(tp, fp, fn) == {"iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_masked_bce_dice_loss_ignores_minus_one() -> None:
    loss_fn = MaskedBCEDiceLoss()
    logits = torch.tensor([[[[5.0, -5.0], [5.0, -5.0]]]], dtype=torch.float32)
    targets_a = torch.tensor([[[1, 0], [-1, -1]]], dtype=torch.long)
    targets_b = torch.tensor([[[1, 0], [0, 1]]], dtype=torch.long)

    # Loss with -1 on bottom row should be much smaller than when bottom row is inverted
    loss_a = loss_fn(logits, targets_a)
    loss_b = loss_fn(logits, targets_b)
    assert loss_a.item() < 0.05
    assert loss_b.item() > 1.0

    # All -1 pixels should yield exact 0 loss without NaN
    all_ignored = torch.full((1, 2, 2), -1, dtype=torch.long)
    loss_zero = loss_fn(logits, all_ignored)
    assert loss_zero.item() == 0.0
    assert not torch.isnan(loss_zero)
