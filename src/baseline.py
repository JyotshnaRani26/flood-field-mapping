"""VH threshold baseline for Sen1Floods11 (threshold tuned on validation split only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio

from src.dataset import load_split_pairs
from src.metrics import confusion_counts, metrics_from_counts


def load_vh_and_labels(data_root: Path, split: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load raw VH (dB) and label arrays for a split."""
    items = []
    for s1_path, lbl_path in load_split_pairs(data_root, split):
        with rasterio.open(s1_path) as src:
            vh = src.read(2).astype(np.float32)
        with rasterio.open(lbl_path) as src:
            lbl = src.read(1).astype(np.int64)
        items.append((vh, lbl))
    return items


def evaluate_threshold(
    items: list[tuple[np.ndarray, np.ndarray]],
    threshold_db: float,
) -> dict[str, float]:
    """Evaluate VH < threshold_db across all tiles in a split, ignoring -1."""
    total_tp = total_fp = total_fn = 0
    for vh, lbl in items:
        valid_vh = np.where(np.isnan(vh), 0.0, vh)
        pred = (valid_vh < threshold_db).astype(np.int64)
        tp, fp, fn, _ = confusion_counts(pred, lbl, ignore_value=-1)
        total_tp += tp
        total_fp += fp
        total_fn += fn
    return metrics_from_counts(total_tp, total_fp, total_fn)


def select_best_threshold_on_val(
    val_items: list[tuple[np.ndarray, np.ndarray]],
    candidates: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Select the VH threshold maximizing Water IoU on validation split only."""
    if candidates is None:
        candidates = np.arange(-24.0, -13.5, 0.5)

    best_thr = float(candidates[0])
    best_metrics = {"iou": -1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    for thr in candidates:
        m = evaluate_threshold(val_items, float(thr))
        if m["iou"] > best_metrics["iou"]:
            best_thr = float(thr)
            best_metrics = m
    return best_thr, best_metrics


def main() -> None:
    data_root = Path("data/sen1floods11")
    out_path = Path("outputs/baseline_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    val_items = load_vh_and_labels(data_root, "valid")
    best_thr, val_metrics = select_best_threshold_on_val(val_items)
    print(f"Selected VH threshold on validation: {best_thr:.1f} dB -> {val_metrics}")

    test_items = load_vh_and_labels(data_root, "test")
    test_metrics = evaluate_threshold(test_items, best_thr)
    print(f"Test ({len(test_items)} chips): {test_metrics}")

    bolivia_items = load_vh_and_labels(data_root, "bolivia")
    bolivia_metrics = evaluate_threshold(bolivia_items, best_thr)
    print(f"Bolivia ({len(bolivia_items)} chips): {bolivia_metrics}")

    results = {
        "model": "VH Threshold Baseline",
        "threshold_db": best_thr,
        "selection_split": "valid",
        "valid": val_metrics,
        "test": test_metrics,
        "bolivia": bolivia_metrics,
    }
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
