"""Train U-Net (ResNet-34 encoder) on Sen1Floods11 S1 chips and evaluate on test & Bolivia."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from src.dataset import Sen1Floods11Dataset, load_split_pairs
from src.metrics import MaskedBCEDiceLoss, confusion_counts, metrics_from_counts


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: MaskedBCEDiceLoss,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[float, dict[str, float], list[dict]]:
    """Evaluate model on a full-chip split, returning (avg_loss, metrics, per_chip_stats)."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    total_tp = total_fp = total_fn = 0
    per_chip: list[dict] = []

    for idx, (images, targets) in enumerate(loader):
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = loss_fn(logits, targets)
        total_loss += float(loss.item())
        n_batches += 1

        probs = torch.sigmoid(logits).squeeze(1)
        preds = (probs >= threshold).long()

        for b in range(images.shape[0]):
            tp, fp, fn, valid = confusion_counts(preds[b], targets[b], ignore_value=-1)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            chip_m = metrics_from_counts(tp, fp, fn)
            per_chip.append({
                "index": idx * loader.batch_size + b,
                "iou": chip_m["iou"],
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "valid": valid,
                "has_water": (tp + fn) > 0,
            })

    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss, metrics_from_counts(total_tp, total_fp, total_fn), per_chip


def plot_curves(history: list[dict], out_path: Path) -> None:
    """Save train/val loss and val IoU curves."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_iou = [h["val_iou"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    axes[0].plot(epochs, train_loss, label="Train loss")
    axes[0].plot(epochs, val_loss, label="Val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE + Dice Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, val_iou, color="tab:green", marker="o", markersize=3, label="Val Water IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Water IoU")
    axes[1].set_title("Validation Water IoU")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_example_predictions(
    model: torch.nn.Module,
    dataset: Sen1Floods11Dataset,
    per_chip: list[dict],
    device: torch.device,
    out_path: Path,
    threshold: float = 0.5,
) -> None:
    """Save 6 example predictions (3 best + 3 worst/failures among water-containing chips)."""
    water_chips = [c for c in per_chip if c["has_water"]]
    if len(water_chips) < 6:
        water_chips = per_chip
    water_chips_sorted = sorted(water_chips, key=lambda c: c["iou"])
    selected = water_chips_sorted[:3] + water_chips_sorted[-3:]

    model.eval()
    fig, axes = plt.subplots(len(selected), 3, figsize=(10.5, 3.0 * len(selected)), dpi=140)
    if len(selected) == 1:
        axes = axes[None, :]

    for row_i, item in enumerate(selected):
        idx = item["index"]
        img_t, lbl_t = dataset[idx]
        logits = model(img_t.unsqueeze(0).to(device))
        pred = (torch.sigmoid(logits).squeeze().cpu().numpy() >= threshold).astype(np.float32)

        vh = img_t[1].numpy()  # scaled [0, 1] corresponding to [-30, 0] dB
        lbl = lbl_t.numpy()
        lbl_vis = np.where(lbl == -1, 0.5, lbl.astype(np.float32))
        chip_name = dataset.pairs[idx][0].stem.replace("_S1Hand", "")
        tag = "Failure" if row_i < 3 else "Good"

        axes[row_i, 0].imshow(vh, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row_i, 0].set_title(f"{tag}: {chip_name}\nVH (scaled)", fontsize=8.5)
        axes[row_i, 1].imshow(lbl_vis, cmap="Blues", vmin=0.0, vmax=1.0)
        axes[row_i, 1].set_title("Ground truth (grey = -1)", fontsize=8.5)
        axes[row_i, 2].imshow(pred, cmap="Blues", vmin=0.0, vmax=1.0)
        axes[row_i, 2].set_title(f"U-Net pred (IoU={item['iou']:.3f})", fontsize=8.5)

        for c_i in range(3):
            axes[row_i, c_i].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/sen1floods11"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--baseline-json", type=Path, default=Path("outputs/baseline_results.json"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | epochs={args.epochs} | batch_size={args.batch_size}")

    train_ds = Sen1Floods11Dataset(args.data_root, "train", crop_size=256, augment=True)
    val_ds = Sen1Floods11Dataset(args.data_root, "valid", crop_size=None, augment=False)
    test_ds = Sen1Floods11Dataset(args.data_root, "test", crop_size=None, augment=False)
    bolivia_ds = Sen1Floods11Dataset(args.data_root, "bolivia", crop_size=None, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=args.num_workers)
    bolivia_loader = DataLoader(bolivia_ds, batch_size=4, shuffle=False, num_workers=args.num_workers)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=2,
        classes=1,
    ).to(device)
    loss_fn = MaskedBCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_iou = -1.0
    best_epoch = 0
    no_improve = 0
    best_ckpt = args.out_dir / "unet_resnet34_best.pt"
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(n_batches, 1)
        val_loss, val_metrics, _ = evaluate_split(model, val_loader, loss_fn, device)
        val_iou = val_metrics["iou"]
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_iou": round(val_iou, 5),
            "val_f1": round(val_metrics["f1"], 5),
        })
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_iou={val_iou:.4f} | val_f1={val_metrics['f1']:.4f}"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, val_iou={best_val_iou:.4f})")
                break

    plot_curves(history, args.out_dir / "unet_training_curves.png")

    # Load best checkpoint (selected on validation only) and score test & Bolivia once
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    _, val_best, _ = evaluate_split(model, val_loader, loss_fn, device)
    _, test_metrics, test_per_chip = evaluate_split(model, test_loader, loss_fn, device)
    _, bolivia_metrics, _ = evaluate_split(model, bolivia_loader, loss_fn, device)

    save_example_predictions(
        model, test_ds, test_per_chip, device, args.out_dir / "unet_examples.png"
    )

    results = {
        "model": "U-Net (ResNet-34)",
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "valid": val_best,
        "test": test_metrics,
        "bolivia": bolivia_metrics,
        "history": history,
    }
    (args.out_dir / "unet_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write comparison table if baseline exists
    rows = []
    if args.baseline_json.exists():
        base = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        for split in ("valid", "test", "bolivia"):
            m = base[split]
            rows.append({
                "model": f"VH Threshold ({base['threshold_db']:.1f} dB)",
                "split": split,
                "iou": round(m["iou"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
            })
    for split in ("valid", "test", "bolivia"):
        m = results[split]
        rows.append({
            "model": f"U-Net ResNet-34 (ep {best_epoch})",
            "split": split,
            "iou": round(m["iou"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
        })

    table_csv = args.out_dir / "results_table.csv"
    with table_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "split", "iou", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Results Summary ===")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
