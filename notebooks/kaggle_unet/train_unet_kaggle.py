"""Kaggle GPU runner for U-Net flood segmentation on Sen1Floods11."""

import os
import subprocess
import sys
from pathlib import Path

EPOCHS = 50  # Full training (up to 50 epochs with early stopping patience=10)

repo_dir = Path("/tmp/repo")
if not repo_dir.exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/JyotshnaRani26/flood-field-mapping.git", str(repo_dir)],
        check=True,
    )
else:
    subprocess.run(["git", "-C", str(repo_dir), "pull"], check=True)

# Install segmentation-models-pytorch & rasterio if missing on Kaggle image
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "rasterio"],
    check=True,
)

os.chdir(repo_dir)

# Locate mounted Kaggle dataset root (contains S1Hand, LabelHand, splits)
data_root = Path("/kaggle/input/sen1floods11-s1hand")
if not (data_root / "S1Hand").exists():
    # Fallback search in case Kaggle nests under dataset slug
    for cand in Path("/kaggle/input").rglob("S1Hand"):
        data_root = cand.parent
        break
print(f"Using data_root={data_root}")

cmd = [
    sys.executable, "-m", "src.train_unet",
    "--data-root", str(data_root),
    "--out-dir", "/kaggle/working/outputs",
    "--baseline-json", str(repo_dir / "outputs" / "baseline_results.json"),
    "--epochs", str(EPOCHS),
    "--batch-size", "16",
    "--lr", "3e-4",
    "--patience", "10",
    "--num-workers", "2",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
