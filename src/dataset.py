"""PyTorch Dataset and preprocessing for Sen1Floods11 v1.1 Sentinel-1 chips."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

S1_MIN_DB = -30.0
S1_MAX_DB = 0.0


def preprocess_s1_db(s1_db: np.ndarray) -> np.ndarray:
    """Clip VV/VH dB to [-30, 0] and scale to [0, 1].

    Args:
        s1_db: Array of shape (2, H, W) in dB (band 0 = VV, band 1 = VH).
    """
    arr = np.nan_to_num(
        s1_db.astype(np.float32),
        nan=S1_MIN_DB,
        posinf=S1_MAX_DB,
        neginf=S1_MIN_DB,
    )
    arr = np.clip(arr, S1_MIN_DB, S1_MAX_DB)
    return (arr - S1_MIN_DB) / (S1_MAX_DB - S1_MIN_DB)


def load_split_pairs(
    data_root: Path,
    split: str,
) -> list[tuple[Path, Path]]:
    """Return list of (s1_path, label_path) for 'train', 'valid', 'test', or 'bolivia'."""
    csv_map = {
        "train": "flood_train_data.csv",
        "valid": "flood_valid_data.csv",
        "test": "flood_test_data.csv",
        "bolivia": "flood_bolivia_data.csv",
    }
    if split not in csv_map:
        raise ValueError(f"Unknown split: {split!r}. Expected one of {list(csv_map)}")

    csv_path = data_root / "splits" / csv_map[split]
    pairs: list[tuple[Path, Path]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            s1_name, lbl_name = row[0].strip(), row[1].strip()
            if s1_name.lower().endswith(".tif"):
                pairs.append((data_root / "S1Hand" / s1_name, data_root / "LabelHand" / lbl_name))
    return pairs


class Sen1Floods11Dataset(Dataset):
    """Sen1Floods11 v1.1 hand-labelled Sentinel-1 dataset."""

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        crop_size: int | None = 256,
        augment: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.crop_size = crop_size
        self.augment = augment
        self.pairs = load_split_pairs(self.data_root, split)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s1_path, lbl_path = self.pairs[idx]
        with rasterio.open(s1_path) as src:
            s1_raw = src.read([1, 2]).astype(np.float32)
        with rasterio.open(lbl_path) as src:
            label = src.read(1).astype(np.int64)

        image = preprocess_s1_db(s1_raw)

        if self.crop_size is not None:
            _, h, w = image.shape
            ch = min(self.crop_size, h)
            cw = min(self.crop_size, w)
            top = random.randint(0, h - ch)
            left = random.randint(0, w - cw)
            image = image[:, top : top + ch, left : left + cw]
            label = label[top : top + ch, left : left + cw]

        if self.augment:
            if random.random() < 0.5:
                image = np.flip(image, axis=2).copy()
                label = np.flip(label, axis=1).copy()
            if random.random() < 0.5:
                image = np.flip(image, axis=1).copy()
                label = np.flip(label, axis=0).copy()
            k = random.randint(0, 3)
            if k > 0:
                image = np.rot90(image, k, axes=(1, 2)).copy()
                label = np.rot90(label, k, axes=(0, 1)).copy()

        return torch.from_numpy(image), torch.from_numpy(label)
