"""Export lightweight EPSG:4326 RGBA PNG overlay of U-Net new flood for the Streamlit map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
import torch

from src.phase4_flood_fields import (
    JRC_OCC,
    JRC_PERM_OCC_THRESHOLD,
    S1_AFTER,
    S1_BEFORE,
    UNET_CKPT,
    load_unet,
    predict_tiled_unet,
)


def main() -> None:
    out_png = Path("outputs/unet_new_flood_overlay.png")
    out_bounds = Path("outputs/unet_new_flood_bounds.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with rasterio.open(S1_BEFORE) as sb, rasterio.open(S1_AFTER) as sa, rasterio.open(JRC_OCC) as sj:
        s1_before = sb.read([1, 2]).astype(np.float32)
        s1_after = sa.read([1, 2]).astype(np.float32)
        h, w = sb.height, sb.width
        src_crs = sb.crs
        src_transform = sb.transform
        src_bounds = sb.bounds
        jrc_occ = sj.read(1)[:h, :w]

    perm_water = jrc_occ >= JRC_PERM_OCC_THRESHOLD
    model = load_unet(UNET_CKPT, device)
    unet_before, _ = predict_tiled_unet(model, s1_before, device)
    unet_after, _ = predict_tiled_unet(model, s1_after, device)
    unet_new_flood = (unet_after & (~unet_before) & (~perm_water)).astype(np.uint8)

    dst_crs = "EPSG:4326"
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, dst_crs, w, h, *src_bounds
    )
    dst_mask = np.zeros((dst_h, dst_w), dtype=np.uint8)
    reproject(
        source=unet_new_flood,
        destination=dst_mask,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest,
    )

    rgba = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
    flood_px = dst_mask == 1
    rgba[flood_px] = [30, 100, 230, 145]  # semi-transparent blue
    Image.fromarray(rgba, mode="RGBA").save(out_png, optimize=True)

    west = dst_transform.c
    north = dst_transform.f
    east = west + dst_w * dst_transform.a
    south = north + dst_h * dst_transform.e
    bounds_dict = {"bounds": [[south, west], [north, east]]}
    out_bounds.write_text(json.dumps(bounds_dict, indent=2), encoding="utf-8")
    print(f"Saved {out_png} ({out_png.stat().st_size / 1024:.1f} KB) with bounds {bounds_dict}")


if __name__ == "__main__":
    main()
