"""Phase 4: Apply U-Net & VH baseline to Kiratpur S1 images, mask permanent water,
compute WorldCover flooded cropland, and overlay on FTW detected fields in EPSG:32645.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize
import segmentation_models_pytorch as smp
import torch

from src.dataset import preprocess_s1_db

UNET_CKPT = Path("outputs/unet_resnet34_best.pt")
S1_BEFORE = Path("data/s1/kiratpur_before_20240924.tif")
S1_AFTER = Path("data/s1/kiratpur_after_20241006.tif")
JRC_OCC = Path("data/ancillary/jrc_occurrence.tif")
WORLDCOVER = Path("data/ancillary/esa_worldcover_2021.tif")
FTW_FIELDS = Path("data/ftw/kiratpur_ftw_prue_seasonal_fields.geojson")

VH_THRESHOLD_DB = -23.0
JRC_PERM_OCC_THRESHOLD = 50  # >=50% water occurrence over 1984-2021
WORLDCOVER_CROPLAND = 40
PIXEL_AREA_HA = 0.01  # 10 m x 10 m = 100 m^2 = 0.01 ha


def load_unet(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=2,
        classes=1,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def predict_tiled_unet(
    model: torch.nn.Module,
    s1_raw_db: np.ndarray,
    device: torch.device,
    tile_size: int = 256,
    stride: int = 128,
    prob_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run overlapping tiled U-Net inference with 2D Hann-window blending."""
    img = preprocess_s1_db(s1_raw_db)  # (2, H, W)
    _, h, w = img.shape

    pad_h = max(tile_size, ((h - tile_size + stride - 1) // stride) * stride + tile_size) - h
    pad_w = max(tile_size, ((w - tile_size + stride - 1) // stride) * stride + tile_size) - w
    img_pad = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, hp, wp = img_pad.shape

    win_1d = np.hanning(tile_size).astype(np.float32)
    win_1d = np.clip(win_1d, 0.05, None)
    win_2d = np.outer(win_1d, win_1d)

    prob_sum = np.zeros((hp, wp), dtype=np.float32)
    weight_sum = np.zeros((hp, wp), dtype=np.float32)

    for y in range(0, hp - tile_size + 1, stride):
        for x in range(0, wp - tile_size + 1, stride):
            patch = torch.from_numpy(img_pad[:, y : y + tile_size, x : x + tile_size]).unsqueeze(0).to(device)
            prob = torch.sigmoid(model(patch)).squeeze().cpu().numpy()
            prob_sum[y : y + tile_size, x : x + tile_size] += prob * win_2d
            weight_sum[y : y + tile_size, x : x + tile_size] += win_2d

    prob_map = (prob_sum / np.maximum(weight_sum, 1e-6))[:h, :w]
    mask = prob_map >= prob_threshold
    return mask, prob_map


def predict_vh_baseline(s1_raw_db: np.ndarray, threshold_db: float = VH_THRESHOLD_DB) -> np.ndarray:
    vh = np.where(np.isnan(s1_raw_db[1]), 0.0, s1_raw_db[1])
    return vh < threshold_db


def compute_field_flood_stats(
    gdf_utm: gpd.GeoDataFrame,
    transform: rasterio.Affine,
    shape: tuple[int, int],
    unet_flood: np.ndarray,
    base_flood: np.ndarray,
) -> gpd.GeoDataFrame:
    """Compute per-field area_ha, flooded_ha, flooded_pct, and low_confidence in EPSG:32645."""
    h, w = shape
    gdf = gdf_utm.copy().reset_index(drop=True)
    gdf["field_id"] = np.arange(1, len(gdf) + 1, dtype=int)
    gdf["area_ha"] = (gdf.geometry.area / 10000.0).round(4)

    shapes = [(geom, int(fid)) for geom, fid in zip(gdf.geometry, gdf["field_id"])]
    id_raster = rasterize(
        shapes,
        out_shape=(h, w),
        transform=transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )

    flat_ids = id_raster.ravel()
    valid = flat_ids > 0
    max_id = len(gdf)

    total_px = np.bincount(flat_ids[valid], minlength=max_id + 1)[1:]
    unet_px = np.bincount(flat_ids[valid & unet_flood.ravel()], minlength=max_id + 1)[1:]
    base_px = np.bincount(flat_ids[valid & base_flood.ravel()], minlength=max_id + 1)[1:]

    # Fallback for tiny polygons with 0 pixel centers inside
    zero_mask = total_px == 0
    if np.any(zero_mask):
        id_touched = rasterize(
            shapes,
            out_shape=(h, w),
            transform=transform,
            fill=0,
            dtype="int32",
            all_touched=True,
        ).ravel()
        for fid_idx in np.where(zero_mask)[0]:
            fid = fid_idx + 1
            m = id_touched == fid
            cnt = int(m.sum())
            if cnt > 0:
                total_px[fid_idx] = cnt
                unet_px[fid_idx] = int((m & unet_flood.ravel()).sum())
                base_px[fid_idx] = int((m & base_flood.ravel()).sum())

    with np.errstate(divide="ignore", invalid="ignore"):
        unet_frac = np.where(total_px > 0, unet_px / total_px, 0.0)
        base_frac = np.where(total_px > 0, base_px / total_px, 0.0)

    gdf["flooded_ha"] = np.round(unet_frac * gdf["area_ha"], 4)
    gdf["flooded_pct"] = np.round(unet_frac * 100.0, 2)
    gdf["low_confidence"] = gdf["area_ha"] < 0.1
    gdf["baseline_flooded_ha"] = np.round(base_frac * gdf["area_ha"], 4)
    gdf["baseline_flooded_pct"] = np.round(base_frac * 100.0, 2)
    return gdf


def save_flood_map(
    bounds: rasterio.coords.BoundingBox,
    vh_after: np.ndarray,
    cropland: np.ndarray,
    unet_flood: np.ndarray,
    base_flood: np.ndarray,
    gdf_utm: gpd.GeoDataFrame,
    out_png: Path,
) -> None:
    """Save 3-panel Phase 4 flood map: U-Net flood, detected fields %, and model disagreement."""
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=160)

    # Panel 1: U-Net new flood over post-flood VH radar
    axes[0].imshow(vh_after, cmap="gray", vmin=-25, vmax=-8, extent=extent, origin="upper")
    crop_overlay = np.ma.masked_where(~cropland, np.ones_like(vh_after))
    axes[0].imshow(crop_overlay, cmap="Greens", alpha=0.18, extent=extent, origin="upper", vmin=0, vmax=1)
    flood_overlay = np.ma.masked_where(~unet_flood, np.ones_like(vh_after))
    axes[0].imshow(flood_overlay, cmap="cool", alpha=0.75, extent=extent, origin="upper", vmin=0, vmax=1)
    axes[0].set_title("U-Net New Flood (cyan)\nover 2024-10-06 VH + WorldCover cropland (green)", fontsize=9.5)

    # Panel 2: FTW detected fields coloured by flooded_pct
    axes[1].imshow(vh_after, cmap="gray", vmin=-25, vmax=-8, extent=extent, origin="upper")
    gdf_utm.plot(
        column="flooded_pct",
        ax=axes[1],
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        linewidth=0.2,
        edgecolor="black",
        legend=True,
        legend_kwds={"label": "Flooded (%)", "fraction": 0.046, "pad": 0.04},
    )
    axes[1].set_title(f"FTW Detected Fields (n={len(gdf_utm)})\nColoured by U-Net Flooded %", fontsize=9.5)

    # Panel 3: U-Net vs -23 dB Baseline disagreement
    # 0 = neither, 1 = both (blue), 2 = U-Net only (cyan), 3 = Baseline only (orange)
    disagree = np.zeros_like(vh_after, dtype=np.uint8)
    both = unet_flood & base_flood
    unet_only = unet_flood & (~base_flood)
    base_only = (~unet_flood) & base_flood
    disagree[both] = 1
    disagree[unet_only] = 2
    disagree[base_only] = 3

    axes[2].imshow(vh_after, cmap="gray", vmin=-25, vmax=-8, extent=extent, origin="upper", alpha=0.55)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cmap_d = ListedColormap(["none", "#1f77b4", "#00e5ff", "#ff7f0e"])
    masked_d = np.ma.masked_where(disagree == 0, disagree)
    axes[2].imshow(masked_d, cmap=cmap_d, vmin=0, vmax=3, extent=extent, origin="upper", alpha=0.85, interpolation="nearest")
    axes[2].legend(
        handles=[
            Patch(facecolor="#1f77b4", label=f"Both ({both.sum()*0.01:.1f} ha)"),
            Patch(facecolor="#00e5ff", label=f"U-Net only ({unet_only.sum()*0.01:.1f} ha)"),
            Patch(facecolor="#ff7f0e", label=f"Baseline only ({base_only.sum()*0.01:.1f} ha)"),
        ],
        loc="lower right",
        fontsize=8,
        framealpha=0.9,
    )
    axes[2].set_title("Model Disagreement\nU-Net vs -23.0 dB VH Baseline", fontsize=9.5)

    for ax in axes:
        ax.set_xlabel("Easting (m, EPSG:32645)")
        ax.set_ylabel("Northing (m, EPSG:32645)")

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with rasterio.open(S1_BEFORE) as sb, rasterio.open(S1_AFTER) as sa:
        s1_before = sb.read([1, 2]).astype(np.float32)
        s1_after = sa.read([1, 2]).astype(np.float32)
        transform = sb.transform
        bounds = sb.bounds
        crs = sb.crs
        h, w = sb.height, sb.width

    with rasterio.open(JRC_OCC) as sj, rasterio.open(WORLDCOVER) as sw:
        jrc_occ = sj.read(1)[:h, :w]
        wc = sw.read(1)[:h, :w]

    perm_water = jrc_occ >= JRC_PERM_OCC_THRESHOLD
    cropland = wc == WORLDCOVER_CROPLAND

    model = load_unet(UNET_CKPT, device)
    unet_before, _ = predict_tiled_unet(model, s1_before, device)
    unet_after, _ = predict_tiled_unet(model, s1_after, device)
    unet_new_flood = unet_after & (~unet_before) & (~perm_water)

    base_before = predict_vh_baseline(s1_before, VH_THRESHOLD_DB)
    base_after = predict_vh_baseline(s1_after, VH_THRESHOLD_DB)
    base_new_flood = base_after & (~base_before) & (~perm_water)

    # Overlay on FTW detected fields in EPSG:32645
    gdf_raw = gpd.read_file(FTW_FIELDS).to_crs(crs)
    gdf_fields = compute_field_flood_stats(gdf_raw, transform, (h, w), unet_new_flood, base_new_flood)

    cols_order = [
        "field_id", "area_ha", "flooded_ha", "flooded_pct", "low_confidence",
        "baseline_flooded_ha", "baseline_flooded_pct", "geometry",
    ]
    gdf_fields = gdf_fields[cols_order]
    gdf_fields.to_crs(epsg=4326).to_file(out_dir / "fields.geojson", driver="GeoJSON")
    gdf_fields.drop(columns=["geometry"]).to_csv(out_dir / "fields.csv", index=False)

    # WorldCover cropland and disagreement summary
    cropland_ha = float(cropland.sum() * PIXEL_AREA_HA)
    unet_flood_ha = float(unet_new_flood.sum() * PIXEL_AREA_HA)
    base_flood_ha = float(base_new_flood.sum() * PIXEL_AREA_HA)
    unet_crop_flood_ha = float((unet_new_flood & cropland).sum() * PIXEL_AREA_HA)
    base_crop_flood_ha = float((base_new_flood & cropland).sum() * PIXEL_AREA_HA)

    both_ha = float((unet_new_flood & base_new_flood).sum() * PIXEL_AREA_HA)
    unet_only_ha = float((unet_new_flood & (~base_new_flood)).sum() * PIXEL_AREA_HA)
    base_only_ha = float(((~unet_new_flood) & base_new_flood).sum() * PIXEL_AREA_HA)

    both_crop_ha = float((unet_new_flood & base_new_flood & cropland).sum() * PIXEL_AREA_HA)
    unet_only_crop_ha = float((unet_new_flood & (~base_new_flood) & cropland).sum() * PIXEL_AREA_HA)
    base_only_crop_ha = float(((~unet_new_flood) & base_new_flood & cropland).sum() * PIXEL_AREA_HA)

    summary = {
        "study_area": "Kiratpur block, Darbhanga, Bihar (10 km x 10 km box)",
        "crs_area": "EPSG:32645",
        "box_area_ha": round(float(h * w * PIXEL_AREA_HA), 2),
        "s1_before_date": "2024-09-24",
        "s1_after_date": "2024-10-06",
        "jrc_permanent_water_ha": round(float(perm_water.sum() * PIXEL_AREA_HA), 2),
        "worldcover_cropland_ha": round(cropland_ha, 2),
        "unet": {
            "total_new_flood_ha": round(unet_flood_ha, 2),
            "flooded_cropland_ha": round(unet_crop_flood_ha, 2),
            "flooded_cropland_pct": round(unet_crop_flood_ha / cropland_ha * 100.0, 2) if cropland_ha > 0 else 0.0,
        },
        "baseline_vh_minus23db": {
            "total_new_flood_ha": round(base_flood_ha, 2),
            "flooded_cropland_ha": round(base_crop_flood_ha, 2),
            "flooded_cropland_pct": round(base_crop_flood_ha / cropland_ha * 100.0, 2) if cropland_ha > 0 else 0.0,
        },
        "disagreement_all_pixels_ha": {
            "both_flood_ha": round(both_ha, 2),
            "unet_only_ha": round(unet_only_ha, 2),
            "baseline_only_ha": round(base_only_ha, 2),
        },
        "disagreement_cropland_ha": {
            "both_flood_ha": round(both_crop_ha, 2),
            "unet_only_ha": round(unet_only_crop_ha, 2),
            "baseline_only_ha": round(base_only_crop_ha, 2),
        },
        "detected_fields_ftw_prue_seasonal": {
            "count": int(len(gdf_fields)),
            "total_area_ha": round(float(gdf_fields["area_ha"].sum()), 2),
            "low_confidence_count": int(gdf_fields["low_confidence"].sum()),
            "unet_flooded_fields_gt50pct": int((gdf_fields["flooded_pct"] >= 50.0).sum()),
            "unet_flooded_area_ha": round(float(gdf_fields["flooded_ha"].sum()), 2),
            "baseline_flooded_area_ha": round(float(gdf_fields["baseline_flooded_ha"].sum()), 2),
        },
    }
    (out_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_flood_map(
        bounds,
        s1_after[1],
        cropland,
        unet_new_flood,
        base_new_flood,
        gdf_fields,
        out_dir / "phase4_flood_map.png",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
