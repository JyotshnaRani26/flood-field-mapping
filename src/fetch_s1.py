"""Fetch Sentinel-1 IW VV/VH before and after GeoTIFFs from Earth Engine and render preview."""

import io
import zipfile
from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests

EE_PROJECT = "flood-field-mapping"
KIRATPUR_BBOX = [86.3155, 25.9506, 86.4155, 26.0408]  # ~10 km x 10 km around Kiratpur
BEFORE_ID = "COPERNICUS/S1_GRD/S1A_IW_GRDH_1SDV_20240924T122146_20240924T122211_055807_06D1A1_E18D"
AFTER_ID = "COPERNICUS/S1_GRD/S1A_IW_GRDH_1SDV_20241006T122147_20241006T122212_055982_06D887_A776"


def download_s1_geotiff(image_id: str, bbox: list[float], out_path: Path) -> None:
    """Download VV and VH bands in EPSG:32645 at 10 m resolution from Earth Engine."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    roi = ee.Geometry.Rectangle(bbox)
    img = ee.Image(image_id).select(["VV", "VH"]).clip(roi)
    url = img.getDownloadURL({
        "scale": 10,
        "crs": "EPSG:32645",
        "region": roi,
        "format": "GEO_TIFF",
    })
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    if resp.content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            tifs = [n for n in zf.namelist() if n.lower().endswith(".tif")]
            out_path.write_bytes(zf.read(tifs[0]))
    else:
        out_path.write_bytes(resp.content)


def render_before_after(before_path: Path, after_path: Path, out_png: Path) -> None:
    """Save a 3-panel before/after/difference VH dB preview image."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(before_path) as sb, rasterio.open(after_path) as sa:
        vh_b = sb.read(2).astype(np.float32)
        vh_a = sa.read(2).astype(np.float32)
        bounds = sb.bounds

    # Match shapes in case of 1-px rounding difference
    h = min(vh_b.shape[0], vh_a.shape[0])
    w = min(vh_b.shape[1], vh_a.shape[1])
    vh_b, vh_a = vh_b[:h, :w], vh_a[:h, :w]
    diff = vh_a - vh_b

    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=160)

    im0 = axes[0].imshow(vh_b, cmap="gray", vmin=-25, vmax=-8, extent=extent, origin="upper")
    axes[0].set_title("Before: 2024-09-24 12:21 UTC\nSentinel-1A IW VH (dB, Asc rel=85)", fontsize=9.5)
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="VH (dB)")

    im1 = axes[1].imshow(vh_a, cmap="gray", vmin=-25, vmax=-8, extent=extent, origin="upper")
    axes[1].set_title("After: 2024-10-06 12:21 UTC\nSentinel-1A IW VH (dB, Asc rel=85)", fontsize=9.5)
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="VH (dB)")

    im2 = axes[2].imshow(diff, cmap="RdBu_r", vmin=-10, vmax=10, extent=extent, origin="upper")
    axes[2].set_title("Change (After − Before VH dB)\nDark blue = new dark water (VH drop)", fontsize=9.5)
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="ΔVH (dB)")

    for ax in axes:
        ax.set_xlabel("Easting (m, EPSG:32645)")
        ax.set_ylabel("Northing (m, EPSG:32645)")

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ee.Initialize(project=EE_PROJECT)
    before_tif = Path("data/s1/kiratpur_before_20240924.tif")
    after_tif = Path("data/s1/kiratpur_after_20241006.tif")
    out_png = Path("outputs/phase1_s1_before_after.png")

    download_s1_geotiff(BEFORE_ID, KIRATPUR_BBOX, before_tif)
    print(f"Downloaded {before_tif}")
    download_s1_geotiff(AFTER_ID, KIRATPUR_BBOX, after_tif)
    print(f"Downloaded {after_tif}")
    render_before_after(before_tif, after_tif, out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
