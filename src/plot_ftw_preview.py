"""Render FTW predicted field boundaries over Sentinel-2 imagery for Phase 1."""

from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.plot import show


def make_rgb(src: rasterio.DatasetReader, bands=(1, 2, 3)) -> np.ndarray:
    """Read 3 bands and percentile-stretch to [0, 1] float32 for display."""
    arr = src.read(list(bands)).astype(np.float32)
    out = np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.float32)
    for i in range(3):
        p2, p98 = np.percentile(arr[i], (2, 98))
        denom = max(p98 - p2, 1e-6)
        out[:, :, i] = np.clip((arr[i] - p2) / denom, 0.0, 1.0)
    return out


def main() -> None:
    s2_path = Path("data/ftw/kiratpur_s2_stack.tif")
    poly_path = Path("data/ftw/kiratpur_ftw_fields.geojson")
    out_path = Path("outputs/phase1_ftw_fields.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(s2_path) as src:
        rgb = make_rgb(src, bands=(1, 2, 3))
        bounds = src.bounds
        crs = src.crs

    gdf = gpd.read_file(poly_path).to_crs(crs)
    cx = (bounds.left + bounds.right) / 2.0
    cy = (bounds.bottom + bounds.top) / 2.0
    half_zoom = 1000.0  # 2 km x 2 km zoom box in UTM meters

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=160)

    # Panel 1: Full 10 km x 10 km box
    axes[0].imshow(
        rgb,
        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
        origin="upper",
    )
    gdf.boundary.plot(ax=axes[0], color="yellow", linewidth=0.45, alpha=0.85)
    axes[0].set_title(
        f"Kiratpur 10 km box — FTW fields (n={len(gdf)})\n"
        "S2 2024-03-12 & 2024-05-16",
        fontsize=10,
    )
    axes[0].set_xlabel("Easting (m, EPSG:32645)")
    axes[0].set_ylabel("Northing (m, EPSG:32645)")

    # Panel 2: 2 km x 2 km center zoom
    axes[1].imshow(
        rgb,
        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
        origin="upper",
    )
    gdf.boundary.plot(ax=axes[1], color="yellow", linewidth=0.9, alpha=0.95)
    axes[1].set_xlim(cx - half_zoom, cx + half_zoom)
    axes[1].set_ylim(cy - half_zoom, cy + half_zoom)
    axes[1].set_title("Center 2 km × 2 km zoom", fontsize=10)
    axes[1].set_xlabel("Easting (m, EPSG:32645)")
    axes[1].set_ylabel("Northing (m, EPSG:32645)")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
