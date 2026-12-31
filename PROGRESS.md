# Progress

## Done
- **Phase 0 (partial):**
  - Installed Python 3.11.9 and created `.venv` with `earthengine-api`, `ftw-tools` (`torchgeo<0.8.0`), `kaggle`, `matplotlib`, `Pillow`, `requests`, `torch`, `rasterio`, `geopandas`, etc.
  - Initialized Git repo (`main` branch) and pushed to `https://github.com/JyotshnaRani26/flood-field-mapping.git` (GitHub auth already working).
  - Created repo structure: `src/`, `notebooks/`, `app/`, `outputs/`, `.gitignore`, `requirements.txt`, `PROGRESS.md`.
- **Phase 1 (FTW field boundaries):**
  - Ran `ftw inference download`, `ftw inference run`, and `ftw inference polygonize` on a 10 km × 10 km box around Kiratpur block, Darbhanga (`86.3155,25.9506,86.4155,26.0408`) using Sentinel-2 L2A scenes `2024-03-12` (0.0% cloud) and `2024-05-16` (2.11% cloud) and FTW v2 checkpoint `3_Class_FULL_FTW_Pretrained_v2.ckpt`.
  - Saved 1,466 field polygons (`data/ftw/kiratpur_ftw_fields.geojson`, median 0.09 ha) and rendered `outputs/phase1_ftw_fields.png`.

## Blocked / Waiting on User
- **Google Earth Engine authentication** (`~/.config/earthengine/credentials` not found) and **Cloud Project ID** needed to fetch Sentinel-1 before/after images around 30 September 2024.
- **Kaggle API token** (`~/.kaggle/kaggle.json` not found) needed for Phase 3 GPU training.

## Next
- Once Earth Engine is authenticated, fetch Sentinel-1 IW before/after images (same orbit direction) for Kiratpur block around 30 September 2024 and save `outputs/phase1_s1_before_after.png`.
- Report Sentinel-1 dates and wait for user approval before Phase 2.

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Render FTW preview (after `data/ftw/` inputs exist): `.\.venv\Scripts\python.exe src\plot_ftw_preview.py`
