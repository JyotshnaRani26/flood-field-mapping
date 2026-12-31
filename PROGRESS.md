# Progress

## Done
- **Phase 0:**
  - Python 3.11.9 `.venv` set up with all Phase 1 dependencies (`earthengine-api`, `ftw-tools`, `torchgeo<0.8.0`, `kaggle`, `geopandas`, `rasterio`, `matplotlib`, etc.).
  - GitHub repo `https://github.com/JyotshnaRani26/flood-field-mapping.git` connected and pushed (`main`).
  - Kaggle API (`~/.kaggle/kaggle.json`) verified working (`kaggle kernels list --mine` succeeded).
  - Earth Engine CLI authenticated (`~/.config/earthengine/credentials` present), project ID `flood-field-mapping`.
- **Phase 1 (FTW field boundary comparison on Kiratpur 10 km box):**
  1. **FTW v2 (`3_Class_FULL_FTW_Pretrained_v2.ckpt`):** 1,466 fields, 236.57 ha total, 0.09 ha median (`outputs/phase1_ftw_fields.png`).
  2. **FTW Global Data 2024 (2nd Ed., `utm45.parquet`):** 0 fields in the Kiratpur bbox (`outputs/phase1_ftw_global2024_fields.png`).
  3. **FTW PRUE (`prue_efnetb3_ccby_checkpoint.ckpt`):** 2,997 fields, 308.58 ha total, 0.08 ha median (`outputs/phase1_ftw_prue_fields.png`) — ~2× more fields than v2, though still sparse across smallholder plots.

## Blocked / Waiting on User
- **Google Earth Engine API disabled on Cloud project `flood-field-mapping` (HTTP 403 `SERVICE_DISABLED`).** User needs to enable `earthengine.googleapis.com` in Google Cloud Console for project `flood-field-mapping`.

## Next
- Once Earth Engine API is enabled, fetch Sentinel-1 IW before/after images (same orbit direction) around 30 September 2024 and save `outputs/phase1_s1_before_after.png`.
- Report Sentinel-1 dates and wait for user approval before Phase 2.

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Render FTW v2 preview: `.\.venv\Scripts\python.exe src\plot_ftw_preview.py`
