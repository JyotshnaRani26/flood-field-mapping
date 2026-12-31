# Progress

## Done
- **Phase 0:**
  - Python 3.11.9 `.venv` set up with all Phase 1 dependencies.
  - GitHub (`main`), Kaggle (`~/.kaggle/kaggle.json`), and Earth Engine CLI authenticated.
- **Phase 1 (FTW detected fields comparison on Kiratpur 10 km box):**
  - Verified `ftw_cli/download_img.py` subtracts `1000` (clamped at 0) when `processing:version >= 4`, correctly handling Sentinel-2 processing baseline `05.10`.
  - **Best result kept:** **FTW PRUE seasonal** (`2023-11-18` planting + `2024-03-12` peak, both PB `05.10`): **5,880 detected fields**, **678.11 ha** total, **0.09 ha** median (`outputs/phase1_ftw_prue_seasonal_fields.png`).
    - Previous PRUE (`2024-03-12` + `2024-05-16`): 2,997 fields, 308.58 ha, 0.08 ha median.
    - Previous FTW v2 (`2024-03-12` + `2024-05-16`): 1,466 fields, 236.57 ha, 0.09 ha median.
    - FTW Global 2024 (2nd Ed. `utm45.parquet`): 0 fields in Kiratpur bbox.
  - **Method note:** Total flooded cropland will be calculated using the **ESA WorldCover cropland class**, while FTW polygons will be used only for field-level results labelled **"detected fields"**.

## Blocked / Waiting on User
- **Earth Engine project registration:** `flood-field-mapping` has the Earth Engine API enabled, but is **not yet registered** to use Earth Engine (`https://console.cloud.google.com/earth-engine/configuration?project=flood-field-mapping`).

## Next
- Once project `flood-field-mapping` is registered in Earth Engine, fetch Sentinel-1 IW before/after images (same orbit direction) around 30 September 2024 and save `outputs/phase1_s1_before_after.png`.
- Report Sentinel-1 dates and wait for user approval before Phase 2.

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Render FTW preview: `.\.venv\Scripts\python.exe src\plot_ftw_preview.py`
