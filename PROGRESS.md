# Progress

## Done
- **Phase 0:**
  - Python 3.11.9 `.venv` set up with all Phase 1 dependencies.
  - GitHub (`main`), Kaggle (`~/.kaggle/kaggle.json`), and Google Earth Engine (`project='flood-field-mapping'`) all connected and verified.
- **Phase 1 (Feasibility check — complete, awaiting user approval):**
  - **Sentinel-1 IW (Asc rel=85, EPSG:32645, 10 m) via Earth Engine (`src/fetch_s1.py`):**
    - Before: `2024-09-24 12:21 UTC` (`S1A_IW_GRDH_1SDV_20240924T122146_20240924T122211_055807_06D1A1_E18D`), `VH < -20 dB`: 12.6%.
    - After: `2024-10-06 12:21 UTC` (`S1A_IW_GRDH_1SDV_20241006T122147_20241006T122212_055982_06D887_A776`), `VH < -20 dB`: 28.3%.
    - Clear new dark floodwater plume visible in `outputs/phase1_s1_before_after.png` west of the river/embankment.
  - **FTW "detected fields" (`kiratpur_ftw_prue_seasonal_fields.geojson`):**
    - Best result kept: **FTW PRUE seasonal** (`2023-11-18` + `2024-03-12`, PB `05.10` rescaled `-1000` to `3.0`): **5,880 detected fields**, **678.11 ha** total, **0.09 ha** median (`outputs/phase1_ftw_prue_seasonal_fields.png`).
  - **Scope rule for Phase 4:** Total flooded cropland will use **ESA WorldCover cropland**, and FTW polygons will be used only for field-level results labelled **"detected fields"**.

## Next (after user approval)
- **Phase 2:** Download Sen1Floods11 v1.1 hand-labelled Sentinel-1 chips, labels, and official splits; build data loader and VH threshold baseline; add unit tests for `-1` mask and metrics; evaluate on test and Bolivia splits.

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Fetch Sentinel-1 & render preview: `.\.venv\Scripts\python.exe src\fetch_s1.py`
3. Render FTW preview: `.\.venv\Scripts\python.exe src\plot_ftw_preview.py`
