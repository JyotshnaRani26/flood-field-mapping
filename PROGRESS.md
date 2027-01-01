# Progress

## Done
- **Phase 0 & Phase 1:** Repo, `.venv`, GitHub, Kaggle, Earth Engine (`flood-field-mapping`) all connected; Sentinel-1 before (`2024-09-24`) & after (`2024-10-06`) saved; FTW PRUE seasonal (`5,880` detected fields, `678.11 ha`) kept.
- **Phase 2 & Phase 3:** Sen1Floods11 v1.1 downloaded; `-1` mask tests passed (`3 passed`); VH baseline (`-23.0 dB`) and U-Net ResNet-34 (best epoch 28, Test IoU `0.6706` vs `0.5302`, Bolivia IoU `0.6310` vs `0.5780`) trained and evaluated.
- **Phase 4 (Flood on fields & cropland — complete):**
  - Applied tiled U-Net (`256x256`, stride `128`, Hann blending) and `-23.0 dB` VH baseline to `2024-09-24` and `2024-10-06` Sentinel-1 images (`src/phase4_flood_fields.py`).
  - Masked JRC permanent water (`occurrence >= 50`, `63.84 ha`).
  - **ESA WorldCover cropland (`7,580.65 ha` in 10 km box):**
    - U-Net flooded cropland: **2,050.33 ha (27.05%)** (`2,244.67 ha` total new flood).
    - `-23.0 dB` baseline flooded cropland: **1,177.17 ha (15.53%)** (`1,267.54 ha` total new flood).
    - Disagreement (all pixels): both `973.62 ha`, U-Net only `1,271.05 ha`, baseline only `293.92 ha`.
  - **FTW PRUE seasonal detected fields (`5,880` fields, `678.11 ha` in `EPSG:32645`):**
    - `3,345` fields flagged `low_confidence` (`area_ha < 0.1`).
    - `1,553` fields >=50% flooded by U-Net (`173.20 ha` flooded by U-Net vs `118.57 ha` by baseline).
  - Saved `outputs/fields.geojson`, `outputs/fields.csv`, `outputs/phase4_summary.json`, and `outputs/phase4_flood_map.png`.

## Next (after user approval)
- **Phase 5:** Build lightweight Streamlit app (`app/streamlit_app.py`) reading only saved results (`outputs/`), push, and guide deployment on Streamlit Community Cloud.

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Run Phase 4 pipeline: `.\.venv\Scripts\python.exe -m src.phase4_flood_fields`
