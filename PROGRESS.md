# Progress

## Done
- **Phase 0 & Phase 1:** Repo, `.venv`, GitHub, Kaggle, Earth Engine (`flood-field-mapping`) all connected; Sentinel-1 before (`2024-09-24`) & after (`2024-10-06`) saved; FTW PRUE seasonal (`5,880` detected fields, `678.11 ha`) kept.
- **Phase 2 & Phase 3:** Sen1Floods11 v1.1 downloaded; `-1` mask tests passed (`3 passed`); VH baseline (`-23.0 dB`) and U-Net ResNet-34 (best epoch 28, Test IoU `0.6706` vs `0.5302`, Bolivia IoU `0.6310` vs `0.5780`) trained and evaluated.
- **Phase 4:** Applied U-Net and `-23.0 dB` baseline to Kiratpur (`EPSG:32645`); ESA WorldCover flooded cropland: **2,050.33 ha (27.05%)** U-Net vs **1,177.17 ha (15.53%)** baseline; **5,880** FTW detected fields (`3,345` low confidence `< 0.1 ha`); saved `outputs/fields.geojson`, `outputs/fields.csv`, `outputs/phase4_summary.json`, `outputs/phase4_flood_map.png`.
- **Phase 5 (Streamlit app — complete):**
  - Built lightweight `app/streamlit_app.py` (reads only saved `outputs/` files, no `torch` or inference) and `app/requirements.txt` for Streamlit Community Cloud.
  - Uses Leaflet Canvas (`prefer_canvas=True`) + simplified WGS84 geometries for fast rendering of 5,880 detected fields, with threshold slider, low-confidence toggle, CSV download, before/after & disagreement maps, Sen1Floods11 scores, and limitations.
  - Tested locally (`Health: 200 ok`, `Page: 200`).

## Next
- Deploy on Streamlit Community Cloud (user action) and proceed to **Phase 6** (README, clean-environment re-run check, secret check, file walkthrough, and 15 interview questions).

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Run Streamlit app locally: `.\.venv\Scripts\streamlit.exe run app\streamlit_app.py`
