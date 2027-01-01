# Progress

## Done
- **Phase 0 – Phase 5:** Complete (repo, `.venv`, GitHub, Kaggle, Earth Engine, Sen1Floods11 v1.1 + `-1` mask tests, `-23.0 dB` VH baseline, U-Net ResNet-34 trained on Kaggle GPU, Kiratpur flood & WorldCover cropland & FTW detected-fields overlay, lightweight Streamlit app).
- **Phase 6 (Final checks & documentation — complete):**
  - Wrote `README.md` with problem, method, data credits/licences, Sen1Floods11 scores, Kiratpur U-Net vs baseline flood figures, app screenshot placeholder, and limitations (no India validation claims).
  - Ran `pytest -q` (`3 passed`), scanned full git history for secrets (`No secrets found`), and verified fresh-clone test + Streamlit app health check (`200 ok`).

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Run unit tests: `.\.venv\Scripts\python.exe -m pytest -q`
3. Run Streamlit app: `.\.venv\Scripts\streamlit.exe run app\streamlit_app.py`
