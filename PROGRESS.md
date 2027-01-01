# Progress

## Done
- **Phase 0 & Phase 1:** Repo, `.venv`, GitHub, Kaggle, Earth Engine (`flood-field-mapping`) all connected; Sentinel-1 before (`2024-09-24`) & after (`2024-10-06`) saved; FTW PRUE seasonal (`5,880` detected fields, `678.11 ha`) kept.
- **Phase 2 (Sen1Floods11 v1.1 data, tests, & VH baseline):**
  - Downloaded Sen1Floods11 v1.1 `S1Hand` (446), `LabelHand` (446), and official splits (`train=252`, `valid=89`, `test=90`, `bolivia=15`).
  - Built `src/dataset.py`, `src/metrics.py`, and `tests/test_metrics_and_mask.py` (`3 passed`).
  - VH threshold baseline (`src/baseline.py`), tuned on validation only (**`-23.0 dB`**):
    - `valid`: IoU `0.4936`, Precision `0.6688`, Recall `0.6532`, F1 `0.6609`
    - `test`: IoU `0.5302`, Precision `0.7139`, Recall `0.6733`, F1 `0.6930`
    - `bolivia`: IoU `0.5780`, Precision `0.8561`, Recall `0.6401`, F1 `0.7325`
- **Phase 3 (U-Net training on Kaggle GPU — complete):**
  - Verified with a 1-epoch smoke test on Kaggle GPU (`flood-field-mapping-unet` v1), then ran full training (`v2`, up to 50 epochs, early stopping patience=10; best epoch **28** on validation IoU).
  - Weights saved locally (`outputs/unet_resnet34_best.pt`, gitignored), along with `outputs/unet_training_curves.png`, `outputs/unet_examples.png`, `outputs/unet_results.json`, and `outputs/results_table.csv`.
  - **U-Net (ResNet-34, epoch 28) vs VH Threshold (-23.0 dB):**
    - `valid`: IoU `0.6421` vs `0.4936` (+0.1485), F1 `0.7820` vs `0.6609`
    - `test`: IoU `0.6706` vs `0.5302` (+0.1404), F1 `0.8028` vs `0.6930`
    - `bolivia`: IoU `0.6310` vs `0.5780` (+0.0530), F1 `0.7737` vs `0.7325`

## Next (after user approval)
- **Phase 4:** Apply `outputs/unet_resnet34_best.pt` and the `-23.0 dB` VH baseline to the Kiratpur before (`2024-09-24`) and after (`2024-10-06`) Sentinel-1 images; remove permanent water using JRC Global Surface Water; compute total flooded cropland using **ESA WorldCover cropland**; overlay on FTW PRUE seasonal **detected fields** in `EPSG:32645`; save `fields.geojson`, `fields.csv`, disagreement map, and summary numbers.

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Run unit tests: `.\.venv\Scripts\python.exe -m pytest -q`
3. Run VH baseline: `.\.venv\Scripts\python.exe -m src.baseline`
4. Train U-Net: `.\.venv\Scripts\python.exe -m src.train_unet` (or via `notebooks/kaggle_unet/train_unet_kaggle.py` on Kaggle GPU)
