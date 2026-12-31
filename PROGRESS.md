# Progress

## Done
- **Phase 0 & Phase 1:** Repo, `.venv`, GitHub, Kaggle, Earth Engine (`flood-field-mapping`) all connected; Sentinel-1 before (`2024-09-24`) & after (`2024-10-06`) saved; FTW PRUE seasonal (`5,880` detected fields, `678.11 ha`) kept.
- **Phase 2 (Sen1Floods11 v1.1 data, tests, & VH baseline):**
  - Downloaded Sen1Floods11 v1.1 `S1Hand` (446), `LabelHand` (446), and official splits (`train=252`, `valid=89`, `test=90`, `bolivia=15`).
  - Built `src/dataset.py` (VV/VH dB clipped to `[-30, 0]`, scaled to `[0, 1]`, `-1` ignore mask) and `src/metrics.py` (`MaskedBCEDiceLoss`, IoU/precision/recall/F1).
  - Unit tests (`tests/test_metrics_and_mask.py`) passed: `3 passed`.
  - VH threshold baseline (`src/baseline.py`), tuned on validation only (**`-23.0 dB`**):
    - `valid` (89): IoU `0.4936`, Precision `0.6688`, Recall `0.6532`, F1 `0.6609`
    - `test` (90): IoU `0.5302`, Precision `0.7139`, Recall `0.6733`, F1 `0.6930`
    - `bolivia` (15): IoU `0.5780`, Precision `0.8561`, Recall `0.6401`, F1 `0.7325`
  - Added `src/train_unet.py` for Phase 3 U-Net (ResNet-34 ImageNet encoder).

## Next
- **Phase 3:** Upload `sen1floods11` S1Hand+LabelHand+splits to Kaggle Dataset, run a **1-epoch** smoke-test on Kaggle GPU, then run full training (up to 50 epochs with early stopping) and report the results table against the baseline.

## How to run
1. Activate `.venv`: `.\.venv\Scripts\Activate.ps1`
2. Run unit tests: `.\.venv\Scripts\python.exe -m pytest -q`
3. Run VH baseline: `.\.venv\Scripts\python.exe -m src.baseline`
