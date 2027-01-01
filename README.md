# Farm Field Flood Mapping — Kiratpur Block, Darbhanga (2024 Kosi Breach)

An end-to-end satellite flood-mapping case study that trains a U-Net (ResNet-34) on Sentinel-1 radar, compares it against a `-23.0 dB` VH threshold baseline, removes permanent water, quantifies flooded cropland via ESA WorldCover, and overlays flood masks onto pretrained Fields of The World (FTW) detected field boundaries for the **29–30 September 2024 Kosi embankment breach** in Kiratpur block, Darbhanga, Bihar.

> **Important:** This is an exploratory case study. **No ground-truth flood extent or cadastral field-boundary validation data exists for Bihar**, so India figures are estimates rather than validated accuracy measurements.

## App Preview

![Streamlit App Screenshot Placeholder](outputs/phase4_flood_map.png)
*(Replace with a live screenshot of the deployed Streamlit Community Cloud app.)*

---

## Method

1. **Flood Segmentation Model (`src/train_unet.py`):**
   - Trained a **U-Net** with a **ResNet-34** ImageNet-pretrained encoder (`segmentation-models-pytorch`) on **Sen1Floods11 v1.1** hand-labelled Sentinel-1 chips (`2` channels: `VV`, `VH` in dB, clipped to `[-30, 0]`, scaled to `[0, 1]`).
   - `256×256` random crops with flips and 90° rotations, masked **BCE + Dice loss** ignoring `-1` nodata/cloud-shadow labels, `AdamW (lr=3e-4)`, batch size `16`, up to `50` epochs on Kaggle GPU with early stopping (`patience=10`; best epoch **28** selected on validation IoU).
   - **Baseline (`src/baseline.py`):** Single VH threshold tuned on the validation split only (`-23.0 dB`), without touching test or Bolivia splits.
2. **Kiratpur Case Study (`src/fetch_s1.py`, `src/phase4_flood_fields.py`):**
   - Fetched same-orbit (`ASCENDING`, relative orbit `85`, `10 m`, `EPSG:32645`) Sentinel-1 IW images from Google Earth Engine for **before (`2024-09-24`)** and **after (`2024-10-06`)** the breach over a `10 km × 10 km` box (`10,120.35 ha`).
   - Applied overlapping tiled U-Net inference (`256×256`, stride `128`, Hann blending) and the `-23.0 dB` baseline with identical preprocessing.
   - Computed **estimated new flood** as: `water_after AND NOT water_before AND NOT JRC_permanent_water` (`JRC Global Surface Water occurrence >= 50`, `63.84 ha`).
3. **Cropland & Detected Fields (`EPSG:32645`):**
   - Total flooded cropland calculated against **ESA WorldCover v200 Cropland** (`class 40`, `7,580.65 ha` in the box).
   - Field-level statistics computed over **5,880 detected fields** from the pretrained **FTW PRUE** model (`prue_efnetb3_ccby`) run on seasonal Sentinel-2 L2A imagery (`2023-11-18` + `2024-03-12`, processing baseline `05.10` rescaled to `3.0`). Fields `< 0.1 ha` (`~10` Sentinel-1 pixels) carry `low_confidence = True`.
4. **Interactive App (`app/streamlit_app.py`):**
   - Lightweight Streamlit + Folium app reading only saved files in `outputs/` (no PyTorch or inference at runtime).

---

## Model Scores (Sen1Floods11 v1.1 Benchmark)

| Model | Split | Water IoU | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| VH Threshold (`-23.0 dB`) | `valid` (89) | 0.4936 | 0.6688 | 0.6532 | 0.6609 |
| **U-Net ResNet-34 (ep 28)** | `valid` (89) | **0.6421** | **0.7979** | **0.7668** | **0.7820** |
| VH Threshold (`-23.0 dB`) | `test` (90) | 0.5302 | 0.7139 | 0.6733 | 0.6930 |
| **U-Net ResNet-34 (ep 28)** | `test` (90) | **0.6706** | **0.7969** | **0.8088** | **0.8028** |
| VH Threshold (`-23.0 dB`) | `bolivia` (15) | 0.5780 | **0.8561** | 0.6401 | 0.7325 |
| **U-Net ResNet-34 (ep 28)** | `bolivia` (15) | **0.6310** | 0.7679 | **0.7796** | **0.7737** |

---

## Estimated New Flood in Kiratpur (10 km Box on 6 October 2024)

| Metric (`EPSG:32645`, box `10,120.35 ha`, WorldCover cropland `7,580.65 ha`) | U-Net (ResNet-34) | VH Baseline (`-23.0 dB`) |
|---|---:|---:|
| **Total estimated new flood (ha)** | **2,244.67** | 1,267.54 |
| **Flooded cropland (ha)** | **2,050.33** | 1,177.17 |
| **Flooded cropland (%)** | **27.05%** | 15.53% |
| **Detected fields (`5,880` fields, `678.11 ha`) flooded area (ha)** | **173.20** | 118.57 |

- **Model disagreement (all pixels):** Both agree on `973.62 ha`; U-Net only `1,271.05 ha`; `-23.0 dB` baseline only `293.92 ha`.
- **Detected fields summary:** `1,553` detected fields are `>= 50%` flooded under U-Net; `3,345` detected fields are `< 0.1 ha` (`low_confidence`).

---

## Limitations

- **No India validation data:** No ground-truth flood map or cadastral parcel boundary dataset is available here; all Bihar numbers are unvalidated estimates.
- **Radar misses water under tall crops:** C-band Sentinel-1 backscatter can remain high over flooded paddy or tall vegetation, underestimating true inundation.
- **Inundation is not crop loss:** Standing water on 6 October 2024 does not directly measure yield loss or crop mortality.
- **Single post-breach date:** Acquired ~6 days after the 29–30 September breach; peak flood extent may have differed.
- **Sparse smallholder detected fields:** Pretrained FTW PRUE detected `678.11 ha` out of `7,580.65 ha` of WorldCover cropland, and `56.9%` of detected fields are under `0.1 ha` (`low_confidence`).

---

## Data Credits & Licences

- **Sen1Floods11 v1.1** (Bonafilia et al., CVPRW 2020) — `CC BY 4.0`
- **Copernicus Sentinel-1 & Sentinel-2** — ESA / Copernicus Sentinel data (free & open)
- **JRC Global Surface Water v1.4** (Pekel et al., 2016) — European Commission JRC / Copernicus
- **ESA WorldCover 2021 v200** — ESA WorldCover consortium, `CC BY 4.0`
- **Fields of The World (FTW) PRUE** (`prue_efnetb3_ccby`) — FTW / Kerner Lab / Taylor Geospatial, `CC BY 4.0`

---

## Quick Start

```powershell
# Run unit tests
.\.venv\Scripts\python.exe -m pytest -q

# Run the lightweight Streamlit app locally
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```
