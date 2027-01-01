"""Lightweight Streamlit app for Kiratpur 2024 flood & detected-fields results."""

from __future__ import annotations

import json
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
STUDY_BOX_BOUNDS = [[25.9506, 86.3155], [26.0408, 86.4155]]

st.set_page_config(
    page_title="Kiratpur Flood Mapping — Detected Fields",
    page_icon="🌊",
    layout="wide",
)


@st.cache_data
def load_summary() -> dict:
    return json.loads((OUT / "phase4_summary.json").read_text(encoding="utf-8"))


@st.cache_data
def load_scores() -> pd.DataFrame:
    return pd.read_csv(OUT / "results_table.csv")


@st.cache_data
def load_fields_csv() -> pd.DataFrame:
    return pd.read_csv(OUT / "fields.csv")


@st.cache_data
def load_flood_bounds() -> list[list[float]]:
    return json.loads((OUT / "unet_new_flood_bounds.json").read_text(encoding="utf-8"))["bounds"]


@st.cache_data
def load_fields_geojson_str() -> str:
    # Simplify slightly in WGS84 (~1 m) to keep browser rendering snappy for 5,880 polygons
    gdf = gpd.read_file(OUT / "fields.geojson")
    gdf["geometry"] = gdf["geometry"].simplify(0.00001, preserve_topology=True)
    return gdf.to_json()


def color_for_pct(pct: float) -> str:
    if pct >= 75:
        return "#99000d"
    if pct >= 50:
        return "#ef3b2c"
    if pct >= 25:
        return "#fc9272"
    if pct > 0:
        return "#fed976"
    return "#ffffb2"


def add_map_legend(m: folium.Map) -> None:
    legend_html = """
    <div style="
        position: fixed; bottom: 24px; left: 24px; z-index: 9999;
        background: rgba(255, 255, 255, 0.94); padding: 10px 12px;
        border: 1px solid #999; border-radius: 6px; font-size: 12px;
        line-height: 1.5; color: #222; box-shadow: 0 1px 4px rgba(0,0,0,0.25);
    ">
      <div style="font-weight: 600; margin-bottom: 4px;">Map Legend</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:rgba(30,100,230,0.65);border:1px solid #1e64e6;margin-right:6px;vertical-align:middle;"></span>U-Net estimated new flood</div>
      <div><span style="display:inline-block;width:12px;height:12px;border:2px solid #111;margin-right:6px;vertical-align:middle;"></span>10 km study box</div>
      <div style="margin-top:4px;font-weight:600;">Detected fields (flooded %)</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#ffffb2;border:1px solid #ccc;margin-right:6px;vertical-align:middle;"></span>0%</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#fed976;border:1px solid #ccc;margin-right:6px;vertical-align:middle;"></span>&gt;0 – 25%</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#fc9272;border:1px solid #ccc;margin-right:6px;vertical-align:middle;"></span>25 – 50%</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#ef3b2c;border:1px solid #ccc;margin-right:6px;vertical-align:middle;"></span>50 – 75%</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#99000d;border:1px solid #ccc;margin-right:6px;vertical-align:middle;"></span>75 – 100%</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


def build_fields_map(
    geojson_str: str,
    flood_bounds: list[list[float]],
    min_pct: float,
    hide_low_conf: bool,
) -> folium.Map:
    data = json.loads(geojson_str)
    filtered_features = []
    for feat in data["features"]:
        props = feat["properties"]
        if props["flooded_pct"] < min_pct:
            continue
        if hide_low_conf and props["low_confidence"]:
            continue
        filtered_features.append(feat)
    data["features"] = filtered_features

    m = folium.Map(
        location=[25.9957, 86.3655],
        zoom_start=13,
        tiles=None,
        prefer_canvas=True,
    )
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite (Esri)",
    ).add_to(m)

    # Semi-transparent blue U-Net new flood overlay
    flood_png = OUT / "unet_new_flood_overlay.png"
    if flood_png.exists():
        folium.raster_layers.ImageOverlay(
            image=str(flood_png),
            bounds=flood_bounds,
            opacity=0.85,
            name="U-Net estimated new flood",
            interactive=False,
        ).add_to(m)

    # 10 km study box outline
    folium.Rectangle(
        bounds=STUDY_BOX_BOUNDS,
        color="#111111",
        weight=2,
        fill=False,
        name="10 km study box",
        tooltip="10 km × 10 km Kiratpur study box",
    ).add_to(m)

    if filtered_features:
        folium.GeoJson(
            data,
            name="Detected fields",
            style_function=lambda feat: {
                "fillColor": color_for_pct(feat["properties"]["flooded_pct"]),
                "color": color_for_pct(feat["properties"]["flooded_pct"]),
                "weight": 0.3,
                "opacity": 0.7,
                "fillOpacity": 0.8,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "field_id",
                    "area_ha",
                    "flooded_ha",
                    "flooded_pct",
                    "baseline_flooded_pct",
                    "low_confidence",
                ],
                aliases=[
                    "Field ID:",
                    "Area (ha):",
                    "U-Net flooded (ha):",
                    "U-Net flooded (%):",
                    "-23 dB baseline (%):",
                    "Low confidence (<0.1 ha):",
                ],
                localize=True,
            ),
        ).add_to(m)

    m.fit_bounds(STUDY_BOX_BOUNDS)
    folium.LayerControl(collapsed=False).add_to(m)
    add_map_legend(m)
    return m


def main() -> None:
    summary = load_summary()
    scores_df = load_scores()
    fields_df = load_fields_csv()

    st.title("Farm Field Flood Mapping — Kiratpur Block, Darbhanga")
    st.caption(
        "Estimated new flood in a 10 km box on 6 October 2024 (post-Kosi embankment breach, "
        "compared against 24 September 2024 pre-flood Sentinel-1 radar and masked for JRC permanent water). "
        "Case study only — no India ground-truth validation exists."
    )

    # Top KPIs: U-Net vs -23 dB Baseline (plain captions, no delta arrows)
    unet = summary["unet"]
    base = summary["baseline_vh_minus23db"]
    det = summary["detected_fields_ftw_prue_seasonal"]
    dis = summary["disagreement_all_pixels_ha"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("U-Net Flooded Cropland (WorldCover)", f"{unet['flooded_cropland_ha']:,.1f} ha")
        st.caption(f"{unet['flooded_cropland_pct']}% of {summary['worldcover_cropland_ha']:,.0f} ha cropland")
    with c2:
        st.metric("-23 dB Baseline Flooded Cropland", f"{base['flooded_cropland_ha']:,.1f} ha")
        st.caption(f"{base['flooded_cropland_pct']}% of cropland")
    with c3:
        st.metric("U-Net Total Estimated New Flood", f"{unet['total_new_flood_ha']:,.1f} ha")
        st.caption(f"vs {base['total_new_flood_ha']:,.1f} ha (-23 dB baseline)")
    with c4:
        st.metric("FTW Detected Fields", f"{det['count']:,}")
        st.caption(f"{det['unet_flooded_fields_gt50pct']:,} fields ≥50% flooded (U-Net)")

    tab_map, tab_imagery, tab_scores, tab_limits = st.tabs(
        ["Detected Fields Map & CSV", "Before/After & Disagreement Maps", "Model Scores (Sen1Floods11)", "Limitations"]
    )

    with tab_map:
        col_ctrl, col_info = st.columns([2, 1])
        with col_ctrl:
            min_pct = st.slider(
                "Minimum U-Net flooded percentage to display",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
            )
        with col_info:
            hide_low_conf = st.checkbox(
                "Hide low-confidence detected fields (< 0.1 ha)",
                value=False,
            )

        filtered = fields_df[fields_df["flooded_pct"] >= min_pct]
        if hide_low_conf:
            filtered = filtered[~filtered["low_confidence"]]

        st.write(
            f"Showing **{len(filtered):,}** of **{len(fields_df):,}** detected fields "
            f"(area: **{filtered['area_ha'].sum():,.2f} ha**, "
            f"U-Net flooded: **{filtered['flooded_ha'].sum():,.2f} ha**, "
            f"-23 dB baseline flooded: **{filtered['baseline_flooded_ha'].sum():,.2f} ha**)."
        )

        geojson_str = load_fields_geojson_str()
        flood_bounds = load_flood_bounds()
        fmap = build_fields_map(geojson_str, flood_bounds, float(min_pct), hide_low_conf)
        st_folium(fmap, width=None, height=560, returned_objects=[])

        st.download_button(
            label="Download filtered detected fields (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="kiratpur_detected_fields_filtered.csv",
            mime="text/csv",
        )

    with tab_imagery:
        st.subheader("Estimated New Flood & Model Disagreement (6 October 2024)")
        st.image(
            str(OUT / "phase4_flood_map.png"),
            caption=(
                f"Both agree: {dis['both_flood_ha']:,.1f} ha | "
                f"U-Net only: {dis['unet_only_ha']:,.1f} ha | "
                f"-23 dB baseline only: {dis['baseline_only_ha']:,.1f} ha"
            ),
            use_container_width=True,
        )
        st.subheader("Sentinel-1 IW VH Radar: Before (2024-09-24) vs After (2024-10-06)")
        st.image(
            str(OUT / "phase1_s1_before_after.png"),
            caption="Ascending orbit rel=85, 10 m, EPSG:32645.",
            use_container_width=True,
        )

    with tab_scores:
        st.subheader("Sen1Floods11 v1.1 Benchmark Scores (No Bihar Ground Truth)")
        st.dataframe(scores_df, use_container_width=True, hide_index=True)
        c_left, c_right = st.columns(2)
        with c_left:
            st.image(str(OUT / "unet_training_curves.png"), caption="U-Net ResNet-34 training & validation curves (best epoch 28)", use_container_width=True)
        with c_right:
            st.image(str(OUT / "unet_examples.png"), caption="Sen1Floods11 test predictions: 3 failures (top) and 3 good examples (bottom)", use_container_width=True)

    with tab_limits:
        st.markdown(
            """
### Key Limitations
- **No India validation data:** No ground-truth flood extent or cadastral field-boundary dataset exists here, so these figures are **estimates** for a case study with no local accuracy score.
- **Radar misses water under tall crops:** Sentinel-1 C-band radar can fail to detect standing water beneath dense paddy or tall vegetation, potentially underestimating flooded cropland.
- **Inundation does not equal crop loss:** Temporary surface water on 6 October 2024 does not directly measure yield loss or crop mortality.
- **Single post-breach snapshot:** The 6 October 2024 image was acquired ~6 days after the 29–30 September breach; peak inundation may have differed.
- **Pretrained detected fields are sparse:** The FTW PRUE model detected **5,880** fields (**678.11 ha**) out of **7,580.65 ha** of ESA WorldCover cropland; **3,345** detected fields are under **0.1 ha** (~10 Sentinel-1 pixels) and carry a `low_confidence` flag.
            """
        )


if __name__ == "__main__":
    main()
