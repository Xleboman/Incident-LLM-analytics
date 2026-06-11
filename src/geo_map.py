
from __future__ import annotations

from typing import Any

import pandas as pd

from src.geo_coords import OBLAST_BOUNDS, resolve_coords, spread_within_muni

SEVERITY_COLORS: dict[int, list[int]] = {
1: [46, 204, 113, 180],
2: [163, 228, 107, 190],
3: [255, 214, 10, 200],
4: [255, 140, 0, 210],
5: [231, 76, 60, 220],
}

def assign_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    muni_counts = out.groupby("municipality", observed=True).cumcount()
    muni_totals = out.groupby("municipality", observed=True)["municipality"].transform("count")

    lats, lons = [], []
    for idx, row in out.iterrows():
        muni = str(row.get("municipality", "")).strip()
        settle = str(row.get("settlement", "")).strip()
        base_lat, base_lon = resolve_coords(muni, settle)
        i = int(muni_counts.loc[idx])
        total = int(muni_totals.loc[idx])
        lat, lon = spread_within_muni(base_lat, base_lon, i, total, muni_key=muni)
        lats.append(lat)
        lons.append(lon)
        out["lat"] = lats
        out["lon"] = lons
        return out

def prepare_incidents_map_data(df: pd.DataFrame, *, category: str | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    work = df.copy()
    if "is_problem" in work.columns:
        work = work[work["is_problem"].astype(bool)]
        if category and category != "Все":
            work = work[work["category"].astype(str) == category]
            if work.empty:
                return work

            work = assign_coordinates(work)
            work["severity"] = pd.to_numeric(work["severity"], errors="coerce").fillna(1).astype(int).clip(1, 5)
            work["color"] = work["severity"].map(lambda s: SEVERITY_COLORS.get(int(s), SEVERITY_COLORS[3]))
            work["radius"] = work["severity"].map({1: 800, 2: 1200, 3: 1800, 4: 2500, 5: 3500}).fillna(1500)
            if "theme" not in work.columns:
                work["theme"] = ""
                work["label"] = (
                work["municipality"].astype(str) + " | " + work["category"].astype(str)
                + " | тяжесть " + work["severity"].astype(str)
                )
                return work.head(8000)

def build_incidents_pydeck(map_df: pd.DataFrame) -> Any:
    import pydeck as pdk

    if map_df.empty:
        return None

    center_lat = (OBLAST_BOUNDS["lat_min"] + OBLAST_BOUNDS["lat_max"]) / 2
    center_lon = (OBLAST_BOUNDS["lon_min"] + OBLAST_BOUNDS["lon_max"]) / 2

    return pdk.Deck(
layers=[
pdk.Layer(
"ScatterplotLayer",
data=map_df,
get_position=["lon", "lat"],
get_fill_color="color",
get_radius="radius",
pickable=True,
opacity=0.82,
)
],
initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=6.2),
tooltip={"text": "{label}"},
map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
)
