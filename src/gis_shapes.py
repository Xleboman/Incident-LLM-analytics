
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from loguru import logger

from config import GIS_REGION_FILTER, GIS_SHAPEFILE

COL_REGION_RU = ("NL_NAME_1", "NAME_1")
COL_DISTRICT_RU = ("NL_NAME_2", "NAME_2")

def _pick_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    upper = {c.upper(): c for c in columns}
    for cand in candidates:
        if cand.upper() in upper:
            return upper[cand.upper()]
    return None

def fix_district_display_name(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return s
    fixes = (
        ("Усt.-", "Усть-"),
        ("Усt-", "Усть-"),
        ("Усt.", "Усть-"),
        ("Усt", "Усть"),
        ("усt.-", "усть-"),
        ("усt-", "усть-"),
        ("усt.", "усть-"),
        ("усt", "усть"),
    )
    for bad, good in fixes:
        s = s.replace(bad, good)
    return s

def normalize_district_key(name: str) -> str:
    s = (name or "").strip().lower()
    s = re.sub(r"^(г\.о\.|городской округ|г\.|город|г\s)\s*", "", s)
    s = re.sub(
        r"\s+(район|р-н|муниципальный округ|муниципальное образование|"
        r"городской округ|г\.о\.|м\.р\.|мо).*$",
        "",
        s,
    )
    s = s.replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip()

DISTRICT_ALIASES: dict[str, str] = {
    "любинский": "любинский",
    "любино": "любинский",
    "москаленский": "москаленский",
    "москаленки": "москаленский",
    "одесский": "одесский",
    "одесское": "одесский",
    "павлоградский": "павлоградский",
    "павлоградка": "павлоградский",
    "русская поляна": "русскополянский",
    "русскополянский": "русскополянский",
    "саргацкий": "саргацкий",
    "саргацкое": "саргацкий",
    "седельниковский": "седельниковский",
    "седельниково": "седельниковский",
    "черлакский": "черлакский",
    "черлак": "черлакский",
    "большеуковский": "большеуковский",
    "большеук": "большеуковский",
    "кормиловский": "кормиловский",
    "кормиловка": "кормиловский",
    "полтавский": "полтавский",
    "полтавка": "полтавский",
    "тюкалинский": "тюкалинский",
    "тюкалинск": "тюкалинский",
    "назваевский": "назваевский",
    "называевск": "назваевский",
    "калачинский": "калачинский",
    "калачинск": "калачинский",
    "исилькульский": "исилькульский",
    "исилькуль": "исилькульский",
    "муромцевский": "муромцевский",
    "муромцево": "муромцевский",
    "большереченский": "большереченский",
    "большеречье": "большереченский",
    "знаменский": "знаменский",
    "знаменское": "знаменский",
    "колосовский": "колосовский",
    "колосовка": "колосовский",
    "нижнеомский": "нижнеомский",
    "нижняя омка": "нижнеомский",
    "оконешниковский": "оконешниковский",
    "оконешниково": "оконешниковский",
    "первомайский": "первомайский",
    "полковниковский": "полковниковский",
    "полковниково": "полковниковский",
    "россошанский": "россошанский",
    "ростовка": "россошанский",
    "таврический": "таврический",
    "таврическое": "таврический",
    "тарский": "тарский",
    "тара": "тарский",
    "тевризский": "тевризский",
    "тевриз": "тевризский",
    "усть-ишимский": "усть-ишимский",
    "усть ишим": "усть-ишимский",
    "шербакульский": "шербакульский",
    "шербакуль": "шербакульский",
    "азовский немецкий национальный": "азовский немецкий национальный",
    "азово": "азовский немецкий национальный",
    "баганский": "баганский",
    "баган": "баганский",
    "болховитинский": "болховитинский",
    "болхов": "болховитинский",
    "горьковский": "горьковский",
    "горьковское": "горьковский",
    "красноярский": "красноярский",
    "красногорское": "красноярский",
    "крутинский": "крутинский",
    "крутинка": "крутинский",
    "марьяновский": "марьяновский",
    "марьяновка": "марьяновский",
    "нововаршавский": "нововаршавский",
    "нововаршавка": "нововаршавский",
    "омск": "омский",
    "русско-полянский": "русскополянский",
    "назваевск": "назваевск",
    "калачинск": "калачинск",
    "тюкалинск": "тюкалинск",
    "исилькуль": "исилькуль",
}

def district_lookup_key(name: str) -> str:
    raw = normalize_district_key(name)
    return DISTRICT_ALIASES.get(raw, raw)

def _filter_oblast_rows(gdf, region_filter: tuple[str, ...] | None):
    filters = region_filter or GIS_REGION_FILTER
    gadm_codes = tuple(f for f in filters if re.match(r"^[A-Za-z]", f))
    ru_exact = tuple(f for f in filters if f not in gadm_codes)

    col_r1 = _pick_column(list(gdf.columns), COL_REGION_RU)
    mask = pd.Series(False, index=gdf.index)

    if gadm_codes and "NAME_1" in gdf.columns:
        mask = mask | gdf["NAME_1"].isin(list(gadm_codes))
    if ru_exact and col_r1:
        mask = mask | gdf[col_r1].astype(str).str.strip().isin(list(ru_exact))

    return gdf.loc[mask].copy()

@lru_cache(maxsize=2)
def load_oblast_districts(
    shapefile: str | None = None,
    region_filter: tuple[str, ...] | None = None,
):
    import geopandas as gpd

    path = Path(shapefile or GIS_SHAPEFILE)
    if not shapefile_ready() and path.parent == Path(GIS_SHAPEFILE).parent:
        raise FileNotFoundError(
            f"Неполный shapefile в {path.parent} (нужны .shp, .shx, .dbf, .prj).\n"
            "Выполните: python scripts/download_gis.py --force"
        )
    if not path.is_file():
        raise FileNotFoundError(
            f"Shapefile не найден: {path}\n"
            "Скачайте GADM/GIS-Lab: python scripts/download_gis.py"
        )

    logger.info("Загрузка границ: {}", path)
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    col_r1 = _pick_column(list(gdf.columns), COL_REGION_RU)
    col_r2 = _pick_column(list(gdf.columns), COL_DISTRICT_RU)
    if not col_r1 or not col_r2:
        raise ValueError(
            f"В shapefile нет колонок {COL_REGION_RU} / {COL_DISTRICT_RU}. "
            f"Найдены: {list(gdf.columns)}"
        )

    gdf = _filter_oblast_rows(gdf, region_filter)

    if gdf.empty:
        filters = region_filter or GIS_REGION_FILTER
        raise ValueError(f"Районы для региона {filters} не найдены в {path.name}")

    gdf["district_name"] = (
        gdf[col_r2].astype(str).replace({"nan": "", "None": ""}).map(fix_district_display_name)
    )
    if "NAME_2" in gdf.columns and col_r2 != "NAME_2":
        empty = gdf["district_name"].str.strip() == ""
        gdf.loc[empty, "district_name"] = (
            gdf.loc[empty, "NAME_2"].astype(str).map(fix_district_display_name)
        )
    gdf["region_name"] = gdf[col_r1].astype(str)
    gdf["district_key"] = gdf["district_name"].map(district_lookup_key)
    if "geometry" in gdf.columns:
        gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    region_label = str(gdf[col_r1].iloc[0]) if len(gdf) else "?"
    logger.info("Загружено {} полигонов районов ({})", len(gdf), region_label)
    return gdf

def aggregate_municipality_stats(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=["municipality", "district_key", "problem_count", "mean_severity", "critical_count"]
        )
    work = df.copy()
    work["severity"] = pd.to_numeric(work["severity"], errors="coerce").fillna(1)
    agg = (
        work.groupby("municipality", observed=True)
        .agg(
            problem_count=("severity", "count"),
            mean_severity=("severity", "mean"),
            critical_count=("severity", lambda s: int((s == 5).sum())),
        )
        .reset_index()
    )
    agg["district_key"] = agg["municipality"].map(district_lookup_key)
    agg["mean_severity_str"] = agg["mean_severity"].map(lambda v: f"{float(v):.1f}")
    agg["problem_count"] = agg["problem_count"].astype(int)
    agg["critical_count"] = agg["critical_count"].astype(int)
    return agg

def join_stats_to_gdf(gdf, stats: pd.DataFrame):
    if stats.empty:
        gdf = gdf.copy()
        gdf["problem_count"] = 0
        gdf["mean_severity"] = 0.0
        gdf["critical_count"] = 0
        gdf["mean_severity_str"] = "—"
        gdf["excel_municipalities"] = "—"
        return gdf

    by_key = (
        stats.groupby("district_key", observed=True)
        .agg(
            problem_count=("problem_count", "sum"),
            mean_severity=("mean_severity", "mean"),
            critical_count=("critical_count", "sum"),
            excel_municipalities=(
                "municipality",
                lambda s: ", ".join(sorted({str(x).strip() for x in s if str(x).strip()})),
            ),
        )
        .reset_index()
    )
    by_key["mean_severity_str"] = by_key["mean_severity"].map(
        lambda v: f"{float(v):.1f}" if v > 0 else "—"
    )

    merged = gdf.merge(by_key, on="district_key", how="left")
    merged["problem_count"] = merged["problem_count"].fillna(0).astype(int)
    merged["mean_severity"] = merged["mean_severity"].fillna(0.0)
    merged["critical_count"] = merged["critical_count"].fillna(0).astype(int)
    merged["mean_severity_str"] = merged["mean_severity_str"].fillna("—")
    merged["excel_municipalities"] = merged["excel_municipalities"].fillna("—")
    return merged

REQUIRED_SHAPE_EXTS = (".shp", ".shx", ".dbf", ".prj")

def shapefile_ready() -> bool:
    stem = Path(GIS_SHAPEFILE).stem
    gis_dir = Path(GIS_SHAPEFILE).parent
    return all((gis_dir / f"{stem}{ext}").is_file() for ext in REQUIRED_SHAPE_EXTS)
