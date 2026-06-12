from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import polars as pl
from loguru import logger

from config import EXCEL_COLUMN_MAP, EXCEL_HEADERS, MIN_INCIDENT_TEXT_LEN, TEXT_SOURCE_COLS
from src.text_coalesce import (
    _BAD_TEXT,
    excluded_municipality_expr,
    loadable_incident_expr,
    pi_response_expr,
)

class DataError(ValueError):
    pass

@dataclass
class ExcelLoadResult:
    df: pl.DataFrame
    raw_rows: int
    loaded_rows: int
    skipped_text: int = 0
    skipped_municipality: int = 0

def _clean(col: str) -> pl.Expr:
    c = pl.col(col).cast(pl.Utf8).str.strip_chars().fill_null("")
    return pl.when(c.str.to_lowercase().is_in(list(_BAD_TEXT))).then(pl.lit("")).otherwise(c)

def _coalesce_incident_text(df: pl.DataFrame) -> pl.DataFrame:
    cols = [c for c in TEXT_SOURCE_COLS if c in df.columns]
    if not cols:
        return df.with_columns(pl.lit("")).alias("incident_text")
    text = _clean(cols[0])
    text = pl.when(pi_response_expr(text)).then(pl.lit("")).otherwise(text)
    drop_cols = [c for c in TEXT_SOURCE_COLS if c in df.columns]
    extra_pi = [c for c in ("text_aj", "text_g", "text_ak") if c in df.columns and c not in drop_cols]
    return df.with_columns(text.alias("incident_text")).drop(drop_cols + extra_pi)

def load_excel_polars(
    source: str | Path | BinaryIO | bytes,
    *,
    nrows: int | None = None,
) -> pl.DataFrame:
    return load_excel_polars_with_stats(source, nrows=nrows).df

def load_excel_polars_with_stats(
    source: str | Path | BinaryIO | bytes,
    *,
    nrows: int | None = None,
) -> ExcelLoadResult:
    try:
        buffer = BytesIO(source) if isinstance(source, bytes) else source
        df = pl.read_excel(buffer)
        if nrows:
            df = df.head(nrows)
    except Exception as exc:
        raise DataError(f"Ошибка чтения Excel: {exc}") from exc

    raw_rows = len(df)
    missing = [h for h in EXCEL_HEADERS if h not in df.columns and h != "Номер инцидента"]
    if missing:
        raise DataError(f"В Excel не найдены столбцы: {', '.join(missing)}")

    df = df.rename({k: v for k, v in EXCEL_COLUMN_MAP.items() if k in df.columns})
    if "incident_id" not in df.columns:
        df = df.with_columns(pl.lit("").alias("incident_id"))

    df = _coalesce_incident_text(df)
    for dc in ("creation_date", "closing_date"):
        if dc in df.columns:
            df = df.with_columns(pl.col(dc).cast(pl.Utf8).str.strip_chars().alias(dc))

    before_text = len(df)
    df = df.filter(loadable_incident_expr("incident_text"))
    skipped_text = before_text - len(df)

    for col in ("group", "theme", "region", "municipality", "settlement"):
        if col in df.columns:
            df = df.with_columns(
                pl.when(pl.col(col).cast(pl.Utf8).str.strip_chars() == "")
                .then(pl.lit("Не указано"))
                .otherwise(pl.col(col).cast(pl.Utf8).str.strip_chars())
                .alias(col)
            )

    skipped_municipality = 0
    if "municipality" in df.columns:
        before_geo = len(df)
        df = df.filter(~excluded_municipality_expr("municipality"))
        skipped_municipality = before_geo - len(df)

    loaded_rows = len(df)
    if loaded_rows < raw_rows:
        logger.info(
            "Загрузка Excel: {} → {} строк (без текста: {}, муниципалитет «{}»: {})",
            raw_rows,
            loaded_rows,
            skipped_text,
            "Омская область, другое",
            skipped_municipality,
        )
    else:
        logger.info("Загружено {} строк (polars)", loaded_rows)
    return ExcelLoadResult(
        df=df,
        raw_rows=raw_rows,
        loaded_rows=loaded_rows,
        skipped_text=skipped_text,
        skipped_municipality=skipped_municipality,
    )
