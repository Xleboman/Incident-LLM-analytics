from __future__ import annotations

import polars as pl
from loguru import logger

def _parse_datetime_col(col: str) -> pl.Expr:
    text = pl.col(col).cast(pl.Utf8).str.strip_chars()
    nonempty = pl.when(text.is_in(["", "nan", "none", "null", "—", "-"])).then(None).otherwise(text)
    return pl.coalesce(
nonempty.str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False),
nonempty.str.strptime(pl.Datetime, format="%d.%m.%Y %H:%M:%S", strict=False),
nonempty.str.strptime(pl.Datetime, format="%d.%m.%Y", strict=False),
nonempty.str.strptime(pl.Datetime, format="%Y-%m-%d", strict=False),
)

def calculate_sla_metrics(df: pl.DataFrame) -> pl.DataFrame:
    if "creation_date" not in df.columns or "closing_date" not in df.columns:
        logger.warning("Даты не найдены — SLA пропущен")
        return df.with_columns(
    pl.lit(None, dtype=pl.Float64).alias("resolution_hours"),
    pl.lit(None, dtype=pl.Float64).alias("resolution_days"),
    )
    df = df.with_columns(
    _parse_datetime_col("creation_date").alias("creation_dt"),
    _parse_datetime_col("closing_date").alias("closing_dt"),
    )
    return df.with_columns(
(pl.col("closing_dt") - pl.col("creation_dt")).dt.total_hours().alias("resolution_hours"),
(pl.col("closing_dt") - pl.col("creation_dt")).dt.total_days().alias("resolution_days"),
)

def calculate_municipality_sla(df: pl.DataFrame) -> pl.DataFrame:
    if "resolution_hours" not in df.columns:
        return pl.DataFrame()
    return df.group_by("municipality").agg(
pl.col("resolution_hours").mean().alias("avg_resolution_hours"),
pl.col("resolution_hours").median().alias("median_resolution_hours"),
pl.col("resolution_hours").max().alias("max_resolution_hours"),
pl.col("resolution_days").mean().alias("avg_resolution_days"),
pl.len().alias("total_incidents"),
)
