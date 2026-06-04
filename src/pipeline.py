from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np
import pandas as pd

from config.settings import COLUMN_HINTS, DEFAULT_PARAMS


@dataclass
class AnalysisResult:

    summary: dict[str, Any]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def has_tables(self) -> bool:
        return bool(self.tables)


def detect_columns(dataframe: pd.DataFrame) -> dict[str, str | None]:

    detected: dict[str, str | None] = {key: None for key in DEFAULT_PARAMS if key.endswith("_col")}
    normalized = {str(column).strip().lower(): column for column in dataframe.columns}

    for param_name, hints in COLUMN_HINTS.items():
        for hint in hints:
            hint_normalized = hint.strip().lower()
            for normalized_column, original_column in normalized.items():
                if normalized_column == hint_normalized or hint_normalized in normalized_column:
                    detected[param_name] = str(original_column)
                    break
            if detected[param_name]:
                break

    return detected


def run_incident_analysis(dataframe: pd.DataFrame, params: dict[str, Any]) -> AnalysisResult:

    if dataframe is None or dataframe.empty:
        raise ValueError("Нет данных для анализа.")

    prepared_params = {**DEFAULT_PARAMS, **(params or {})}
    df = dataframe.copy()
    warnings: list[str] = []

    df, filter_info = _apply_filters(df, prepared_params, warnings)
    tables = _build_tables(df, prepared_params, warnings)
    summary = _build_summary(df, prepared_params, filter_info)

    return AnalysisResult(summary=summary, tables=tables, warnings=warnings)


def _apply_filters(
    dataframe: pd.DataFrame,
    params: dict[str, Any],
    warnings: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = dataframe.copy()
    filter_info: dict[str, Any] = {"source_rows": int(dataframe.shape[0])}

    date_column = params.get("created_at_col")
    if date_column and date_column in df.columns:
        parsed_dates = pd.to_datetime(df[date_column], errors="coerce")
        df["__created_at"] = parsed_dates

        date_from = params.get("date_from")
        date_to = params.get("date_to")

        if date_from:
            df = df[df["__created_at"] >= pd.Timestamp(date_from)]
        if date_to:
            df = df[df["__created_at"] <= pd.Timestamp(date_to) + pd.Timedelta(days=1)]

        filter_info["date_from"] = str(date_from) if date_from else None
        filter_info["date_to"] = str(date_to) if date_to else None
    elif params.get("date_from") or params.get("date_to"):
        warnings.append("Фильтр по датам не применён: не выбрана колонка даты создания.")

    text_column = params.get("text_col")
    keyword = str(params.get("keyword") or "").strip()
    if keyword:
        if text_column and text_column in df.columns:
            mask = df[text_column].astype(str).str.contains(keyword, case=False, na=False, regex=False)
            df = df[mask]
            filter_info["keyword"] = keyword
        else:
            warnings.append("Фильтр по ключевому слову не применён: не выбрана текстовая колонка.")

    filter_info["filtered_rows"] = int(df.shape[0])
    return df.reset_index(drop=True), filter_info


def _build_summary(
    dataframe: pd.DataFrame,
    params: dict[str, Any],
    filter_info: dict[str, Any],
) -> dict[str, Any]:
    df = dataframe
    summary: dict[str, Any] = {
        "Всего строк после фильтров": int(df.shape[0]),
        "Всего колонок": int(df.shape[1]),
        "Строк в исходном файле": filter_info.get("source_rows"),
        "Отфильтровано строк": filter_info.get("source_rows", 0) - int(df.shape[0]),
        "Дубликатов строк": int(df.duplicated().sum()) if not df.empty else 0,
        "Пустых значений": int(df.isna().sum().sum()) if not df.empty else 0,
    }

    for label, param_name in (
        ("Уникальных категорий", "category_col"),
        ("Уникальных приоритетов/уровней", "severity_col"),
        ("Уникальных статусов", "status_col"),
    ):
        column = params.get(param_name)
        if column and column in df.columns:
            summary[label] = int(df[column].nunique(dropna=True))

    created_col = params.get("created_at_col")
    resolved_col = params.get("resolved_at_col")
    if created_col and resolved_col and created_col in df.columns and resolved_col in df.columns:
        durations = _calculate_durations(df, created_col, resolved_col)
        if not durations.empty:
            summary["Среднее время решения, ч"] = round(float(durations.mean()), 2)
            summary["Медианное время решения, ч"] = round(float(durations.median()), 2)

    return summary


def _build_tables(
    dataframe: pd.DataFrame,
    params: dict[str, Any],
    warnings: list[str],
) -> dict[str, pd.DataFrame]:
    df = dataframe
    tables: dict[str, pd.DataFrame] = {}
    top_n = int(params.get("top_n") or 10)

    if params.get("include_missing_report", True):
        tables["Качество данных"] = _missing_report(df)

    for table_name, param_name in (
        ("Инциденты по категориям", "category_col"),
        ("Инциденты по важности", "severity_col"),
        ("Инциденты по статусам", "status_col"),
    ):
        column = params.get(param_name)
        if column and column in df.columns:
            tables[table_name] = _value_counts(df, column, top_n=top_n)

    created_col = params.get("created_at_col")
    if created_col and created_col in df.columns:
        trend = _time_trend(df, created_col, params.get("time_group") or "D")
        if not trend.empty:
            tables["Динамика инцидентов"] = trend

    created_col = params.get("created_at_col")
    resolved_col = params.get("resolved_at_col")
    if created_col and resolved_col and created_col in df.columns and resolved_col in df.columns:
        durations = _duration_report(df, created_col, resolved_col, params.get("category_col"))
        if not durations.empty:
            tables["Время решения"] = durations

    text_col = params.get("text_col")
    if params.get("include_text_terms", True) and text_col and text_col in df.columns:
        text_terms = _top_terms(df[text_col], top_n=top_n)
        if not text_terms.empty:
            tables["Частые слова"] = text_terms
        else:
            warnings.append("Не удалось выделить частые слова из текстовой колонки.")

    return tables


def _missing_report(dataframe: pd.DataFrame) -> pd.DataFrame:
    total_rows = max(len(dataframe), 1)
    report = pd.DataFrame(
        {
            "Колонка": dataframe.columns,
            "Пустых значений": dataframe.isna().sum().astype(int).values,
            "Доля пустых, %": (dataframe.isna().mean() * 100).round(2).values,
            "Тип данных": [str(dtype) for dtype in dataframe.dtypes],
        }
    )
    report["Заполнено значений"] = total_rows - report["Пустых значений"]
    return report.sort_values("Доля пустых, %", ascending=False).reset_index(drop=True)


def _value_counts(dataframe: pd.DataFrame, column: str, *, top_n: int) -> pd.DataFrame:
    counts = (
        dataframe[column]
        .fillna("Не указано")
        .astype(str)
        .value_counts(dropna=False)
        .head(top_n)
        .rename_axis(column)
        .reset_index(name="Количество")
    )
    total = counts["Количество"].sum()
    counts["Доля, %"] = np.where(total > 0, (counts["Количество"] / total * 100).round(2), 0)
    return counts


def _time_trend(dataframe: pd.DataFrame, column: str, group_freq: str) -> pd.DataFrame:
    dates = pd.to_datetime(dataframe[column], errors="coerce").dropna()
    if dates.empty:
        return pd.DataFrame()

    trend = (
        dates.to_frame(name="Дата")
        .assign(Период=lambda frame: frame["Дата"].dt.to_period(group_freq).dt.to_timestamp())
        .groupby("Период")
        .size()
        .reset_index(name="Количество")
        .sort_values("Период")
    )
    return trend


def _calculate_durations(dataframe: pd.DataFrame, created_col: str, resolved_col: str) -> pd.Series:
    created = pd.to_datetime(dataframe[created_col], errors="coerce")
    resolved = pd.to_datetime(dataframe[resolved_col], errors="coerce")
    durations = (resolved - created).dt.total_seconds() / 3600
    return durations[(durations.notna()) & (durations >= 0)]


def _duration_report(
    dataframe: pd.DataFrame,
    created_col: str,
    resolved_col: str,
    category_col: str | None,
) -> pd.DataFrame:
    df = dataframe.copy()
    df["__duration_hours"] = _calculate_durations(df, created_col, resolved_col)
    df = df[df["__duration_hours"].notna()]

    if df.empty:
        return pd.DataFrame()

    if category_col and category_col in df.columns:
        report = (
            df.groupby(df[category_col].fillna("Не указано").astype(str))["__duration_hours"]
            .agg(["count", "mean", "median", "max"])
            .reset_index()
            .rename(
                columns={
                    category_col: "Категория",
                    "count": "Кол-во решённых",
                    "mean": "Среднее, ч",
                    "median": "Медиана, ч",
                    "max": "Максимум, ч",
                }
            )
        )
    else:
        report = pd.DataFrame(
            [
                {
                    "Кол-во решённых": int(df["__duration_hours"].count()),
                    "Среднее, ч": df["__duration_hours"].mean(),
                    "Медиана, ч": df["__duration_hours"].median(),
                    "Максимум, ч": df["__duration_hours"].max(),
                }
            ]
        )

    numeric_columns = report.select_dtypes(include="number").columns
    report[numeric_columns] = report[numeric_columns].round(2)
    return report


def _top_terms(series: pd.Series, *, top_n: int) -> pd.DataFrame:
    stop_words = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "или",
        "для",
        "что",
        "это",
        "как",
        "при",
        "над",
        "под",
        "без",
        "уже",
        "нет",
    }
    text = " ".join(series.dropna().astype(str).tolist()).lower()
    words = re.findall(r"[a-zа-яё0-9_\-]{3,}", text, flags=re.IGNORECASE)
    filtered_words = [word for word in words if word not in stop_words]

    if not filtered_words:
        return pd.DataFrame()

    counts = pd.Series(filtered_words).value_counts().head(top_n)
    return counts.rename_axis("Слово").reset_index(name="Количество")
