from __future__ import annotations

from io import BytesIO
import json
import re
import zipfile
from typing import Any

import pandas as pd

from src.pipeline import AnalysisResult


def build_excel_report(result: AnalysisResult) -> bytes:

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        _summary_dataframe(result.summary).to_excel(writer, sheet_name="Сводка", index=False)

        if result.warnings:
            pd.DataFrame({"Предупреждение": result.warnings}).to_excel(
                writer, sheet_name="Предупреждения", index=False
            )

        used_sheet_names = {"Сводка", "Предупреждения"}
        for table_name, table in result.tables.items():
            sheet_name = _safe_sheet_name(table_name, used_sheet_names)
            table.to_excel(writer, sheet_name=sheet_name, index=False)

    return output.getvalue()


def build_csv_zip(result: AnalysisResult) -> bytes:

    output = BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.csv", _summary_dataframe(result.summary).to_csv(index=False))
        if result.warnings:
            warnings_csv = pd.DataFrame({"warning": result.warnings}).to_csv(index=False)
            archive.writestr("warnings.csv", warnings_csv)

        for table_name, table in result.tables.items():
            filename = _safe_filename(table_name) + ".csv"
            archive.writestr(filename, table.to_csv(index=False))

    return output.getvalue()


def build_json_report(result: AnalysisResult) -> bytes:

    payload: dict[str, Any] = {
        "summary": result.summary,
        "warnings": result.warnings,
        "tables": {
            table_name: table.where(pd.notna(table), None).to_dict(orient="records")
            for table_name, table in result.tables.items()
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def _summary_dataframe(summary: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Показатель": key, "Значение": value} for key, value in summary.items()]
    )


def _safe_sheet_name(name: str, used_names: set[str]) -> str:
    clean_name = re.sub(r"[\\/*?:\[\]]", " ", str(name)).strip()[:31] or "Лист"
    candidate = clean_name
    index = 1
    while candidate in used_names:
        suffix = f"_{index}"
        candidate = clean_name[: 31 - len(suffix)] + suffix
        index += 1
    used_names.add(candidate)
    return candidate


def _safe_filename(name: str) -> str:
    clean_name = re.sub(r"[^a-zA-Zа-яА-ЯёЁ0-9_-]+", "_", str(name)).strip("_")
    return clean_name or "table"
