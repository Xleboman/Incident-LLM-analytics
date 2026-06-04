"""Utilities for loading user-uploaded datasets.

Supported formats: CSV, Excel and Parquet. All functions are framework-agnostic:
Streamlit passes uploaded file bytes to this module, and the module returns a
pandas DataFrame plus metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd


class DataLoadingError(ValueError):
    """"""


@dataclass(frozen=True)
class LoadedDataset:


    dataframe: pd.DataFrame
    filename: str
    extension: str
    sheet_name: str | None = None

    @property
    def rows_count(self) -> int:
        return int(self.dataframe.shape[0])

    @property
    def columns_count(self) -> int:
        return int(self.dataframe.shape[1])


def get_extension(filename: str) -> str:

    return Path(filename).suffix.lower().lstrip(".")


def read_file_bytes(file: BinaryIO | bytes) -> bytes:

    if isinstance(file, bytes):
        return file
    if hasattr(file, "getvalue"):
        return file.getvalue()
    return file.read()


def get_excel_sheet_names(file_bytes: bytes) -> list[str]:

    try:
        excel = pd.ExcelFile(BytesIO(file_bytes))
        return list(excel.sheet_names)
    except Exception as exc: 
        raise DataLoadingError(f"Не удалось прочитать листы Excel-файла: {exc}") from exc


def load_dataset(
    file: BinaryIO | bytes,
    filename: str,
    *,
    sheet_name: str | None = None,
    csv_separator: str | None = None,
) -> LoadedDataset:
    
    extension = get_extension(filename)
    file_bytes = read_file_bytes(file)

    if not file_bytes:
        raise DataLoadingError("Файл пустой.")

    try:
        if extension == "csv":
            dataframe = _read_csv(file_bytes, csv_separator=csv_separator)
        elif extension in {"xlsx", "xls"}:
            dataframe = pd.read_excel(BytesIO(file_bytes), sheet_name=sheet_name or 0)
        elif extension == "parquet":
            dataframe = pd.read_parquet(BytesIO(file_bytes))
        else:
            raise DataLoadingError(
                "Неподдерживаемый формат файла. Используйте CSV, XLSX, XLS или Parquet."
            )
    except DataLoadingError:
        raise
    except Exception as exc: 
        raise DataLoadingError(f"Не удалось прочитать файл: {exc}") from exc

    dataframe = normalize_dataframe(dataframe)

    if dataframe.empty:
        raise DataLoadingError("После чтения получилась пустая таблица.")

    return LoadedDataset(
        dataframe=dataframe,
        filename=filename,
        extension=extension,
        sheet_name=sheet_name,
    )


def normalize_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:

    df = dataframe.copy()
    df.columns = [str(column).strip() for column in df.columns]
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    return df.reset_index(drop=True)


def _read_csv(file_bytes: bytes, *, csv_separator: str | None) -> pd.DataFrame:

    buffer = BytesIO(file_bytes)

    if csv_separator and csv_separator != "auto":
        return pd.read_csv(buffer, sep=csv_separator)

    attempts = (
        {"sep": None, "engine": "python", "encoding": "utf-8-sig"},
        {"sep": ";", "encoding": "utf-8-sig"},
        {"sep": ",", "encoding": "utf-8-sig"},
        {"sep": ";", "encoding": "cp1251"},
        {"sep": ",", "encoding": "cp1251"},
    )

    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            buffer.seek(0)
            return pd.read_csv(buffer, **kwargs)
        except Exception as exc:
            last_error = exc

    raise DataLoadingError(f"Не удалось распознать CSV-файл: {last_error}")
