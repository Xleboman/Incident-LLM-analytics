from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd

# Конфигурация из второго коммита
OUTPUT_DIR_JSON = Path('../data/json_from_llm')
REQUIRED_COLUMNS = ['V', 'W', 'Y', 'Z', 'AK']


class DataLoadingError(ValueError):
    """Исключение при ошибках загрузки и валидации данных."""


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
            # Читаем как str, чтобы сохранить логику второго коммита
            dataframe = pd.read_excel(BytesIO(file_bytes), sheet_name=sheet_name or 0, dtype=str)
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

    # Валидация и очистка данных
    dataframe = validate_and_normalize_dataframe(dataframe)

    return LoadedDataset(
        dataframe=dataframe,
        filename=filename,
        extension=extension,
        sheet_name=sheet_name,
    )


def validate_and_normalize_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    df = dataframe.copy()
    
    # 1. Сначала приводим имена колонок к строкам и убираем пробелы
    df.columns = [str(column).strip() for column in df.columns]
    
    # 2. Проверка обязательных столбцов (из второго коммита)
    loss = set(REQUIRED_COLUMNS) - set(df.columns)
    if loss:
        raise DataLoadingError(f"В файле отсутствуют обязательные столбцы: {loss}")
        
    # 3. Оставляем только нужные колонки
    df = df[REQUIRED_COLUMNS].copy()
    
    # 4. Очистка строк и заполнение пустот
    df = df.fillna('')
    for col in ['Y', 'Z']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
    # 5. Удаляем совсем пустые строки/столбцы, если они остались
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    
    if df.empty:
        raise DataLoadingError("После обработки получилась пустая таблица.")
        
    return df.reset_index(drop=True)


def save_to_json(dataset: LoadedDataset) -> Path:
    """Функция сохранения результата в JSON (бизнес-логика второго коммита)."""
    OUTPUT_DIR_JSON.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR_JSON / 'incidents.json'
    
    dataset.dataframe.to_json(output_file, orient='records', ensure_ascii=False, indent=2)
    return output_file


def _read_csv(file_bytes: bytes, *, csv_separator: str | None) -> pd.DataFrame:
    buffer = BytesIO(file_bytes)

    if csv_separator and csv_separator != "auto":
        return pd.read_csv(buffer, sep=csv_separator, dtype=str)

    attempts = (
        {"sep": None, "engine": "python", "encoding": "utf-8-sig", "dtype": str},
        {"sep": ";", "encoding": "utf-8-sig", "dtype": str},
        {"sep": ",", "encoding": "utf-8-sig", "dtype": str},
        {"sep": ";", "encoding": "cp1251", "dtype": str},
        {"sep": ",", "encoding": "cp1251", "dtype": str},
    )

    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            buffer.seek(0)
            return pd.read_csv(buffer, **kwargs)
        except Exception as exc:
            last_error = exc

    raise DataLoadingError(f"Не удалось распознать CSV-файл: {last_error}")
