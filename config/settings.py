"""Application settings for the Streamlit incident analytics dashboard."""

from __future__ import annotations

APP_TITLE = "Incident LLM Analytics"
APP_ICON = "📊"
APP_LAYOUT = "wide"

SUPPORTED_EXTENSIONS = ("csv", "xlsx", "xls", "parquet")
MAX_PREVIEW_ROWS = 1000

PAGES = (
    "1. Загрузка данных",
    "2. Настройка расчёта",
    "3. Запуск анализа",
    "4. Результаты",
    "5. Выгрузка",
)

DEFAULT_PARAMS = {
    "category_col": None,
    "severity_col": None,
    "status_col": None,
    "created_at_col": None,
    "resolved_at_col": None,
    "text_col": None,
    "date_from": None,
    "date_to": None,
    "keyword": "",
    "top_n": 10,
    "time_group": "D",
    "include_missing_report": True,
    "include_text_terms": True,
}

TIME_GROUPS = {
    "По дням": "D",
    "По неделям": "W",
    "По месяцам": "M",
}

COLUMN_HINTS = {
    "category_col": (
        "category",
        "type",
        "incident_type",
        "issue_type",
        "кategoria",
        "категория",
        "тип",
        "тип инцидента",
    ),
    "severity_col": (
        "severity",
        "priority",
        "criticality",
        "level",
        "важность",
        "приоритет",
        "критичность",
        "уровень",
    ),
    "status_col": (
        "status",
        "state",
        "resolution",
        "статус",
        "состояние",
    ),
    "created_at_col": (
        "created_at",
        "created",
        "opened_at",
        "start_time",
        "date",
        "дата",
        "создан",
        "создано",
        "дата создания",
        "открыт",
    ),
    "resolved_at_col": (
        "resolved_at",
        "closed_at",
        "finished_at",
        "end_time",
        "решен",
        "закрыт",
        "дата закрытия",
        "дата решения",
    ),
    "text_col": (
        "description",
        "summary",
        "message",
        "text",
        "prompt",
        "response",
        "описание",
        "сообщение",
        "текст",
    ),
}
