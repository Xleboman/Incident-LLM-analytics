from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DB = DATA_DIR / "llm_cache.sqlite"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
OUTPUT_DIR = DATA_DIR / "output"

EXCEL_HEADERS = (
    "Номер инцидента",
    "Группа тем",
    "Тема",
    "Регион",
    "Муниципалитет",
    "Населенный пункт",
    "Улица",
    "Дом",
    "2ой ответ ПИ",
    "Текст инцидента",
    "1ый ответ ПИ",
    "Общий текст первого ответа",
)
EXCEL_COLUMN_MAP = {
    "Номер инцидента": "incident_id",
    "Группа тем": "group",
    "Тема": "theme",
    "Регион": "region",
    "Муниципалитет": "municipality",
    "Населенный пункт": "settlement",
    "Улица": "street",
    "Дом": "house",
    "2ой ответ ПИ": "text_ak",
    "Текст инцидента": "text_ai",
    "1ый ответ ПИ": "text_aj",
    "Общий текст первого ответа": "text_g",
}
TEXT_SOURCE_COLS = ("text_ak", "text_ai", "text_aj", "text_g")
CATEGORY_COLS = ("group", "theme", "region", "municipality", "settlement")

CHUNK_SIZE = 5_000
LLM_BATCH_SIZE = 64
TOP_N_CHART = 10
TOP_N_SUMMARY = 3
EXAMPLES_PER_DISTRICT = 3

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 150

APP_TITLE = "Аналитика обращений граждан"
APP_ICON = "📊"
MAX_PREVIEW = 500
PAGES = (
    "1. Загрузка данных",
    "2. Запуск анализа",
    "3. Результаты",
)

FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "text": "Во дворе по ул. Ленина, 12 огромная яма — машины объезжают по газону, создаётся аварийная ситуация.",
        "is_problem": True,
        "severity": 4,
        "core_issue": "яма во дворе",
    },
    {
        "text": "Третий день нет отопления в квартире, батареи холодные, дети мёрзнут.",
        "is_problem": True,
        "severity": 4,
        "core_issue": "отсутствие отопления",
    },
    {
        "text": "На остановке не горит освещение, вечером опасно выходить из автобуса.",
        "is_problem": True,
        "severity": 3,
        "core_issue": "нет освещения",
    },
    {
        "text": "Спасибо за оперативное решение вопроса с вывозом мусора!",
        "is_problem": False,
        "severity": 1,
        "core_issue": "благодарность",
    },
    {
        "text": "Подскажите, куда обратиться за справкой о составе семьи?",
        "is_problem": False,
        "severity": 1,
        "core_issue": "консультация",
    },
    {
        "text": "Реклама криптовалюты в комментариях, удалите спам.",
        "is_problem": False,
        "severity": 1,
        "core_issue": "спам",
    },
]

INCIDENT_SYSTEM = (
    "Ты аналитик обращений граждан. Отвечай только валидным JSON. "
    "Все текстовые поля строго на русском языке, без иероглифов и латиницы."
)

INCIDENT_PROMPT = """\
Изучи данные инцидента и верни строго действительный JSON-объект без лишнего текста и markdown.
Ключи:
- "is_problem" (boolean: true — реальная проблема/жалоба; false — благодарность, вопрос, спам)
- "severity" (integer 1–5: 1 консультация, 5 критическая авария/ЧС)
- "core_issue" (string: суть проблемы на русском, 3–5 слов, только кириллица)

Группа: {group}
Тема: {theme}
Текст инцидента: {text}"""


class IncidentLLMResponse(BaseModel):
    is_problem: bool = False
    severity: int = Field(default=1, ge=1, le=5)
    core_issue: str = Field(default="не определено", max_length=120)

    @field_validator("severity", mode="before")
    @classmethod
    def clamp_severity(cls, v: object) -> int:
        try:
            n = int(v)
        except (TypeError, ValueError):
            return 1
        return max(1, min(5, n))

    @field_validator("core_issue", mode="before")
    @classmethod
    def strip_issue(cls, v: object) -> str:
        from src.text_utils import sanitize_russian

        return sanitize_russian(str(v or ""))
