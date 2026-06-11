
from __future__ import annotations

from config import TEXT_SOURCE_COLS

_BAD_TEXT = frozenset(
{"", "nan", "none", "null", "—", "-", "не указано", "'", '"', "''", "n/a"}
)

def clean_text_cell(value: object) -> str:
    s = str(value or "").strip()
    if s.lower() in _BAD_TEXT:
        return ""
    return s
