from __future__ import annotations

import re

import polars as pl

from config import EXCLUDED_MUNICIPALITY_PHRASE, MIN_INCIDENT_LETTERS, MIN_INCIDENT_TEXT_LEN

_BAD_TEXT = frozenset(
    {"", "nan", "none", "null", "—", "-", "не указано", "'", '"', "''", "n/a"}
)

_LETTER_RE = re.compile(r"[а-яёa-z]", re.IGNORECASE)
_GARBAGE_ONLY_RE = re.compile(r"^[\s'\"!?.…,;:\-–—]+$")

_PI_ID_RE = re.compile(r"\[id\d+", re.IGNORECASE)
_PI_GREETING_RE = re.compile(r"^[^,\n]{1,50},\s*здравствуйте", re.IGNORECASE)
_PI_PHRASES = (
    "уточните",
    "благодарим за обращение",
    "информация направлена",
    "по факту вашего обращения",
    "в соответствии с",
    "принято к рассмотрению",
)


def clean_text_cell(value: object) -> str:
    s = str(value or "").strip()
    if s.lower() in _BAD_TEXT:
        return ""
    return s


def _letter_count(text: str) -> int:
    return len(_LETTER_RE.findall(text))


def is_meaningful_incident_text(text: str) -> bool:
    s = clean_text_cell(text)
    if len(s) < MIN_INCIDENT_TEXT_LEN:
        return False
    if _GARBAGE_ONLY_RE.match(s):
        return False
    letters = _letter_count(s)
    if letters < MIN_INCIDENT_LETTERS:
        return False
    if letters / max(len(s), 1) < 0.35:
        return False
    compact = re.sub(r"\s+", "", s).lower()
    if len(compact) >= 3 and len(set(compact)) <= 2:
        return False
    return True


def loadable_incident_expr(expr: str | pl.Expr) -> pl.Expr:
    c = expr if isinstance(expr, pl.Expr) else pl.col(expr).cast(pl.Utf8).str.strip_chars()
    low = c.str.to_lowercase()
    return (
        (c.str.len_chars() >= MIN_INCIDENT_TEXT_LEN)
        & ~low.is_in(list(_BAD_TEXT))
        & ~pi_response_expr(c)
        & ~c.str.contains(r"^[\s'\"!?.…,;:\-–—]+$")
    )


def meaningful_incident_expr(expr: str | pl.Expr) -> pl.Expr:
    c = expr if isinstance(expr, pl.Expr) else pl.col(expr).cast(pl.Utf8).str.strip_chars()
    letters = c.str.count_matches(r"(?i)[а-яёa-z]")
    length = c.str.len_chars().clip(1, None)
    return (
        (c.str.len_chars() >= MIN_INCIDENT_TEXT_LEN)
        & (letters >= MIN_INCIDENT_LETTERS)
        & (letters / length >= 0.35)
        & ~c.str.contains(r"^[\s'\"!?.…,;:\-–—]+$")
    )


def looks_like_pi_response(text: str) -> bool:
    s = clean_text_cell(text)
    if not s:
        return False
    if _PI_ID_RE.search(s):
        return True
    if _PI_GREETING_RE.match(s):
        return True
    low = s.lower()
    if "здравствуйте" in low and any(p in low for p in _PI_PHRASES):
        return True
    return False


def _normalized_municipality(value: object) -> str:
    s = clean_text_cell(value).lower()
    return re.sub(r"\s*,\s*", ", ", s)


def is_excluded_municipality(value: object) -> bool:
    return _normalized_municipality(value) == EXCLUDED_MUNICIPALITY_PHRASE


def excluded_municipality_expr(col: str) -> pl.Expr:
    c = (
        pl.col(col)
        .cast(pl.Utf8)
        .str.strip_chars()
        .str.to_lowercase()
        .str.replace_all(r"\s*,\s*", ", ")
    )
    return c == pl.lit(EXCLUDED_MUNICIPALITY_PHRASE)


def pi_response_expr(expr: str | pl.Expr) -> pl.Expr:
    c = expr if isinstance(expr, pl.Expr) else pl.col(expr).cast(pl.Utf8).str.strip_chars()
    low = c.str.to_lowercase()
    phrase_hit = pl.lit(False)
    for phrase in _PI_PHRASES:
        phrase_hit = phrase_hit | low.str.contains(phrase)
    return (
        c.str.contains(r"(?i)\[id\d+")
        | c.str.contains(r"^[^,\n]{1,50},\s*здравствуйте")
        | (low.str.contains("здравствуйте") & phrase_hit)
    )
