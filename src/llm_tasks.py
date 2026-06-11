from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
from loguru import logger

from config import DISTRICT_SUMMARY_EXAMPLES, DISTRICT_SUMMARY_TOP_N
from src.text_utils import sanitize_russian

if TYPE_CHECKING:
    from src.local_llm import LocalLLM

def parse_yes_no(text: str) -> bool:
    low = (text or "").lower().strip()
    if not low:
        return True
    first = low.split()[0].rstrip(".,!?:;")
    if first in ("нет", "no") or low.startswith("не "):
        return False
    if first in ("да", "yes"):
        return True
    return "жалоб" in low or ("проблем" in low and "не проблем" not in low)

def build_verify_prompt(text: str) -> str:
    snippet = (text or "")[:800]
    return (
        "Это обращение гражданина содержит реальную проблему или жалобу? "
        f"Текст: «{snippet}». Ответь одним словом: да или нет."
    )

def verify_problems_batch(llm: LocalLLM, texts: list[str]) -> list[bool]:
    if not texts:
        return []
    try:
        prompts = [build_verify_prompt(t) for t in texts]
        responses = llm.generate_batch(prompts, max_new_tokens=16)
        return [parse_yes_no(r) for r in responses]
    except Exception as exc:
        logger.warning("LLM-верификация не удалась: {}", exc)
        return [True] * len(texts)

def build_district_summary_prompt(municipality: str, examples: list[str]) -> str:
    joined = "\n".join(f"- {e[:300]}" for e in examples[:DISTRICT_SUMMARY_EXAMPLES])
    return (
        f"Составь краткий отчёт (3-4 предложения) по муниципалитету «{municipality}». "
        f"Примеры обращений:\n{joined}"
    )

def build_citizen_reply_prompt(text: str, category: str, severity: int) -> str:
    snippet = (text or "")[:1200]
    return (
        "Ты — вежливый сотрудник администрации региона. "
        f"Напиши официальный, но человечный ответ гражданину на его жалобу: «{snippet}». "
        f"Учти, что наша система классифицировала проблему как «{category}» "
        f"с уровнем критичности {severity} и уже направила её в профильное ведомство. "
        "Объем ответа: 3-5 предложений."
    )

def generate_citizen_reply(
    llm: LocalLLM,
    text: str,
    *,
    category: str = "Прочее",
    severity: int = 1,
) -> str:
    if not llm.ready:
        return ""
    try:
        prompt = build_citizen_reply_prompt(text, category, severity)
        resp = llm.generate_batch([prompt], max_new_tokens=220)
        return sanitize_russian(resp[0] if resp else "")
    except Exception as exc:
        logger.warning("Генерация ответа гражданину: {}", exc)
        return ""

def generate_district_summaries(df: pl.DataFrame, llm: LocalLLM) -> dict[str, str]:
    if not llm.ready or "municipality" not in df.columns:
        return {}
    problems = df.filter(pl.col("is_problem"))
    if problems.is_empty():
        return {}

    top_munis = (
        problems.group_by("municipality")
        .len()
        .sort("len", descending=True)
        .head(DISTRICT_SUMMARY_TOP_N)
        .get_column("municipality")
        .to_list()
    )

    prompts: list[str] = []
    names: list[str] = []
    for muni in top_munis:
        examples = (
            problems.filter(pl.col("municipality") == muni)
            .sort("severity", descending=True)
            .get_column("incident_text")
            .head(DISTRICT_SUMMARY_EXAMPLES)
            .cast(pl.Utf8)
            .to_list()
        )
        if not examples:
            continue
        names.append(str(muni))
        prompts.append(build_district_summary_prompt(str(muni), examples))

    if not prompts:
        return {}

    try:
        responses = llm.generate_batch(prompts, max_new_tokens=200)
        return {
            name: sanitize_russian(resp)
            for name, resp in zip(names, responses, strict=False)
            if resp
        }
    except Exception as exc:
        logger.warning("Суммаризация топ-районов: {}", exc)
        return {}
