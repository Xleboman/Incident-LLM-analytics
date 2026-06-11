
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from config import CATEGORIES
from src.analytics import _top_values
from src.local_llm import LocalLLM
from src.text_utils import sanitize_russian

SYSTEM_PROMPT = (
    "Ты — AI-аналитик обращений граждан Омской области. "
    "Отвечай кратко, по-русски, строго по контексту данных. "
    "Цифры и названия муниципалитетов бери только из блока «Факты». "
    "Если данных недостаточно — честно скажи об этом. Не выдумывай."
)

_COUNT_RE = re.compile(
    r"(больше\s+всего|наибольш|максим|лидер|топ[\s-]?\d*|"
    r"в\s+каком\s+(район|муниципал)|сколько\s+обращ|число\s+обращ)",
    re.IGNORECASE,
)
_SEVERITY_RE = re.compile(
    r"(самые\s+тяжел|тяжел[ыеой]+\s+проблем|ср\.?\s*тяжест|критич|чп|опасн)",
    re.IGNORECASE,
)

_CATEGORY_HINTS: tuple[tuple[str, str], ...] = (
    ("жкх", "ЖКХ"),
    ("дорог", "Дороги"),
    ("образован", "Образование"),
    ("здравоохран", "Здравоохранение"),
    ("социальн", "Социальная сфера"),
    ("благоустрой", "Благоустройство"),
    ("администрац", "Администрация"),
)

def _ranking_table(analytics: dict[str, Any]) -> pd.DataFrame:
    for key in ("chart", "top10", "top3"):
        data = analytics.get(key)
        if isinstance(data, pd.DataFrame) and not data.empty:
            if "municipality" in data.columns and "problem_count" in data.columns:
                return data.sort_values("problem_count", ascending=False).reset_index(drop=True)
    return pd.DataFrame()

def _problems_df(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty or "is_problem" not in df.columns:
        return pd.DataFrame()
    work = df[df["is_problem"].astype(bool)].copy()
    if "severity" in work.columns:
        work["severity"] = pd.to_numeric(work["severity"], errors="coerce").fillna(1)
    return work

def _detect_category(message: str) -> str | None:
    msg = message.lower()
    for hint, category in _CATEGORY_HINTS:
        if hint in msg:
            return category
    for cat in CATEGORIES:
        if cat.lower() in msg:
            return cat
    return None

def _rank_municipalities(
    problems: pd.DataFrame,
    *,
    category: str | None,
    sort_by: str,
) -> pd.DataFrame:
    work = problems.copy()
    if category and "category" in work.columns:
        work = work[work["category"].astype(str) == category]
    if work.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for muni, grp in work.groupby("municipality", observed=True):
        theme_col = grp["theme"] if "theme" in grp.columns else pd.Series(dtype=str)
        rows.append(
            {
                "municipality": str(muni),
                "problem_count": len(grp),
                "mean_severity": float(grp["severity"].mean()),
                "top_themes": _top_values(theme_col, 3),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    if sort_by == "severity":
        return out.sort_values(
            ["mean_severity", "problem_count"], ascending=False
        ).reset_index(drop=True)
    return out.sort_values(
        ["problem_count", "mean_severity"], ascending=False
    ).reset_index(drop=True)

def try_rule_based_reply(
    user_message: str,
    analytics: dict[str, Any],
    *,
    df: pd.DataFrame | None = None,
) -> str | None:
    category = _detect_category(user_message)
    by_severity = bool(_SEVERITY_RE.search(user_message))
    by_count = bool(_COUNT_RE.search(user_message))

    if not by_severity and not by_count:
        return None

    problems = _problems_df(df)
    if not problems.empty:
        table = _rank_municipalities(
            problems,
            category=category,
            sort_by="severity" if by_severity else "count",
        )
    else:
        table = _ranking_table(analytics)
        if category:
            return (
                f"Нет детализации по категории «{category}» в сохранённых данных. "
                "Перезапустите анализ или уточните вопрос."
            )

    if table.empty:
        if category:
            return f"Проблемных обращений по категории «{category}» не найдено."
        return "Проблемных обращений в данных нет."

    leader = table.iloc[0]
    leader_name = str(leader.get("municipality", "—"))
    leader_count = int(leader.get("problem_count", 0))
    leader_sev = float(leader.get("mean_severity", 0))
    themes = leader.get("top_themes") or []
    themes_str = ", ".join(themes) if isinstance(themes, list) and themes else "—"

    cat_part = f" по категории «{category}»" if category else ""

    if by_severity and not by_count:
        lines = [
            f"Самые тяжёлые проблемы{cat_part} — в **{leader_name}**: "
            f"ср. тяжесть **{leader_sev:.1f}** ({leader_count} обращ.).",
        ]
        if themes_str != "—":
            lines.append(f"Типовые темы: {themes_str}.")
    else:
        lines = [
            f"Больше всего проблемных обращений{cat_part} — в **{leader_name}**: "
            f"**{leader_count}** шт., ср. тяжесть {leader_sev:.1f}.",
        ]
        if themes_str != "—":
            lines.append(f"Типовые темы: {themes_str}.")

    if len(table) > 1:
        others = ", ".join(
            f"{str(r['municipality'])} ({int(r['problem_count'])})"
            for _, r in table.iloc[1:6].iterrows()
        )
        lines.append(f"Далее: {others}.")

    return " ".join(lines)

def build_analytics_context(analytics: dict[str, Any], *, region_name: str = "") -> str:
    lines = [f"Регион: {region_name or 'Омская область'}"]
    lines.append(f"Всего обращений: {analytics.get('total_rows', 0)}")
    lines.append(f"Проблемных: {analytics.get('problems_count', 0)}")
    lines.append(f"Критических (тяжесть 5): {analytics.get('critical_count', 0)}")

    table = _ranking_table(analytics)
    if not table.empty:
        leader = table.iloc[0]
        lines.append(
            f"ФАКТ — лидер по числу проблем: {leader['municipality']} "
            f"({int(leader['problem_count'])} обращений, ср.тяжесть {float(leader['mean_severity']):.1f})"
        )
        lines.append("ТОП муниципалитетов по числу проблем:")
        for _, r in table.head(10).iterrows():
            lines.append(
                f"  {r.get('municipality')}: {int(r.get('problem_count', 0))} проблем, "
                f"ср.тяжесть {float(r.get('mean_severity', 0)):.1f}"
            )

    top3: pd.DataFrame = analytics.get("top3", pd.DataFrame())
    if isinstance(top3, pd.DataFrame) and not top3.empty:
        lines.append("ТОП-3 (детали):")
        for _, r in top3.iterrows():
            themes = r.get("top_themes") or []
            t = ", ".join(themes) if isinstance(themes, list) else str(themes)
            lines.append(
                f"  {r.get('municipality')}: {r.get('problem_count')} проблем, "
                f"ср.тяжесть {float(r.get('mean_severity', 0)):.1f}, темы: {t}"
            )

    stats = analytics.get("category_stats") or []
    if stats:
        lines.append("Категории:")
        for item in stats[:8]:
            lines.append(f"  {item.get('category')}: {item.get('count')}")

    anomalies = analytics.get("anomalies") or []
    if anomalies:
        lines.append("Аномалии:")
        for a in anomalies[:5]:
            lines.append(f"  {a.get('message', '')}")

    summaries = analytics.get("llm_summaries") or {}
    if summaries:
        lines.append("LLM-суммаризации районов:")
        for muni, text in list(summaries.items())[:5]:
            lines.append(f"  {muni}: {text[:200]}")

    return "\n".join(lines)

def chat_reply(
    llm: LocalLLM,
    user_message: str,
    history: list[dict[str, str]],
    *,
    context: str,
    analytics: dict[str, Any] | None = None,
    df: pd.DataFrame | None = None,
) -> str:
    if analytics is not None:
        factual = try_rule_based_reply(user_message, analytics, df=df)
        if factual:
            return factual

    if not llm.ready:
        return "LLM не загружена. Включите LLM при анализе или дождитесь загрузки модели."

    parts = [f"Контекст данных:\n{context}\n"]
    for msg in history[-6:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"{role.upper()}: {content}")
    parts.append(f"USER: {user_message}")
    parts.append("ASSISTANT:")

    prompt = "\n".join(parts)
    try:
        resp = llm.generate_batch([prompt], max_new_tokens=400)
        return sanitize_russian(resp[0] if resp else "Не удалось получить ответ.")
    except Exception as exc:
        return f"Ошибка: {exc}"
