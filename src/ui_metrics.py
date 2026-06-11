from __future__ import annotations

from typing import Any

import streamlit as st

def _fmt_sec(value: float) -> str:
    if value >= 120:
        return f"{value / 60:.1f} мин"
    return f"{value:.1f} с"

def _fmt_rate(value: float) -> str:
    if value <= 0:
        return "—"
    if value >= 1000:
        return f"{value:,.0f} стр/с".replace(",", " ")
    return f"{value:.0f} стр/с"

def render_pipeline_metrics(metrics: dict[str, Any] | None) -> None:
    if not metrics:
        return

    st.markdown("### Метрики обработки")

    total = float(metrics.get("total_sec", 0))
    rows = int(metrics.get("rows_processed", 0))
    problems = int(metrics.get("problems_found", 0))
    critical = int(metrics.get("critical_found", 0))
    rate = float(metrics.get("rows_per_sec", 0))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Время всего", _fmt_sec(total))
    c2.metric("Строк обработано", f"{rows:,}".replace(",", " "))
    c3.metric("Скорость", _fmt_rate(rate))
    c4.metric("Проблемных", f"{problems:,}".replace(",", " "))
    c5.metric("Критических (5)", f"{critical:,}".replace(",", " "))

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Загрузка Excel", _fmt_sec(float(metrics.get("load_sec", 0))))
    c7.metric("Классификация ML", _fmt_sec(float(metrics.get("classify_sec", 0))))
    c8.metric("Аналитика", _fmt_sec(float(metrics.get("analytics_sec", 0))))
    llm_t = float(metrics.get("llm_load_sec", 0)) + float(metrics.get("llm_summaries_sec", 0))
    c9.metric("LLM (загрузка + сводки)", _fmt_sec(llm_t))

    gpu = str(metrics.get("gpu_label", "—"))
    ram_start = float(metrics.get("ram_gb_start", 0))
    ram_end = float(metrics.get("ram_gb_end", 0))
    st.caption(
        f"{gpu} · ML: {metrics.get('device_ml', 'cpu')} · "
        f"LLM GPU-слоёв: {metrics.get('llm_gpu_layers', 0)} · "
        f"RAM: {ram_start:.1f} → {ram_end:.1f} ГБ"
    )

    stages = metrics.get("stages") or {}
    if stages:
        with st.expander("Детализация по этапам"):
            for name, sec in stages.items():
                st.write(f"**{name}** — {_fmt_sec(float(sec))}")
