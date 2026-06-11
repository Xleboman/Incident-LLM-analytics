from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import streamlit as st

from src.export_report import build_executive_docx, build_executive_excel, build_executive_pdf
from src.folium_map import (
    MAP_DISPLAY_HEIGHT,
    MAP_DISPLAY_WIDTH,
    build_district_folium_map,
    prepare_district_map_data,
    render_map_legend,
)
from src.gis_shapes import shapefile_ready
from src.llm_tasks import generate_citizen_reply
from src.local_llm import LocalLLM
from src.pipeline_hybrid import PipelineResult
from src.semantic_search import SemanticIndex, semantic_search
from src.ui import render_charts
from src.ui_critical import render_critical_by_municipality_list, render_district_side_panel
from src.ui_metrics import render_pipeline_metrics

def _enriched_to_pandas(enriched: Any) -> pd.DataFrame:
    if enriched is None:
        return pd.DataFrame()
    if isinstance(enriched, pl.DataFrame):
        return enriched.to_pandas()
    return pd.DataFrame(enriched)

def render_anomaly_alerts(analytics: dict[str, Any]) -> None:
    alerts = analytics.get("anomalies") or []
    if not alerts:
        return
    st.markdown("### ⚠️ Аномалии и всплески")
    for alert in alerts[:5]:
        st.error(alert.get("message", "Обнаружена аномалия"))

def _ensure_semantic_index(df: Any) -> str | None:
    path = st.session_state.get("semantic_index_path") or ""
    if path and Path(path).is_file():
        return path
    if df is None:
        return None
    with st.spinner("Построение индекса для поиска (один раз)…"):
        from src.ml_classifier import MLClassifierBackend

        backend = MLClassifierBackend()
        backend.load()
        try:
            work = df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)
            index = SemanticIndex.build(work, backend)
            saved = index.save()
            path = str(saved)
            st.session_state["semantic_index_path"] = path
            return path
        finally:
            backend.dispose()

def render_semantic_search(analytics: dict[str, Any], df: Any = None) -> None:
    st.markdown("### 🔍 Семантический поиск")

    query = st.text_input("Запрос", placeholder='Например: "проблемы с отоплением"')
    top_n = st.slider("Количество результатов", 3, 15, 5)

    if not query:
        st.caption("Поиск находит похожие обращения по смыслу. Индекс строится при первом запросе.")
        return

    if st.button("Искать", type="primary"):
        with st.spinner("Поиск…"):
            try:
                index_path = analytics.get("semantic_index_path") or _ensure_semantic_index(df)
                if not index_path:
                    st.warning("Нет данных для индексации.")
                    return
                index = SemanticIndex.load(index_path)
                backend = st.session_state.get("_search_backend")
                if backend is None or not backend.ready:
                    from src.ml_classifier import MLClassifierBackend

                    backend = MLClassifierBackend()
                    backend.load()
                    st.session_state["_search_backend"] = backend
                hits = semantic_search(query, index, backend, top_n=top_n)
                if hits.empty:
                    st.warning("Ничего не найдено.")
                else:
                    st.dataframe(
                        hits[
                            [c for c in (
                                "similarity", "theme", "municipality", "category",
                                "severity", "incident_text",
                            ) if c in hits.columns]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
            except Exception as exc:
                st.error(f"Ошибка поиска: {exc}")

def _get_llm_lazy() -> LocalLLM | None:
    llm = st.session_state.get("_ui_llm")
    if llm is not None and llm.ready:
        return llm
    try:
        llm = LocalLLM()
        llm.load()
        st.session_state["_ui_llm"] = llm
        return llm
    except Exception as exc:
        st.warning(f"LLM недоступна: {exc}")
        return None

def render_citizen_reply_tool(df: pd.DataFrame) -> None:
    st.markdown("### ✉️ Ответы гражданам")
    problems = df[df["is_problem"].astype(bool)] if "is_problem" in df.columns else df
    if problems.empty:
        st.info("Проблемных обращений нет.")
        return

    options = problems.head(200).reset_index(drop=True)
    labels = [
        f"{row.get('municipality', '—')} | {str(row.get('theme', ''))[:40]} | "
        f"тяж.{row.get('severity', '—')}"
        for _, row in options.iterrows()
    ]
    idx = st.selectbox("Выберите обращение", range(len(labels)), format_func=lambda i: labels[i])
    row = options.iloc[idx]
    st.text_area("Текст жалобы", str(row.get("incident_text", ""))[:1500], height=120, disabled=True)

    if st.button("Сгенерировать официальный ответ"):
        llm = _get_llm_lazy()
        if not llm:
            return
        with st.spinner("Генерация…"):
            reply = generate_citizen_reply(
                llm,
                str(row.get("incident_text", "")),
                category=str(row.get("category", "Прочее")),
                severity=int(row.get("severity", 1)),
            )
        if reply:
            st.success("Готовый ответ:")
            st.text_area("Ответ", reply, height=160)
        else:
            st.error("Не удалось сгенерировать ответ.")

def render_incident_map(
    df: pd.DataFrame,
    *,
    region_name: str = "",
    critical: pd.DataFrame | None = None,
) -> None:
    st.markdown("### 🗺️ Карта по районам")
    if df.empty:
        st.info("Нет данных для карты.")
        return

    cats = ["Все"] + sorted(df["category"].dropna().astype(str).unique().tolist()) if "category" in df.columns else ["Все"]
    category = st.selectbox("Категория", cats, key="map_category")

    if not shapefile_ready():
        st.warning(
            "Shapefile неполный или отсутствует. Скачайте все компоненты GADM:\n\n"
            "`python scripts/download_gis.py --force`"
        )
        return
    try:
        from streamlit_folium import st_folium

        merged = prepare_district_map_data(df, category=category)
        district_catalog = merged[
            [
                "district_key",
                "district_name",
                "excel_municipalities",
                "problem_count",
                "mean_severity_str",
                "critical_count",
            ]
        ].copy()
        names = sorted(district_catalog["district_name"].astype(str).unique().tolist())
        if not names:
            st.info("Нет данных для карты по выбранной категории.")
            return

        picker_key = f"map_district_picker_{category}"
        if picker_key not in st.session_state:
            st.session_state[picker_key] = names[0]

        selected_name = st.selectbox("Район", names, key=picker_key)
        selected_row = district_catalog[
            district_catalog["district_name"].astype(str) == selected_name
        ].iloc[0]
        selected_key = str(selected_row.get("district_key", ""))

        folium_map = build_district_folium_map(merged, selected_district_key=selected_key)
        panel_id = f"map_panel_{category}"

        map_col, panel_col = st.columns([1.5, 1], gap="medium")
        with map_col:
            with st.container(border=True):
                st_folium(
                    folium_map,
                    width=MAP_DISPLAY_WIDTH,
                    height=MAP_DISPLAY_HEIGHT,
                    returned_objects=[],
                    key=f"district_map_{category}_{selected_key}",
                )
            render_map_legend(region_name)
        with panel_col:
            with st.container(border=True):
                render_district_side_panel(
                    selected_name=selected_name,
                    critical=critical,
                    district_catalog=district_catalog,
                    panel_id=panel_id,
                )
    except ImportError:
        st.error("Установите: pip install geopandas folium streamlit-folium")
    except Exception as exc:
        st.error(f"Ошибка карты: {exc}")

def render_chatbot_panel(
    analytics: dict[str, Any],
    *,
    region_name: str = "",
    df: pd.DataFrame | None = None,
) -> None:
    st.markdown("#### 💬 Чат-аналитик")
    st.caption("Спросите о топ-районах, категориях и аномалиях.")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    chat_box = st.container(height=420)
    with chat_box:
        if not st.session_state.chat_messages:
            st.info("Отчёт готов. Задайте вопрос по данным.")
        for msg in st.session_state.chat_messages:
            role = msg["role"]
            icon = "🧑" if role == "user" else "🤖"
            st.markdown(f"**{icon}** {msg['content']}")

    if prompt := st.chat_input("Сообщение…", key="chat_side_input"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        llm = _get_llm_lazy()
        if not llm:
            reply = "LLM недоступна. Скачайте модель: `python scripts/download_llm.py`"
        else:
            from src.chatbot import build_analytics_context, chat_reply

            ctx = build_analytics_context(analytics, region_name=region_name)
            with st.spinner("…"):
                reply = chat_reply(
                    llm,
                    prompt,
                    st.session_state.chat_messages[:-1],
                    context=ctx,
                    analytics=analytics,
                    df=df,
                )
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        st.rerun()

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Очистить", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()
    with c2:
        if st.button("Скрыть", use_container_width=True):
            st.session_state.chat_panel_open = False
            st.rerun()

def render_downloads(
    result: PipelineResult,
    *,
    region_name: str = "",
    compact: bool = False,
) -> None:
    st.markdown("### 📥 Скачать отчёты")
    analytics = result.analytics
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if compact:
        row1 = st.columns(2)
        row2 = st.columns(2)
        slots = [row1[0], row1[1], row2[0], row2[1]]
    else:
        slots = list(st.columns(4))
    col1, col2, col3, col4 = slots
    with col1:
        if result.excel_bytes:
            st.download_button(
                "Excel (ТОП)",
                data=result.excel_bytes,
                file_name=f"top_report_{stamp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
    with col2:
        docx_data = getattr(result, "executive_docx_bytes", None)
        if not docx_data:
            try:
                docx_data = build_executive_docx(
                    analytics,
                    region_name=region_name,
                    executive_summary=result.executive_summary,
                )
            except Exception as exc:
                st.warning(f"DOCX: {exc}")
                docx_data = None
        if docx_data:
            st.download_button(
                "Отчёт (DOCX)",
                data=docx_data,
                file_name=f"otchet_{stamp}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                type="primary",
                use_container_width=True,
            )
    with col3:
        xlsx_data = result.executive_excel_bytes
        if not xlsx_data:
            try:
                xlsx_data = build_executive_excel(
                    analytics,
                    region_name=region_name,
                    executive_summary=result.executive_summary,
                )
            except Exception as exc:
                st.warning(f"Excel: {exc}")
                xlsx_data = None
        if xlsx_data:
            st.download_button(
                "Полный отчёт (Excel)",
                data=xlsx_data,
                file_name=f"executive_report_{stamp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
    with col4:
        try:
            pdf_bytes = build_executive_pdf(
                analytics,
                region_name=region_name,
                executive_summary=result.executive_summary,
            )
            st.download_button(
                "Отчёт PDF",
                data=pdf_bytes,
                file_name=f"executive_report_{stamp}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as exc:
            st.caption(f"PDF: {exc}")

def _render_results_body(
    result: PipelineResult,
    analytics: dict[str, Any],
    df: pd.DataFrame,
    *,
    region_name: str,
) -> None:
    render_anomaly_alerts(analytics)

    chart = analytics.get("chart")
    critical_df = analytics.get("critical")
    if chart is not None and not chart.empty:
        render_charts(chart, critical=critical_df)
    elif analytics.get("problems_count", 0) == 0:
        st.warning("Проблемных обращений не выявлено.")
    else:
        st.warning("Данные для графиков не сформированы.")

    st.divider()
    render_incident_map(df, region_name=region_name, critical=critical_df)

    st.divider()
    render_semantic_search(analytics, df=df)

    st.divider()
    render_citizen_reply_tool(df)

    st.divider()
    top3 = analytics.get("top3")
    if top3 is not None and not top3.empty:
        cols = [
            c for c in ("rank", "municipality", "problem_count", "mean_severity", "example_reason")
            if c in top3.columns
        ]
        st.markdown("### ТОП‑3 проблемных территорий")
        st.dataframe(top3[cols], use_container_width=True, hide_index=True)

    critical = analytics.get("critical")
    st.markdown("### Критические обращения (тяжесть 5)")
    render_critical_by_municipality_list(critical, list_id="tables_critical")

def render_results_page(result: PipelineResult, *, region_name: str = "") -> None:
    analytics = result.analytics
    df = _enriched_to_pandas(result.enriched)
    metrics = analytics.get("pipeline_metrics")
    if metrics is None and result.metrics is not None:
        metrics = result.metrics.to_dict()
    render_pipeline_metrics(metrics)

    if st.session_state.get("chat_panel_open"):
        main_col, chat_col = st.columns([0.72, 0.28], gap="medium")
        with main_col:
            _render_results_body(result, analytics, df, region_name=region_name)
        with chat_col:
            with st.container(border=True):
                render_chatbot_panel(analytics, region_name=region_name, df=df)
        render_downloads(result, region_name=region_name, compact=True)
    else:
        if st.button("💬 Открыть чат-аналитик", type="secondary"):
            st.session_state.chat_panel_open = True
            st.rerun()
        _render_results_body(result, analytics, df, region_name=region_name)
        render_downloads(result, region_name=region_name)
