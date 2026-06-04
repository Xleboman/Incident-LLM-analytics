
from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd
import streamlit as st

from config.settings import (
    APP_ICON,
    APP_LAYOUT,
    APP_TITLE,
    DEFAULT_PARAMS,
    MAX_PREVIEW_ROWS,
    PAGES,
    SUPPORTED_EXTENSIONS,
    TIME_GROUPS,
)
from src.data_loader import DataLoadingError, get_excel_sheet_names, load_dataset, read_file_bytes
from src.pipeline import AnalysisResult, detect_columns, run_incident_analysis
from src.report_generator import build_csv_zip, build_excel_report, build_json_report


STATE_DEFAULTS: dict[str, Any] = {
    "page": PAGES[0],
    "dataset": None,
    "dataset_meta": None,
    "params": DEFAULT_PARAMS.copy(),
    "analysis_result": None,
    "last_error": None,
    "run_history": [],
}


def main() -> None:

    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout=APP_LAYOUT)
    init_session_state()
    render_styles()

    st.title(f"{APP_ICON} {APP_TITLE}")
    st.caption("Каркас Streamlit-приложения для загрузки данных, настройки расчёта, анализа и выгрузки результатов.")

    render_sidebar()

    page = st.session_state.page
    if page == PAGES[0]:
        render_upload_page()
    elif page == PAGES[1]:
        render_settings_page()
    elif page == PAGES[2]:
        render_run_page()
    elif page == PAGES[3]:
        render_results_page()
    elif page == PAGES[4]:
        render_export_page()


def init_session_state() -> None:

    for key, default_value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_value.copy() if isinstance(default_value, dict) else default_value


def render_styles() -> None:

    st.markdown(
        """
        <style>
            .block-container { padding-top: 2rem; padding-bottom: 3rem; }
            [data-testid="stMetricValue"] { font-size: 1.5rem; }
            .app-card {
                border: 1px solid rgba(49, 51, 63, 0.12);
                border-radius: 14px;
                padding: 1rem;
                background: rgba(250, 250, 250, 0.7);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:

    st.sidebar.header("Навигация")
    st.sidebar.radio("Страница", PAGES, key="page", label_visibility="collapsed")

    st.sidebar.divider()
    dataset = get_dataset()
    result = get_result()
    st.sidebar.write("**Состояние**")
    st.sidebar.write("Данные:", "✅ загружены" if dataset is not None else "—")
    st.sidebar.write("Расчёт:", "✅ выполнен" if result is not None else "—")

    if st.sidebar.button("Сбросить состояние", use_container_width=True):
        reset_state()
        st.rerun()


def render_upload_page() -> None:

    st.subheader("1. Загрузка данных")
    st.write("Загрузите таблицу с инцидентами. Данные сохраняются в `st.session_state`, поэтому не пропадают при переходе между страницами.")

    uploaded_file = st.file_uploader(
        "Файл с данными",
        type=list(SUPPORTED_EXTENSIONS),
        help="Поддерживаются CSV, XLSX, XLS и Parquet.",
    )

    if not uploaded_file:
        render_current_dataset_preview()
        return

    file_bytes = read_file_bytes(uploaded_file)
    extension = uploaded_file.name.split(".")[-1].lower()

    sheet_name = None
    if extension in {"xlsx", "xls"}:
        try:
            sheets = get_excel_sheet_names(file_bytes)
            sheet_name = st.selectbox("Лист Excel", sheets)
        except DataLoadingError as exc:
            st.error(str(exc))
            return

    csv_separator = None
    if extension == "csv":
        csv_separator = st.selectbox(
            "Разделитель CSV",
            options=["auto", ",", ";", "\\t"],
            format_func=lambda value: "авто" if value == "auto" else ("табуляция" if value == "\\t" else value),
        )
        if csv_separator == "\\t":
            csv_separator = "\t"

    if st.button("Прочитать файл", type="primary", use_container_width=True):
        try:
            loaded = load_dataset(
                file_bytes,
                uploaded_file.name,
                sheet_name=sheet_name,
                csv_separator=csv_separator,
            )
        except DataLoadingError as exc:
            st.session_state.last_error = str(exc)
            st.error(str(exc))
            return

        st.session_state.dataset = loaded.dataframe
        st.session_state.dataset_meta = {
            "filename": loaded.filename,
            "extension": loaded.extension,
            "sheet_name": loaded.sheet_name,
            "rows_count": loaded.rows_count,
            "columns_count": loaded.columns_count,
        }
        st.session_state.params = {**DEFAULT_PARAMS, **detect_columns(loaded.dataframe)}
        st.session_state.analysis_result = None
        st.session_state.last_error = None
        st.success("Файл прочитан. Колонки для расчёта предварительно определены автоматически.")

    render_current_dataset_preview()


def render_settings_page() -> None:

    st.subheader("2. Настройка расчёта")
    dataset = get_dataset()
    if dataset is None:
        st.info("Сначала загрузите файл на странице «Загрузка данных».")
        return

    params = {**DEFAULT_PARAMS, **st.session_state.params}
    columns = [None, *list(dataset.columns)]

    st.write("Выберите, какие колонки таблицы отвечают за категорию, статус, даты и текст инцидента.")

    col_left, col_right = st.columns(2)
    with col_left:
        params["category_col"] = select_column("Категория / тип инцидента", columns, params.get("category_col"))
        params["severity_col"] = select_column("Важность / приоритет", columns, params.get("severity_col"))
        params["status_col"] = select_column("Статус", columns, params.get("status_col"))
        params["text_col"] = select_column("Текст / описание", columns, params.get("text_col"))

    with col_right:
        params["created_at_col"] = select_column("Дата создания", columns, params.get("created_at_col"))
        params["resolved_at_col"] = select_column("Дата решения / закрытия", columns, params.get("resolved_at_col"))
        params["time_group"] = st.selectbox(
            "Группировка динамики",
            list(TIME_GROUPS.keys()),
            index=list(TIME_GROUPS.values()).index(params.get("time_group", "D"))
            if params.get("time_group", "D") in TIME_GROUPS.values()
            else 0,
        )
        params["time_group"] = TIME_GROUPS[params["time_group"]]
        params["top_n"] = st.slider("Сколько значений показывать в топах", 3, 50, int(params.get("top_n") or 10))

    st.divider()
    st.write("**Фильтры перед расчётом**")
    filter_left, filter_right = st.columns(2)
    with filter_left:
        params["date_from"] = st.date_input(
            "Дата от",
            value=to_date_value(params.get("date_from")),
            format="DD.MM.YYYY",
        )
        if isinstance(params["date_from"], date):
            params["date_from"] = params["date_from"].isoformat()
    with filter_right:
        params["date_to"] = st.date_input(
            "Дата до",
            value=to_date_value(params.get("date_to")),
            format="DD.MM.YYYY",
        )
        if isinstance(params["date_to"], date):
            params["date_to"] = params["date_to"].isoformat()

    params["keyword"] = st.text_input("Ключевое слово в описании", value=str(params.get("keyword") or ""))

    params["include_missing_report"] = st.checkbox(
        "Добавить отчёт по качеству данных",
        value=bool(params.get("include_missing_report", True)),
    )
    params["include_text_terms"] = st.checkbox(
        "Добавить частые слова из текстовой колонки",
        value=bool(params.get("include_text_terms", True)),
    )

    if st.button("Сохранить настройки", type="primary", use_container_width=True):
        st.session_state.params = params
        st.success("Настройки сохранены.")

    with st.expander("Текущие параметры"):
        st.json(params)


def render_run_page() -> None:

    st.subheader("3. Запуск анализа")
    dataset = get_dataset()
    if dataset is None:
        st.info("Сначала загрузите файл на странице «Загрузка данных».")
        return

    st.write("Нажмите кнопку ниже, чтобы передать данные и настройки в расчётный модуль `src/pipeline.py`.")

    with st.expander("Что будет вызвано"):
        st.code("run_incident_analysis(dataframe=st.session_state.dataset, params=st.session_state.params)", language="python")

    if st.button("Запустить расчёт", type="primary", use_container_width=True):
        progress = st.progress(0, text="Подготовка данных...")
        try:
            progress.progress(35, text="Выполняется расчёт...")
            result = run_incident_analysis(dataset, st.session_state.params)
            progress.progress(80, text="Сохраняем результат в состояние страницы...")
            st.session_state.analysis_result = result
            st.session_state.run_history.append(
                {
                    "rows": result.summary.get("Всего строк после фильтров"),
                    "tables": list(result.tables.keys()),
                }
            )
            progress.progress(100, text="Готово")
            st.success("Расчёт выполнен. Перейдите на страницу «Результаты» или «Выгрузка».")
        except Exception as exc:  
            st.session_state.last_error = str(exc)
            st.error(f"Ошибка расчёта: {exc}")

    result = get_result()
    if result is not None:
        render_summary_metrics(result)


def render_results_page() -> None:

    st.subheader("4. Результаты")
    result = get_result()
    if result is None:
        st.info("Сначала запустите расчёт.")
        return

    render_summary_metrics(result)

    if result.warnings:
        with st.expander("Предупреждения"):
            for warning in result.warnings:
                st.warning(warning)

    for table_name, table in result.tables.items():
        st.markdown(f"### {table_name}")
        st.dataframe(table, use_container_width=True, hide_index=True)
        render_table_chart(table_name, table)


def render_export_page() -> None:

    st.subheader("5. Выгрузка")
    result = get_result()
    if result is None:
        st.info("Сначала запустите расчёт.")
        return

    st.write("Скачайте результат в нужном формате. Файлы формируются из сохранённого состояния `analysis_result`.")

    excel_bytes = build_excel_report(result)
    csv_zip_bytes = build_csv_zip(result)
    json_bytes = build_json_report(result)

    col_excel, col_csv, col_json = st.columns(3)
    with col_excel:
        st.download_button(
            "Скачать Excel",
            data=excel_bytes,
            file_name="incident_analytics_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with col_csv:
        st.download_button(
            "Скачать CSV ZIP",
            data=csv_zip_bytes,
            file_name="incident_analytics_tables.zip",
            mime="application/zip",
            use_container_width=True,
        )
    with col_json:
        st.download_button(
            "Скачать JSON",
            data=json_bytes,
            file_name="incident_analytics_report.json",
            mime="application/json",
            use_container_width=True,
        )


def render_current_dataset_preview() -> None:

    dataset = get_dataset()
    meta = st.session_state.dataset_meta
    if dataset is None or not meta:
        st.info("Пока данные не загружены.")
        return

    st.success(f"Загружен файл: {meta['filename']} — {meta['rows_count']} строк, {meta['columns_count']} колонок.")
    st.dataframe(dataset.head(MAX_PREVIEW_ROWS), use_container_width=True, hide_index=True)


def render_summary_metrics(result: AnalysisResult) -> None:

    summary_items = list(result.summary.items())
    if not summary_items:
        return

    columns = st.columns(min(4, len(summary_items)))
    for index, (label, value) in enumerate(summary_items[:8]):
        columns[index % len(columns)].metric(label, value)

    with st.expander("Полная сводка"):
        st.dataframe(
            pd.DataFrame([{"Показатель": key, "Значение": value} for key, value in result.summary.items()]),
            use_container_width=True,
            hide_index=True,
        )


def render_table_chart(table_name: str, table: pd.DataFrame) -> None:

    if table.empty:
        return

    if table_name == "Динамика инцидентов" and {"Период", "Количество"}.issubset(table.columns):
        chart_data = table.set_index("Период")[["Количество"]]
        st.line_chart(chart_data)
    elif "Количество" in table.columns and len(table.columns) >= 2:
        x_column = table.columns[0]
        chart_data = table[[x_column, "Количество"]].set_index(x_column)
        st.bar_chart(chart_data)


def select_column(label: str, options: list[str | None], current_value: str | None) -> str | None:

    index = options.index(current_value) if current_value in options else 0
    return st.selectbox(
        label,
        options=options,
        index=index,
        format_func=lambda value: "— не выбрано —" if value is None else str(value),
    )


def to_date_value(value: Any) -> date | None:

    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def get_dataset() -> pd.DataFrame | None:

    dataset = st.session_state.get("dataset")
    return dataset if isinstance(dataset, pd.DataFrame) else None


def get_result() -> AnalysisResult | None:

    result = st.session_state.get("analysis_result")
    return result if isinstance(result, AnalysisResult) else None


def reset_state() -> None:

    for key in list(STATE_DEFAULTS.keys()):
        if key in st.session_state:
            del st.session_state[key]
    init_session_state()


if __name__ == "__main__":
    main()
