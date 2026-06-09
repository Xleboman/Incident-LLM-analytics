from __future__ import annotations

import base64
import html
from datetime import datetime
from io import BytesIO
from pathlib import Path
from textwrap import dedent
from typing import Any

import pandas as pd
import streamlit as st
from loguru import logger

from config import APP_ICON, APP_TITLE, DEFAULT_MODEL, MAX_PREVIEW, PAGES, ROOT
from src.data import load_excel
from src.llm import LLMEngine
from src.pipeline import PipelineResult, run_pipeline
from src.ui import render_charts, render_summary

ASSETS = ROOT / "assets"
LOGOS = ASSETS / "logos"
FONTS = ASSETS / "fonts"
ILLUSTRATIONS = ASSETS / "illustrations"

STATE: dict[str, Any] = {
    "nav_page": PAGES[0],
    "file_bytes": None,
    "filename": None,
    "preview": None,
    "settings": {"model": DEFAULT_MODEL, "skip_llm": False, "use_cache": True, "region": "Омская область"},
    "result": None,
    "ui_theme": "Светлая",
    "sidebar_open": True,
}

REAL_FILE_COLUMNS = [
    "Дата создания", "Дата окончания", "Группа тем", "Тема", "Регион", "Муниципалитет",
    "Населенный пункт", "Улица", "Дом", "Объект старый", "Объект", "Тип инцидента",
    "Итог", "Есть медиафайл в ответе", "Есть медиафайл в сообщении", "Урл поста",
    "Урл блога", "Текст инцидента", "1ый ответ ПИ", "2ой ответ ПИ", "3ий ответ ПИ",
    "Причина закрытия", "Аудитория", "Вовлеченность", "URL автора", "Аккаунт публикации ответа",
    "Теги", "Примечание", "Время попадания на шаг оценка удовлетворенности", "Опрос отправлен",
]


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide", initial_sidebar_state="collapsed")
    _init_state()
    _render_styles()

    if st.session_state.get("sidebar_open", True):
        side_col, main_col = st.columns([0.26, 0.74], gap="large")
        with side_col:
            _side_panel()
        with main_col:
            _render_main_content()
    else:
        st.markdown('<div class="sr-open-menu-wrap"></div>', unsafe_allow_html=True)
        if st.button("☰ Открыть меню", key="open_sidebar", use_container_width=False):
            st.session_state.sidebar_open = True
            st.rerun()
        _render_main_content()


def _render_main_content() -> None:
    _render_header()
    _render_process_steps(st.session_state.nav_page)

    page = st.session_state.nav_page
    if page == PAGES[0]:
        _page_upload()
    elif page == PAGES[1]:
        _page_run()
    else:
        _page_results_export()


def _init_state() -> None:
    for key, value in STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, dict) else value
    if st.session_state.get("nav_page") not in PAGES:
        st.session_state.nav_page = PAGES[0]
    settings = st.session_state.get("settings")
    if isinstance(settings, dict):
        settings["skip_llm"] = False


def _b64(path: Path) -> str:
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except FileNotFoundError:
        return ""


def _img_src(path: Path, mime: str) -> str:
    encoded = _b64(path)
    return f"data:{mime};base64,{encoded}" if encoded else ""


def _font_face(name: str, filename: str, weight: int) -> str:
    path = FONTS / filename
    if not path.exists():
        path = ROOT / filename
    encoded = _b64(path)
    if not encoded:
        return ""
    ext = "opentype" if path.suffix.lower() == ".otf" else "truetype"
    return (
        f"@font-face{{font-family:'{name}';src:url(data:font/{ext};base64,{encoded}) format('{ext}');"
        f"font-weight:{weight};font-style:normal;font-display:swap;}}"
    )


def _render_styles() -> None:
    is_dark = st.session_state.get("ui_theme") == "Тёмная"
    font_css = "\n".join(
        [
            _font_face("CoFo Kak", "cofo-kak-black.otf", 900),
            _font_face("Avenir Next Cyr", "avenirnextcyr-light.ttf", 300),
            _font_face("Avenir Next Cyr", "avenirnextcyr-regular.ttf", 400),
            _font_face("Avenir Next Cyr", "avenirnextcyr-demi.ttf", 600),
        ]
    )

    if is_dark:
        palette = {
            "bg": "#050608",
            "bg2": "#0B0D11",
            "surface": "#0F1218",
            "surface2": "#151A22",
            "text": "#F6F8FC",
            "muted": "#A9B4C7",
            "line": "rgba(255,255,255,.10)",
            "line2": "rgba(255,255,255,.16)",
            "accent": "#2F7DFF",
            "accent2": "#76B7FF",
            "soft": "rgba(47,125,255,.12)",
            "shadow": "none",
            "logo_bg": "rgba(255,255,255,.92)",
            "logo_shadow": "0 0 0 1px rgba(255,255,255,.10)",
        }
    else:
        palette = {
            "bg": "#FFFFFF",
            "bg2": "#F7FAFF",
            "surface": "#FFFFFF",
            "surface2": "#F0F3FA",
            "text": "#07142E",
            "muted": "#5C6B82",
            "line": "#E3EAF5",
            "line2": "#CBD8EA",
            "accent": "#1F7AFF",
            "accent2": "#55AAFF",
            "soft": "#EEF6FF",
            "shadow": "0 10px 24px rgba(7,20,46,.045)",
            "logo_bg": "transparent",
            "logo_shadow": "none",
        }

    st.markdown(
        f"""
        <style>
        {font_css}
        :root {{
            --sr-bg: {palette['bg']};
            --sr-bg-2: {palette['bg2']};
            --sr-surface: {palette['surface']};
            --sr-surface-2: {palette['surface2']};
            --sr-text: {palette['text']};
            --sr-muted: {palette['muted']};
            --sr-line: {palette['line']};
            --sr-line-2: {palette['line2']};
            --sr-accent: {palette['accent']};
            --sr-accent-2: {palette['accent2']};
            --sr-soft: {palette['soft']};
            --sr-shadow: {palette['shadow']};
            --sr-radius: 18px;
            --sr-logo-bg: {palette['logo_bg']};
            --sr-logo-shadow: {palette['logo_shadow']};
        }}
        * {{ box-sizing: border-box; }}
        .stApp {{
            background: var(--sr-bg);
            color: var(--sr-text);
            font-family: 'Avenir Next Cyr', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}
        [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stToolbar"] {{ background: transparent; }}
        .block-container {{
            max-width: 1600px;
            padding: 1.2rem 1.5rem 4rem 1.5rem;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
        [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * {{
            font-family: 'Avenir Next Cyr', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--sr-text);
        }}
        .sr-title {{
            font-family: 'CoFo Kak', Impact, 'Arial Black', sans-serif !important;
            font-weight: 900 !important;
            font-size: clamp(3.5rem, 6.2vw, 6.4rem);
            line-height: .9;
            letter-spacing: .03em;
            color: var(--sr-text);
            margin: 0;
            text-transform: uppercase;
            max-width: 100%;
            display: inline-flex;
            flex-direction: column;
            align-items: flex-start;
            gap: 0;
        }}
        .sr-title, .sr-title * {{
            font-family: 'CoFo Kak', Impact, 'Arial Black', sans-serif !important;
            font-weight: 900 !important;
            color: var(--sr-text) !important;
        }}
        .sr-title-line {{
            display: block;
            white-space: nowrap;
            font-family: 'CoFo Kak', Impact, 'Arial Black', sans-serif !important;
            font-weight: 900 !important;
        }}
        .stApp h2 {{ font-size: 1.35rem; font-weight: 600; margin: 0 0 .8rem; }}
        .stApp h3 {{ font-size: 1.08rem; font-weight: 600; margin: 0 0 .6rem; }}
        .sr-topbar {{
            display:flex; align-items:center; justify-content:space-between; gap: 1.25rem;
            margin-bottom: 1.35rem; min-height: 38px;
        }}
        .sr-brands {{
            display:flex; align-items:center; gap: .9rem; min-width:0;
            padding:.35rem .55rem; border-radius: 14px; background: var(--sr-logo-bg); box-shadow: var(--sr-logo-shadow);
        }}
        .sr-gov-logo {{height:38px; max-width:240px; width:auto; object-fit:contain;}}
        .sr-signal-logo {{height:74px; max-width:320px; width:auto; object-fit:contain;}}
        .sr-divider {{height:30px; width:1px; background:var(--sr-line-2);}}
        .sr-context {{
            color:var(--sr-muted) !important; font-size:.94rem; white-space:nowrap;
        }}
        .sr-side-card {{
            position: sticky; top: .75rem;
        }}
        .sr-menu-icon {{
            width:42px; height:42px; border-radius:14px; background:var(--sr-soft);
            display:flex; align-items:center; justify-content:center; color:var(--sr-accent);
            font-size:1.25rem; font-weight:600; margin-bottom:.25rem;
        }}
        .sr-side-title {{
            color: var(--sr-text); font-weight: 600; font-size: 1rem; margin: 0 0 .45rem;
        }}
        .sr-status-line {{
            color: var(--sr-muted); font-size: .92rem; line-height: 1.45; margin: .35rem 0;
            overflow-wrap: anywhere;
        }}
        .sr-hero {{
            position:relative; overflow:hidden; padding: 1rem 0 2.7rem 0; margin-bottom: 1rem;
            min-height: 380px;
            border-bottom: 1px solid var(--sr-line);
        }}
        .sr-hero-city {{
            position:absolute; right:0; bottom:0; width:min(52vw, 650px); max-width:100%; opacity: 1; pointer-events:none;
        }}
        .sr-hero-content {{ position:relative; z-index:1; max-width: 1100px; padding-top: .25rem; }}
        .sr-eyebrow {{
            color:var(--sr-accent) !important; text-transform:uppercase; letter-spacing:.18em;
            font-size:.82rem; font-weight:600; margin-bottom: 1.25rem;
        }}
        .sr-subtitle {{
            color:var(--sr-accent) !important; font-size:1.42rem; line-height:1.35; font-weight:600;
            margin: 1.4rem 0 1.1rem 0;
        }}
        .sr-description {{ color:var(--sr-muted) !important; max-width:820px; line-height:1.82; font-size:1.06rem; margin:0; }}
        .sr-stepper {{
            display:grid; grid-template-columns: repeat(3, 1fr); gap:.75rem; margin: 1.25rem 0 1.15rem;
        }}
        .sr-step {{
            display:flex; align-items:center; gap:.75rem; padding:.72rem .85rem; border:1px solid var(--sr-line);
            border-radius: 14px; background: var(--sr-surface); min-height: 56px;
        }}
        .sr-step.active {{ background: var(--sr-soft); border-color: rgba(31,122,255,.32); }}
        .sr-step-num {{
            width:32px; height:32px; border-radius:50%; display:flex; align-items:center; justify-content:center;
            font-weight:600; border:1px solid var(--sr-line-2); color:var(--sr-muted); flex:0 0 32px;
        }}
        .sr-step.active .sr-step-num {{ background:var(--sr-accent); border-color:var(--sr-accent); color:#fff; }}
        .sr-step-label {{ color:var(--sr-text); font-size:.96rem; font-weight:600; }}
        .sr-grid {{ display:grid; grid-template-columns:minmax(0,2.2fr) minmax(280px,.95fr); gap:1rem; align-items:stretch; }}
        .sr-cards3 {{ display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:1.15rem; margin-top:1.15rem; }}
        .sr-card {{
            background: var(--sr-surface); border:1px solid var(--sr-line); border-radius: var(--sr-radius);
            padding:1.4rem; box-shadow:var(--sr-shadow);
        }}
        .sr-card.soft {{ background: var(--sr-bg-2); }}
        .sr-card-title {{ font-size:1.1rem; font-weight:600; margin-bottom:.65rem; color:var(--sr-text); }}
        .sr-card-text {{ color:var(--sr-muted) !important; font-size:.94rem; line-height:1.55; margin:0; }}
        .sr-upload-zone {{
            border:1.5px dashed rgba(31,122,255,.45); border-radius:16px; background:var(--sr-bg-2);
            min-height: 168px; display:flex; align-items:center; justify-content:center; text-align:center; padding:1.2rem;
            margin: .75rem 0 1rem;
        }}
        .sr-upload-icon {{font-size:2.6rem; color:var(--sr-accent); line-height:1; margin-bottom:.45rem;}}
        .sr-required-list {{ display:grid; gap:.54rem; margin-top:.6rem; }}
        .sr-check {{display:flex; align-items:flex-start; gap:.55rem; color:var(--sr-muted); font-size:.95rem;}}
        .sr-check span:first-child {{color:var(--sr-accent); font-weight:600;}}
        .sr-info {{ margin-top:.7rem; padding-top:.7rem; border-top:1px solid var(--sr-line); color:var(--sr-muted); font-size:.85rem; line-height:1.45; }}
        .sr-mini-table-wrap {{ width:100%; overflow-x:auto; border:1px solid var(--sr-line); border-radius:12px; margin-top:.7rem; }}
        .sr-mini-table {{ border-collapse:collapse; min-width:860px; width:100%; font-size:.82rem; }}
        .sr-mini-table th, .sr-mini-table td {{ border-right:1px solid var(--sr-line); padding:.62rem .7rem; white-space:nowrap; color:var(--sr-muted); }}
        .sr-mini-table th {{ background:var(--sr-surface-2); color:var(--sr-text); font-weight:600; }}
        .sr-link {{ color:var(--sr-accent) !important; font-weight:600; margin-top:.8rem; display:inline-block; }}
        .sr-feature-icon {{
            width:42px; height:42px; border-radius:14px; background:var(--sr-soft); display:flex; align-items:center; justify-content:center;
            color:var(--sr-accent); font-size:1.3rem; margin-bottom:.75rem;
        }}
        .sr-panel-title {{ font-size:1.25rem; font-weight:600; margin-bottom:.5rem; }}
        .sr-callout {{
            border-left:3px solid var(--sr-accent); background:var(--sr-soft); border-radius:0 12px 12px 0;
            padding:.9rem 1rem; color:var(--sr-muted); line-height:1.55; margin:.75rem 0 1rem;
        }}
        .sr-section-label {{
            color: var(--sr-text); font-size: 1.25rem; font-weight: 600; margin: 1.5rem 0 .85rem;
        }}
        .sr-summary-card {{
            display: flex; gap: 1rem; background: var(--sr-surface); border: 1px solid var(--sr-line);
            border-radius: var(--sr-radius); padding: 1.25rem 1.35rem; line-height: 1.7; white-space: pre-wrap;
        }}
        .sr-summary-icon {{ font-size: 1.5rem; flex: 0 0 auto; }}
        .sr-summary-body {{ color: var(--sr-muted); font-size: .96rem; }}


        /* Нативный st.sidebar не используется: меню отрисовано как обычная
           колонка приложения, поэтому оно стабильно видно и закрывается. */
        section[data-testid="stSidebar"] {{ display: none !important; }}
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {{
            color: var(--sr-text);
        }}
        [data-testid="stSidebar"] .stRadio > div {{ gap:.25rem; }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{
            padding:.65rem .7rem; border-radius:12px; margin:.1rem 0;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background: var(--sr-soft); border-left:3px solid var(--sr-accent);
        }}
        .stButton > button, .stDownloadButton > button, button[data-testid="baseButton-secondary"], button[data-testid="baseButton-primary"] {{
            border-radius:14px !important; min-height:46px !important; font-weight:600 !important; box-shadow:none !important;
            border:1px solid var(--sr-line-2) !important; transition: .16s ease !important;
            background: var(--sr-surface) !important; color: var(--sr-text) !important;
        }}
        button[data-testid="baseButton-primary"] {{
            background: var(--sr-accent) !important; color:#fff !important; border-color:var(--sr-accent) !important;
        }}
        .stButton > button:disabled, .stDownloadButton > button:disabled, button:disabled {{
            background: var(--sr-surface-2) !important; color: var(--sr-muted) !important; opacity: 1 !important;
        }}
        .stButton > button:disabled *, .stDownloadButton > button:disabled *, button:disabled * {{
            color: var(--sr-muted) !important; opacity: 1 !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{ transform: translateY(-1px); border-color:var(--sr-accent) !important; color: var(--sr-text) !important; }}
        button[kind="primary"], button[data-testid="baseButton-primary"] {{ background: var(--sr-accent) !important; color:#fff !important; border-color:var(--sr-accent) !important; }}
        button[kind="primary"] p, button[data-testid="baseButton-primary"] p {{ color:#fff !important; }}
        button:disabled, button[data-testid="baseButton-primary"]:disabled, button[data-testid="baseButton-secondary"]:disabled {{
            background: var(--sr-surface-2) !important;
            border-color: var(--sr-line-2) !important;
            color: var(--sr-muted) !important;
            opacity: 1 !important;
        }}
        button:disabled p, button:disabled span, button:disabled div {{ color: var(--sr-muted) !important; }}
        .sr-stepper-gap {{ height: 1.25rem; }}
        div[data-testid="column"] .stButton button[kind="secondary"] {{
            background: var(--sr-surface) !important;
            color: var(--sr-text) !important;
        }}
        div[data-testid="column"] .stButton button[kind="primary"],
        div[data-testid="column"] button[data-testid="baseButton-primary"] {{
            background: var(--sr-accent) !important;
            color: #fff !important;
            border-color: var(--sr-accent) !important;
        }}
        div[data-testid="column"] .stButton button[kind="primary"] p,
        div[data-testid="column"] button[data-testid="baseButton-primary"] p {{ color:#fff !important; }}
        .stFileUploader section {{
            background: var(--sr-bg-2) !important; border:1px solid var(--sr-line-2) !important;
            border-radius:14px !important; padding:.75rem !important; min-height:52px !important;
        }}
        .stFileUploader [data-testid="stFileUploaderDropzoneInstructions"],
        .stFileUploader small,
        .stFileUploader svg,
        [data-testid="stTooltipIcon"] {{ display:none !important; }}
        .stFileUploader button {{ font-size:0 !important; min-height:38px !important; padding:.5rem 1rem !important; background:var(--sr-surface) !important; color:var(--sr-text) !important; }}
        .stFileUploader button * {{ display:none !important; }}
        .stFileUploader button::after {{ content:'Выбрать файл'; font-size:.92rem; font-family:'Avenir Next Cyr', system-ui, sans-serif; color:var(--sr-text); }}
        div[data-baseweb="select"] > div, .stTextInput input, textarea, input {{
            background-color:var(--sr-surface) !important; color:var(--sr-text) !important; border-color:var(--sr-line-2) !important;
            border-radius:12px !important;
        }}
        [data-testid="stMetric"] {{
            background: var(--sr-surface); border:1px solid var(--sr-line); border-radius:16px; padding:.9rem 1rem;
            box-shadow:none;
        }}
        [data-testid="stMetricValue"] {{ color:var(--sr-accent); font-weight:600; }}
        [data-testid="stDataFrame"], [data-testid="stTable"] {{ border:1px solid var(--sr-line); border-radius:16px; overflow:hidden; }}
        .stAlert, div[data-testid="stExpander"] {{ border-radius:16px; }}
        header[data-testid="stHeader"] {{
            height: 2.75rem;
            background: transparent !important;
            pointer-events: none !important;
        }}
        .stDeployButton, [data-testid="stToolbar"] {{ display:none !important; }}


        div[data-testid="stHorizontalBlock"]:has(.sr-sidebar-marker) {{ align-items: flex-start; }}
        div[data-testid="stHorizontalBlock"]:has(.sr-sidebar-marker) > div[data-testid="column"]:first-child {{ padding-top: 0 !important; }}
        div[data-testid="stHorizontalBlock"]:has(.sr-sidebar-marker) > div[data-testid="column"]:first-child [data-testid="stVerticalBlock"] {{ gap: .45rem; }}
        div[data-testid="stHorizontalBlock"]:has(.sr-sidebar-marker) > div[data-testid="column"]:first-child [data-testid="stVerticalBlockBorderWrapper"] {{
            position: sticky; top: .75rem; background: var(--sr-surface); border-color: var(--sr-line);
            border-radius:18px; box-shadow: var(--sr-shadow); padding-top: .15rem;
        }}
        .sr-wide-section {{ width:100%; margin-top: 1.25rem; }}
        .sr-open-menu-wrap {{ position: relative; z-index: 10; margin-top: .35rem; margin-bottom: 1rem; display: inline-block; }}
        .sr-open-menu-wrap + div[data-testid="stButton"] button,
        div[data-testid="stVerticalBlock"] > div:has(.sr-open-menu-wrap) + div[data-testid="stButton"] button {{
            min-height: 48px !important;
            padding: .65rem 1.1rem !important;
        }}
        .sr-dataframe-wide [data-testid="stDataFrame"] {{ width: 100% !important; }}
        .sr-dataframe-wide [data-testid="stDataFrame"] > div {{ width: 100% !important; }}
        .stMarkdown a[href^="#"], a.anchor-link, a.header-link, .stHeading a, [data-testid="stMarkdownContainer"] a[href^="#"] {{ display:none !important; }}
        .sr-title a, .sr-title svg {{ display:none !important; }}
        /* страховка от текстовых названий иконок, если браузер не подгрузил icon-font */
        .material-symbols-rounded, .material-icons, [class*="material-symbols"], [class*="material-icons"] {{ font-size:0 !important; width:0 !important; overflow:hidden !important; }}
        @media (max-width: 980px) {{
            section[data-testid="stSidebar"] {{ z-index: 100000 !important; }}
            .block-container {{ padding: 1rem 1rem 2rem 1rem; }}
            .sr-side-card {{ position: relative; top: 0; margin-bottom: 1rem; }}
            .sr-drawer-spacer, .sr-collapsed-caption {{ display:none !important; }}
            .sr-grid, .sr-cards3, .sr-stepper {{ grid-template-columns:1fr; }}
            .sr-hero {{ min-height:auto; padding: .6rem 0 1.6rem 0; }}
            .sr-hero-city {{ position:relative; width:100%; margin-top:1.1rem; opacity:.82; }}
            .sr-topbar {{ align-items:flex-start; flex-direction:column; }}
            .sr-title {{ font-size: clamp(2.8rem, 11vw, 4.2rem); }}
        }}
        @media (max-width: 480px) {{
            .block-container {{ padding-left: 8px; padding-right: 8px; padding-top: 8px; }}
            .sr-side-card {{ border-radius: 14px; }}
            .sr-card {{ padding: 1rem; border-radius: 14px; }}
            .sr-title {{ font-size: clamp(2.1rem, 13vw, 3rem); letter-spacing:.03em; }}
            .sr-subtitle {{ font-size:1.05rem; }}
            .sr-description {{ font-size:.94rem; }}
            .sr-gov-logo {{height:38px; max-width:240px;}}
            .sr-signal-logo {{height:62px; max-width:250px;}}
            .sr-context {{font-size:.78rem; white-space:normal;}}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _toggle_sidebar() -> None:
    st.session_state.sidebar_open = not bool(st.session_state.get("sidebar_open", True))


def _side_panel() -> None:
    st.markdown('<span class="sr-sidebar-marker"></span>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="sr-side-card">', unsafe_allow_html=True)
        st.markdown('<div class="sr-menu-icon">☰</div>', unsafe_allow_html=True)
        st.markdown('<div class="sr-side-title">Навигация</div>', unsafe_allow_html=True)
        st.radio("Раздел", PAGES, key="nav_page", label_visibility="collapsed")
        st.divider()
        st.markdown('<div class="sr-side-title">Статус обработки</div>', unsafe_allow_html=True)
        current_file = html.escape(str(st.session_state.filename or "не загружен"))
        analysis_status = "завершён" if st.session_state.result else "не запущен"
        st.markdown(f'<div class="sr-status-line"><b>Файл:</b> {current_file}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sr-status-line"><b>Анализ:</b> {analysis_status}</div>', unsafe_allow_html=True)
        st.divider()
        st.markdown('<div class="sr-side-title">Внешний вид</div>', unsafe_allow_html=True)
        st.radio("Тема интерфейса", ["Светлая", "Тёмная"], key="ui_theme", horizontal=False, label_visibility="collapsed")
        if st.button("Скрыть меню", key="hide_sidebar", use_container_width=True):
            st.session_state.sidebar_open = False
            st.rerun()
        if st.button("Очистить данные", use_container_width=True):
            keep_theme = st.session_state.get("ui_theme", "Светлая")
            for key in list(STATE.keys()):
                if key in st.session_state:
                    del st.session_state[key]
            _init_state()
            st.session_state.ui_theme = keep_theme
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

def _collapsed_side_panel() -> None:
    pass


def _render_header() -> None:
    gov = _img_src(LOGOS / "government_omsk.png", "image/png")
    signal = _img_src(LOGOS / "signal_region.svg", "image/svg+xml")
    city = _img_src(ILLUSTRATIONS / "omsk_line.svg", "image/svg+xml")
    st.markdown(
        dedent(
            f"""
            <div class="sr-topbar">
                <div class="sr-brands">
                    {'<img class="sr-gov-logo" src="' + gov + '" alt="Правительство Омской области">' if gov else '<b>Правительство Омской области</b>'}
                    <div class="sr-divider"></div>
                    {'<img class="sr-signal-logo" src="' + signal + '" alt="Сигнал региона">' if signal else '<b>Сигнал региона</b>'}
                </div>
                <div class="sr-context">Аналитика обращений граждан · Омская область</div>
            </div>
            <section class="sr-hero">
                <div class="sr-hero-content">
                    <div class="sr-eyebrow">Единый аналитический контур для обращений граждан</div>
                    <div class="sr-title"><span class="sr-title-line">СИГНАЛ</span><span class="sr-title-line">РЕГИОНА</span></div>
                    <div class="sr-subtitle">Платформа анализа обращений граждан</div>
                    <p class="sr-description">
                        Сервис предназначен для автоматизированной обработки массива обращений граждан до 400&nbsp;000 записей.
                        Он выделяет обращения, содержащие проблему, определяет уровень критичности, группирует данные
                        по муниципалитетам и населённым пунктам, формирует аналитический отчёт и краткую справку для руководства.
                    </p>
                </div>
                {'<img class="sr-hero-city" src="' + city + '" alt="">' if city else ''}
            </section>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def _render_process_steps(current_page: str) -> None:
    current_index = PAGES.index(current_page) if current_page in PAGES else 0

    def _go(page: str) -> None:
        st.session_state.nav_page = page

    cols = st.columns(len(PAGES), gap="small")
    for index, page in enumerate(PAGES):
        label = page.split(". ", 1)[1] if ". " in page else page
        number = index + 1
        with cols[index]:
            button_label = f"{number}. {label}"
            st.button(
                button_label,
                key=f"step_nav_{index}",
                type="primary" if index == current_index else "secondary",
                use_container_width=True,
                on_click=_go,
                args=(page,),
            )
    st.markdown('<div class="sr-stepper-gap"></div>', unsafe_allow_html=True)

def _nav_next(current: str, *, label: str | None = None) -> None:
    try:
        index = PAGES.index(current)
    except ValueError:
        return
    if index >= len(PAGES) - 1:
        return

    def _go() -> None:
        st.session_state.nav_page = PAGES[index + 1]

    st.button(label or f"Далее: {PAGES[index + 1]}", type="primary", use_container_width=True, on_click=_go)


def _template_excel_bytes() -> bytes:
    sample = pd.DataFrame(
        [
            {
                "Дата создания": "12.05.2025",
                "Дата окончания": "13.05.2025",
                "Группа тем": "ЖКХ",
                "Тема": "Дороги",
                "Регион": "Омская область",
                "Муниципалитет": "г. Омск",
                "Населенный пункт": "Омск",
                "Улица": "Ленина",
                "Дом": "1",
                "Объект старый": "",
                "Объект": "Дворовая территория",
                "Тип инцидента": "Жалоба",
                "Итог": "",
                "Есть медиафайл в ответе": "Нет",
                "Есть медиафайл в сообщении": "Да",
                "Урл поста": "",
                "Урл блога": "",
                "Текст инцидента": "Во дворе большая яма, машины объезжают по газону.",
                "1ый ответ ПИ": "",
                "2ой ответ ПИ": "",
                "3ий ответ ПИ": "",
                "Причина закрытия": "",
                "Аудитория": "",
                "Вовлеченность": "",
                "URL автора": "",
                "Аккаунт публикации ответа": "",
                "Теги": "",
                "Примечание": "",
                "Время попадания на шаг оценка удовлетворенности": "",
                "Опрос отправлен": "",
            }
        ],
        columns=REAL_FILE_COLUMNS,
    )
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        sample.to_excel(writer, index=False, sheet_name="Инциденты")
    return buffer.getvalue()


def _requirements_card() -> None:
    rows = "".join(f"<div class='sr-check'><span>✓</span><span>{html.escape(x)}</span></div>" for x in [
        "Дата создания", "Группа тем", "Тема", "Муниципалитет", "Населенный пункт", "Текст инцидента"
    ])
    st.markdown(
        f"""
        <div class="sr-card">
            <div class="sr-card-title">Поля для анализа</div>
            <div class="sr-required-list">{rows}</div>
            <div class="sr-info">Обязательные поля: <b>Текст инцидента</b> и <b>Муниципалитет</b>. Остальные поля используются для более точной группировки и отчёта.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _file_structure_card() -> None:
    headers = REAL_FILE_COLUMNS
    th = "".join(f"<th>{html.escape(col)}</th>" for col in headers)
    values = ["12.05.2025", "13.05.2025", "ЖКХ", "Дороги", "Омская область", "г. Омск", "Омск"] + ["…"] * (len(headers) - 7)
    td = "".join(f"<td>{html.escape(v)}</td>" for v in values)
    st.markdown(
        f"""
        <div class="sr-card soft">
            <div class="sr-card-title">Структура входного файла</div>
            <div class="sr-mini-table-wrap"><table class="sr-mini-table"><thead><tr>{th}</tr></thead><tbody><tr>{td}</tr></tbody></table></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _feature_cards() -> None:
    cards = [
        ("10", "ТОП‑10 муниципалитетов", "Рейтинг территорий по количеству и тяжести обращений граждан."),
        ("3", "ТОП‑3 проблемных района", "Территории, где требуется первоочередное управленческое внимание."),
        ("≡", "Сводка для руководства", "Краткое резюме по причинам, рискам и рекомендуемым действиям."),
    ]
    html_cards = []
    for icon, title, text in cards:
        html_cards.append(
            f"<div class='sr-card'><div class='sr-feature-icon'>{icon}</div>"
            f"<div class='sr-card-title'>{html.escape(title)}</div><p class='sr-card-text'>{html.escape(text)}</p></div>"
        )
    st.markdown(f"<div class='sr-cards3'>{''.join(html_cards)}</div>", unsafe_allow_html=True)


def _page_upload() -> None:
    left, right = st.columns([2.15, 1], gap="large")
    uploaded = None
    read_click = False

    with left:
        st.markdown(
            """
            <div class="sr-card">
                <div class="sr-panel-title">Загрузка реестра обращений</div>
                <p class="sr-card-text">Загрузите реестр обращений в формате Excel. После проверки сервис определит количество записей и готовность данных к анализу.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Файл реестра обращений",
            type=["xlsx", "xls"],
            key="incident_file_uploader",
        )
        col_a, col_b = st.columns([1, 1])
        with col_a:
            read_click = st.button("Проверить файл", type="secondary", use_container_width=True, disabled=uploaded is None)
        with col_b:
            st.download_button(
                "Скачать шаблон",
                data=_template_excel_bytes(),
                file_name="signal_region_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    with right:
        _requirements_card()

    if uploaded and read_click:
        try:
            raw = uploaded.read()
            df = load_excel(BytesIO(raw))
            st.session_state.file_bytes = raw
            st.session_state.filename = uploaded.name
            st.session_state.preview = df
            st.session_state.result = None
        except Exception as exc:
            st.error(f"Ошибка чтения файла: {exc}")

    preview = st.session_state.preview
    if preview is not None:
        filename = html.escape(str(st.session_state.filename or "файл"))
        st.success(f"Файл загружен: {filename}. Найдено {len(preview):,} строк.".replace(",", " "))

        def _go_to_analysis() -> None:
            st.session_state.nav_page = PAGES[1]

        st.button("Перейти к анализу данных", type="primary", use_container_width=True, on_click=_go_to_analysis)

        st.markdown('<div class="sr-wide-section">', unsafe_allow_html=True)
        st.subheader("Проверка данных")
        col1, col2, col3 = st.columns(3)
        col1.metric("Строк", f"{len(preview):,}".replace(",", " "))
        col2.metric("Муниципалитетов", preview["municipality"].nunique())
        col3.metric("С текстом обращения", int((preview["incident_text"].str.len() > 5).sum()))
        preview_rows = min(max(MAX_PREVIEW, 100), len(preview))
        st.markdown('<div class="sr-dataframe-wide">', unsafe_allow_html=True)
        st.dataframe(preview.head(preview_rows), use_container_width=True, hide_index=True, height=760)
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.write("")
    _feature_cards()
    st.write("")
    _file_structure_card()

def _page_run() -> None:
    st.subheader("Анализ данных")
    if not st.session_state.file_bytes:
        st.info("Сначала загрузите Excel-файл на экране «Загрузка файла».")
        return

    st.markdown(
        """
        <div class="sr-callout">
            Пайплайн определит, является ли запись реальной проблемой, оценит тяжесть по шкале 1–5,
            выделит суть обращения и сгруппирует результаты по муниципалитетам и населённым пунктам.
        </div>
        """,
        unsafe_allow_html=True,
    )
    settings = st.session_state.settings
    settings["region"] = st.text_input("Регион для справки", value=settings.get("region", "Омская область"))
    st.session_state.settings = settings

    bar = st.progress(0.0)
    status = st.empty()

    def on_progress(frac: float, msg: str) -> None:
        bar.progress(min(1.0, frac))
        status.info(msg)

    if st.button("Запустить анализ", type="primary", use_container_width=True):
        try:
            engine = LLMEngine(model_name=settings.get("model"), use_cache=settings.get("use_cache", True))
            result = run_pipeline(
                BytesIO(st.session_state.file_bytes),
                engine=engine,
                skip_llm=settings.get("skip_llm", False),
                region_name=settings.get("region", ""),
                progress=on_progress,
            )
            st.session_state.result = result
            bar.progress(1.0)
            problems = result.analytics.get("problems_count", 0)
            if problems == 0:
                status.warning("Анализ завершён, но проблемные обращения не найдены. Проверьте состав файла.")
            else:
                status.success(f"Готово: найдено {problems:,} проблемных обращений.".replace(",", " "))
        except Exception as exc:
            logger.exception("pipeline")
            status.error(f"Ошибка анализа: {exc}")

    result: PipelineResult | None = st.session_state.result
    if result:
        col1, col2 = st.columns(2)
        col1.metric("Всего строк", result.analytics.get("total_rows", 0))
        col2.metric("Проблемных обращений", result.analytics.get("problems_count", 0))
        with st.expander("Лог обработки"):
            for line in result.logs:
                st.text(line)
        _nav_next(PAGES[1], label="Открыть результаты и выгрузку")


def _page_results_export() -> None:
    st.subheader("Результаты и выгрузка")
    result: PipelineResult | None = st.session_state.result
    if not result:
        st.info("Сначала запустите анализ данных.")
        return

    render_summary(result.executive_summary)

    analytics = result.analytics
    chart = analytics.get("chart")
    if chart is not None and not chart.empty:
        render_charts(chart)
    elif analytics.get("problems_count", 0) == 0:
        st.warning("Проблемных обращений не выявлено — графики и таблицы пусты.")
    else:
        st.warning("Данные для графиков не сформированы.")

    top3 = analytics.get("top3")
    if top3 is not None and not top3.empty:
        cols = [c for c in ("rank", "municipality", "problem_count", "mean_severity", "example_reason") if c in top3.columns]
        st.markdown("### ТОП‑3 проблемных территорий")
        st.dataframe(top3[cols], use_container_width=True, hide_index=True)

    critical = analytics.get("critical")
    critical_count = analytics.get("critical_count", 0)
    st.markdown("### Критические обращения, тяжесть 5")
    if critical is not None and not critical.empty:
        st.caption(f"Найдено {critical_count} обращений с максимальной тяжестью.")
        display = critical.copy()
        display["incident_text"] = display["incident_text"].astype(str).str.slice(0, 250)
        display = display.rename(
            columns={
                "incident_id": "Номер инцидента",
                "municipality": "Муниципалитет",
                "settlement": "Населённый пункт",
                "core_issue": "Суть проблемы",
                "incident_text": "Текст, фрагмент",
            }
        )
        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("Обращений с тяжестью 5 не выявлено.")

    st.markdown("### Скачать отчёты")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    col1, col2 = st.columns(2)
    with col1:
        if result.excel_bytes:
            st.download_button(
                "Скачать Excel-отчёт",
                data=result.excel_bytes,
                file_name=f"signal_region_report_{stamp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True,
            )
        else:
            st.warning("Excel-отчёт не сформирован: нет данных для ТОП‑3/10.")
    with col2:
        st.download_button(
            "Скачать справку для руководства",
            data=result.executive_summary.encode("utf-8"),
            file_name=f"signal_region_summary_{stamp}.txt",
            mime="text/plain",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
