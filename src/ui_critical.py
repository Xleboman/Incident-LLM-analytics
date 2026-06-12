from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from src.gis_shapes import district_lookup_key

MAP_INCIDENTS_PAGE_SIZE = 3


def _incident_key(incident_id: str, municipality: str) -> str:
    raw = f"{incident_id}|{municipality}"
    return hashlib.md5(raw.encode(), usedforsecurity=False).hexdigest()[:12]


def render_emergency_dispatch_button(
    *,
    incident_id: str,
    municipality: str,
    button_key: str,
) -> None:
    if st.button(
        "Направить обращение для экстренного реагирования",
        key=button_key,
        type="secondary",
        use_container_width=True,
    ):
        st.info(
            f"Заготовка интеграции: обращение №{incident_id} "
            f"({municipality}) будет передано в контур экстренного реагирования."
        )


def filter_critical_for_district(
    critical: pd.DataFrame | None,
    district_key: str,
) -> pd.DataFrame:
    if critical is None or critical.empty or not district_key:
        return pd.DataFrame()
    work = critical.copy()
    work["_district_key"] = work["municipality"].astype(str).map(district_lookup_key)
    return work[work["_district_key"] == district_key].drop(columns=["_district_key"], errors="ignore")


def _render_incident_card_rows(
    incidents: pd.DataFrame,
    *,
    key_prefix: str,
    text_max_len: int,
    start_index: int = 0,
) -> None:
    for card_i, (idx, row) in enumerate(incidents.iterrows()):
        inc_id = str(row.get("incident_id", idx))
        muni = str(row.get("municipality", "—"))
        category = str(row.get("category") or row.get("core_issue") or "—")
        registry_theme = str(row.get("theme", "")).strip()
        settlement = str(row.get("settlement", "—"))
        full_text = str(row.get("incident_text", ""))
        text = full_text[:text_max_len]

        with st.container(border=True):
            st.markdown(f"**№ {inc_id}** · {muni}, {settlement}")
            st.caption(f"Категория: {category}")
            if registry_theme and registry_theme not in {"—", "nan", category}:
                st.caption(f"Тема реестра: {registry_theme}")
            st.write(text + ("…" if len(full_text) > text_max_len else ""))
            uid = _incident_key(inc_id, muni)
            render_emergency_dispatch_button(
                incident_id=inc_id,
                municipality=muni,
                button_key=f"emergency_{key_prefix}_c{start_index + card_i}_{uid}",
            )


def render_critical_incident_cards(
    incidents: pd.DataFrame,
    *,
    key_prefix: str,
    text_max_len: int = 280,
    page_size: int | None = None,
) -> None:
    if incidents.empty:
        st.caption("Критических обращений (тяжесть 5) в этом районе нет.")
        return

    work = incidents.reset_index(drop=True)
    if page_size is None or len(work) <= page_size:
        _render_incident_card_rows(work, key_prefix=key_prefix, text_max_len=text_max_len)
        return

    page_key = f"{key_prefix}_page"
    total = len(work)
    max_page = max(0, (total - 1) // page_size)
    if page_key not in st.session_state:
        st.session_state[page_key] = 0
    page = min(int(st.session_state[page_key]), max_page)
    st.session_state[page_key] = page

    start = page * page_size
    end = min(start + page_size, total)
    _render_incident_card_rows(
        work.iloc[start:end],
        key_prefix=key_prefix,
        text_max_len=text_max_len,
        start_index=start,
    )

    nav_prev, nav_info, nav_next = st.columns([1, 2.2, 1])
    with nav_prev:
        if st.button("◀", key=f"{key_prefix}_prev", disabled=page <= 0, use_container_width=True):
            st.session_state[page_key] = max(0, page - 1)
            st.rerun()
    with nav_info:
        st.caption(f"Показано {start + 1}–{end} из {total}")
    with nav_next:
        if st.button("▶", key=f"{key_prefix}_next", disabled=page >= max_page, use_container_width=True):
            st.session_state[page_key] = min(max_page, page + 1)
            st.rerun()

def render_critical_by_municipality_list(
    critical: pd.DataFrame | None,
    *,
    list_id: str = "critical",
) -> None:
    if critical is None or critical.empty:
        st.info("Критических обращений (тяжесть 5) не выявлено.")
        return

    grouped = (
        critical.groupby("municipality", observed=True)
        .size()
        .reset_index(name="critical_count")
        .sort_values("critical_count", ascending=False)
    )

    st.caption(f"Всего критических обращений: {len(critical):,}".replace(",", " "))

    for exp_i, (_, meta) in enumerate(grouped.iterrows()):
        muni = str(meta["municipality"])
        count = int(meta["critical_count"])
        subset = critical[critical["municipality"].astype(str) == muni]
        with st.expander(f"{muni} — {count} обращ.", expanded=False):
            render_critical_incident_cards(
                subset,
                key_prefix=f"{list_id}_exp{exp_i}",
                text_max_len=280,
                page_size=MAP_INCIDENTS_PAGE_SIZE,
            )

def render_district_side_panel(
    *,
    selected_name: str,
    critical: pd.DataFrame | None,
    district_catalog: pd.DataFrame | None,
    panel_id: str = "map",
) -> None:
    st.markdown("#### Показатели района")

    catalog = district_catalog if district_catalog is not None else pd.DataFrame()
    if catalog.empty or not selected_name:
        st.info("Нет данных по районам.")
        return

    row = catalog[catalog["district_name"].astype(str) == str(selected_name)]
    if row.empty:
        st.info("Выберите район в списке выше.")
        return

    r = row.iloc[0]
    district_key = str(r.get("district_key", ""))
    st.markdown(f"**{r.get('district_name', selected_name)}**")
    if r.get("excel_municipalities") and str(r.get("excel_municipalities")) != "—":
        st.caption(f"Муниципалитеты (Excel): {r.get('excel_municipalities')}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Обращений", int(r.get("problem_count", 0)))
    m2.metric("Ср. тяжесть", str(r.get("mean_severity_str", "—")))
    m3.metric("Критических (5)", int(r.get("critical_count", 0)))

    st.markdown("##### Критическая тяжесть (5)")
    district_critical = filter_critical_for_district(critical, district_key)
    safe_key = district_key or selected_name.replace(" ", "_")
    render_critical_incident_cards(
        district_critical,
        key_prefix=f"{panel_id}_{safe_key}",
        text_max_len=220,
        page_size=MAP_INCIDENTS_PAGE_SIZE,
    )
