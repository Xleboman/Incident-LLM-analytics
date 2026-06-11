
from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import streamlit as st

from src.gis_shapes import district_lookup_key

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

def render_critical_incident_cards(
incidents: pd.DataFrame,
*,
key_prefix: str,
text_max_len: int = 280,
) -> None:
    if incidents.empty:
        st.caption("Критических обращений (тяжесть 5) в этом районе нет.")
        return

    for card_i, (idx, row) in enumerate(incidents.iterrows()):
        inc_id = str(row.get("incident_id", idx))
        muni = str(row.get("municipality", "—"))
        theme = str(row.get("theme", "—"))
        settlement = str(row.get("settlement", "—"))
        text = str(row.get("incident_text", ""))[:text_max_len]

        with st.container(border=True):
            st.markdown(f"**№ {inc_id}** · {muni}, {settlement}")
            st.caption(f"Тема: {theme}")
            st.write(text + ("…" if len(str(row.get("incident_text", ""))) > text_max_len else ""))
            uid = _incident_key(inc_id, muni)
            render_emergency_dispatch_button(
            incident_id=inc_id,
            municipality=muni,
            button_key=f"emergency_{key_prefix}_c{card_i}_{uid}",
            )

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
            )

def resolve_district_name_from_click(
clicked_feature: dict[str, Any] | None,
catalog: pd.DataFrame,
) -> str:
    if not clicked_feature or not isinstance(clicked_feature, dict):
        return ""
    props = clicked_feature.get("properties") or {}
    name = str(props.get("district_name", "")).strip()
    if name and not catalog.empty and name in catalog["district_name"].astype(str).tolist():
        return name
    key = str(props.get("district_key", "")).strip()
    if key and not catalog.empty and "district_key" in catalog.columns:
        match = catalog[catalog["district_key"].astype(str) == key]
        if not match.empty:
            return str(match.iloc[0]["district_name"])
        return name

def district_click_signature(clicked_feature: dict[str, Any] | None) -> str:
    if not clicked_feature or not isinstance(clicked_feature, dict):
        return ""
    props = clicked_feature.get("properties") or {}
    key = str(props.get("district_key", "")).strip()
    if key:
        return key
    return str(props.get("district_name", "")).strip()

def apply_map_district_click(
clicked_feature: dict[str, Any] | None,
*,
catalog: pd.DataFrame,
picker_key: str,
click_store_key: str,
) -> None:
    sig = district_click_signature(clicked_feature)
    if not sig:
        return
    picked = resolve_district_name_from_click(clicked_feature, catalog)
    if not picked:
        return
    names = catalog["district_name"].astype(str).tolist() if not catalog.empty else []
    if picked not in names:
        return
    if st.session_state.get(click_store_key) == sig:
        return
    st.session_state[click_store_key] = sig
    st.session_state[picker_key] = picked
    st.rerun()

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
        )
