from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import NagarSetuEngine
from ui import (
    inject_theme,
    render_analytics_view,
    render_command_view,
    render_home_view,
    render_intake_view,
)
from ui.components import render_html

STATE_DIR = Path("data/state")
EVAL_REPORT_PATH = STATE_DIR / "eval_report.json"

st.set_page_config(
    page_title="NagarSetu · Civic Operations Command",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()


@st.cache_resource
def load_engine() -> NagarSetuEngine:
    eng = NagarSetuEngine(taxonomy_path="data/taxonomy.json", state_dir=STATE_DIR)
    if eng.tickets:
        eng.router._ensure_ready()
    return eng


def load_eval_report() -> dict | None:
    if EVAL_REPORT_PATH.exists():
        return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    return None


engine = load_engine()
eval_report = load_eval_report()

with st.sidebar:
    render_html(
        [
            "<div class='ns-brand'>🏛️ NagarSetu</div>",
            "<div class='ns-brand-sub'>CIVIC OPS · PARAM 2 ENGINE</div>",
        ]
    )

    if not engine.tickets:
        st.error("No bootstrapped state found. Run `python scripts/bootstrap.py` first.")
        st.stop()

    nav = st.radio(
        "Workspace",
        options=[
            "Overview",
            "Command Center",
            "Citizen Intake",
            "Performance & Model",
        ],
        index=0,
        key="main_nav",
    )

    kpis_side = engine.get_kpis()
    active_clusters = sum(
        1 for i in engine.incidents if i["citizens_affected"] >= 2 and i.get("unsolved_count", 0) > 0
    )
    render_html(
        [
            "<div class='ns-sb-pulse'>",
            "<div class='ns-kpi-label' style='margin-bottom:0.35rem;'>Live Operational Pulse</div>",
            f"<div class='ns-sb-row'><span>Unsolved Incidents</span><span class='ns-mono' style='color:#EB6A6A;'>{kpis_side['unsolved_incidents']}</span></div>",
            f"<div class='ns-sb-row'><span>Critical Open</span><span class='ns-mono' style='color:#E05252;'>{kpis_side['critical_unsolved_incidents']}</span></div>",
            f"<div class='ns-sb-row'><span>Active Clusters (≥2)</span><span class='ns-mono' style='color:#E59252;'>{active_clusters}</span></div>",
            f"<div class='ns-sb-row'><span>Embedding Space</span><span class='ns-mono' style='color:#A0A6B2;'>2048-d</span></div>",
            "</div>",
        ]
    )

    st.write("")
    with st.expander("Engine Thresholds", expanded=False):
        tau_min = st.slider("OOD Abstention (τ_min)", 0.45, 0.80, float(engine.router.tau_min), 0.01)
        tau_margin = st.slider("Multi-Dept Margin (Δ)", 0.005, 0.10, float(engine.router.tau_margin), 0.005)
        tau_dup = st.slider("Duplicate Floor (ABTT-1)", 0.25, 0.80, float(engine.tau_dup), 0.01)
        enforce_window = st.toggle("7-day window on live intake", value=False)
        engine.router.tau_min = tau_min
        engine.router.tau_margin = tau_margin
        engine.tau_dup = tau_dup

    if st.button("Reload Cached State", width="stretch"):
        st.cache_resource.clear()
        st.rerun()

if nav == "Overview":
    render_home_view(engine, eval_report)
elif nav == "Command Center":
    render_command_view(engine)
elif nav == "Citizen Intake":
    render_intake_view(engine, enforce_window=enforce_window)
else:
    render_analytics_view(engine, eval_report)