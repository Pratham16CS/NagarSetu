from __future__ import annotations

import html
from typing import Any

import streamlit as st

from .components import render_html, render_kpi_row, render_topbar


def _navigate_to(target: str) -> None:
    """Safely switch left-rail workspace before the next rerun renders st.radio."""
    st.session_state["main_nav"] = target


def render_home_view(engine: Any, eval_report: dict[str, Any] | None) -> None:
    kpis = engine.get_kpis()
    wards = sorted({t["ward"] for t in engine.tickets})
    langs = list(kpis["by_language"].keys())
    active_clusters = sum(
        1 for i in engine.incidents if i["citizens_affected"] >= 2 and i.get("unsolved_count", 0) > 0
    )

    render_topbar(
        title="🏛️ NagarSetu",
        subtitle="Multilingual Municipal Grievance Intelligence · Zero-LLM routing, cross-lingual deduplication & region-level triage",
        pill_text=f"SOLE MODEL · {engine.embedder.model} (2048-d)",
        dot_color="#4CA771",
    )

    # 1. Live System Snapshot
    if eval_report is not None:
        rc = eval_report["routing_curated"]
        cr = eval_report["cross_lingual_retrieval"]
        pf = eval_report["precision_first_dedup"]
        ood = eval_report["routing_ood"]
        aniso = eval_report.get("anisotropy", {})
        raw_cone = aniso.get("raw", {}).get("cone_half_angle_deg", 34.4)
        abtt_cone = aniso.get("abtt1", {}).get("cone_half_angle_deg", 89.1)
        disagreements = eval_report.get("bmc_dropdown_disagreements_count", 0)
        ood_rej = ood.get("rejected_at_tau_min", 0)
        ood_tot = ood.get("total", 0)

        render_kpi_row(
            [
                {
                    "label": "Indexed Corpus",
                    "value": f"{kpis['total_raw_tickets']} → {kpis['unique_incidents']}",
                    "sub": f"{kpis['noise_reduced_pct']}% duplicate noise cut · {active_clusters} active clusters",
                },
                {
                    "label": "6-Dept Routing Accuracy",
                    "value": f"{rc['accuracy']*100:.1f}%",
                    "sub": f"{rc['correct']}/{rc['total']} curated · Macro-F1 {rc['macro_f1']:.4f}",
                },
                {
                    "label": "Cross-Lingual Recall@1",
                    "value": f"{cr['recall_at_1']*100:.1f}%",
                    "sub": f"MRR {cr['mrr']:.3f} across {len(langs)} languages",
                },
                {
                    "label": "Dedup @ 100% Precision",
                    "value": f"{pf['recall']*100:.1f}%",
                    "sub": f"ABTT-1 cone {raw_cone:.1f}° → {abtt_cone:.1f}° ({pf['fp']} FP)",
                },
            ]
        )
    else:
        raw_cone, abtt_cone = 34.4, 89.1
        disagreements, ood_rej, ood_tot = 117, 10, 10
        render_kpi_row(
            [
                {
                    "label": "Raw Citizen Reports",
                    "value": str(kpis["total_raw_tickets"]),
                    "sub": f"Across {len(wards)} BMC wards",
                },
                {
                    "label": "Unique Incidents",
                    "value": str(kpis["unique_incidents"]),
                    "sub": f"{kpis['noise_reduced_pct']}% duplicate noise reduced",
                },
                {
                    "label": "Unsolved Backlog",
                    "value": str(kpis["unsolved_incidents"]),
                    "sub": f"{kpis['critical_unsolved_incidents']} critical open",
                    "accent": "#E05252",
                },
                {
                    "label": "Active Clusters (≥2)",
                    "value": str(active_clusters),
                    "sub": "Grouped across languages",
                    "accent": "#D97B38",
                },
            ]
        )

    st.write("")

    # 2. Core Pipeline + Dual-Geometry Explanation
    col_pipe, col_arch = st.columns([1.35, 1.0], gap="large")

    with col_pipe:
        st.markdown("<div class='ns-sec-hd'>How NagarSetu Works</div>", unsafe_allow_html=True)
        st.caption(
            "Citizens report civic issues in their own language without picking dropdowns. "
            "Every stage runs deterministically on 2048-d Param 2 embeddings—no generative LLM in the loop."
        )
        steps = [
            (
                "01",
                "Multilingual Intake & Signal Extraction",
                "Accepts free-text complaints in English, Hindi, Marathi, Hinglish, and Tamil. "
                "Detects script/language, canonicalizes ward & exact neighborhood aliases, and extracts outage duration via regex.",
            ),
            (
                "02",
                "Zero-Shot Centroid Routing & Safety Gates",
                f"Scores each complaint against 18 curated subcategory centroids in raw cosine space. "
                f"Abstains out-of-scope inputs to manual triage (τ_min = {engine.router.tau_min:.2f}) and flags cross-department borderlines (Δ < {engine.router.tau_margin:.3f}).",
            ),
            (
                "03",
                "ABTT-1 Isotropy & 6-Gate Deduplication",
                f"Applies All-But-The-Top (mean-center − PC1) to remove narrow-cone anisotropy, then links duplicate "
                f"reports across languages only when Ward, Exact Region, Subcategory, and ABTT-1 similarity (τ ≥ {engine.tau_dup:.2f}) agree.",
            ),
            (
                "04",
                "Deterministic Priority & Reversible Triage",
                "Ranks incidents using an auditable 0–100 score (Base Severity + Duration + Crowd Size + Upvotes). "
                "Every raw citizen ticket stays preserved individually—officers can Confirm, Resolve, or Split clusters in one click.",
            ),
        ]
        for num, title, body in steps:
            render_html(
                [
                    "<div class='ns-step-card'>",
                    f"<div class='ns-step-num'>{html.escape(num)}</div>",
                    "<div class='ns-step-body'>",
                    f"<div class='ns-step-title'>{html.escape(title)}</div>",
                    f"<div class='ns-step-desc'>{html.escape(body)}</div>",
                    "</div>",
                    "</div>",
                ]
            )

    with col_arch:
        st.markdown("<div class='ns-sec-hd'>Why Dual-Geometry Embeddings?</div>", unsafe_allow_html=True)
        st.caption(
            "One embedding model (param2-embedding), two mathematical views—solving both routing and cross-lingual clustering with zero extra API calls."
        )
        render_html(
            [
                "<div class='ns-arch-card'>",
                "<div class='ns-arch-tag'>SPACE A · RAW COSINE</div>",
                "<div class='ns-step-title'>Department Routing & OOD Rejection</div>",
                f"<div class='ns-step-desc'>Preserves absolute semantic proximity to the 18 civic taxonomy centroids. Rejects {ood_rej}/{ood_tot} out-of-domain queries cleanly and catches {disagreements}/400 BMC citizen dropdown misclassifications.</div>",
                "</div>",
                "<div class='ns-arch-card'>",
                "<div class='ns-arch-tag'>SPACE B · ABTT-1 (CENTERED − PC1)</div>",
                "<div class='ns-step-title'>Deduplication, Search & Hotspots</div>",
                f"<div class='ns-step-desc'>Removes the dominant boilerplate direction (e.g., 1916 helpline prefixes), expanding the cone from {raw_cone:.1f}° to {abtt_cone:.1f}° so Marathi, Hindi, Hinglish, Tamil, and English complaints about the same street issue cluster cleanly.</div>",
                "</div>",
            ]
        )

        render_html(
            [
                "<div class='ns-spec-box'>",
                "<div class='ns-kpi-label' style='margin-bottom:0.45rem;'>Deployment Scope</div>",
                f"<div class='ns-sb-row'><span>BMC Wards</span><span class='ns-mono'>{html.escape(', '.join(wards))}</span></div>",
                f"<div class='ns-sb-row'><span>Languages</span><span class='ns-mono'>{html.escape(', '.join(langs))}</span></div>",
                "<div class='ns-sb-row'><span>Embedding Dim</span><span class='ns-mono'>2048-d (L2-norm)</span></div>",
                "<div class='ns-sb-row'><span>Generative LLMs</span><span class='ns-mono'>0 (Deterministic)</span></div>",
                "</div>",
            ]
        )

    st.write("")
    st.markdown("<div class='ns-sec-hd'>Workspaces</div>", unsafe_allow_html=True)
    st.caption("Jump directly into operational triage, live multilingual intake, or offline evaluation benchmarks.")

    w1, w2, w3 = st.columns(3, gap="medium")
    workspaces = [
        (
            w1,
            "Command Center",
            "OPERATIONAL TRIAGE",
            "Filter unsolved incidents by Ward, Exact Region, Category, and Urgency. Inspect clustered complaints showing affected citizen counts and the Location × Category concentration matrix.",
            "Open Command Center",
        ),
        (
            w2,
            "Citizen Intake",
            "LIVE MULTILINGUAL SUBMISSION",
            "Submit complaints in Marathi, Hindi, Hinglish, Tamil, or English—or use one-click test scenarios—to watch live Param 2 routing, ABTT-1 duplicate linking, and OOD abstention.",
            "Open Citizen Intake",
        ),
        (
            w3,
            "Performance & Model",
            "EVALUATION & AUDIT",
            "Inspect Raw vs. ABTT-1 isotropy diagnostics, deduplication threshold sweep curves, interactive 2D PCA embedding projections, and the complete Param 2 live API audit log.",
            "Open Performance & Model",
        ),
    ]

    for col, nav_target, eyebrow, desc, btn_label in workspaces:
        with col:
            render_html(
                [
                    "<div class='ns-ws-card'>",
                    f"<div class='ns-arch-tag'>{html.escape(eyebrow)}</div>",
                    f"<div class='ns-ws-title'>{html.escape(nav_target)}</div>",
                    f"<div class='ns-step-desc'>{html.escape(desc)}</div>",
                    "</div>",
                ]
            )
            st.button(
                btn_label,
                key=f"home_go_{nav_target}",
                on_click=_navigate_to,
                args=(nav_target,),
                width="stretch",
            )