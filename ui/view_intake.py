from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from .components import apply_dark_plotly_layout, badge_html, render_html, render_topbar
from .theme import CATEGORY_PALETTE

DEMO_COMPLAINTS = [
    {
        "label": "MR · No water (Parel)",
        "ward": "F/S",
        "region": "Parel",
        "text": "आमच्या भागात ४ दिवसांपासून नळाला पाणी येत नाही, खूप त्रास होत आहे.",
    },
    {
        "label": "HI · Garbage (Andheri W)",
        "ward": "K/W",
        "region": "Andheri West",
        "text": "अंधेरी वेस्ट गली में 5 दिन से कचरा नहीं उठाया गया है, बहुत बदबू आ रही है।",
    },
    {
        "label": "HI · Power cut (Versova)",
        "ward": "K/W",
        "region": "Versova",
        "text": "वर्सोवा में रोज़ शाम को फीडर बॉक्स ट्रिप होने से बिजली चली जाती है।",
    },
    {
        "label": "HI-EN · Water + Road",
        "ward": "L",
        "region": "Kurla West",
        "text": "Kurla West main road pe paani bhar gaya hai aur bade gaddhe ke karan bike fisal rahi hai.",
    },
    {
        "label": "EN · Open manhole (Sion)",
        "ward": "F/N",
        "region": "Sion",
        "text": "Open manhole with broken cover right outside municipal school gate in Sion for 2 days, very dangerous.",
    },
    {
        "label": "OOD · Spam check",
        "ward": "F/S",
        "region": "Dadar East",
        "text": "Who scored the fastest century in yesterday's cricket match between India and Australia?",
    },
]


def _apply_demo(demo: dict[str, str]) -> None:
    st.session_state["intake_ward"] = demo["ward"]
    st.session_state["intake_region_choice"] = demo["region"]
    st.session_state["intake_custom_region"] = ""
    st.session_state["intake_text"] = demo["text"]


def render_intake_view(engine: Any, enforce_window: bool) -> None:
    if "intake_text" not in st.session_state:
        st.session_state["intake_text"] = ""
    if "intake_ward" not in st.session_state:
        st.session_state["intake_ward"] = "K/W"
    if "intake_region_choice" not in st.session_state:
        st.session_state["intake_region_choice"] = "Versova"
    if "intake_custom_region" not in st.session_state:
        st.session_state["intake_custom_region"] = ""

    render_topbar(
        title="Citizen Grievance Intake",
        subtitle="Submit naturally in English, हिंदी, मराठी, Hinglish, or தமிழ் — routed & deduplicated live via Param 2.",
        pill_text="LIVE TRIAGE · ZERO LLM",
    )

    st.caption("Quick test scenarios:")
    pill_cols = st.columns(len(DEMO_COMPLAINTS))
    for col, demo in zip(pill_cols, DEMO_COMPLAINTS):
        with col:
            st.button(
                demo["label"],
                key=f"demo_{demo['label']}",
                on_click=_apply_demo,
                args=(demo,),
                width="stretch",
            )

    ward_options = sorted({t["ward"] for t in engine.tickets} | {"F/S", "F/N", "K/W", "L"})
    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        with c1:
            ward = st.selectbox("BMC Ward", options=ward_options, key="intake_ward")
        with c2:
            ward_regions = engine.get_regions_for_ward(ward)
            region_choices = ward_regions + ["Other / Custom"]
            if st.session_state["intake_region_choice"] not in region_choices:
                st.session_state["intake_region_choice"] = region_choices[0]
            region_choice = st.selectbox("Exact Region / Locality", options=region_choices, key="intake_region_choice")

        custom_region = ""
        if region_choice == "Other / Custom":
            custom_region = st.text_input(
                "Enter exact locality",
                key="intake_custom_region",
                placeholder="e.g., Versova, Parel, Hindmata, Lokhandwala",
            )
        selected_region = custom_region.strip() if region_choice == "Other / Custom" else region_choice

        raw_text = st.text_area(
            "Complaint description",
            key="intake_text",
            height=105,
            placeholder="उदा. आमच्या परिसरात तीन दिवसांपासून पाणी येत नाही...",
        )
        b_col, _ = st.columns([1.2, 3])
        with b_col:
            submitted = st.button("Analyze & Route Complaint", type="primary", width="stretch")

    if submitted:
        if not raw_text.strip():
            st.warning("Enter a complaint description or choose a quick scenario above.")
        else:
            with st.spinner("Embedding via Param 2 · Routing (Raw) · 6-Gate Deduplication (ABTT-1)..."):
                result = engine.ingest_ticket(
                    raw_text=raw_text.strip(),
                    ward=ward,
                    locality=selected_region,
                    enforce_time_window=enforce_window,
                    persist=True,
                )
            st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        t = res["ticket"]
        inc = res["incident"]

        st.write("")
        if t["abstained"]:
            st.warning(
                f"Abstained → Central Manual Triage Desk · Top raw centroid similarity `{t['routing_confidence']:.3f}` "
                f"< floor `{engine.router.tau_min:.2f}`."
            )
        elif res["action"] == "linked_duplicate":
            st.success(
                f"Linked to Existing Cluster `{inc['incident_id']}` · ABTT-1 similarity `{res['duplicate_similarity']:.3f}` "
                f"≥ `{engine.tau_dup:.2f}` · Ward `{inc['ward']}` ({inc['region']}) · "
                f"**{inc['citizens_affected']} citizens affected**"
            )
        else:
            st.info(
                f"Opened New Incident `{inc['incident_id']}` in Ward `{t['ward']}` ({t['region']}) · "
                f"Max ABTT-1 similarity `{res['duplicate_similarity']:.3f}` < `{engine.tau_dup:.2f}`."
            )

        left, right = st.columns([1.25, 1.0], gap="large")
        with left:
            with st.container(border=True):
                prio_txt = f"{inc['priority_level']} · {inc['priority_score']}/100"
                render_html(
                    [
                        "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;'>",
                        f"<span class='ns-sec-hd ns-mono'>Case Receipt · {html.escape(t['ticket_id'])}</span>",
                        badge_html(prio_txt, inc["priority_level"]),
                        "</div>",
                    ]
                )
                st.markdown(
                    f"""
| Field | Value | Signal |
| :--- | :--- | :--- |
| **Category / Subcategory** | {t['category']} → **{t['subcategory']}** | Raw Centroid Router |
| **Department** | {t['department']} | Deterministic Lookup |
| **Confidence / Margin (Δ)** | `{t['routing_confidence']:.3f}` / `{t['routing_margin']:.3f}` | Cosine + Margin Gate |
| **Multi-Dept Flag** | {"Also notify " + str(t.get("secondary_department")) if t["multi_department_flag"] else "No"} | Δ < {engine.router.tau_margin:.3f} |
| **Ward · Exact Region** | Ward `{t['ward']}` · **{t['region']}** | Canonical Alias |
| **Script / Language** | {t['detected_script']} ({t['detected_language']}) | Unicode Heuristic |
| **Duration Extracted** | {f"{t['extracted_duration_days']} days (`{t['duration_match']}`)" if t['extracted_duration_days'] else "Not specified"} | Multilingual Regex |
"""
                )
                st.caption("Priority Breakdown: " + json.dumps(inc.get("priority_breakdown", {})))

        with right:
            with st.container(border=True):
                st.markdown("<div class='ns-sec-hd'>Top-3 Subcategory Centroid Similarities</div>", unsafe_allow_html=True)
                tm_df = pd.DataFrame(t["top_matches"])
                fig_tm = px.bar(
                    tm_df,
                    x="score",
                    y="subcategory",
                    orientation="h",
                    color="category",
                    color_discrete_map=CATEGORY_PALETTE,
                    text="score",
                    range_x=[0, 1.05],
                )
                apply_dark_plotly_layout(fig_tm, height=220, show_legend=False)
                fig_tm.update_layout(yaxis={"title": ""}, xaxis={"title": "Raw Cosine Similarity"})
                fig_tm.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                st.plotly_chart(fig_tm, width="stretch")

                if res["action"] == "linked_duplicate":
                    med = engine.ticket_by_id.get(inc["medoid_ticket_id"])
                    if med and med["ticket_id"] != t["ticket_id"]:
                        st.markdown("<div class='ns-sec-hd'>Linked Cluster Medoid</div>", unsafe_allow_html=True)
                        render_html(
                            [
                                "<div class='ns-quote'>",
                                f"<div class='ns-muted' style='margin-bottom:0.2rem;'>{html.escape(med['ticket_id'])} · {html.escape(med['detected_language'])} · Ward {html.escape(med['ward'])} ({html.escape(med['region'])})</div>",
                                html.escape(med["raw_text"]),
                                "</div>",
                            ]
                        )