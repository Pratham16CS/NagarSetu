from __future__ import annotations

import html
from collections import Counter, defaultdict
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from .components import (
    apply_dark_plotly_layout,
    badge_html,
    lang_chips_html,
    neutral_badge_html,
    render_cluster_impact_row,
    render_html,
    render_kpi_row,
    render_region_category_rollup_row,
    render_topbar,
)
from .theme import PRIORITY_STYLE

PRIO_TAG = {
    "Critical": "● Critical",
    "High": "● High",
    "Medium": "● Medium",
    "Low": "● Low",
}


def _render_incident_inspector(engine: Any, inc: dict[str, Any]) -> None:
    """Right-hand detail inspector for the currently selected incident."""
    level = inc.get("priority_level", "Low")
    score = inc.get("priority_score", 0)
    p_hex = PRIORITY_STYLE.get(level, PRIORITY_STYLE["Low"])["hex"]
    region = inc.get("region") or inc.get("locality") or "Unspecified"
    med = engine.ticket_by_id.get(inc["medoid_ticket_id"], {})
    med_text = " ".join(str(med.get("raw_text", "")).split())
    med_lang = med.get("detected_language", "Unknown")

    unsolved = int(inc.get("unsolved_count", 0))
    affected = int(inc.get("citizens_affected", 1))
    status_tag = (
        neutral_badge_html(f"{unsolved} Unsolved", "red")
        if unsolved > 0
        else neutral_badge_html("Resolved", "green")
    )
    verified_tag = neutral_badge_html("Operator Verified", "blue") if inc.get("operator_verified") else ""
    prio_label = f"{level} · {score}/100"

    pb = inc.get("priority_breakdown", {})
    base_pts = pb.get("base_severity", 0)
    dur_pts = pb.get("duration_bonus", 0)
    crowd_pts = pb.get("crowd_bonus", 0)
    up_pts = pb.get("upvote_bonus", 0)

    render_html(
        [
            f"<div class='ns-inspector' style='border-left-color:{p_hex};'>",
            "<div style='display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;'>",
            f"<span class='ns-cluster-loc'>Ward {html.escape(inc['ward'])} · {html.escape(region)}</span>",
            f"<span class='ns-mono ns-muted'>{html.escape(inc['incident_id'])}</span>",
            "</div>",
            f"<div class='ns-cluster-title' style='margin-top:0.35rem;'>{html.escape(inc['category'])} → {html.escape(inc['subcategory'])}</div>",
            f"<div style='margin:0.3rem 0 0.5rem 0;'>{badge_html(prio_label, level)}{status_tag}{verified_tag}</div>",
            f"<div class='ns-muted'>{html.escape(inc['department'])} · {html.escape(inc['created_at'])} → {html.escape(inc['last_reported_at'])}</div>",
            "<div class='ns-impact-strip'>",
            f"<div><span class='ns-impact-num'>{affected}</span> <span class='ns-muted'>Citizens Affected</span></div>",
            f"<div>{lang_chips_html(inc.get('language_breakdown', {}))}</div>",
            "</div>",
            f"<div class='ns-quote'><div class='ns-muted' style='margin-bottom:0.2rem;'>Representative Medoid · {html.escape(med_lang)}</div>{html.escape(med_text)}</div>",
            "<div class='ns-score-grid'>",
            f"<div class='ns-score-cell'><div class='ns-score-cell-k'>Base</div><div class='ns-score-cell-v'>{base_pts}</div></div>",
            f"<div class='ns-score-cell'><div class='ns-score-cell-k'>Duration</div><div class='ns-score-cell-v'>+{dur_pts}</div></div>",
            f"<div class='ns-score-cell'><div class='ns-score-cell-k'>Crowd</div><div class='ns-score-cell-v'>+{crowd_pts}</div></div>",
            f"<div class='ns-score-cell'><div class='ns-score-cell-k'>Upvotes</div><div class='ns-score-cell-v'>+{up_pts}</div></div>",
            "</div>",
            "</div>",
        ]
    )

    a1, a2 = st.columns(2)
    with a1:
        if not inc.get("operator_verified"):
            if st.button("Confirm Cluster", key=f"insp_confirm_{inc['incident_id']}", width="stretch"):
                engine.confirm_incident(inc["incident_id"])
                st.rerun()
        else:
            st.button("Cluster Verified", key=f"insp_ver_{inc['incident_id']}", disabled=True, width="stretch")
    with a2:
        if unsolved > 0:
            if st.button("Mark Resolved", key=f"insp_resolve_{inc['incident_id']}", type="primary", width="stretch"):
                engine.mark_incident_resolved(inc["incident_id"])
                st.rerun()
        else:
            st.button("Resolved", key=f"insp_res_done_{inc['incident_id']}", disabled=True, width="stretch")

    st.markdown(
        f"<div class='ns-sec-hd' style='margin-top:0.65rem;'>Linked Citizen Reports ({len(inc['linked_ticket_ids'])})</div>",
        unsafe_allow_html=True,
    )
    for tid in inc["linked_ticket_ids"][:15]:
        mt = engine.ticket_by_id.get(tid)
        if not mt:
            continue
        with st.container(border=True):
            c_txt, c_act = st.columns([4.4, 1.0])
            with c_txt:
                sim_note = (
                    f"ABTT-1 {mt['duplicate_similarity']:.3f}"
                    if mt.get("is_duplicate_link")
                    else "Cluster Anchor"
                )
                st.markdown(f"**`{tid}`** · `{mt['detected_language']}` · `{mt['status']}` · *{sim_note}*")
                st.caption(mt["raw_text"])
            with c_act:
                if len(inc["linked_ticket_ids"]) > 1:
                    if st.button("Split", key=f"insp_split_{inc['incident_id']}_{tid}", width="stretch"):
                        engine.split_ticket_from_incident(tid)
                        st.rerun()


def _render_triage_tab(engine: Any, filtered: list[dict[str, Any]]) -> None:
    if not filtered:
        st.info("No incidents match the active filters.")
        return

    tbl_rows = []
    for inc in filtered:
        langs = ", ".join(f"{k[:2].upper()}×{v}" for k, v in inc.get("language_breakdown", {}).items())
        tbl_rows.append(
            {
                "Urgency": PRIO_TAG.get(inc["priority_level"], inc["priority_level"]),
                "Score": int(inc["priority_score"]),
                "Location": f"{inc['ward']} · {inc.get('region', 'Unspecified')}",
                "Issue": f"{inc['category']} — {inc['subcategory']}",
                "Affected": int(inc["citizens_affected"]),
                "Unsolved": int(inc.get("unsolved_count", 0)),
                "Languages": langs,
                "Updated": inc["last_reported_at"],
                "ID": inc["incident_id"],
            }
        )
    df = pd.DataFrame(tbl_rows)

    col_list, col_detail = st.columns([1.45, 1.0], gap="large")
    with col_list:
        st.markdown(f"<div class='ns-sec-hd'>Prioritized Incident Queue ({len(filtered)})</div>", unsafe_allow_html=True)
        st.caption("Click any row to inspect its representative medoid, linked multilingual reports, and actions.")
        selection = st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            height=580,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Urgency": st.column_config.TextColumn("Urgency", width="small"),
                "Score": st.column_config.ProgressColumn("Priority", min_value=0, max_value=100, format="%d"),
                "Location": st.column_config.TextColumn("Ward · Region", width="medium"),
                "Issue": st.column_config.TextColumn("Category & Subcategory", width="large"),
                "Affected": st.column_config.NumberColumn("Affected", format="%d"),
                "Unsolved": st.column_config.NumberColumn("Open", format="%d"),
                "Languages": st.column_config.TextColumn("Langs", width="small"),
                "Updated": st.column_config.TextColumn("Date", width="small"),
                "ID": st.column_config.TextColumn("Incident ID", width="small"),
            },
        )
        selected_rows = selection.selection.rows if selection and hasattr(selection, "selection") else []
        chosen_idx = selected_rows[0] if selected_rows else 0
        chosen_inc = filtered[min(chosen_idx, len(filtered) - 1)]

    with col_detail:
        st.markdown("<div class='ns-sec-hd'>Case Inspector</div>", unsafe_allow_html=True)
        _render_incident_inspector(engine, chosen_inc)


def _render_clustered_impact_tab(engine: Any, filtered: list[dict[str, Any]]) -> None:
    heat_rows = [
        {
            "Location": f"{i['ward']} · {i.get('region', 'Unspecified')}",
            "Category": i["category"],
            "Citizens": int(i["citizens_affected"]),
            "Unsolved": int(i.get("unsolved_count", 0)),
        }
        for i in filtered
    ]
    if heat_rows:
        h_df = pd.DataFrame(heat_rows)
        metric_col = "Unsolved" if h_df["Unsolved"].sum() > 0 else "Citizens"
        piv = h_df.pivot_table(index="Location", columns="Category", values=metric_col, aggfunc="sum", fill_value=0)
        piv["_tot"] = piv.sum(axis=1)
        piv = piv.sort_values("_tot", ascending=False).drop(columns=["_tot"]).head(12)

        with st.container(border=True):
            st.markdown(
                f"<div class='ns-sec-hd'>Location × Category Concentration Matrix ({metric_col} Citizen Reports)</div>",
                unsafe_allow_html=True,
            )
            st.caption("Spotting surges by neighborhood and department at a glance.")
            fig_hm = px.imshow(
                piv,
                text_auto=True,
                aspect="auto",
                color_continuous_scale=[[0.0, "#121316"], [0.3, "#2A3242"], [0.7, "#C26D3A"], [1.0, "#E05252"]],
                labels=dict(x="Category", y="Ward · Exact Region", color=metric_col),
            )
            apply_dark_plotly_layout(fig_hm, height=max(260, 34 * len(piv) + 90), show_legend=False)
            fig_hm.update_xaxes(side="top", tickangle=-15)
            fig_hm.update_traces(textfont=dict(size=12, color="#F8FAFC"))
            st.plotly_chart(fig_hm, width="stretch")

    st.write("")
    hdr_l, hdr_r = st.columns([1.4, 1.4])
    with hdr_l:
        st.markdown("<div class='ns-sec-hd'>Clustered Complaints Representing Affected Citizens</div>", unsafe_allow_html=True)
    with hdr_r:
        view_mode = st.radio(
            "Cluster Grouping",
            ["Merged Multi-Citizen Incidents (≥2 Reports)", "Location × Category Rollup"],
            horizontal=True,
            label_visibility="collapsed",
            key="cmd_cluster_mode",
        )

    if view_mode.startswith("Merged"):
        multi = [i for i in filtered if i["citizens_affected"] >= 2]
        st.caption(
            f"Showing {len(multi)} deduplicated clusters where one representative complaint stands for multiple affected citizens."
        )
        if not multi:
            st.info("No multi-citizen clusters (≥2 reports) match the active filters.")
            return

        for inc in multi[:20]:
            med = engine.ticket_by_id.get(inc["medoid_ticket_id"])
            render_cluster_impact_row(inc, med)
            with st.expander(f"Inspect all {inc['citizens_affected']} linked reports & actions · {inc['incident_id']}"):
                b1, b2, _ = st.columns([1.1, 1.1, 3.0])
                with b1:
                    if not inc.get("operator_verified"):
                        if st.button("Confirm Cluster", key=f"cl_conf_{inc['incident_id']}", width="stretch"):
                            engine.confirm_incident(inc["incident_id"])
                            st.rerun()
                with b2:
                    if inc.get("unsolved_count", 0) > 0:
                        if st.button("Mark Resolved", key=f"cl_res_{inc['incident_id']}", type="primary", width="stretch"):
                            engine.mark_incident_resolved(inc["incident_id"])
                            st.rerun()
                for tid in inc["linked_ticket_ids"]:
                    mt = engine.ticket_by_id.get(tid)
                    if not mt:
                        continue
                    tc1, tc2 = st.columns([5.2, 0.9])
                    with tc1:
                        sim_txt = f"ABTT-1 `{mt['duplicate_similarity']:.3f}`" if mt.get("is_duplicate_link") else "anchor"
                        st.markdown(
                            f"- **`{tid}`** `{mt['detected_language']}` · `{mt['status']}` · {sim_txt} — {mt['raw_text']}"
                        )
                    with tc2:
                        if len(inc["linked_ticket_ids"]) > 1:
                            if st.button("Split", key=f"cl_spl_{inc['incident_id']}_{tid}", width="stretch"):
                                engine.split_ticket_from_incident(tid)
                                st.rerun()
    else:
        grouped: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
            lambda: {
                "incidents": 0,
                "citizens": 0,
                "unsolved": 0,
                "max_score": 0,
                "langs": Counter(),
                "subcats": Counter(),
                "inc_list": [],
            }
        )
        for inc in filtered:
            key = (inc["ward"], inc.get("region", "Unspecified"), inc["category"])
            g = grouped[key]
            g["incidents"] += 1
            g["citizens"] += int(inc["citizens_affected"])
            g["unsolved"] += int(inc.get("unsolved_count", 0))
            g["max_score"] = max(g["max_score"], int(inc["priority_score"]))
            g["subcats"][inc["subcategory"]] += int(inc["citizens_affected"])
            g["inc_list"].append(inc)
            for lg, cnt in inc.get("language_breakdown", {}).items():
                g["langs"][lg] += cnt

        ranked = sorted(
            grouped.items(),
            key=lambda kv: (kv[1]["citizens"], kv[1]["unsolved"], kv[1]["max_score"]),
            reverse=True,
        )
        st.caption(
            f"Showing {len(ranked)} active (Ward · Exact Region × Category) operational clusters sorted by citizens affected."
        )
        for (ward, reg, cat), g in ranked[:18]:
            top_inc = sorted(g["inc_list"], key=lambda x: (x["priority_score"], x["citizens_affected"]), reverse=True)[0]
            med = engine.ticket_by_id.get(top_inc["medoid_ticket_id"], {})
            raw_med = " ".join(str(med.get("raw_text", "")).split())
            top_medoid = (raw_med[:165] + "…") if len(raw_med) > 165 else raw_med
            sub_str = ", ".join(f"{s} ({c})" for s, c in g["subcats"].most_common(2))
            render_region_category_rollup_row(
                {
                    "ward": ward,
                    "region": reg,
                    "category": cat,
                    "incidents": g["incidents"],
                    "citizens": g["citizens"],
                    "unsolved": g["unsolved"],
                    "max_score": g["max_score"],
                    "langs": dict(g["langs"]),
                    "subcategories_str": sub_str,
                    "top_medoid": top_medoid,
                }
            )
            with st.expander(f"View {g['incidents']} underlying incidents in {ward} · {reg} ({cat})"):
                for inc in sorted(g["inc_list"], key=lambda x: x["priority_score"], reverse=True):
                    st.markdown(
                        f"- **`{inc['incident_id']}`** · {inc['priority_level']} ({inc['priority_score']}) · "
                        f"**{inc['subcategory']}** · `{inc['citizens_affected']}` citizens (`{inc.get('unsolved_count', 0)}` unsolved)"
                    )


def _render_search_hotspots_tab(engine: Any, q_ward: str, q_region: str, q_cat: str) -> None:
    left_s, right_h = st.columns([1.45, 1.0], gap="large")
    with left_s:
        st.markdown("<div class='ns-sec-hd'>Cross-Lingual Semantic Search (ABTT-1 Space)</div>", unsafe_allow_html=True)
        st.caption("Query in English, Hindi, Marathi, Hinglish, or Tamil — retrieves matching reports across all scripts.")
        s1, s2 = st.columns([3.2, 1.1])
        with s1:
            search_q = st.text_input(
                "Semantic query",
                placeholder="e.g., open manhole near school, evening power cut Versova, dirty drinking water",
                label_visibility="collapsed",
                key="cmd_sem_q",
            )
        with s2:
            unsolved_only = st.checkbox("Unsolved only", value=True, key="cmd_sem_unsolved")

        if search_q.strip():
            hits = engine.semantic_search(
                search_q.strip(),
                top_k=10,
                ward=q_ward,
                region=q_region,
                category=q_cat,
                unsolved_only=unsolved_only,
                min_score=0.20,
            )
            if not hits:
                st.info("No matching complaints above ABTT-1 similarity 0.20 in this scope.")
            else:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "ABTT-1": h["search_score"],
                                "Status": h["status"],
                                "Ticket": h["ticket_id"],
                                "Location": f"{h['ward']} · {h['region']}",
                                "Language": h["detected_language"],
                                "Subcategory": h["subcategory"],
                                "Complaint": h["raw_text"],
                            }
                            for h in hits
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    height=420,
                )
        else:
            st.info("Type a complaint phrase above to search across all 5 languages in real time.")

    with right_h:
        with st.container(border=True):
            st.markdown("<div class='ns-sec-hd'>Emergent Cross-Incident Hotspots (Zero-LLM)</div>", unsafe_allow_html=True)
            dist_thresh = st.slider("ABTT-1 Cosine Distance Threshold", 0.25, 0.75, 0.55, 0.05, key="cmd_hs_dist")
            hotspots = engine.get_hotspots(distance_threshold=dist_thresh, min_incidents=2, unsolved_only=True)
            st.caption(f"{len(hotspots)} active hotspot themes discovered via AgglomerativeClustering + exact medoids.")
            for hs in hotspots[:5]:
                med_t = engine.ticket_by_id.get(hs["medoid_ticket_id"], {})
                with st.container(border=True):
                    st.markdown(f"**{hs['hotspot_id']} · {hs['dominant_category']}**")
                    st.caption(f"{hs['incident_count']} incidents · {hs['total_citizens_affected']} citizens affected")
                    if med_t:
                        st.markdown(f"*{med_t.get('detected_language')}:* {med_t.get('raw_text', '')[:160]}")


def render_command_view(engine: Any) -> None:
    kpis = engine.get_kpis()
    multi_active = [
        i for i in engine.incidents if i["citizens_affected"] >= 2 and i.get("unsolved_count", 0) > 0
    ]

    render_topbar(
        title="Officer Command Center",
        subtitle="Municipal grievance triage · Region × Category clustered impact · Zero-LLM multilingual intelligence",
        pill_text=f"ACTIVE BACKLOG · {kpis['unsolved_incidents']} INCIDENTS",
    )

    render_kpi_row(
        [
            {
                "label": "Unsolved Incidents",
                "value": str(kpis["unsolved_incidents"]),
                "sub": f"{kpis['unsolved_tickets']} raw reports · {kpis['critical_unsolved_incidents']} critical open",
                "accent": "#E05252",
            },
            {
                "label": "Active Clustered Alerts",
                "value": str(len(multi_active)),
                "sub": f"{sum(i['citizens_affected'] for i in multi_active)} citizens grouped (≥2 reports)",
                "accent": "#D97B38",
            },
            {
                "label": "Duplicate Noise Cut",
                "value": f"{kpis['noise_reduced_pct']}%",
                "sub": f"{kpis['duplicate_links']} linked · {kpis['unique_incidents']}/{kpis['total_raw_tickets']} unique",
                
            },
            {
                "label": "Multi-Dept / Abstained",
                "value": f"{kpis['multi_dept_flagged']} / {kpis['abstained_manual_triage']}",
                "sub": "Borderline handoffs & manual desk",
                "accent": "#C9A23F",
            },
        ]
    )

    st.write("")

    f1, f2, f3, f4, f5 = st.columns([0.85, 1.25, 1.25, 1.05, 1.25])
    with f1:
        q_ward = st.selectbox("Ward", ["All"] + sorted({i["ward"] for i in engine.incidents}), key="cmd_ward")
    with f2:
        reg_opts = ["All"] + engine.get_regions_for_ward(q_ward)
        if st.session_state.get("cmd_region") not in reg_opts:
            st.session_state["cmd_region"] = "All"
        q_region = st.selectbox("Exact Region", reg_opts, key="cmd_region")
    with f3:
        q_cat = st.selectbox("Category", ["All"] + sorted({i["category"] for i in engine.incidents}), key="cmd_cat")
    with f4:
        q_status = st.selectbox("Status", ["Unsolved Only", "All", "Resolved / Closed"], index=0, key="cmd_status")
    with f5:
        all_dates = [pd.to_datetime(i["last_reported_at"]).date() for i in engine.incidents]
        min_d, max_d = min(all_dates), max(all_dates)
        date_range = st.date_input("Period", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="cmd_dates")

    p_col, t_col = st.columns([2.6, 1.0])
    with p_col:
        q_priorities = st.multiselect(
            "Urgency Filter",
            options=["Critical", "High", "Medium", "Low"],
            default=["Critical", "High", "Medium", "Low"],
            key="cmd_prio",
        )
    with t_col:
        st.write("")
        only_clustered = st.toggle("Show multi-citizen clusters only (≥2)", value=False, key="cmd_only_clust")

    start_d, end_d = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (min_d, max_d)

    filtered = [
        i for i in engine.incidents
        if (q_ward == "All" or i["ward"] == q_ward)
        and (q_region == "All" or i.get("region", "Unspecified") == q_region)
        and (q_cat == "All" or i["category"] == q_cat)
        and (
            q_status == "All"
            or (q_status == "Unsolved Only" and i.get("unsolved_count", 0) > 0)
            or (q_status == "Resolved / Closed" and i.get("unsolved_count", 0) == 0)
        )
        and (i.get("priority_level") in q_priorities)
        and (start_d <= pd.to_datetime(i["last_reported_at"]).date() <= end_d)
        and (not only_clustered or i["citizens_affected"] >= 2)
    ]
    filtered.sort(
        key=lambda x: (x.get("unsolved_count", 0) > 0, x["priority_score"], x["citizens_affected"]),
        reverse=True,
    )

    tab_queue, tab_clusters, tab_search = st.tabs(
        [
            f"Incident Triage Queue ({len(filtered)})",
            f"Clustered Impact · Location × Category ({sum(1 for i in filtered if i['citizens_affected'] >= 2)})",
            "Cross-Lingual Search & Hotspots",
        ]
    )

    with tab_queue:
        _render_triage_tab(engine, filtered)

    with tab_clusters:
        _render_clustered_impact_tab(engine, filtered)

    with tab_search:
        _render_search_hotspots_tab(engine, q_ward, q_region, q_cat)