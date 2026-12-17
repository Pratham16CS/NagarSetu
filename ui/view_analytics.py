from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from .components import apply_dark_plotly_layout, render_kpi_row, render_topbar
from .theme import CATEGORY_PALETTE


def render_analytics_view(engine: Any, eval_report: dict[str, Any] | None) -> None:
    render_topbar(
        title="Performance & Model Analytics",
        subtitle="Offline benchmark metrics · Raw vs. ABTT-1 isotropy geometry · 2D PCA manifold · Param 2 API audit log",
        pill_text="MODEL · param2-embedding (2048-d)",
    )

    if eval_report is not None:
        rc = eval_report["routing_curated"]
        cr = eval_report["cross_lingual_retrieval"]
        pf = eval_report["precision_first_dedup"]
        ood = eval_report["routing_ood"]
        aniso = eval_report.get("anisotropy", {})
        raw_cone = aniso.get("raw", {}).get("cone_half_angle_deg", 0.0)
        abtt_cone = aniso.get("abtt1", {}).get("cone_half_angle_deg", 0.0)

        render_kpi_row(
            [
                {
                    "label": "6-Dept Routing",
                    "value": f"{rc['accuracy']*100:.1f}%",
                    "sub": f"{rc['correct']}/{rc['total']} curated · Macro-F1 {rc['macro_f1']:.4f}",
                    "accent": "#3B82F6",
                },
                {
                    "label": "Cross-Lingual R@1",
                    "value": f"{cr['recall_at_1']*100:.1f}%",
                    "sub": f"MRR {cr['mrr']:.3f} ({cr['queries']} non-EN queries)",
                    "accent": "#10B981",
                },
                {
                    "label": "Dedup Recall @ 100% Prec",
                    "value": f"{pf['recall']*100:.1f}%",
                    "sub": f"ABTT-1 τ={pf['tau']} · TP={pf['tp']}, FP={pf['fp']}",
                    "accent": "#22C55E",
                },
                {
                    "label": "OOD Spam Rejected",
                    "value": f"{ood.get('rejected_at_tau_min', 0)}/{ood['total']}",
                    "sub": f"Max OOD {ood['max_score']:.3f} < τ_min {eval_report['current_config']['tau_min']}",
                    "accent": "#EAB308",
                },
                {
                    "label": "Isotropy Cone Angle",
                    "value": f"{abtt_cone:.1f}°",
                    "sub": f"Expanded from {raw_cone:.1f}° raw cone",
                    "accent": "#A855F7",
                },
            ]
        )
        st.write("")
    else:
        st.warning("Run `python evaluate.py` to populate `data/state/eval_report.json`.")

    t_bench, t_pca, t_audit = st.tabs(
        [
            "Geometry & Calibration Benchmarks",
            "2D Embedding Manifold (PCA)",
            "Corpus Quality & Param 2 API Audit",
        ]
    )

    with t_bench:
        if eval_report is not None:
            c_left, c_right = st.columns([1.25, 1.0], gap="large")
            with c_left:
                with st.container(border=True):
                    st.markdown(
                        "<div class='ns-sec-hd'>Raw Cosine vs. ABTT-1 Geometry Proof</div>",
                        unsafe_allow_html=True,
                    )
                    if "space_comparison" in eval_report:
                        st.dataframe(pd.DataFrame(eval_report["space_comparison"]), width="stretch", hide_index=True)

                    aniso = eval_report.get("anisotropy", {})
                    if aniso:
                        st.caption("Anisotropy diagnostics across 460 L2-normalized 2048-d vectors:")
                        a_df = pd.DataFrame(
                            [
                                {"Space": "Raw Param 2 Cosine", **aniso["raw"]},
                                {"Space": "ABTT-1 (Centered − PC1)", **aniso["abtt1"]},
                            ]
                        )
                        st.dataframe(a_df, width="stretch", hide_index=True)

            with c_right:
                with st.container(border=True):
                    st.markdown(
                        "<div class='ns-sec-hd'>ABTT-1 Threshold Calibration Curve</div>",
                        unsafe_allow_html=True,
                    )
                    sw_df = pd.DataFrame(eval_report["dedup_sweep"])
                    fig_sw = px.line(
                        sw_df,
                        x="tau",
                        y=["precision", "recall", "f1"],
                        labels={"tau": "ABTT-1 Cosine Threshold (τ_dup)", "value": "Score", "variable": "Metric"},
                        color_discrete_map={"precision": "#4CA771", "recall": "#5B8DEF", "f1": "#D97B38"},
                    )
                    fig_sw.add_vline(
                        x=engine.tau_dup,
                        line_dash="dash",
                        line_color="#F8FAFC",
                        annotation_text=f"Active τ={engine.tau_dup:.2f}",
                    )
                    apply_dark_plotly_layout(fig_sw, height=340, show_legend=True)
                    fig_sw.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=""))
                    st.plotly_chart(fig_sw, width="stretch")

    with t_pca:
        with st.container(border=True):
            h1, h2 = st.columns([1.3, 1.7])
            with h1:
                st.markdown("<div class='ns-sec-hd'>2D Param 2 Embedding Space (PCA)</div>", unsafe_allow_html=True)
            with h2:
                space_view = st.radio(
                    "Vector Space",
                    [
                        "ABTT-1 Corrected (Mean-Centered − PC1)",
                        "Raw Param 2 Cosine (Shows 1916 Helpline Islands)",
                    ],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="ana_pca_toggle",
                )

            use_abtt = space_view.startswith("ABTT-1")
            tids = [t["ticket_id"] for t in engine.tickets]
            ticket_mat = np.vstack(
                [(engine.abtt_vec_map[tid] if use_abtt else engine.ticket_vec_map[tid]) for tid in tids]
            ).astype(np.float32)

            raw_centroids = engine.router._matrix
            centroid_mat = (
                engine.abtt.transform(raw_centroids) if (use_abtt and raw_centroids is not None) else raw_centroids
            )
            combined = np.vstack([ticket_mat, centroid_mat]) if centroid_mat is not None else ticket_mat
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(combined)
            ev = pca.explained_variance_ratio_ * 100.0
            t_coords = coords[: len(tids)]

            plot_df = pd.DataFrame(
                {
                    "PC1": t_coords[:, 0],
                    "PC2": t_coords[:, 1],
                    "Category": [t["category"] for t in engine.tickets],
                    "Subcategory": [t["subcategory"] for t in engine.tickets],
                    "Language": [t["detected_language"] for t in engine.tickets],
                    "Ward": [t["ward"] for t in engine.tickets],
                    "Region": [t.get("region", "Unspecified") for t in engine.tickets],
                    "Status": [t.get("status", "Open") for t in engine.tickets],
                    "Text": [t["raw_text"][:130] for t in engine.tickets],
                }
            )
            fig_pca = px.scatter(
                plot_df,
                x="PC1",
                y="PC2",
                color="Category",
                color_discrete_map=CATEGORY_PALETTE,
                symbol="Language",
                hover_data=["Ward", "Region", "Status", "Subcategory", "Text"],
                opacity=0.84,
                labels={"PC1": f"PC1 ({ev[0]:.1f}% var)", "PC2": f"PC2 ({ev[1]:.1f}% var)"},
            )
            if centroid_mat is not None:
                c_coords = coords[len(tids) :]
                fig_pca.add_trace(
                    go.Scatter(
                        x=c_coords[:, 0],
                        y=c_coords[:, 1],
                        mode="markers",
                        name="Taxonomy Centroids (18)",
                        marker=dict(symbol="star", size=14, color="#F8FAFC", line=dict(color="#090D16", width=1.2)),
                        text=[f"{c.category} / {c.subcategory}" for c in engine.router.centroids],
                        hovertemplate="<b>Centroid:</b> %{text}<extra></extra>",
                    )
                )
            apply_dark_plotly_layout(fig_pca, height=500, show_legend=True)
            st.plotly_chart(fig_pca, width="stretch")

    with t_audit:
        c1, c2 = st.columns([1.0, 1.35], gap="large")
        with c1:
            with st.container(border=True):
                st.markdown("<div class='ns-sec-hd'>Multilingual Corpus Breakdown</div>", unsafe_allow_html=True)
                kpis = engine.get_kpis()
                lang_df = pd.DataFrame([{"Language": k, "Reports": v} for k, v in kpis["by_language"].items()])
                fig_l = px.bar(lang_df, x="Language", y="Reports", text="Reports", color_discrete_sequence=["#3B82F6"])
                apply_dark_plotly_layout(fig_l, height=250, show_legend=False)
                fig_l.update_layout(xaxis={"title": ""}, yaxis={"title": "Reports"})
                fig_l.update_traces(textposition="outside")
                st.plotly_chart(fig_l, width="stretch")

        with c2:
            with st.container(border=True):
                if eval_report is not None:
                    cnt = eval_report["bmc_dropdown_disagreements_count"]
                    st.markdown(
                        f"<div class='ns-sec-hd'>BMC Citizen Dropdown vs. Semantic Corrections ({cnt} / 400)</div>",
                        unsafe_allow_html=True,
                    )
                    dis_df = pd.DataFrame(eval_report["bmc_dropdown_disagreements_sample"])
                    if not dis_df.empty:
                        st.dataframe(
                            dis_df[["ticket_id", "region", "reported_dropdown", "predicted_category", "predicted_subcategory", "text"]],
                            width="stretch",
                            hide_index=True,
                            height=250,
                        )

        with st.container(border=True):
            st.markdown("<div class='ns-sec-hd'>Live Param 2 Embedding API Audit Log</div>", unsafe_allow_html=True)
            audit_entries = engine.embedder.read_audit_log(limit=100)
            if audit_entries:
                a_df = pd.DataFrame(audit_entries)
                st.caption(
                    f"100% `param2-embedding` · **{int(a_df['live_api_batches'].sum())} live API batches** · "
                    f"**{int(a_df['cache_hits'].sum())} SQLite cache hits** · "
                    f"**{float(a_df['latency_ms'].sum())/1000:.2f} s** total live latency."
                )
                st.dataframe(a_df, width="stretch", hide_index=True)
            else:
                st.info("No audit log entries recorded yet.")