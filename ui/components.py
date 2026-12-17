from __future__ import annotations

import html
from typing import Any

import streamlit as st

from .theme import PRIORITY_STYLE


def render_html(parts: list[str] | str) -> None:
    """Emit guaranteed single-line HTML so Streamlit Markdown never misparses blocks as code."""
    raw = "".join(parts) if isinstance(parts, list) else parts
    one_line = " ".join(line.strip() for line in raw.splitlines() if line.strip())
    st.markdown(one_line, unsafe_allow_html=True)


def badge_html(label: str, level: str = "Low") -> str:
    st_cfg = PRIORITY_STYLE.get(level, PRIORITY_STYLE["Low"])
    return (
        f"<span class='ns-badge' style='background:{st_cfg['bg']};"
        f"color:{st_cfg['text']};border-color:{st_cfg['border']};'>"
        f"{html.escape(label)}</span>"
    )


def neutral_badge_html(label: str, tint: str = "slate") -> str:
    presets = {
        "blue": ("rgba(91,141,239,0.12)", "#8AB0F5", "rgba(91,141,239,0.30)"),
        "slate": ("rgba(160,166,178,0.10)", "#B8BEC9", "rgba(160,166,178,0.22)"),
        "green": ("rgba(76,167,113,0.12)", "#5EBD84", "rgba(76,167,113,0.30)"),
        "red": ("rgba(224,82,82,0.12)", "#EB6A6A", "rgba(224,82,82,0.30)"),
    }
    bg, fg, bd = presets.get(tint, presets["slate"])
    return (
        f"<span class='ns-badge' style='background:{bg};color:{fg};border-color:{bd};'>"
        f"{html.escape(label)}</span>"
    )


def lang_chips_html(lang_breakdown: dict[str, int]) -> str:
    return "".join(
        f"<span class='ns-chip'>{html.escape(str(lang))} ×{cnt}</span>"
        for lang, cnt in lang_breakdown.items()
    )


def render_topbar(title: str, subtitle: str, pill_text: str, dot_color: str = "#5B8DEF") -> None:
    render_html(
        [
            "<div class='ns-topbar'>",
            "<div>",
            f"<div class='ns-topbar-title'>{html.escape(title)}</div>",
            f"<div class='ns-topbar-sub'>{html.escape(subtitle)}</div>",
            "</div>",
            f"<span class='ns-status-pill'><span class='ns-dot' style='background:{dot_color};'></span>{html.escape(pill_text)}</span>",
            "</div>",
        ]
    )


def render_kpi_row(items: list[dict[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        dot = it.get("accent")
        dot_html = f"<span class='ns-dot' style='background:{dot};'></span>" if dot else ""
        with col:
            render_html(
                [
                    "<div class='ns-kpi'>",
                    "<div class='ns-kpi-head'>",
                    dot_html,
                    f"<span class='ns-kpi-label'>{html.escape(it['label'])}</span>",
                    "</div>",
                    f"<div class='ns-kpi-val'>{html.escape(it['value'])}</div>",
                    f"<div class='ns-kpi-sub'>{html.escape(it.get('sub', ''))}</div>",
                    "</div>",
                ]
            )


def render_cluster_impact_row(
    inc: dict[str, Any],
    medoid_ticket: dict[str, Any] | None,
) -> None:
    """High-contrast operational row highlighting how many citizens are affected for a location & category."""
    level = inc.get("priority_level", "Low")
    score = inc.get("priority_score", 0)
    p_hex = PRIORITY_STYLE.get(level, PRIORITY_STYLE["Low"])["hex"]
    region = inc.get("region") or inc.get("locality") or "Unspecified"
    affected = int(inc.get("citizens_affected", 1))
    unsolved = int(inc.get("unsolved_count", 0))

    raw_text = " ".join(str((medoid_ticket or {}).get("raw_text", "")).split())
    excerpt = (raw_text[:175] + "…") if len(raw_text) > 175 else raw_text
    med_lang = (medoid_ticket or {}).get("detected_language", "Unknown")

    status_tag = (
        neutral_badge_html(f"{unsolved} Unsolved", "red")
        if unsolved > 0
        else neutral_badge_html("Resolved", "green")
    )
    verified_tag = neutral_badge_html("Verified", "blue") if inc.get("operator_verified") else ""
    prio_label = f"{level} · {score}"

    render_html(
        [
            f"<div class='ns-cluster-row' style='border-left-color:{p_hex};'>",
            "<div class='ns-cluster-counter'>",
            f"<div class='ns-cluster-counter-num'>{affected}</div>",
            "<div class='ns-cluster-counter-lbl'>Affected</div>",
            "</div>",
            "<div class='ns-cluster-body'>",
            "<div class='ns-cluster-meta'>",
            f"<span class='ns-cluster-loc'>Ward {html.escape(inc['ward'])} · {html.escape(region)}</span>",
            f"<span class='ns-mono ns-muted'>{html.escape(inc['incident_id'])} · {html.escape(inc['department'])}</span>",
            "</div>",
            f"<div class='ns-cluster-title'>{html.escape(inc['category'])} → {html.escape(inc['subcategory'])}</div>",
            f"<div class='ns-cluster-excerpt'><strong>[{html.escape(med_lang)}]</strong> {html.escape(excerpt)}</div>",
            "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.35rem;'>",
            f"<div>{badge_html(prio_label, level)}{status_tag}{verified_tag}</div>",
            f"<div>{lang_chips_html(inc.get('language_breakdown', {}))}</div>",
            "</div>",
            "</div>",
            "</div>",
        ]
    )


def render_region_category_rollup_row(row: dict[str, Any]) -> None:
    """Rollup row aggregating all active incidents in a single (Ward, Exact Region, Category)."""
    score = int(row["max_score"])
    level = "Critical" if score >= 65 else ("High" if score >= 50 else ("Medium" if score >= 35 else "Low"))
    p_hex = PRIORITY_STYLE[level]["hex"]
    peak_label = f"Peak {level} · {score}"

    render_html(
        [
            f"<div class='ns-cluster-row' style='border-left-color:{p_hex};'>",
            "<div class='ns-cluster-counter'>",
            f"<div class='ns-cluster-counter-num'>{row['citizens']}</div>",
            "<div class='ns-cluster-counter-lbl'>Citizens</div>",
            "</div>",
            "<div class='ns-cluster-body'>",
            "<div class='ns-cluster-meta'>",
            f"<span class='ns-cluster-loc'>Ward {html.escape(row['ward'])} · {html.escape(row['region'])}</span>",
            f"<span class='ns-mono ns-muted'>{row['incidents']} incidents · {row['unsolved']} unsolved reports</span>",
            "</div>",
            f"<div class='ns-cluster-title'>{html.escape(row['category'])}</div>",
            f"<div class='ns-cluster-excerpt'><strong>Representative report:</strong> {html.escape(row['top_medoid'])}</div>",
            "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.35rem;'>",
            f"<div>{badge_html(peak_label, level)}{neutral_badge_html(row['subcategories_str'], 'slate')}</div>",
            f"<div>{lang_chips_html(row['langs'])}</div>",
            "</div>",
            "</div>",
            "</div>",
        ]
    )


def apply_dark_plotly_layout(fig: Any, height: int = 320, show_legend: bool = True) -> Any:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        showlegend=show_legend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#121316",
        font=dict(family="Inter, sans-serif", color="#A0A6B2", size=12),
        margin=dict(l=10, r=10, t=22, b=10),
        xaxis=dict(gridcolor="#23262D", zerolinecolor="#262930"),
        yaxis=dict(gridcolor="#23262D", zerolinecolor="#262930"),
    )
    return fig