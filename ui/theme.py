from __future__ import annotations

import streamlit as st

# Calculated Neutral-Graphite Elevation Scale (WCAG AA/AAA verified)
BG_CANVAS = "#0F1012"     # L0: rel_lum 0.0052
BG_SIDEBAR = "#131417"    # L1: rel_lum 0.0070
BG_SURFACE = "#17191D"    # L2: rel_lum 0.0097
BG_ELEVATED = "#1C1E24"   # L3: rel_lum 0.0130
BORDER_SUBTLE = "#262930"
BORDER_STRONG = "#343842"

TEXT_PRIMARY = "#ECEEF2"   # 15.15:1 on L2 (AAA)
TEXT_SECONDARY = "#A0A6B2" #  7.20:1 on L2 (AAA)
TEXT_MUTED = "#858C9A"     #  5.21:1 on L2 (AA)
ACCENT_STEEL = "#5B8DEF"   #  5.45:1 on L2 (AA)

# Desaturated Semantic Urgency Tokens (no neon glow)
PRIORITY_STYLE = {
    "Critical": {
        "hex": "#E05252",
        "text": "#EB6A6A",
        "bg": "rgba(224, 82, 82, 0.11)",
        "border": "rgba(224, 82, 82, 0.30)",
    },
    "High": {
        "hex": "#D97B38",
        "text": "#E59252",
        "bg": "rgba(217, 123, 56, 0.11)",
        "border": "rgba(217, 123, 56, 0.30)",
    },
    "Medium": {
        "hex": "#C9A23F",
        "text": "#D9B65B",
        "bg": "rgba(201, 162, 63, 0.10)",
        "border": "rgba(201, 162, 63, 0.28)",
    },
    "Low": {
        "hex": "#4CA771",
        "text": "#5EBD84",
        "bg": "rgba(76, 167, 113, 0.10)",
        "border": "rgba(76, 167, 113, 0.28)",
    },
}

CATEGORY_PALETTE = {
    "Drainage & Sewerage": "#5B8DEF",
    "Roads & Footpaths": "#8B95A5",
    "Water Supply": "#4CA771",
    "Solid Waste": "#D97B38",
    "Streetlights & Electricity": "#9B87D9",
    "Public Health & Safety": "#E05252",
    "Unclassified / Out-of-Scope": "#6B7280",
}


def inject_theme() -> None:
    st.markdown(
        """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp { background-color: #0F1012; color: #ECEEF2; }
#MainMenu, footer, [data-testid="stDeployButton"], .stAppDeployButton { display: none !important; }

/* Fix clipped title: transparent non-blurring header + generous top clearance */
header[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: none !important;
    height: 2.5rem;
}
.block-container {
    padding-top: 2.6rem !important;
    padding-bottom: 2.5rem;
    max-width: 1480px;
}

/* Native bordered containers harmonized to L2 surface */
[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color: #262930 !important;
    background-color: #17191D;
    border-radius: 8px;
}

/* Left Rail Navigation (L1) */
[data-testid="stSidebar"] { background-color: #131417; border-right: 1px solid #262930; }
[data-testid="stSidebar"] .stRadio > label { display: none; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] { gap: 0.25rem; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
    background: transparent; border: 1px solid transparent; border-radius: 6px;
    padding: 0.5rem 0.7rem; transition: background 0.12s ease; color: #A0A6B2; font-weight: 500;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {
    background: #1C1E24; color: #ECEEF2;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {
    background: #1C1E24; border-color: #343842; color: #ECEEF2; font-weight: 600;
}

/* Minimal Monochrome Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem; border-bottom: 1px solid #262930; padding-bottom: 0; margin-bottom: 0.9rem;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; color: #858C9A; font-weight: 500; font-size: 0.85rem;
    padding: 0.5rem 0.9rem; border-radius: 0;
}
.stTabs [aria-selected="true"] {
    color: #ECEEF2 !important; background: transparent;
    border-bottom: 2px solid #ECEEF2 !important; font-weight: 600;
}

/* Typography & Topbar */
.ns-mono { font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }
.ns-topbar {
    display: flex; justify-content: space-between; align-items: flex-end;
    border-bottom: 1px solid #262930; padding-bottom: 0.85rem; margin-bottom: 1.1rem;
    gap: 1rem; flex-wrap: wrap;
}
.ns-topbar-title {
    font-size: 1.45rem; font-weight: 600; color: #ECEEF2; margin: 0; letter-spacing: -0.02em; line-height: 1.2;
}
.ns-topbar-sub { font-size: 0.84rem; color: #858C9A; margin: 0.28rem 0 0 0; }
.ns-status-pill {
    display: inline-flex; align-items: center; gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 500;
    padding: 0.32rem 0.7rem; border-radius: 6px;
    background: #17191D; color: #CBD0DA; border: 1px solid #2E323B; white-space: nowrap;
}
.ns-dot {
    display: inline-block; width: 7px; height: 7px; border-radius: 999px; flex-shrink: 0;
}

/* Monochrome KPI Tiles (no rainbow top bars) */
.ns-kpi {
    background: #17191D; border: 1px solid #262930; border-radius: 8px;
    padding: 0.9rem 1.05rem;
}
.ns-kpi-head {
    display: flex; align-items: center; gap: 0.45rem; margin-bottom: 0.35rem;
}
.ns-kpi-label {
    font-size: 0.71rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.05em; color: #858C9A;
}
.ns-kpi-val {
    font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
    font-size: 1.55rem; font-weight: 600; color: #ECEEF2; line-height: 1.15;
}
.ns-kpi-sub { font-size: 0.76rem; color: #858C9A; margin-top: 0.28rem; }

/* Badges & Language Chips */
.ns-badge {
    display: inline-block; font-size: 0.71rem; font-weight: 600;
    padding: 0.15rem 0.52rem; border-radius: 5px; border: 1px solid transparent;
    margin-right: 0.28rem; line-height: 1.3;
}
.ns-chip {
    display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.69rem;
    font-weight: 500; padding: 0.14rem 0.45rem; border-radius: 4px;
    background: #1C1E24; color: #A0A6B2; border: 1px solid #2E323B; margin-right: 0.24rem;
}

/* Inspector Panel */
.ns-inspector {
    background: #17191D; border: 1px solid #262930; border-left-width: 3px;
    border-radius: 8px; padding: 1rem 1.1rem; margin-bottom: 0.75rem;
}
.ns-quote {
    background: #121316; border-left: 2px solid #3F4450; border-radius: 0 5px 5px 0;
    padding: 0.65rem 0.85rem; margin: 0.6rem 0; color: #D8DCE4;
    font-size: 0.87rem; line-height: 1.48;
}
.ns-impact-strip {
    display: flex; align-items: center; justify-content: space-between;
    background: #121316; border: 1px solid #262930; border-radius: 6px;
    padding: 0.55rem 0.8rem; margin: 0.55rem 0; gap: 0.5rem; flex-wrap: wrap;
}
.ns-impact-num {
    font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 600; color: #ECEEF2;
}
.ns-score-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.4rem; margin-top: 0.55rem;
}
.ns-score-cell {
    background: #121316; border: 1px solid #262930; border-radius: 5px;
    padding: 0.38rem 0.5rem; text-align: center;
}
.ns-score-cell-k { font-size: 0.65rem; text-transform: uppercase; color: #858C9A; letter-spacing: 0.04em; }
.ns-score-cell-v { font-family: 'JetBrains Mono', monospace; font-size: 0.90rem; font-weight: 600; color: #ECEEF2; }

/* Clustered Impact Rows */
.ns-cluster-row {
    display: flex; align-items: stretch; gap: 0.9rem;
    background: #17191D; border: 1px solid #262930; border-left-width: 3px;
    border-radius: 8px; padding: 0.85rem 1rem; margin-bottom: 0.45rem;
}
.ns-cluster-counter {
    min-width: 78px; display: flex; flex-direction: column; justify-content: center;
    align-items: center; background: #121316; border: 1px solid #262930;
    border-radius: 6px; padding: 0.45rem 0.5rem; text-align: center;
}
.ns-cluster-counter-num {
    font-family: 'JetBrains Mono', monospace; font-size: 1.48rem; font-weight: 600;
    color: #ECEEF2; line-height: 1.1;
}
.ns-cluster-counter-lbl {
    font-size: 0.63rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.05em; color: #858C9A; margin-top: 0.16rem;
}
.ns-cluster-body { flex: 1; min-width: 0; }
.ns-cluster-meta {
    display: flex; justify-content: space-between; align-items: center;
    gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.22rem;
}
.ns-cluster-loc { font-size: 0.79rem; font-weight: 600; color: #A0A6B2; }
.ns-cluster-title { font-size: 0.95rem; font-weight: 600; color: #ECEEF2; margin: 0.12rem 0 0.3rem 0; }
.ns-cluster-excerpt { font-size: 0.84rem; color: #B8BEC9; line-height: 1.42; margin-bottom: 0.45rem; }

/* Sidebar & Section Headings */
.ns-sec-hd { font-size: 0.94rem; font-weight: 600; color: #ECEEF2; margin: 0.1rem 0 0.35rem 0; }
.ns-muted { font-size: 0.77rem; color: #858C9A; }
.ns-brand { font-size: 1.2rem; font-weight: 600; color: #ECEEF2; letter-spacing: -0.02em; margin-bottom: 0.1rem; }
.ns-brand-sub {
    font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; color: #747B89;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.9rem;
}
.ns-sb-pulse {
    background: #17191D; border: 1px solid #262930; border-radius: 8px;
    padding: 0.68rem 0.82rem; margin-top: 0.55rem;
}
.ns-sb-row {
    display: flex; justify-content: space-between; font-size: 0.78rem;
    color: #A0A6B2; padding: 0.2rem 0;
}
/* Home / Overview Cards */
.ns-step-card {
    display: flex; align-items: flex-start; gap: 0.85rem;
    background: #17191D; border: 1px solid #262930; border-radius: 8px;
    padding: 0.82rem 0.95rem; margin-bottom: 0.5rem;
}
.ns-step-num {
    font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; font-weight: 600;
    color: #858C9A; background: #121316; border: 1px solid #262930;
    border-radius: 5px; padding: 0.22rem 0.48rem; flex-shrink: 0; margin-top: 0.08rem;
}
.ns-step-body { flex: 1; min-width: 0; }
.ns-step-title { font-size: 0.92rem; font-weight: 600; color: #ECEEF2; margin-bottom: 0.2rem; }
.ns-step-desc { font-size: 0.82rem; color: #A0A6B2; line-height: 1.48; }
.ns-arch-card {
    background: #17191D; border: 1px solid #262930; border-radius: 8px;
    padding: 0.85rem 1rem; margin-bottom: 0.55rem;
}
.ns-arch-tag {
    font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; font-weight: 600;
    letter-spacing: 0.06em; color: #858C9A; margin-bottom: 0.28rem;
}
.ns-spec-box {
    background: #131417; border: 1px solid #262930; border-radius: 8px;
    padding: 0.78rem 0.95rem; margin-top: 0.25rem;
}
.ns-ws-card {
    background: #17191D; border: 1px solid #262930; border-radius: 8px;
    padding: 0.95rem 1rem; margin-bottom: 0.55rem; min-height: 148px;
}
.ns-ws-title { font-size: 1.0rem; font-weight: 600; color: #ECEEF2; margin-bottom: 0.35rem; }
</style>""",
        unsafe_allow_html=True,
    )