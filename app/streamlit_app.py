"""
IPL Match Intelligence — analytics dashboard
============================================
Eight interactive modules on strictly point-in-time ML pipelines with chronological evaluation:
  1. Live In-Match  — 2nd-innings calibrated win probability, exact Shapley drivers, what-if panel,
                      and 1st-innings live projected score
  2. Replay & WPA   — ball-by-ball replay of held-out chases with win-probability added
  3. Next Ball      — 7-class next-delivery model and a simulated next over, optionally by batter/bowler
  4. Player Impact  — season and career WPA leaderboards for batters and bowlers
  5. Phases         — powerplay / middle / death analytics and where the 2023 drift came from
  6. Matchups       — team head-to-head, venue profile, batter-vs-bowler explorer
  7. Pre-Match      — rolling league-par 1st-innings benchmark and win probability (honestly near chance)
  8. Model Card     — baselines with 95% CIs, reliability, drift audit, experiments, monitoring log

Run locally:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import inspect
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Streamlit keeps imported modules cached between script versions. After a redeploy that adds
# functions or parameters to `src`, the old cached module would raise ImportError/TypeError, so drop and re-import.
_cached_models = sys.modules.get("src.models")
_cached_replay = sys.modules.get("src.replay")
_stale_replay = (
    _cached_replay is not None
    and (
        not hasattr(_cached_replay, "build_live_context_lookup")
        or len(inspect.signature(_cached_replay.build_live_context_lookup).parameters) < 3
    )
)
if (_cached_models is not None and not hasattr(_cached_models, "load_nextball")) or _stale_replay:
    for _name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
        del sys.modules[_name]

from src.branding import ACTIVE_TEAMS, team_abbr, team_color  # noqa: E402
from src.data_loader import is_batter_ball, is_bowler_wicket, load_processed_or_build  # noqa: E402
from src.live_features import (  # noqa: E402
    FIRST_INNINGS_LIVE_COLS,
    LIVE_FEATURE_COLS,
    compute_first_innings_state_features,
    compute_live_state_features,
)
from src.dashboard_tabs import (  # noqa: E402
    UI,
    render_model_card_extras,
    render_next_ball,
    render_phases,
    render_players,
)
from src.models import load_all, load_first_innings_model, load_nextball, load_player_impact  # noqa: E402
from src.phases import prepare_phase_frame  # noqa: E402
from src.monitoring import compute_era_drift_report  # noqa: E402
from src.replay import (  # noqa: E402
    build_live_context_lookup,
    explain_live_prediction,
    player_wpa_summary,
    replay_match,
    top_turning_points,
)

# =============================================================================
# Franchise branding (shared with the training pipeline)
# =============================================================================
ACTIVE_VENUES_PRIORITY = [
    "Wankhede Stadium",
    "M Chinnaswamy Stadium",
    "MA Chidambaram Stadium",
    "Eden Gardens",
    "Narendra Modi Stadium",
    "Arun Jaitley Stadium",
    "Rajiv Gandhi International Stadium",
    "Sawai Mansingh Stadium",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium",
]

_team_color = team_color
_team_abbr = team_abbr


# =============================================================================
# Page config & Global CSS
# =============================================================================
st.set_page_config(
    page_title="IPL Match Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BROADCAST_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
    --bg-deep:      #060A16;
    --bg-surface:   rgba(15, 23, 42, 0.72);
    --bg-card:      rgba(30, 41, 59, 0.45);
    --bg-card-hi:   rgba(30, 41, 59, 0.68);
    --border:       rgba(148, 163, 184, 0.16);
    --border-hi:    rgba(249, 205, 5, 0.35);
    --gold:         #F9CD05;
    --sky:          #38BDF8;
    --emerald:      #10B981;
    --crimson:      #EF4444;
    --text-1:       #F8FAFC;
    --text-2:       #CBD5E1;
    --text-3:       #94A3B8;
}

html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 12% 0%, #172042 0%, #090E1E 45%, #050812 100%) !important;
    background-attachment: fixed !important;
    color: var(--text-1) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { display: none; }
.main .block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 3rem !important;
    max-width: 1320px !important;
}

/* Top Hero & Executive Strip */
.hero-wrap {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
    padding-bottom: 1.1rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.2rem;
}
.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    margin: 0 0 4px 0;
    background: linear-gradient(120deg, #FFFFFF 0%, #F9CD05 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: 0.9rem;
    color: var(--text-3);
    margin: 0;
    max-width: 680px;
}
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 1.4rem;
}
.kpi-pill {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 16px;
}
.kpi-pill .k-lbl {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--text-3);
    margin-bottom: 4px;
}
.kpi-pill .k-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-1);
    font-variant-numeric: tabular-nums;
}
.kpi-pill .k-sub {
    font-size: 0.72rem;
    color: var(--emerald);
    margin-top: 2px;
}

/* Navigation Tabs */
[data-baseweb="tab-list"] {
    gap: 6px;
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 5px;
    margin-bottom: 1.4rem;
}
[data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-3) !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 9px 16px !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
[data-baseweb="tab"]:hover {
    color: var(--text-1) !important;
    background: rgba(255, 255, 255, 0.04) !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #F9CD05 0%, #F59E0B 100%) !important;
    color: #090E1E !important;
    font-weight: 700 !important;
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

/* Section Headers */
.sec-hdr {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--gold);
    margin: 0.4rem 0 0.8rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.sec-hdr::before {
    content: '';
    width: 3px; height: 13px;
    background: var(--gold);
    border-radius: 2px;
}

/* Broadcast Scoreboard Banner */
.scoreboard {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.72) 100%);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 22px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}
.sb-teams {
    display: flex;
    align-items: center;
    gap: 12px;
}
.team-badge {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.82rem;
    padding: 5px 10px;
    border-radius: 8px;
    color: #090E1E;
    letter-spacing: 0.04em;
}
.sb-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--text-1);
    font-variant-numeric: tabular-nums;
}
.sb-overs {
    font-size: 0.85rem;
    color: var(--text-3);
    margin-left: 6px;
}
.sb-eq {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--gold);
    text-align: right;
}
.sb-sub {
    font-size: 0.76rem;
    color: var(--text-3);
    text-align: right;
    margin-top: 2px;
}

/* Split Probability Bar */
.prob-wrap {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.prob-bar {
    display: flex;
    height: 14px;
    border-radius: 999px;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.08);
    margin: 10px 0;
}
.prob-legend {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    color: var(--text-2);
    font-variant-numeric: tabular-nums;
}

/* Cards & Grids */
.grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 15px 18px;
}
.card .c-lbl {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--text-3);
    margin-bottom: 6px;
}
.card .c-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text-1);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.card .c-val.gold { color: var(--gold); }
.card .c-val.good { color: var(--emerald); }
.card .c-val.bad  { color: var(--crimson); }
.card .c-val.sky  { color: var(--sky); }
.card .c-delta {
    font-size: 0.76rem;
    color: var(--text-3);
    margin-top: 4px;
}

/* Buttons & Inputs */
.stButton > button {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-2) !important;
    border-radius: 10px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    padding: 6px 12px !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    border-color: var(--gold) !important;
    color: var(--gold) !important;
    background: rgba(249, 205, 5, 0.08) !important;
}
[data-baseweb="select"] > div {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-1) !important;
}
[data-baseweb="popover"] {
    background: #0F172A !important;
    border: 1px solid var(--border) !important;
}
[data-baseweb="menu"] li { color: var(--text-1) !important; }
.stSelectbox label, .stSlider label, .stRadio label {
    color: var(--text-2) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}
[data-testid="stAlert"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-left: 3px solid var(--gold) !important;
    color: var(--text-2) !important;
    border-radius: 12px !important;
}
.web-cta {
    margin-top: 2.2rem;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.72) 100%);
    border: 1px solid var(--border-hi);
    border-radius: 16px;
    padding: 16px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}
.web-cta-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-1);
    margin-bottom: 3px;
}
.web-cta-sub {
    font-size: 0.8rem;
    color: var(--text-3);
}
.web-cta-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: linear-gradient(135deg, #F9CD05 0%, #F59E0B 100%);
    color: #090E1E !important;
    font-weight: 700;
    font-size: 0.8rem;
    padding: 9px 16px;
    border-radius: 10px;
    text-decoration: none !important;
    white-space: nowrap;
    transition: transform 0.15s ease, opacity 0.15s ease;
}
.web-cta-btn:hover {
    opacity: 0.92;
    transform: translateY(-1px);
    color: #090E1E !important;
    text-decoration: none !important;
}
.app-footer {
    text-align: center;
    color: var(--text-3);
    font-size: 0.78rem;
    margin-top: 1.1rem;
    padding-top: 1.1rem;
    border-top: 1px solid var(--border);
}

/* Compact hero overrides, status chips, captions, responsive grids */
.hero-title { font-size: 1.7rem !important; margin: 0 !important; }
.hero-sub { font-size: 0.82rem !important; }
.hero-wrap { padding-bottom: 0.7rem !important; margin-bottom: 0.7rem !important; }
.chip-row { display:flex; flex-wrap:wrap; gap:8px; margin: 0 0 0.9rem 0; }
.chip {
    font-size: 0.72rem; color: var(--text-2);
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 11px; white-space: nowrap;
}
.chip b { color: var(--text-1); font-weight: 600; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
.dot.ok { background: var(--emerald); } .dot.warn { background: #F59E0B; } .dot.bad { background: var(--crimson); }
.howto {
    font-size: 0.8rem; color: var(--text-3); margin: 0 0 0.9rem 0;
    border-left: 2px solid var(--border-hi); padding-left: 10px;
}
.tbl { width:100%; border-collapse: collapse; font-size: 0.8rem; margin-bottom: 14px; }
.tbl th { text-align:left; color: var(--text-3); font-weight:600; font-size:0.68rem;
          text-transform:uppercase; letter-spacing:0.08em; padding:6px 8px; border-bottom:1px solid var(--border); }
.tbl td { padding:7px 8px; border-bottom:1px solid var(--border); color: var(--text-2);
          font-variant-numeric: tabular-nums; }
.tbl tr.hi td { color: var(--text-1); font-weight:600; background: rgba(249,205,5,0.07); }
.ci { color: var(--text-3); font-size: 0.72rem; }
/* keep expander headers dark in every state (focus/hover/active default to white otherwise) */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] summary:focus,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stExpander"] summary:active,
[data-testid="stExpander"] details[open] > summary {
    background: rgba(30, 41, 59, 0.55) !important;
    color: var(--text-1) !important;
}
[data-testid="stExpander"] summary * { color: var(--text-1) !important; }
@media (max-width: 900px) {
    .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid-3 { grid-template-columns: repeat(1, minmax(0, 1fr)); }
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-title { font-size: 1.35rem !important; }
    .sb-score { font-size: 1.4rem; }
    [data-baseweb="tab"] { padding: 7px 10px !important; font-size: 0.7rem !important; }
}
</style>
"""
st.markdown(BROADCAST_CSS, unsafe_allow_html=True)

# =============================================================================
# Cached loaders
# =============================================================================
@st.cache_resource
def _load_models():
    score_m, win_m, live_m, st_store = load_all(ROOT / "models")
    inn1_m = load_first_innings_model(ROOT / "models")
    return score_m, win_m, live_m, inn1_m, st_store


@st.cache_resource
def _load_extras():
    """Next-ball model, player ratings and WPA leaderboards (None if the artifacts are absent)."""
    try:
        artifact, ratings = load_nextball(ROOT / "models")
        return artifact, ratings, load_player_impact(ROOT / "models")
    except FileNotFoundError:
        return None, None, None


@st.cache_data
def _load_data():
    return load_processed_or_build(
        raw_dir=ROOT / "data" / "raw",
        processed_dir=ROOT / "data" / "processed",
    )


@st.cache_data
def _load_metrics():
    return joblib.load(ROOT / "models" / "metrics.joblib")


try:
    score_model, win_model, live_model, inn1_model, store = _load_models()
    matches, deliveries, innings = _load_data()
    metrics = _load_metrics()
except FileNotFoundError as e:
    st.error(
        f"Model or data artifact missing:\n\n{e}\n\n"
        "Run `python -c \"from src.models import build_and_save_all; build_and_save_all()\"` first."
    )
    st.stop()


@st.cache_data(show_spinner=False)
def _context(_innings, _matches, _deliveries, n_rows: int):
    try:
        return build_live_context_lookup(_innings, _matches, _deliveries)
    except TypeError:
        # A hot-reloaded Streamlit process can still hold the previous `src.replay` module (one-argument version)
        # until the app is rebooted; fall back so the dashboard keeps working instead of crashing.
        return build_live_context_lookup(_innings)


@st.cache_data(show_spinner=False)
def _drift(_innings, _deliveries, _matches, n_rows: int):
    return compute_era_drift_report(_innings, _deliveries, _matches, split_season=2023)


@st.cache_data(show_spinner=False)
def _replay(match_id: int, _matches, _deliveries, _ctx, n_rows: int):
    summary, df = replay_match(match_id, _matches, _deliveries, live_model, _ctx)
    return summary, df, top_turning_points(df, n=5), *player_wpa_summary(df)


@st.cache_data(show_spinner=False)
def _phase_frame(_matches, _deliveries, n_rows: int):
    return prepare_phase_frame(_matches, _deliveries)


@st.cache_data(show_spinner=False)
def _top_players(_deliveries, n_rows: int):
    bats = _deliveries.groupby("batsman")["batsman_runs"].sum().nlargest(120).index.tolist()
    bowls = _deliveries.groupby("bowler")["total_runs"].count().nlargest(120).index.tolist()
    return bats, bowls


LIVE_CTX = _context(innings, matches, deliveries, len(innings))
VENUE_AVG = LIVE_CTX["venue_avg"]
CHASE_STR = LIVE_CTX["chasing_strength"]
BOWL_STR = LIVE_CTX["bowling_strength"]
GLOBAL_MEAN = LIVE_CTX["global_mean"]

# Sort active IPL teams & major stadiums first (no defunct teams on first load!)
ORDERED_TEAMS = [t for t in ACTIVE_TEAMS if t in store.teams] + [
    t for t in store.teams if t not in ACTIVE_TEAMS
]
ORDERED_VENUES = [v for v in ACTIVE_VENUES_PRIORITY if v in store.venues] + [
    v for v in store.venues if v not in ACTIVE_VENUES_PRIORITY
]


def _card(label: str, value: str, delta: str = "", cls: str = "") -> str:
    d_html = f'<div class="c-delta">{delta}</div>' if delta else ""
    return (
        f'<div class="card">'
        f'<div class="c-lbl">{label}</div>'
        f'<div class="c-val {cls}">{value}</div>'
        f'{d_html}'
        f'</div>'
    )


def _dark_fig(fig: go.Figure, height: int = 330, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=13.5, family="Inter")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#CBD5E1", family="Inter", size=11.5),
        height=height,
        margin=dict(l=18, r=18, t=64 if title else 16, b=56),
        xaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.2)"),
    )
    return fig


def _pad_bar_axis(fig: go.Figure, values, pad: float = 1.45) -> None:
    """Symmetric x-range with headroom so outside bar labels are never clipped."""
    m = max((abs(float(v)) for v in values), default=1.0) or 1.0
    fig.update_xaxes(range=[-m * pad, m * pad])
    fig.update_traces(cliponaxis=False)


def _howto(text: str) -> None:
    st.markdown(f'<div class="howto">{text}</div>', unsafe_allow_html=True)


def _ci_txt(ci, scale: float = 100.0, fmt: str = "{:.1f}", suffix: str = "%") -> str:
    if not ci or any(v != v for v in ci):
        return ""
    return f'<span class="ci">[{fmt.format(ci[0] * scale)}–{fmt.format(ci[1] * scale)}{suffix}]</span>'


def _drift_dot(status: str) -> str:
    cls = {"SIGNIFICANT_DRIFT": "bad", "MODERATE_DRIFT": "warn"}.get(status, "ok")
    return f'<span class="dot {cls}"></span>'


# =============================================================================
# Hero & provenance chips (kept compact so the live answer stays above the fold)
# =============================================================================
lm = metrics["live_winprob_model"]
meta = metrics.get("meta", {})
final_stage = lm["accuracy_by_stage"].get("19-20", {})
final_acc = final_stage.get("accuracy", float("nan"))
drift_summary = _drift(innings, deliveries, matches, len(innings))
inn1_psi = drift_summary["metrics"][0]["psi"]
inn1_shift = drift_summary["metrics"][0]["shift"]
worst_status = (
    "SIGNIFICANT_DRIFT" if any(m["status"] == "SIGNIFICANT_DRIFT" for m in drift_summary["metrics"])
    else "MODERATE_DRIFT" if any(m["status"] == "MODERATE_DRIFT" for m in drift_summary["metrics"])
    else "STABLE"
)

st.markdown(
    f"""
    <div class="hero-wrap">
      <div>
        <div class="hero-title">IPL Match Intelligence</div>
        <p class="hero-sub">Calibrated live win probability, ball-by-ball WPA replay and Impact Player drift monitoring &mdash; evaluated on a strictly chronological hold-out.</p>
      </div>
    </div>
    <div class="chip-row">
      <span class="chip"><b>{len(matches):,}</b> matches · <b>{len(deliveries):,}</b> deliveries</span>
      <span class="chip">Data through <b>{meta.get('data_through', 'n/a')}</b></span>
      <span class="chip">Live model <b>{str(lm.get('model', 'n/a')).replace('_', ' ')}</b> · hold-out 2023+</span>
      <span class="chip">Final-over acc <b>{final_acc:.1%}</b> · Log-loss <b>{lm['log_loss']:.3f}</b></span>
      <span class="chip">{_drift_dot(worst_status)}Drift <b>{worst_status.replace('_', ' ').title()}</b> (PSI {inn1_psi:.2f})</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# Tabs
# =============================================================================
tab_live, tab_replay, tab_next, tab_players, tab_phase, tab_hist, tab_pre, tab_card = st.tabs([
    "Live In-Match",
    "Replay & WPA",
    "Next Ball",
    "Player Impact",
    "Phases",
    "Matchups",
    "Pre-Match",
    "Model Card",
])

# =============================================================================
# TAB 1 — LIVE IN-MATCH (Broadcast Desk)
# =============================================================================
with tab_live:
    innings_mode = st.radio(
        "Innings mode",
        ["2nd Innings — Chase Win Probability", "1st Innings — Live Projected Score"],
        horizontal=True,
        label_visibility="collapsed",
    )
    _howto(
        "Set the match situation (or tap a demo scenario) and the model returns the chasing side's win probability, "
        "with the five factors that push it above or below a par chase (<b>exact Shapley values</b>) and a "
        "what-if panel for the next ball and next over."
    )

    if innings_mode.startswith("2nd"):
        # Initialize session state defaults for presets (MI vs CSK at Wankhede)
        defaults = {
            "live_chase": "Mumbai Indians",
            "live_bowl": "Chennai Super Kings",
            "live_venue": "Wankhede Stadium",
            "live_target": 186,
            "live_over": 14,
            "live_ball": 0,
            "live_score": 134,
            "live_wkts": 3,
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        # One-click recruiter demo scenarios
        st.markdown('<div class="sec-hdr">Quick Demo Scenarios</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3, gap="small")
        if p1.button("Last-Over Thriller (18 off 6)", width="stretch"):
            st.session_state.update({
                "live_chase": "Royal Challengers Bengaluru",
                "live_bowl": "Chennai Super Kings",
                "live_venue": "M Chinnaswamy Stadium",
                "live_target": 204, "live_over": 19, "live_ball": 0,
                "live_score": 186, "live_wkts": 5,
            })
        if p2.button("Wankhede Cruise (134/3 in 14 ov)", width="stretch"):
            st.session_state.update({
                "live_chase": "Mumbai Indians",
                "live_bowl": "Chennai Super Kings",
                "live_venue": "Wankhede Stadium",
                "live_target": 186, "live_over": 14, "live_ball": 0,
                "live_score": 134, "live_wkts": 3,
            })
        if p3.button("Chepauk Collapse (94/6 chasing 172)", width="stretch"):
            st.session_state.update({
                "live_chase": "Kolkata Knight Riders",
                "live_bowl": "Chennai Super Kings",
                "live_venue": "MA Chidambaram Stadium",
                "live_target": 172, "live_over": 13, "live_ball": 2,
                "live_score": 94, "live_wkts": 6,
            })

        c_left, c_right = st.columns([0.92, 1.48], gap="large")
        with c_left:
            st.markdown('<div class="sec-hdr">Match Controls</div>', unsafe_allow_html=True)
            team_chase = st.selectbox("Chasing Team", ORDERED_TEAMS, key="live_chase")
            team_bowl = st.selectbox("Defending Team", ORDERED_TEAMS, key="live_bowl")
            venue_live = st.selectbox("Venue", ORDERED_VENUES, key="live_venue")

            if team_chase == team_bowl:
                st.warning("Select two different franchises to compute live win probability.")
            else:
                target_runs = st.slider("Target (runs needed to win)", 80, 280, key="live_target")
                ov_col, b_col = st.columns(2)
                over_done = ov_col.slider("Completed overs", 0, 20, key="live_over")
                balls_extra = b_col.slider("Balls bowled in current over (0–5)", 0, 5, key="live_ball") if over_done < 20 else 0
                legal_balls_done = min(over_done * 6 + balls_extra, 120)
                max_score = max(target_runs + 6, target_runs)
                if st.session_state["live_score"] > max_score:
                    st.session_state["live_score"] = max_score
                current_score = st.slider("Current Score (runs)", 0, max_score, key="live_score")
                wickets_lost = st.slider("Wickets Lost (so far)", 0, 10, key="live_wkts")

        if team_chase != team_bowl:
            v_avg = float(VENUE_AVG.get(venue_live, GLOBAL_MEAN))
            c_str = float(CHASE_STR.get(team_chase, GLOBAL_MEAN))
            b_str = float(BOWL_STR.get(team_bowl, GLOBAL_MEAN))

            feats = compute_live_state_features(
                target=target_runs,
                current_score=current_score,
                wickets_lost=wickets_lost,
                legal_balls_done=legal_balls_done,
                venue_avg=v_avg,
                chasing_team_strength=c_str,
                bowling_team_strength=b_str,
            )
            X_live = pd.DataFrame([feats])[LIVE_FEATURE_COLS].values
            p_chase = float(live_model.predict_proba(X_live)[0, 1])
            p_bowl = 1.0 - p_chase

            c_col = _team_color(team_chase, "#F9CD05")
            b_col_hex = _team_color(team_bowl, "#38BDF8")
            c_abbr = _team_abbr(team_chase)
            b_abbr = _team_abbr(team_bowl)

            runs_need = int(feats["runs_to_win"])
            balls_left = int(feats["balls_remaining"])
            wkts_left = int(feats["wickets_in_hand"])

            if runs_need == 0:
                eq_text = f"{c_abbr} WON by {wkts_left} wickets"
            elif wkts_left == 0 or balls_left == 0:
                eq_text = f"{b_abbr} WON by {max(runs_need - 1, 0)} runs"
            else:
                eq_text = f"{c_abbr} need {runs_need} runs off {balls_left} balls"

            with c_right:
                st.markdown(
                    f"""
                    <div class="scoreboard">
                      <div class="sb-teams">
                        <span class="team-badge" style="background:{c_col};">{c_abbr}</span>
                        <div>
                          <span class="sb-score">{current_score}/{wickets_lost}</span>
                          <span class="sb-overs">({over_done}.{balls_extra} ov · Target {target_runs})</span>
                        </div>
                      </div>
                      <div>
                        <div class="sb-eq">{eq_text}</div>
                        <div class="sb-sub">vs {team_bowl} · {venue_live}</div>
                      </div>
                    </div>
                    <div class="prob-wrap">
                      <div class="prob-legend">
                        <span><strong style="color:{c_col}">{team_chase}</strong> &nbsp;{p_chase:.1%}</span>
                        <span>{p_bowl:.1%}&nbsp; <strong style="color:{b_col_hex}">{team_bowl}</strong></span>
                      </div>
                      <div class="prob-bar">
                        <div style="width:{p_chase*100:.1f}%;background:{c_col};"></div>
                        <div style="width:{p_bowl*100:.1f}%;background:{b_col_hex};"></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Clean 4-card telemetry (no nonsensical -99 RR diff)
                par_runs = target_runs * (legal_balls_done / 120.0)
                pace_delta = current_score - par_runs
                rrr_str = f"{feats['required_run_rate']:.2f}" if (balls_left > 0 and runs_need > 0) else "—"
                crr_str = f"{feats['current_run_rate']:.2f}" if legal_balls_done > 0 else "—"
                cards_html = "".join([
                    _card("Required RR", rrr_str, "runs/over needed", "bad" if (balls_left > 0 and feats["required_run_rate"] > 11) else "gold"),
                    _card("Current RR", crr_str, f"after {over_done}.{balls_extra} overs"),
                    _card("Wickets in Hand", f"{wkts_left}/10", "batting depth", "bad" if wkts_left <= 3 else "good"),
                    _card("Pace vs. Par", f"{pace_delta:+.0f} runs", f"runs ahead/behind a steady-pace par of {par_runs:.0f}", "good" if pace_delta >= 0 else "bad"),
                ])
                st.markdown(f'<div class="grid-4">{cards_html}</div>', unsafe_allow_html=True)

                # Side-by-side Gauge + Exact Shapley Drivers
                g_col, s_col = st.columns([0.85, 1.25], gap="medium")
                with g_col:
                    fig_g = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=p_chase * 100.0,
                            number={"suffix": "%", "font": {"size": 34, "color": "#F8FAFC", "family": "JetBrains Mono"}},
                            title={"text": f"{c_abbr} Win Probability", "font": {"size": 12.5, "color": "#CBD5E1"}},
                            gauge={
                                "axis": {"range": [0, 100], "tickcolor": "#94A3B8", "tickwidth": 1},
                                "bar": {"color": c_col, "thickness": 0.72},
                                "bgcolor": "rgba(15,23,42,0.5)",
                                "borderwidth": 0,
                                "threshold": {"line": {"color": "#F8FAFC", "width": 2}, "thickness": 0.85, "value": 50},
                            },
                        )
                    )
                    _dark_fig(fig_g, height=255)
                    fig_g.update_layout(margin=dict(l=34, r=34, t=42, b=10))
                    st.plotly_chart(fig_g, width="stretch")

                with s_col:
                    exp = explain_live_prediction(
                        live_model,
                        target=target_runs,
                        current_score=current_score,
                        wickets_lost=wickets_lost,
                        legal_balls_done=legal_balls_done,
                        venue_avg=v_avg,
                        chasing_team_strength=c_str,
                        bowling_team_strength=b_str,
                    )
                    drv_df = pd.DataFrame(exp["drivers"])
                    d_colors = ["#10B981" if v >= 0 else "#EF4444" for v in drv_df["contribution"]]
                    fig_drv = go.Figure(
                        go.Bar(
                            x=drv_df["contribution"] * 100.0,
                            y=drv_df["feature"],
                            orientation="h",
                            marker_color=d_colors,
                            text=[f"{v*100:+.1f} pp" for v in drv_df["contribution"]],
                            textposition="outside",
                        )
                    )
                    fig_drv.update_yaxes(autorange="reversed")
                    fig_drv.update_xaxes(title="Contribution (percentage points)")
                    _pad_bar_axis(fig_drv, drv_df["contribution"] * 100.0)
                    _dark_fig(
                        fig_drv,
                        height=255,
                        title=f"Shapley Drivers ({exp['base_prob']:.0%} par → {exp['predicted_prob']:.0%})",
                    )
                    st.plotly_chart(fig_drv, width="stretch")

                # What-if: how much would the next ball / next over move the win probability?
                def _p_after(add_runs: int, add_wkts: int, add_balls: int) -> float:
                    f = compute_live_state_features(
                        target=target_runs,
                        current_score=current_score + add_runs,
                        wickets_lost=min(wickets_lost + add_wkts, 10),
                        legal_balls_done=min(legal_balls_done + add_balls, 120),
                        venue_avg=v_avg,
                        chasing_team_strength=c_str,
                        bowling_team_strength=b_str,
                    )
                    return float(live_model.predict_proba(pd.DataFrame([f])[LIVE_FEATURE_COLS].values)[0, 1])

                if legal_balls_done < 120 and runs_need > 0 and wkts_left > 0:
                    scenarios = [
                        ("Next ball: dot", 0, 0, 1), ("Next ball: single", 1, 0, 1),
                        ("Next ball: four", 4, 0, 1), ("Next ball: six", 6, 0, 1),
                        ("Next ball: wicket", 0, 1, 1),
                        ("Next over: 6 runs", 6, 0, 6), ("Next over: 14 runs", 14, 0, 6),
                        ("Next over: 4 runs + wicket", 4, 1, 6),
                    ]
                    wi = [(lbl, _p_after(r_, w_, b_) - p_chase) for lbl, r_, w_, b_ in scenarios]
                    fig_wi = go.Figure(go.Bar(
                        x=[v * 100.0 for _, v in wi], y=[lbl for lbl, _ in wi], orientation="h",
                        marker_color=["#10B981" if v >= 0 else "#EF4444" for _, v in wi],
                        text=[f"{v*100:+.1f} pp" for _, v in wi], textposition="outside",
                    ))
                    fig_wi.update_yaxes(autorange="reversed")
                    fig_wi.update_xaxes(title=f"Change in {c_abbr} win probability (pp)")
                    _pad_bar_axis(fig_wi, [v * 100.0 for _, v in wi])
                    _dark_fig(fig_wi, height=300, title="What-if: swing in win probability")
                    st.plotly_chart(fig_wi, width="stretch")

    else:
        # 1st Innings Live Projected Score + Trajectory Fan Chart
        c_left, c_right = st.columns([0.92, 1.48], gap="large")
        with c_left:
            st.markdown('<div class="sec-hdr">1st Innings Controls</div>', unsafe_allow_html=True)
            t_bat = st.selectbox("Batting Team", ORDERED_TEAMS, index=0, key="inn1_bat")
            t_bowl = st.selectbox("Bowling Team", ORDERED_TEAMS, index=1, key="inn1_bowl")
            v_inn1 = st.selectbox("Venue", ORDERED_VENUES, index=0, key="inn1_ven")

            if t_bat == t_bowl:
                st.warning("Select two different franchises.")
            else:
                ov1, b1 = st.columns(2)
                over_1 = ov1.slider("Completed overs", 1, 19, 12, key="inn1_ov")
                balls_1 = b1.slider("Balls bowled in current over (0–5)", 0, 5, 0, key="inn1_b")
                legal_1 = min(over_1 * 6 + balls_1, 120)
                score_1 = st.slider("Current Score (runs)", 0, 260, int(over_1 * 9.0), key="inn1_sc")
                wkts_1 = st.slider("Wickets Lost (so far)", 0, 9, 2, key="inn1_wk")
                max_l5 = max(min(score_1, 120), 1)
                runs_l5 = st.slider("Runs scored in the last 5 overs", 0, max_l5, min(score_1, 48), key="inn1_l5")

        if t_bat != t_bowl:
            v_avg1 = float(VENUE_AVG.get(v_inn1, GLOBAL_MEAN))
            feats1 = compute_first_innings_state_features(
                current_score=score_1,
                wickets_lost=wkts_1,
                legal_balls_done=legal_1,
                runs_last_30_balls=float(runs_l5),
                venue_avg=v_avg1,
                batting_team_strength=float(CHASE_STR.get(t_bat, GLOBAL_MEAN)),
                bowling_team_strength=float(BOWL_STR.get(t_bowl, GLOBAL_MEAN)),
            )
            im = metrics["first_innings_score_model"]
            X1 = pd.DataFrame([feats1])[FIRST_INNINGS_LIVE_COLS].values
            proj = max(float(score_1), float(inn1_model.predict(X1)[0]))
            bucket = "0-5" if over_1 < 5 else "5-10" if over_1 < 10 else "10-15" if over_1 < 15 else "15-20"
            sigma1 = float(im.get("stage_resid_std", {}).get(bucket, im["resid_std"]))
            lo1 = max(float(score_1), proj - 1.282 * sigma1)
            hi1 = proj + 1.282 * sigma1
            bat_col = _team_color(t_bat, "#F9CD05")

            with c_right:
                st.markdown(
                    f"""
                    <div class="scoreboard">
                      <div class="sb-teams">
                        <span class="team-badge" style="background:{bat_col};">{_team_abbr(t_bat)}</span>
                        <div>
                          <span class="sb-score">{score_1}/{wkts_1}</span>
                          <span class="sb-overs">({over_1}.{balls_1} ov · {v_inn1})</span>
                        </div>
                      </div>
                      <div>
                        <div class="sb-eq">Projected Final: {proj:.0f} runs</div>
                        <div class="sb-sub">Nominal 80% interval: {lo1:.0f} – {hi1:.0f} (empirical hold-out coverage {im.get("pi80_coverage", float("nan")):.0%})</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                rem_rr = 6.0 * (proj - score_1) / max(120 - legal_1, 1)
                inn1_cards = "".join([
                    _card("Projected Total", f"{proj:.0f}", f"vs venue avg {v_avg1:.0f}", "gold"),
                    _card("Current RR", f"{feats1['current_run_rate']:.2f}", "runs/over so far"),
                    _card("Projected Finish RR", f"{rem_rr:.2f}", "remaining overs", "sky"),
                ])
                st.markdown(f'<div class="grid-3">{inn1_cards}</div>', unsafe_allow_html=True)

                # Projected Score Trajectory Chart
                cur_ov = legal_1 / 6.0
                fig_proj = go.Figure()
                fig_proj.add_hline(y=v_avg1, line_dash="dot", line_color="#94A3B8", annotation_text=f"Venue Avg ({v_avg1:.0f})")
                fig_proj.add_trace(go.Scatter(
                    x=[0, cur_ov], y=[0, score_1], mode="lines+markers",
                    name="Actual Pace", line=dict(color=bat_col, width=3),
                ))
                fig_proj.add_trace(go.Scatter(
                    x=[cur_ov, 20, 20, cur_ov], y=[score_1, hi1, lo1, score_1],
                    fill="toself", fillcolor="rgba(249, 205, 5, 0.14)",
                    line=dict(color="rgba(0,0,0,0)"), name="Nominal 80% interval",
                ))
                fig_proj.add_trace(go.Scatter(
                    x=[cur_ov, 20], y=[score_1, proj], mode="lines+markers",
                    name="Model Projection", line=dict(color="#F9CD05", width=2.5, dash="dash"),
                ))
                fig_proj.update_xaxes(title="Overs", range=[0, 20.5])
                fig_proj.update_yaxes(title="Runs", range=[0, max(hi1 + 25, v_avg1 + 30)])
                _dark_fig(fig_proj, height=290, title="Live 1st-Innings Score Trajectory & Uncertainty Band")
                st.plotly_chart(fig_proj, width="stretch")


# =============================================================================
# TAB 2 — MATCH REPLAY & WIN PROBABILITY ADDED (WPA)
# =============================================================================
with tab_replay:
    _howto(
        "Replays a real chase ball by ball. The line is the model's win probability for the chasing side; "
        "<b>WPA</b> (win-probability added) is how much each delivery moved it, in <b>pp</b> (percentage points, e.g. +10 pp = win chance rose from 50% to 60%). Drag the slider or press play. "
        "Demo matches below are <b>held-out</b> (2023+), i.e. never seen in training."
    )
    valid_matches = matches.dropna(subset=["winner", "season"]).copy()
    valid_matches = valid_matches.sort_values(["season", "date", "id"], ascending=[False, False, False])
    DRAMATIC = metrics.get("dramatic_matches", [])

    if "rep_match_id" not in st.session_state:
        st.session_state["rep_match_id"] = (
            DRAMATIC[0]["match_id"] if DRAMATIC else int(valid_matches["id"].iloc[0])
        )

    if DRAMATIC:
        st.markdown('<div class="sec-hdr">Most dramatic held-out chases (1-click)</div>', unsafe_allow_html=True)
        per_row = 3
        for r0 in range(0, len(DRAMATIC), per_row):
            row_cols = st.columns(per_row, gap="small")
            for j, th in enumerate(DRAMATIC[r0:r0 + per_row]):
                if row_cols[j].button(th["label"], width="stretch", key=f"th_{r0 + j}"):
                    st.session_state["rep_match_id"] = th["match_id"]

    rc1, rc2 = st.columns([0.8, 2.4], gap="medium")
    seasons_avail = sorted(valid_matches["season"].dropna().astype(int).unique().tolist(), reverse=True)
    cur_m = valid_matches[valid_matches["id"] == st.session_state["rep_match_id"]]
    default_season = int(cur_m["season"].iloc[0]) if len(cur_m) else seasons_avail[0]
    sel_season = rc1.selectbox(
        "Filter Season", seasons_avail,
        index=seasons_avail.index(default_season) if default_season in seasons_avail else 0,
        key="rep_season",
    )
    season_matches = valid_matches[valid_matches["season"] == sel_season]
    match_options = {
        int(r["id"]): f"{str(r['date'])[:10]} · {r['team1']} vs {r['team2']} ({r['venue']})"
        for _, r in season_matches.iterrows()
    }
    opt_keys = list(match_options.keys())
    default_idx = opt_keys.index(st.session_state["rep_match_id"]) if st.session_state["rep_match_id"] in opt_keys else 0
    sel_mid = rc2.selectbox(
        "Or Pick Any Historical Match",
        options=opt_keys,
        index=default_idx,
        format_func=lambda x: match_options[x],
        key="rep_match_select",
    )
    st.session_state["rep_match_id"] = sel_mid

    try:
        summary, rep_df, turns, bat_wpa, bowl_wpa = _replay(
            sel_mid, matches, deliveries, LIVE_CTX, len(deliveries)
        )
    except ValueError as exc:
        st.info(f"Match {sel_mid} cannot be replayed ({exc}); showing a demo match instead.")
        sel_mid = DRAMATIC[0]["match_id"] if DRAMATIC else sel_mid
        summary, rep_df, turns, bat_wpa, bowl_wpa = _replay(
            sel_mid, matches, deliveries, LIVE_CTX, len(deliveries)
        )

    n_balls = len(rep_df)
    if st.session_state.get("rep_for") != sel_mid:
        st.session_state.update({"rep_for": sel_mid, "rep_ball": n_balls, "rep_play": False})
        if st.session_state.get("rep_ball_slider") is not None:
            st.session_state["rep_ball_slider"] = n_balls

    top_turn = turns.iloc[0]
    top_bat = bat_wpa.iloc[0]
    top_bowl = bowl_wpa.iloc[0]
    chase_col = _team_color(summary["chasing_team"], "#F9CD05")
    bowl_col = _team_color(summary["bowling_team"], "#38BDF8")
    c_ab, b_ab = _team_abbr(summary["chasing_team"]), _team_abbr(summary["bowling_team"])
    tp_pos = int(rep_df["abs_wpa"].to_numpy().argmax())

    spot_html = "".join([
        _card(
            "Match Outcome & Drama",
            f"{_team_abbr(summary['winner'])} Won",
            f"Target {summary['target']} · {summary['max_swing']*100:.0f} pp max swing",
            "gold",
        ),
        _card(
            "Biggest Turning Point",
            f"{top_turn['wpa']*100:+.1f} pp",
            f"Ov {top_turn['over_label']} · {top_turn['event'][:44]}",
            "good" if top_turn["wpa"] >= 0 else "bad",
        ),
        _card(
            "Clutch MVPs (Total WPA)",
            f"{top_bat['batsman']} ({top_bat['total_wpa']*100:+.1f}pp)",
            f"Top Bowler: {top_bowl['bowler']} ({top_bowl['total_wpa']*100:+.1f}pp)",
            "sky",
        ),
    ])
    st.markdown(f'<div class="grid-3">{spot_html}</div>', unsafe_allow_html=True)

    # The toggle lives outside the fragment so that flipping it triggers a full rerun, which
    # re-creates the fragment with (or without) a run_every timer.
    st.toggle("Auto-play the replay (restarts from ball 0 if at the end)", key="rep_play")
    playing = bool(st.session_state.get("rep_play", False))

    def _scrubber():
        finished_now = False
        if st.session_state.get("rep_play"):
            cur = int(st.session_state.get("rep_ball_slider", n_balls))
            if cur >= n_balls:  # pressing play at the end restarts the replay
                cur = 0
            nxt = cur + 3
            finished = nxt >= n_balls
            st.session_state["rep_ball_slider"] = min(nxt, n_balls)
            if finished:
                st.session_state["rep_play"] = False
                finished_now = True
        elif "rep_ball_slider" not in st.session_state:
            st.session_state["rep_ball_slider"] = n_balls

        k = st.slider("Ball of the chase", 0, n_balls, key="rep_ball_slider")
        st.session_state["rep_ball"] = k
        if finished_now:
            st.rerun()

        if k == 0:
            score, wk, p_now, ev, ovs = 0, 0, float(rep_df["p_before"].iloc[0]), "Chase begins", "0.0"
            delta = 0.0
        else:
            r = rep_df.iloc[k - 1]
            score, wk, p_now, ev = int(r["cum_runs"]), int(r["cum_wkts"]), float(r["p_chase"]), str(r["event"])
            ovs = str(r["over_label"])
            delta = float(r["wpa"])
        p_bowl = 1.0 - p_now
        d_cls = "#10B981" if delta >= 0 else "#EF4444"
        st.markdown(
            f"""
            <div class="scoreboard">
              <div class="sb-teams">
                <span class="team-badge" style="background:{chase_col};">{c_ab}</span>
                <div><span class="sb-score">{score}/{wk}</span>
                <span class="sb-overs">({ovs} ov · Target {summary['target']})</span></div>
              </div>
              <div>
                <div class="sb-eq">{ev}</div>
                <div class="sb-sub">vs {summary['bowling_team']} · ΔWP <span style="color:{d_cls}">{delta*100:+.1f} pp</span></div>
              </div>
            </div>
            <div class="prob-wrap">
              <div class="prob-legend">
                <span><strong style="color:{chase_col}">{summary['chasing_team']}</strong> &nbsp;{p_now:.1%}</span>
                <span>{p_bowl:.1%}&nbsp; <strong style="color:{bowl_col}">{summary['bowling_team']}</strong></span>
              </div>
              <div class="prob-bar">
                <div style="width:{p_now*100:.1f}%;background:{chase_col};"></div>
                <div style="width:{p_bowl*100:.1f}%;background:{bowl_col};"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        x_all = rep_df["over_decimal"]
        y_all = rep_df["p_chase"] * 100.0
        fig_worm = go.Figure()
        fig_worm.add_hline(y=50, line_dash="dash", line_color="rgba(148,163,184,0.35)")
        fig_worm.add_trace(go.Scatter(
            x=x_all, y=y_all, mode="lines", name="Full chase", hoverinfo="skip",
            line=dict(color="rgba(148,163,184,0.35)", width=2, dash="dot"),
        ))
        played = rep_df.iloc[:k]
        if k:
            fig_worm.add_trace(go.Scatter(
                x=played["over_decimal"], y=played["p_chase"] * 100.0, mode="lines",
                name=f"P({summary['chasing_team']} wins)",
                line=dict(color=chase_col, width=3), fill="tozeroy", fillcolor="rgba(249, 205, 5, 0.10)",
                customdata=np.stack(
                    [played["over_label"], played["cum_runs"], played["cum_wkts"], played["event"], played["wpa"] * 100.0],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>Over %{customdata[0]}</b> · Score %{customdata[1]}/%{customdata[2]}<br>"
                    "%{customdata[3]}<br>Win Prob: <b>%{y:.1f}%</b> (ΔWP: %{customdata[4]:+.1f} pp)<extra></extra>"
                ),
            ))
            wk_df = played[played["is_wicket"] == 1]
            if len(wk_df):
                fig_worm.add_trace(go.Scatter(
                    x=wk_df["over_decimal"], y=wk_df["p_chase"] * 100.0, mode="markers", name="Wicket",
                    marker=dict(color="#EF4444", size=8, line=dict(color="#FFFFFF", width=1.2)),
                    text=wk_df["event"], hovertemplate="<b>WICKET</b> · %{text}<br>Win Prob: %{y:.1f}%<extra></extra>",
                ))
            if tp_pos < k:
                tp_row = rep_df.iloc[tp_pos]
                fig_worm.add_trace(go.Scatter(
                    x=[tp_row["over_decimal"]], y=[tp_row["p_chase"] * 100.0], mode="markers", name="Top Turning Point",
                    marker=dict(color="#F9CD05", size=14, symbol="star", line=dict(color="#060A16", width=1.2)),
                    hovertemplate=f"<b>TOP TURNING POINT (Ov {tp_row['over_label']})</b><br>{tp_row['event']}<br>ΔWP: {tp_row['wpa']*100:+.1f} pp<extra></extra>",
                ))
        fig_worm.add_trace(go.Scatter(
            x=[float(rep_df.iloc[k - 1]["over_decimal"]) if k else 0.0], y=[p_now * 100.0], mode="markers", name="Now", showlegend=False,
            marker=dict(color="#F8FAFC", size=11, line=dict(color=chase_col, width=3)), hoverinfo="skip",
        ))
        fig_worm.update_xaxes(title="Overs Completed", range=[0, 20.2])
        fig_worm.update_yaxes(title=f"{summary['chasing_team']} Win Prob (%)", range=[0, 102])
        _dark_fig(
            fig_worm, height=350,
            title=f"{summary['chasing_team']} chasing {summary['target']} vs {summary['bowling_team']} ({summary['venue']})",
        )
        st.plotly_chart(fig_worm, width="stretch", key="worm_chart")

    st.fragment(run_every=0.45 if playing else None)(_scrubber)()

    st.markdown('<div class="sec-hdr">Top 5 Match-Turning Deliveries (by |ΔWP|)</div>', unsafe_allow_html=True)
    turns_disp = turns.rename(columns={
        "over_label": "Over", "cum_runs": "Runs", "cum_wkts": "Wkts",
        "event": "Delivery Event", "p_before": "WP Before", "p_chase": "WP After", "wpa": "ΔWP",
    })
    turns_disp["WP Before"] = turns_disp["WP Before"].map(lambda v: f"{v:.1%}")
    turns_disp["WP After"] = turns_disp["WP After"].map(lambda v: f"{v:.1%}")
    turns_disp["ΔWP"] = turns_disp["ΔWP"].map(lambda v: f"{v*100:+.1f} pp")
    st.dataframe(turns_disp, width="stretch", hide_index=True)

    w1, w2 = st.columns(2, gap="large")
    with w1:
        st.markdown('<div class="sec-hdr">Chasing Batters — Win Probability Added</div>', unsafe_allow_html=True)
        b_show = bat_wpa.head(6).copy()
        b_show["total_wpa"] = b_show["total_wpa"].map(lambda v: f"{v*100:+.1f} pp")
        b_show["peak_play"] = b_show["peak_play"].map(lambda v: f"{v*100:+.1f} pp")
        st.dataframe(
            b_show.rename(columns={"batsman": "Batter", "balls": "Balls", "runs": "Runs", "total_wpa": "Total WPA", "peak_play": "Peak Ball"}),
            width="stretch", hide_index=True,
        )
    with w2:
        st.markdown('<div class="sec-hdr">Defending Bowlers — Win Probability Added</div>', unsafe_allow_html=True)
        bw_show = bowl_wpa.head(6).copy()
        bw_show["total_wpa"] = bw_show["total_wpa"].map(lambda v: f"{v*100:+.1f} pp")
        bw_show["peak_play"] = bw_show["peak_play"].map(lambda v: f"{v*100:+.1f} pp")
        st.dataframe(
            bw_show.rename(columns={"bowler": "Bowler", "balls": "Balls", "runs_conceded": "Runs", "wickets": "Wkts", "total_wpa": "Total WPA", "peak_play": "Peak Ball"}),
            width="stretch", hide_index=True,
        )


# =============================================================================
# TABS — NEXT BALL, PLAYER IMPACT, PHASE ANALYTICS
# =============================================================================
NB_ARTIFACT, PLAYER_RATINGS, PLAYER_IMPACT = _load_extras()
_ui = UI(
    card=_card, howto=_howto, dark_fig=_dark_fig, pad_axis=_pad_bar_axis,
    teams=ORDERED_TEAMS, venues=ORDERED_VENUES, venue_avg=VENUE_AVG,
    bat_strength=CHASE_STR, bowl_strength=BOWL_STR, global_mean=GLOBAL_MEAN,
)
with tab_next:
    render_next_ball(_ui, NB_ARTIFACT, PLAYER_RATINGS, metrics.get("nextball_model"))
with tab_players:
    render_players(_ui, PLAYER_IMPACT)
with tab_phase:
    render_phases(_ui, _phase_frame(matches, deliveries, len(deliveries)))

# =============================================================================
# TAB 3 — PRE-MATCH FORECAST (Detrended Par + Tale of the Tape)
# =============================================================================
with tab_pre:
    sm = metrics["score_model"]
    wm = metrics["winprob_model"]
    _howto(
        "Before the toss, franchise and venue history carry very little signal. This tab is deliberately an "
        "<b>honest baseline</b>: the score forecast is the best model selected on a validation block "
        f"(<b>{sm['selected'].replace('_', ' ')}</b>) and the win forecast is shown with its real hold-out accuracy."
    )
    c1, c2, c3 = st.columns(3, gap="medium")
    team_a = c1.selectbox("Team Batting First", ORDERED_TEAMS, index=0, key="pre_a")
    team_b = c2.selectbox("Team Bowling First", ORDERED_TEAMS, index=1, key="pre_b")
    venue = c3.selectbox("Venue", ORDERED_VENUES, index=0, key="pre_v")

    if team_a == team_b:
        st.warning("Select two different franchises to compute a pre-match forecast.")
    else:
        feat1 = store.row(team_a, team_b, venue)
        feat2 = store.row(team_b, team_a, venue)
        f1 = feat1.iloc[0]
        f2 = feat2.iloc[0]

        pred_inn1 = float(score_model.predict(feat1.values)[0])
        sigma_r = float(sm["resid_std"])
        lo1, hi1 = pred_inn1 - 1.282 * sigma_r, pred_inn1 + 1.282 * sigma_r
        p_a_win = float(win_model.predict_proba(feat1.values)[0, 1])
        p_b_win = 1.0 - p_a_win
        elo_diff = float(f1["elo_diff"])
        a_col = _team_color(team_a, "#F9CD05")
        b_col = _team_color(team_b, "#38BDF8")

        pre_cards = "".join([
            _card(
                f"Projected 1st-Inn Total ({_team_abbr(team_a)})",
                f"{pred_inn1:.0f} runs",
                f"Nominal 80% PI: {lo1:.0f} – {hi1:.0f} (hold-out coverage {sm['pi80_coverage']:.0%}) · {sm['selected'].replace('_', ' ')}",
                "gold",
            ),
            _card(
                "Venue & Era Par",
                f"{f1['venue_factor']:.0f} runs",
                f"Recent 40-match league par: {f1['recent_league_avg']:.0f}",
                "sky",
            ),
            _card(
                "Elo Strength Edge",
                f"{elo_diff:+.0f} Elo",
                f"{_team_abbr(team_a)} {f1['batting_elo']:.0f} vs {_team_abbr(team_b)} {f1['bowling_elo']:.0f}",
                "good" if elo_diff >= 0 else "bad",
            ),
        ])
        st.markdown(f'<div class="grid-3">{pre_cards}</div>', unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="prob-wrap">
              <div class="prob-legend">
                <span><strong style="color:{a_col}">{team_a} (Bats 1st)</strong> &nbsp;{p_a_win:.1%}</span>
                <span>{p_b_win:.1%}&nbsp; <strong style="color:{b_col}">{team_b} (Chases)</strong></span>
              </div>
              <div class="prob-bar">
                <div style="width:{p_a_win*100:.1f}%;background:{a_col};"></div>
                <div style="width:{p_b_win*100:.1f}%;background:{b_col};"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Tale of the Tape Comparison Chart
        comp_metrics = ["EWMA Batting Avg", "Last-5 Form (Runs)", "Venue Batting Avg", "H2H Win Share (%)"]
        vals_a = [f1["batting_team_strength"], f1["batting_recent_form"], f1["bat_at_venue"], f1["h2h_bat_share"] * 100.0]
        vals_b = [f2["batting_team_strength"], f2["batting_recent_form"], f2["bat_at_venue"], f2["h2h_bat_share"] * 100.0]

        fig_tape = go.Figure()
        fig_tape.add_trace(go.Bar(name=_team_abbr(team_a), x=comp_metrics, y=vals_a, marker_color=a_col, text=[f"{v:.1f}" for v in vals_a], textposition="outside"))
        fig_tape.add_trace(go.Bar(name=_team_abbr(team_b), x=comp_metrics, y=vals_b, marker_color=b_col, text=[f"{v:.1f}" for v in vals_b], textposition="outside"))
        fig_tape.update_layout(barmode="group", legend=dict(orientation="h", y=-0.28, yanchor="top", x=0))
        _dark_fig(fig_tape, height=300, title="Pre-Match Tale of the Tape (Strictly Point-in-Time Features)")
        st.plotly_chart(fig_tape, width="stretch")

        lo_a, hi_a = wm["accuracy_ci95"]
        st.info(
            f"Honest evaluation: on the 2023+ hold-out ({wm['n_test']} matches) pre-match win accuracy is "
            f"{wm['accuracy']:.1%} (95% CI {lo_a:.0%}–{hi_a:.0%}; base rate {wm['base_rate']:.1%}), ROC-AUC {wm['roc_auc']:.2f} "
            f"and the score forecast RMSE is {sm['rmse']:.1f} runs vs {sm['baseline_rmse']:.1f} for the rolling league par. "
            "Rosters reset every mega-auction and toss/dew/squad news dominate, so use the Live tab once play begins."
        )


# =============================================================================
# TAB 4 — HISTORICAL CONTEXT & BATTER-VS-BOWLER MATCHUPS
# =============================================================================
with tab_hist:
    _howto("Franchise head-to-head, venue scoring profile and a batter-vs-bowler explorer over every IPL delivery.")
    c1, c2, c3 = st.columns(3, gap="medium")
    team_a = c1.selectbox("Franchise A", ORDERED_TEAMS, index=0, key="hist_a")
    team_b = c2.selectbox("Franchise B", ORDERED_TEAMS, index=1, key="hist_b")
    venue = c3.selectbox("Stadium", ORDERED_VENUES, index=0, key="hist_v")

    h_col1, h_col2 = st.columns([1.05, 1.35], gap="large")
    with h_col1:
        st.markdown(f'<div class="sec-hdr">Franchise Head-to-Head — {_team_abbr(team_a)} vs {_team_abbr(team_b)}</div>', unsafe_allow_html=True)
        if team_a == team_b:
            st.warning("Pick two different franchises for H2H.")
        else:
            h2h = matches[
                ((matches["team1"] == team_a) & (matches["team2"] == team_b))
                | ((matches["team1"] == team_b) & (matches["team2"] == team_a))
            ]
            h2h = h2h[h2h["winner"].isin([team_a, team_b])]
            if len(h2h):
                wa = int((h2h["winner"] == team_a).sum())
                wb = int((h2h["winner"] == team_b).sum())
                n_ties = int((h2h["result_type"].fillna("") == "tie").sum()) if "result_type" in h2h.columns else 0
                sub_lbl = f"completed ({n_ties} Super Over)" if n_ties else "completed"
                h2h_html = "".join([
                    _card("Matches", str(len(h2h)), sub_lbl),
                    _card(f"{_team_abbr(team_a)} Wins", str(wa), f"{wa/len(h2h):.1%} win rate", "gold"),
                    _card(f"{_team_abbr(team_b)} Wins", str(wb), f"{wb/len(h2h):.1%} win rate", "sky"),
                ])
                st.markdown(f'<div class="grid-3">{h2h_html}</div>', unsafe_allow_html=True)
            else:
                st.info(f"No historical fixtures between {team_a} and {team_b}.")

        v_inn = innings[(innings["venue"] == venue) & (innings["inning"] == 1)]
        if len(v_inn):
            st.markdown(f'<div class="sec-hdr">Venue Scoring Profile — {venue}</div>', unsafe_allow_html=True)
            v_html = "".join([
                _card("Avg 1st Inn", f"{v_inn['innings_total'].mean():.1f}", "runs", "gold"),
                _card("Std Dev", f"{v_inn['innings_total'].std():.1f}", "runs (spread of 1st-inn totals)"),
                _card("Sample Size", str(len(v_inn)), "matches"),
            ])
            st.markdown(f'<div class="grid-3">{v_html}</div>', unsafe_allow_html=True)

    with h_col2:
        v_inn = innings[(innings["venue"] == venue) & (innings["inning"] == 1)]
        if len(v_inn):
            fig_v = go.Figure(
                go.Histogram(x=v_inn["innings_total"], nbinsx=22, marker_color="#F9CD05", opacity=0.85)
            )
            fig_v.add_vline(x=float(v_inn["innings_total"].mean()), line_dash="dash", line_color="#38BDF8")
            fig_v.update_xaxes(title="1st-Innings Total (runs)")
            fig_v.update_yaxes(title="Matches")
            _dark_fig(fig_v, height=295, title=f"1st-Innings Score Distribution at {venue}")
            st.plotly_chart(fig_v, width="stretch")

    # Batter vs. Bowler Explorer with Iconic Rivalry Presets
    st.markdown(f'<div class="sec-hdr" style="margin-top:0.8rem;">Batter vs. Bowler Matchup Explorer ({len(deliveries):,} deliveries)</div>', unsafe_allow_html=True)
    top_batters, top_bowlers = _top_players(deliveries, len(deliveries))

    if "m_bat" not in st.session_state:
        st.session_state["m_bat"] = "V Kohli" if "V Kohli" in top_batters else top_batters[0]
    if "m_bowl" not in st.session_state:
        st.session_state["m_bowl"] = "RA Jadeja" if "RA Jadeja" in top_bowlers else top_bowlers[0]

    r1, r2, r3 = st.columns(3, gap="small")
    if r1.button("V Kohli vs RA Jadeja", width="stretch"):
        st.session_state["m_bat"], st.session_state["m_bowl"] = "V Kohli", "RA Jadeja"
    if r2.button("RG Sharma vs SP Narine", width="stretch"):
        st.session_state["m_bat"], st.session_state["m_bowl"] = "RG Sharma", "SP Narine"
    if r3.button("KL Rahul vs JJ Bumrah", width="stretch"):
        st.session_state["m_bat"], st.session_state["m_bowl"] = "KL Rahul", "JJ Bumrah"

    mc1, mc2 = st.columns(2, gap="medium")
    sel_bat = mc1.selectbox("Batter (Top 120)", top_batters, key="m_bat")
    sel_bowl = mc2.selectbox("Bowler (Top 120)", top_bowlers, key="m_bowl")

    mu = deliveries[
        deliveries["inning"].isin([1, 2])
        & (deliveries["batsman"] == sel_bat)
        & (deliveries["bowler"] == sel_bowl)
    ].copy()
    if len(mu):
        mu["_wkt"] = (is_bowler_wicket(mu) & (mu["player_dismissed"] == mu["batsman"])).astype(int)
        faced = is_batter_ball(mu)
        mu["_faced"] = faced.astype(int)
        balls_faced = int(mu["_faced"].sum())
        runs_scored = int(mu["batsman_runs"].sum())
        dismissals = int(mu["_wkt"].sum())
        dots = int((faced & (mu["batsman_runs"] == 0) & (mu["extra_runs"] == 0)).sum())
        sr = 100.0 * runs_scored / max(balls_faced, 1)
        boundaries = int(mu["batsman_runs"].isin([4, 6]).sum())

        mu_html = "".join([
            _card("Runs (Balls)", f"{runs_scored} ({balls_faced}b)", f"{boundaries} boundaries", "gold"),
            _card("Strike Rate", f"{sr:.1f}", "runs per 100 balls", "good" if sr >= 130 else ""),
            _card("Dismissals", str(dismissals), f"{runs_scored/dismissals:.1f} runs per dismissal" if dismissals else "Avg: no dismissals", "bad" if dismissals >= 3 else ""),
            _card("Dot Ball %", f"{100.0 * dots / max(balls_faced, 1):.1f}%", "% of balls faced scoring 0 runs"),
        ])
        st.markdown(f'<div class="grid-4">{mu_html}</div>', unsafe_allow_html=True)

        # Phase Breakdown (Powerplay / Middle / Death)
        mu["phase"] = pd.cut(mu["over"], bins=[-1, 5, 14, 25], labels=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"])
        ph = mu.groupby("phase", observed=False).agg(
            balls=("_faced", "sum"),
            runs=("batsman_runs", "sum"),
            wkts=("_wkt", "sum"),
        ).reset_index()
        ph["sr"] = np.where(ph["balls"] > 0, 100.0 * ph["runs"] / ph["balls"], 0.0)

        fig_ph = go.Figure(
            go.Bar(
                x=ph["phase"].astype(str),
                y=ph["sr"],
                marker_color=["#38BDF8", "#F9CD05", "#EF4444"],
                text=[f"SR {r.sr:.0f} ({int(r.runs)}r / {int(r.balls)}b, {int(r.wkts)}w)" for _, r in ph.iterrows()],
                textposition="outside",
            )
        )
        fig_ph.update_yaxes(title="Strike Rate")
        _dark_fig(fig_ph, height=250, title=f"Phase-by-Phase Strike Rate: {sel_bat} vs {sel_bowl}")
        st.plotly_chart(fig_ph, width="stretch")
    else:
        st.info(f"No head-to-head IPL deliveries found between {sel_bat} and {sel_bowl}.")


# =============================================================================
# TAB 5 — MODEL CARD & CONCEPT-DRIFT MONITOR
# =============================================================================
with tab_card:
    sm = metrics["score_model"]
    wm = metrics["winprob_model"]
    im = metrics["first_innings_score_model"]
    base_lr = next((v for k, v in lm.get("baselines", {}).items() if k.startswith("Logistic")), None)
    base_rate_m = lm.get("baselines", {}).get("Base rate")

    _howto(
        "Everything below is measured on matches the model never saw (chronological 2023+ hold-out). "
        "Model choice was made on an earlier validation block, and every headline number carries a "
        "match-clustered bootstrap 95% interval. A model only counts if it beats the simple baselines."
    )

    lift_ll = (base_lr["log_loss"] - lm["log_loss"]) if base_lr else float("nan")
    mc_cards = "".join([
        _card("Live Final-Over Acc", f"{final_acc:.1%}",
              f"95% CI {final_stage.get('accuracy_ci95', [float('nan')] * 2)[0]:.0%}–{final_stage.get('accuracy_ci95', [float('nan')] * 2)[1]:.0%} · AUC {final_stage.get('roc_auc', float('nan')):.3f}", "gold"),
        _card("Live Log-Loss", f"{lm['log_loss']:.3f}",
              f"Brier {lm['brier_score']:.3f} · ECE {lm['ece']:.3f}", "good"),
        _card("Lift vs 4-var Baseline", f"{lift_ll:+.3f} LL",
              f"baseline {base_lr['log_loss']:.3f} · acc {base_lr['accuracy']:.1%}" if base_lr else "", "sky"),
        _card("Impact Player Drift", f"PSI {inn1_psi:.2f}", f"{inn1_shift:+.1f} run shift (2023+)",
              "bad" if worst_status == "SIGNIFICANT_DRIFT" else "gold"),
    ])
    st.markdown(f'<div class="grid-4">{mc_cards}</div>', unsafe_allow_html=True)

    # ---- Model vs baselines table -------------------------------------------------------
    st.markdown('<div class="sec-hdr">Live chase model vs. baselines (2023+ hold-out, 95% match-clustered CI)</div>', unsafe_allow_html=True)

    def _row(name: str, m: dict, hi: bool = False) -> str:
        ci = m.get("ci95", {})
        return (
            f'<tr class="{"hi" if hi else ""}"><td>{name}</td>'
            f'<td>{m["accuracy"]:.1%} {_ci_txt(ci.get("accuracy"))}</td>'
            f'<td>{m["log_loss"]:.3f} {_ci_txt(ci.get("log_loss"), 1.0, "{:.3f}", "")}</td>'
            f'<td>{m["brier_score"]:.3f}</td><td>{m["roc_auc"]:.3f}</td></tr>'
        )

    rows_html = _row(f"Selected: {str(lm.get('model', 'model')).replace('_', ' ')}", lm, hi=True)
    for bname, bm in lm.get("baselines", {}).items():
        rows_html += _row(bname, bm)
    st.markdown(
        '<table class="tbl"><tr><th>Model</th><th>Accuracy</th><th>Log-loss</th><th>Brier</th><th>ROC-AUC</th></tr>'
        + rows_html + "</table>",
        unsafe_allow_html=True,
    )

    cand = lm.get("candidates", {})
    if cand:
        with st.expander("All candidates considered (selected on validation log-loss, not on the test set)"):
            cdf = pd.DataFrame(cand).T.reset_index().rename(columns={
                "index": "Candidate", "val_log_loss": "Validation LL",
                "test_log_loss": "Hold-out LL", "test_accuracy": "Hold-out Acc",
            })
            st.dataframe(cdf, width="stretch", hide_index=True)

    m_col1, m_col2 = st.columns(2, gap="large")
    with m_col1:
        stages = list(lm["accuracy_by_stage"].keys())
        accs = [lm["accuracy_by_stage"][st_]["accuracy"] * 100.0 for st_ in stages]
        fig_st = go.Figure()
        fig_st.add_trace(go.Bar(x=stages, y=accs, name="Selected model", marker_color="#F9CD05",
                                text=[f"{v:.0f}%" for v in accs], textposition="outside"))
        if base_lr:
            b_acc = [base_lr["accuracy_by_stage"].get(st_, {}).get("accuracy", float("nan")) * 100.0 for st_ in stages]
            fig_st.add_trace(go.Scatter(x=stages, y=b_acc, name="4-var logistic baseline", mode="lines+markers",
                                        line=dict(color="#38BDF8", width=2.5, dash="dot")))
        fig_st.update_xaxes(title="Chase Stage (Overs Completed)")
        fig_st.update_yaxes(title="Accuracy (%)", range=[55, 102])
        fig_st.update_layout(legend=dict(orientation="h", y=-0.28, yanchor="top", x=0))
        _dark_fig(fig_st, height=320, title="Accuracy by stage of chase vs. baseline (hold-out)")
        st.plotly_chart(fig_st, width="stretch")

    with m_col2:
        rel = pd.DataFrame(lm.get("reliability", []))
        fig_rel = go.Figure()
        fig_rel.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Perfect calibration",
                                     line=dict(color="rgba(148,163,184,0.6)", dash="dash")))
        if len(rel):
            fig_rel.add_trace(go.Scatter(
                x=rel["mean_pred"] * 100, y=rel["observed"] * 100, mode="lines+markers", name="Model",
                line=dict(color="#10B981", width=3),
                marker=dict(size=(6 + 22 * rel["n"] / rel["n"].max()), color="#F9CD05"),
                customdata=rel["n"], hovertemplate="Predicted %{x:.0f}% → observed %{y:.0f}%<br>n=%{customdata:,} balls<extra></extra>",
            ))
        fig_rel.update_xaxes(title="Predicted win probability (%)", range=[0, 100])
        fig_rel.update_yaxes(title="Observed win frequency (%)", range=[0, 100])
        fig_rel.update_layout(legend=dict(orientation="h", y=-0.28, yanchor="top", x=0))
        _dark_fig(fig_rel, height=320, title=f"Reliability curve (ECE {lm['ece']:.3f}; marker size = sample count)")
        st.plotly_chart(fig_rel, width="stretch")

    # ---- Regression + pre-match baselines -----------------------------------------------
    st.markdown('<div class="sec-hdr">Score models and pre-match win model vs. naive baselines</div>', unsafe_allow_html=True)
    reg_rows = (
        f'<tr class="hi"><td>Live 1st-innings projection ({im.get("model", "HistGB")})</td>'
        f'<td>{im["rmse"]:.1f} {_ci_txt(im.get("rmse_ci95"), 1.0, "{:.1f}", "")}</td>'
        f'<td>{im["baseline_rmse"]:.1f} ({im["baseline_name"]})</td><td>{im["pi80_coverage"]:.0%}</td></tr>'
        f'<tr><td>Pre-match 1st-innings score ({sm["selected"].replace("_", " ")})</td>'
        f'<td>{sm["rmse"]:.1f} {_ci_txt(sm.get("rmse_ci95"), 1.0, "{:.1f}", "")}</td>'
        f'<td>{sm["baseline_rmse"]:.1f} ({sm["baseline_name"]})</td><td>{sm["pi80_coverage"]:.0%}</td></tr>'
    )
    st.markdown(
        '<table class="tbl"><tr><th>Regression task</th><th>RMSE (runs)</th><th>Naive baseline RMSE</th><th>Nominal-80% PI coverage</th></tr>'
        + reg_rows + "</table>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="howto">Pre-match win probability: accuracy <b>{wm["accuracy"]:.1%}</b> {_ci_txt(wm.get("accuracy_ci95"))} '
        f'vs base rate {wm["base_rate"]:.1%}; ROC-AUC {wm["roc_auc"]:.2f}; log-loss {wm["log_loss"]:.3f} vs {wm["baseline_log_loss"]:.3f} for a constant. '
        "There is no usable pre-match signal from franchise-and-venue features alone, and the model card says so. "
        "Prediction intervals under-cover after the 2023 scoring jump, which is exactly what the drift monitor below flags.</div>",
        unsafe_allow_html=True,
    )

    # ---- Drift ----------------------------------------------------------------------------
    d_col1, d_col2 = st.columns([1.1, 1.0], gap="large")
    with d_col1:
        trend_df = pd.DataFrame(drift_summary["season_trend"])
        fig_drift = go.Figure()
        fig_drift.add_vrect(
            x0=2022.5, x1=max(trend_df["season"]) + 0.5,
            fillcolor="rgba(239, 68, 68, 0.14)", line_width=0,
        )
        fig_drift.add_annotation(
            x=2022.3, y=1.0, xref="x", yref="paper", xanchor="right", yanchor="top",
            text="Impact Player era (2023+) →", showarrow=False, font=dict(color="#EF4444", size=11),
        )
        fig_drift.add_trace(go.Scatter(
            x=trend_df["season"], y=trend_df["mean_inn1"], mode="lines+markers",
            line=dict(color="#38BDF8", width=3), marker=dict(size=7, color="#F9CD05"), name="Mean 1st-Inn Runs",
        ))
        fig_drift.update_xaxes(title="IPL Season", range=[float(trend_df["season"].min()) - 0.5, float(trend_df["season"].max()) + 0.5], dtick=2)
        fig_drift.update_yaxes(title="Avg 1st-Innings Runs")
        _dark_fig(fig_drift, height=300, title="Concept-drift monitor: league scoring inflation")
        st.plotly_chart(fig_drift, width="stretch")
    with d_col2:
        d_rows = "".join(
            f'<tr><td>{_drift_dot(m["status"])}{m["metric"]}</td><td>{m["baseline_mean"]:.1f} → {m["current_mean"]:.1f}</td>'
            f'<td>{m["shift"]:+.1f}</td><td>{m["psi"]:.2f}</td></tr>'
            for m in drift_summary["metrics"]
        )
        st.markdown('<div class="sec-hdr">Drift audit: 2008–2022 vs 2023+</div>', unsafe_allow_html=True)
        st.markdown(
            '<table class="tbl"><tr><th>Metric</th><th>Mean</th><th>Shift</th><th>PSI</th></tr>' + d_rows + "</table>"
            '<div class="ci">PSI &lt; 0.10 stable · 0.10–0.25 moderate · &ge; 0.25 significant</div>',
            unsafe_allow_html=True,
        )

    render_model_card_extras(metrics)

    _hist_path = ROOT / "reports" / "drift_history.csv"
    if _hist_path.exists():
        with st.expander("Monitoring log: drift snapshots taken after each data sync"):
            _hist = pd.read_csv(_hist_path)
            st.caption(
                "A scheduled GitHub Action appends one row whenever new Cricsheet matches arrive. "
                "PSI is era-split (2008-2022 vs 2023+); the last column is the newest season alone "
                "(blank until it has 30+ innings)."
            )
            _cols = ["snapshot_utc", "data_through", "n_matches", "psi_inn1_total", "psi_inn2_total",
                     "psi_powerplay", "psi_boundary", "psi_inn1_latest_season"]
            st.dataframe(_hist[[c for c in _cols if c in _hist.columns]].tail(12).iloc[::-1],
                         hide_index=True, width="stretch")

    with st.expander("Provenance, API & architecture"):
        st.markdown(
            f"""
            - **Data:** {meta.get('n_matches', len(matches)):,} matches / {meta.get('n_deliveries', len(deliveries)):,} deliveries, through {meta.get('data_through', 'n/a')} (seasons {meta.get('first_season', '?')}-{meta.get('last_season', '?')}).
            - **Trained:** {meta.get('trained_at', 'n/a')} with scikit-learn {meta.get('sklearn_version', '?')}.
            - **Protocol:** chronological fit / validation / test; point-in-time features (enforced by invariance tests); boosting iterations and model family chosen on validation only.
            - **FastAPI** (`uvicorn src.api:app`): `GET /health`, `GET /v1/metadata`, `POST /v1/predict/live`, `POST /v1/predict/first-innings`, `POST /v1/predict/prematch`, `GET /v1/matches/{{id}}/replay`, `GET /v1/monitoring/drift`. Unknown teams or venues return HTTP 422 with the valid names.
            """
        )

st.markdown(
    '<div class="web-cta">'
    "<div>"
    '<div class="web-cta-title">View the dashboard with our custom web frontend &amp; interactive plots</div>'
    '<div class="web-cta-sub">Team-themed UI, smooth custom charts, instant sliders, and one-click shareable match views — '
    '<a href="https://simply-mihir.github.io/ipl-analytics/" target="_blank" rel="noopener noreferrer" '
    'style="color:#F9CD05;text-decoration:none;">simply-mihir.github.io/ipl-analytics</a></div>'
    "</div>"
    '<a class="web-cta-btn" href="https://simply-mihir.github.io/ipl-analytics/" target="_blank" rel="noopener noreferrer">'
    "Open Web Dashboard &#8599;</a>"
    "</div>"
    f'<div class="app-footer">IPL Match Intelligence · data through {meta.get("data_through", "n/a")} · model trained {meta.get("trained_at", "n/a")} · '
    '<a href="https://simply-mihir.github.io/ipl-analytics/" target="_blank" rel="noopener noreferrer" style="color:#F9CD05;text-decoration:none;">Web app</a> · '
    '<a href="https://github.com/simply-mihir/ipl-analytics" target="_blank" rel="noopener noreferrer" style="color:#F9CD05;text-decoration:none;">GitHub</a> · '
    '<a href="https://simply-mihir-ipl-analytics-api.hf.space/docs" target="_blank" rel="noopener noreferrer" style="color:#F9CD05;text-decoration:none;">Live API docs</a></div>',
    unsafe_allow_html=True,
)
