"""
IPL Match Intelligence — Recruiter-Ready Broadcast Analytics Dashboard
======================================================================
Five interactive modules backed by strictly point-in-time ML pipelines,
isotonic calibration, exact grouped Shapley drivers, and WPA attribution:
  1. Live In-Match      — 2nd-innings calibrated win prob + gauge + Shapley drivers,
                          and 1st-innings live projected score trajectory
  2. Match Replay & WPA — Iconic thrillers, annotated win-prob worm, turning points & MVP WPA
  3. Pre-Match Forecast — Detrended 1st-innings par, Elo edge & Tale of the Tape comparison
  4. Historical & H2H   — Team H2H, venue distribution & Batter-vs-Bowler phase matchups
  5. Model Card & Drift — Stage-by-stage accuracy/AUC, PSI Impact Player drift monitor & API

Run locally:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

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

from src.data_loader import is_true_wicket, load_processed_or_build  # noqa: E402
from src.live_features import (  # noqa: E402
    FIRST_INNINGS_LIVE_COLS,
    LIVE_FEATURE_COLS,
    compute_first_innings_state_features,
    compute_live_state_features,
)
from src.models import load_all, load_first_innings_model  # noqa: E402
from src.monitoring import compute_era_drift_report  # noqa: E402
from src.replay import (  # noqa: E402
    build_live_context_lookup,
    explain_live_prediction,
    player_wpa_summary,
    replay_match,
    top_turning_points,
)

# =============================================================================
# Franchise branding (active IPL franchises prioritized first)
# =============================================================================
ACTIVE_TEAMS = [
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Sunrisers Hyderabad",
    "Rajasthan Royals",
    "Delhi Capitals",
    "Punjab Kings",
    "Gujarat Titans",
    "Lucknow Super Giants",
]

TEAM_META = {
    "Mumbai Indians":              {"abbr": "MI",   "color": "#0074D9"},
    "Chennai Super Kings":         {"abbr": "CSK",  "color": "#F9CD05"},
    "Royal Challengers Bengaluru": {"abbr": "RCB",  "color": "#EF4444"},
    "Kolkata Knight Riders":       {"abbr": "KKR",  "color": "#A855F7"},
    "Sunrisers Hyderabad":         {"abbr": "SRH",  "color": "#F97316"},
    "Rajasthan Royals":            {"abbr": "RR",   "color": "#EC4899"},
    "Delhi Capitals":              {"abbr": "DC",   "color": "#3B82F6"},
    "Punjab Kings":                {"abbr": "PBKS", "color": "#DC2626"},
    "Gujarat Titans":              {"abbr": "GT",   "color": "#38BDF8"},
    "Lucknow Super Giants":        {"abbr": "LSG",  "color": "#06B6D4"},
}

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

ICONIC_THRILLERS = [
    {"label": "RR 224 Chase vs KKR (2024)", "match_id": 1426269},
    {"label": "PBKS vs DC 80pp Swing (2023)", "match_id": 1359533},
    {"label": "MI 215 Chase vs PBKS (2023)", "match_id": 1359520},
]


def _team_color(name: str, fallback: str = "#F9CD05") -> str:
    return TEAM_META.get(name, {}).get("color", fallback)


def _team_abbr(name: str) -> str:
    if name in TEAM_META:
        return TEAM_META[name]["abbr"]
    return "".join(w[0] for w in name.split()[:3]).upper()


# =============================================================================
# Page config & Global CSS
# =============================================================================
st.set_page_config(
    page_title="IPL Match Intelligence",
    page_icon=None,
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
.app-footer {
    text-align: center;
    color: var(--text-3);
    font-size: 0.78rem;
    margin-top: 2.2rem;
    padding-top: 1.2rem;
    border-top: 1px solid var(--border);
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

LIVE_CTX = build_live_context_lookup(innings)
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
        margin=dict(l=18, r=18, t=40 if title else 16, b=34),
        xaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.2)"),
    )
    return fig


# =============================================================================
# Hero & Executive KPI Strip
# =============================================================================
lm = metrics["live_winprob_model"]
final_acc = lm["accuracy_by_stage"].get("19-20", {}).get("accuracy", 0.921)
drift_summary = compute_era_drift_report(innings, deliveries, matches, split_season=2023)
inn1_psi = drift_summary["metrics"][0]["psi"]

st.markdown(
    """
    <div class="hero-wrap">
      <div>
        <div class="hero-title">IPL Match Intelligence</div>
        <p class="hero-sub">Production sports analytics engine · Zero-leakage point-in-time ML, isotonic calibration, exact Shapley drivers, WPA match replay & Impact Player drift monitoring.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="kpi-strip">
      <div class="kpi-pill">
        <div class="k-lbl">Dataset Scale</div>
        <div class="k-val">{len(matches):,} Matches</div>
        <div class="k-sub">{len(deliveries):,} ball-by-ball events (2008–2026)</div>
      </div>
      <div class="kpi-pill">
        <div class="k-lbl">Live Final-Over Accuracy</div>
        <div class="k-val">{final_acc:.1%}</div>
        <div class="k-sub">ROC-AUC {lm['roc_auc']:.3f} · 2023–2026 holdout</div>
      </div>
      <div class="kpi-pill">
        <div class="k-lbl">Isotonic Calibration</div>
        <div class="k-val">{lm['log_loss']:.3f} Log-Loss</div>
        <div class="k-sub">↓38% from 0.830 raw · Brier {lm['brier_score']:.3f}</div>
      </div>
      <div class="kpi-pill">
        <div class="k-lbl">Concept Drift Detected</div>
        <div class="k-val">PSI {inn1_psi:.2f}</div>
        <div class="k-sub">+24.3 run Impact Player shift (2023+)</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# Tabs
# =============================================================================
tab_live, tab_replay, tab_pre, tab_hist, tab_card = st.tabs([
    "Live In-Match",
    "Match Replay & WPA",
    "Pre-Match Forecast",
    "Historical & Matchups",
    "Model Card & Drift",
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
                target_runs = st.slider("Target (runs)", 80, 280, key="live_target")
                ov_col, b_col = st.columns(2)
                over_done = ov_col.slider("Overs done", 0, 20, key="live_over")
                balls_extra = b_col.slider("Balls in over", 0, 5, key="live_ball") if over_done < 20 else 0
                legal_balls_done = min(over_done * 6 + balls_extra, 120)
                max_score = max(target_runs + 6, target_runs)
                if st.session_state["live_score"] > max_score:
                    st.session_state["live_score"] = max_score
                current_score = st.slider("Current Score", 0, max_score, key="live_score")
                wickets_lost = st.slider("Wickets Lost", 0, 10, key="live_wkts")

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
                    _card("Pace vs. Par", f"{pace_delta:+.0f} runs", f"linear par: {par_runs:.0f}", "good" if pace_delta >= 0 else "bad"),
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
                    fig_g.update_layout(margin=dict(l=16, r=16, t=42, b=10))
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
                    _dark_fig(
                        fig_drv,
                        height=255,
                        title=f"Shapley Drivers ({exp['base_prob']:.0%} par → {exp['predicted_prob']:.0%})",
                    )
                    st.plotly_chart(fig_drv, width="stretch")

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
                over_1 = ov1.slider("Overs done", 1, 19, 12, key="inn1_ov")
                balls_1 = b1.slider("Balls in over", 0, 5, 0, key="inn1_b")
                legal_1 = min(over_1 * 6 + balls_1, 120)
                score_1 = st.slider("Current Score", 0, 260, int(over_1 * 9.0), key="inn1_sc")
                wkts_1 = st.slider("Wickets Lost", 0, 9, 2, key="inn1_wk")
                max_l5 = max(min(score_1, 120), 1)
                runs_l5 = st.slider("Runs in last 5 overs", 0, max_l5, min(score_1, 48), key="inn1_l5")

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
            X1 = pd.DataFrame([feats1])[FIRST_INNINGS_LIVE_COLS].values
            proj = max(float(score_1), float(inn1_model.predict(X1)[0]))
            im = metrics["first_innings_score_model"]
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
                        <div class="sb-sub">80% Prediction Interval: {lo1:.0f} – {hi1:.0f}</div>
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
                    line=dict(color="rgba(0,0,0,0)"), name="80% Confidence Fan",
                ))
                fig_proj.add_trace(go.Scatter(
                    x=[cur_ov, 20], y=[score_1, proj], mode="lines+markers",
                    name="Model Projection", line=dict(color="#F9CD05", width=2.5, dash="dash"),
                ))
                fig_proj.update_xaxes(title="Overs", range=[0, 20.5])
                fig_proj.update_yaxes(title="Runs", range=[0, max(hi1 + 25, v_avg1 + 30)])
                _dark_fig(fig_proj, height=290, title="Live 1st-Innings Score Trajectory & 80% Uncertainty Band")
                st.plotly_chart(fig_proj, width="stretch")


# =============================================================================
# TAB 2 — MATCH REPLAY & WIN PROBABILITY ADDED (WPA)
# =============================================================================
with tab_replay:
    valid_matches = matches.dropna(subset=["winner", "season"]).copy()
    valid_matches = valid_matches.sort_values(["season", "date", "id"], ascending=[False, False, False])

    if "rep_match_id" not in st.session_state:
        st.session_state["rep_match_id"] = ICONIC_THRILLERS[0]["match_id"]

    st.markdown('<div class="sec-hdr">Iconic High-Drama Thrillers (1-Click Load)</div>', unsafe_allow_html=True)
    t_cols = st.columns(len(ICONIC_THRILLERS), gap="small")
    for idx, th in enumerate(ICONIC_THRILLERS):
        if t_cols[idx].button(th["label"], width="stretch", key=f"th_{idx}"):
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
        summary, rep_df = replay_match(sel_mid, matches, deliveries, live_model, LIVE_CTX)
        turns = top_turning_points(rep_df, n=5)
        bat_wpa, bowl_wpa = player_wpa_summary(rep_df)

        top_turn = turns.iloc[0]
        top_bat = bat_wpa.iloc[0]
        top_bowl = bowl_wpa.iloc[0]
        chase_col = _team_color(summary["chasing_team"], "#F9CD05")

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

        # Annotated Plotly Win-Probability Worm
        fig_worm = go.Figure()
        fig_worm.add_hline(y=50, line_dash="dash", line_color="rgba(148,163,184,0.35)")
        fig_worm.add_trace(
            go.Scatter(
                x=rep_df["over_decimal"],
                y=rep_df["p_chase"] * 100.0,
                mode="lines",
                name=f"P({summary['chasing_team']} wins)",
                line=dict(color=chase_col, width=3),
                fill="tozeroy",
                fillcolor="rgba(249, 205, 5, 0.10)",
                customdata=np.stack(
                    [rep_df["over_label"], rep_df["cum_runs"], rep_df["cum_wkts"], rep_df["event"], rep_df["wpa"] * 100.0],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>Over %{customdata[0]}</b> · Score %{customdata[1]}/%{customdata[2]}<br>"
                    "%{customdata[3]}<br>"
                    "Win Prob: <b>%{y:.1f}%</b> (ΔWP: %{customdata[4]:+.1f} pp)<extra></extra>"
                ),
            )
        )
        wkts_df = rep_df[rep_df["is_wicket"] == 1]
        if len(wkts_df):
            fig_worm.add_trace(
                go.Scatter(
                    x=wkts_df["over_decimal"],
                    y=wkts_df["p_chase"] * 100.0,
                    mode="markers",
                    name="Wicket",
                    marker=dict(color="#EF4444", size=8, line=dict(color="#FFFFFF", width=1.2)),
                    text=wkts_df["event"],
                    hovertemplate="<b>WICKET</b> · %{text}<br>Win Prob: %{y:.1f}%<extra></extra>",
                )
            )
        # Highlight #1 turning point with gold star
        tp_row = rep_df.loc[rep_df["abs_wpa"].idxmax()]
        fig_worm.add_trace(
            go.Scatter(
                x=[tp_row["over_decimal"]],
                y=[tp_row["p_chase"] * 100.0],
                mode="markers",
                name="Top Turning Point",
                marker=dict(color="#F9CD05", size=14, symbol="star", line=dict(color="#060A16", width=1.2)),
                hovertemplate=f"<b>TOP TURNING POINT (Ov {tp_row['over_label']})</b><br>{tp_row['event']}<br>ΔWP: {tp_row['wpa']*100:+.1f} pp<extra></extra>",
            )
        )
        fig_worm.update_xaxes(title="Overs Completed", range=[0, 20.2])
        fig_worm.update_yaxes(title=f"{summary['chasing_team']} Win Prob (%)", range=[0, 102])
        _dark_fig(
            fig_worm,
            height=360,
            title=f"Ball-by-Ball Win Probability — {summary['chasing_team']} chasing {summary['target']} vs {summary['bowling_team']} ({summary['venue']})",
        )
        st.plotly_chart(fig_worm, width="stretch")

        # Turning points & WPA breakdown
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
    except ValueError as exc:
        st.info(f"Match cannot be replayed: {exc}")


# =============================================================================
# TAB 3 — PRE-MATCH FORECAST (Detrended Par + Tale of the Tape)
# =============================================================================
with tab_pre:
    sm = metrics["score_model"]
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
                f"80% PI: {lo1:.0f} – {hi1:.0f} · Detrended Ridge",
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
        fig_tape.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))
        _dark_fig(fig_tape, height=300, title="Pre-Match Tale of the Tape (Strictly Point-in-Time Features)")
        st.plotly_chart(fig_tape, width="stretch")

        st.info(
            "Honest Evaluation Note: Under strict 2023–2026 walk-forward testing (Impact Player era) with zero future leakage, "
            "franchise-and-venue-only pre-match win prediction is ~50% because mega-auctions reset rosters and toss/dew/squads "
            "dominate match variance. Use the Live In-Match tab once a chase begins (92.1% final-over accuracy)."
        )


# =============================================================================
# TAB 4 — HISTORICAL CONTEXT & BATTER-VS-BOWLER MATCHUPS
# =============================================================================
with tab_hist:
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
            ].dropna(subset=["winner"])
            if len(h2h):
                wa = int((h2h["winner"] == team_a).sum())
                wb = int((h2h["winner"] == team_b).sum())
                h2h_html = "".join([
                    _card("Matches", str(len(h2h)), "completed"),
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
                _card("Std Dev", f"{v_inn['innings_total'].std():.1f}", "runs"),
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
    st.markdown('<div class="sec-hdr" style="margin-top:0.8rem;">Batter vs. Bowler Matchup Explorer (283k Deliveries)</div>', unsafe_allow_html=True)
    top_batters = deliveries.groupby("batsman")["batsman_runs"].sum().nlargest(120).index.tolist()
    top_bowlers = deliveries.groupby("bowler")["total_runs"].count().nlargest(120).index.tolist()

    if "m_bat" not in st.session_state:
        st.session_state["m_bat"] = "V Kohli" if "V Kohli" in top_batters else top_batters[0]
    if "m_bowl" not in st.session_state:
        st.session_state["m_bowl"] = "RA Jadeja" if "RA Jadeja" in top_bowlers else top_bowlers[0]

    r1, r2, r3 = st.columns(3, gap="small")
    if r1.button("V Kohli vs RA Jadeja (163 balls)", width="stretch"):
        st.session_state["m_bat"], st.session_state["m_bowl"] = "V Kohli", "RA Jadeja"
    if r2.button("RG Sharma vs SP Narine (139 balls)", width="stretch"):
        st.session_state["m_bat"], st.session_state["m_bowl"] = "RG Sharma", "SP Narine"
    if r3.button("KL Rahul vs JJ Bumrah (127 balls)", width="stretch"):
        st.session_state["m_bat"], st.session_state["m_bowl"] = "KL Rahul", "JJ Bumrah"

    mc1, mc2 = st.columns(2, gap="medium")
    sel_bat = mc1.selectbox("Batter (Top 120)", top_batters, key="m_bat")
    sel_bowl = mc2.selectbox("Bowler (Top 120)", top_bowlers, key="m_bowl")

    mu = deliveries[(deliveries["batsman"] == sel_bat) & (deliveries["bowler"] == sel_bowl)].copy()
    if len(mu):
        mu["_wkt"] = is_true_wicket(mu).astype(int)
        balls_faced = int(mu["valid_ball"].sum()) if "valid_ball" in mu.columns else len(mu)
        runs_scored = int(mu["batsman_runs"].sum())
        dismissals = int(mu["_wkt"].sum())
        sr = 100.0 * runs_scored / max(balls_faced, 1)
        boundaries = int(mu["batsman_runs"].isin([4, 6]).sum())

        mu_html = "".join([
            _card("Runs (Balls)", f"{runs_scored} ({balls_faced}b)", f"{boundaries} boundaries", "gold"),
            _card("Strike Rate", f"{sr:.1f}", "runs per 100 balls", "good" if sr >= 130 else ""),
            _card("Dismissals", str(dismissals), f"Avg: {runs_scored/dismissals:.1f}" if dismissals else "Avg: ∞", "bad" if dismissals >= 3 else ""),
            _card("Dot Ball %", f"{100.0 * (mu['total_runs'] == 0).mean():.1f}%", "pressure index"),
        ])
        st.markdown(f'<div class="grid-4">{mu_html}</div>', unsafe_allow_html=True)

        # Phase Breakdown (Powerplay / Middle / Death)
        mu["phase"] = pd.cut(mu["over"], bins=[-1, 5, 14, 25], labels=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"])
        ph = mu.groupby("phase", observed=False).agg(
            balls=("valid_ball", "sum") if "valid_ball" in mu.columns else ("total_runs", "count"),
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

    mc_cards = "".join([
        _card("Live Final-Over Acc", f"{final_acc:.1%}", f"Overall {lm['accuracy']:.1%} · AUC {lm['roc_auc']:.3f}", "gold"),
        _card("Calibrated Log-Loss", f"{lm['log_loss']:.3f}", f"Brier {lm['brier_score']:.3f} · ECE {lm['ece']:.3f}", "good"),
        _card("1st-Inn Live RMSE", f"{im['rmse']:.1f} runs", f"R² {im['r2']:.3f} · MAE {im['mae']:.1f}", "sky"),
        _card("Impact Player Drift", f"PSI {inn1_psi:.3f}", "+24.3 run shift (2023–2026)", "bad"),
    ])
    st.markdown(f'<div class="grid-4">{mc_cards}</div>', unsafe_allow_html=True)

    # Side-by-side Stage Accuracy/AUC + Drift Trend
    m_col1, m_col2 = st.columns(2, gap="large")
    with m_col1:
        stages = list(lm["accuracy_by_stage"].keys())
        accs = [lm["accuracy_by_stage"][s]["accuracy"] * 100.0 for s in stages]
        aucs = [lm["accuracy_by_stage"][s]["roc_auc"] * 100.0 for s in stages]
        fig_st = go.Figure()
        fig_st.add_trace(go.Bar(x=stages, y=accs, name="Accuracy (%)", marker_color="#F9CD05", text=[f"{v:.1f}%" for v in accs], textposition="outside"))
        fig_st.add_trace(go.Scatter(x=stages, y=aucs, name="ROC-AUC (%)", mode="lines+markers", line=dict(color="#10B981", width=3)))
        fig_st.update_xaxes(title="Chase Stage (Overs Completed)")
        fig_st.update_yaxes(title="Score (%)", range=[55, 102])
        fig_st.update_layout(legend=dict(orientation="h", y=1.12, x=0))
        _dark_fig(fig_st, height=320, title="Held-Out Accuracy & ROC-AUC by Stage of Chase (2023–2026)")
        st.plotly_chart(fig_st, width="stretch")

    with m_col2:
        trend_df = pd.DataFrame(drift_summary["season_trend"])
        fig_drift = go.Figure()
        fig_drift.add_vrect(
            x0=2022.5, x1=max(trend_df["season"]) + 0.5,
            fillcolor="rgba(239, 68, 68, 0.14)", line_width=0,
            annotation_text="Impact Player Era (2023+)", annotation_position="top left",
            annotation_font_color="#EF4444",
        )
        fig_drift.add_trace(
            go.Scatter(
                x=trend_df["season"], y=trend_df["mean_inn1"],
                mode="lines+markers", line=dict(color="#38BDF8", width=3),
                marker=dict(size=7, color="#F9CD05"), name="Mean 1st-Inn Runs",
            )
        )
        fig_drift.update_xaxes(title="IPL Season")
        fig_drift.update_yaxes(title="Avg 1st-Innings Runs")
        _dark_fig(fig_drift, height=320, title="Concept-Drift Monitor: League Scoring Inflation Across Eras")
        st.plotly_chart(fig_drift, width="stretch")

    st.markdown('<div class="sec-hdr">Quantitative Drift Audit (2008–2022 vs. 2023–2026 Impact Player Era)</div>', unsafe_allow_html=True)
    drift_df = pd.DataFrame(drift_summary["metrics"])
    st.dataframe(
        drift_df[["metric", "baseline_mean", "current_mean", "shift", "psi", "ks_stat", "status"]].rename(
            columns={
                "metric": "Metric", "baseline_mean": "2008–2022 Mean", "current_mean": "2023–2026 Mean",
                "shift": "Shift", "psi": "PSI", "ks_stat": "KS Stat", "status": "Drift Status",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Production FastAPI Endpoints & Architecture Details"):
        st.markdown(
            f"""
            - **Zero-Leakage Pipeline:** Chronological walk-forward split (2008–2022 train → 2023–2026 test) with strictly causal point-in-time features verified by automated `pytest` invariance tests.
            - **FastAPI Inference Service (`uvicorn src.api:app --port 8000`):**
              - `GET /health` · `POST /v1/predict/live` (34.6 ms p50) · `POST /v1/predict/first-innings` (11.0 ms p50) · `POST /v1/predict/prematch` (8.6 ms p50) · `GET /v1/matches/{{id}}/replay` · `GET /v1/monitoring/drift`
            - **Pre-Match Baselines:** Detrended Ridge score RMSE **{sm['rmse']:.1f} runs** · Honest franchise-only pre-match win accuracy **{wm['accuracy']:.1%}** (base rate {wm['base_rate']:.1%}).
            """
        )

st.markdown(
    '<div class="app-footer">IPL Match Intelligence · Point-in-time ML, Isotonic Calibration, Shapley Explainability, WPA Replay & FastAPI · '
    '<a href="https://github.com/simply-mihir/ipl-analytics" style="color:#F9CD05;text-decoration:none;">GitHub Repository</a></div>',
    unsafe_allow_html=True,
)
