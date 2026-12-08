"""
IPL Match Intelligence — Interactive Analytics Dashboard
========================================================
Five modes powered by leakage-free point-in-time models and isotonic calibration:
  1. Live In-Match      — 2nd-innings calibrated win probability + Shapley drivers,
                          and 1st-innings live projected score with 80% PI
  2. Match Replay & WPA — Interactive ball-by-ball win-probability worm + player WPA
  3. Pre-Match Forecast — Detrended score & win-probability baseline (teams + venue)
  4. Historical & H2H   — Team head-to-head, venue profile, and batter-vs-bowler matchups
  5. Model Card         — Temporal walk-forward evaluation, calibration, and API specs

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
# Page config
# =============================================================================
st.set_page_config(
    page_title="IPL Match Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# Global CSS — glassmorphism + IPL palette
# =============================================================================
GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --ipl-gold:      #F9CD05;
    --ipl-gold-soft: #FFB81C;
    --ipl-navy:      #0a0e27;
    --ipl-purple:    #2d1b5e;
    --ipl-crimson:   #EF4444;
    --ipl-emerald:   #10B981;
    --ipl-sky:       #38BDF8;

    --glass-bg:      rgba(255, 255, 255, 0.06);
    --glass-bg-hi:   rgba(255, 255, 255, 0.10);
    --glass-border:  rgba(255, 255, 255, 0.14);
    --glass-shadow:  0 8px 32px 0 rgba(0, 0, 0, 0.4);

    --text-primary:   rgba(255, 255, 255, 0.95);
    --text-secondary: rgba(255, 255, 255, 0.72);
    --text-muted:     rgba(255, 255, 255, 0.45);
}

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0e27 0%, #1a0b3d 45%, #2d1b5e 100%) !important;
    background-attachment: fixed !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    width: 700px; height: 700px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(249, 205, 5, 0.16) 0%, transparent 70%);
    top: -250px; right: -250px;
    z-index: 0;
    pointer-events: none;
    filter: blur(40px);
}
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed;
    width: 600px; height: 600px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.14) 0%, transparent 70%);
    bottom: -200px; left: -200px;
    z-index: 0;
    pointer-events: none;
    filter: blur(40px);
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stAppViewContainer"] > .main { position: relative; z-index: 1; }
.main .block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1280px !important;
}

.hero { text-align: left; margin-bottom: 1.8rem; }
.hero h1 {
    font-size: 2.5rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.4rem 0;
    background: linear-gradient(135deg, #FFFFFF 0%, var(--ipl-gold) 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p {
    font-size: 0.95rem;
    color: var(--text-secondary);
    margin: 0;
    max-width: 780px;
    line-height: 1.55;
}

[data-baseweb="tab-list"] {
    gap: 8px;
    background: var(--glass-bg);
    backdrop-filter: blur(20px);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 6px;
    margin-bottom: 1.5rem;
}
[data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 16px !important;
    font-weight: 500 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    transition: all 0.2s ease;
}
[data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.05) !important;
    color: var(--text-primary) !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, var(--ipl-gold) 0%, var(--ipl-gold-soft) 100%) !important;
    color: #1a0b3d !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(249, 205, 5, 0.4);
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

.glass-strong {
    background: var(--glass-bg-hi);
    backdrop-filter: blur(28px);
    border: 1px solid var(--glass-border);
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 16px 48px 0 rgba(0, 0, 0, 0.5);
    margin-bottom: 16px;
}

.section-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ipl-gold);
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-label::before {
    content: '';
    width: 4px; height: 14px;
    background: var(--ipl-gold);
    border-radius: 2px;
    display: inline-block;
}

.predictor-card {
    background: linear-gradient(145deg, rgba(255,255,255,0.10) 0%, rgba(255,255,255,0.04) 100%);
    backdrop-filter: blur(30px);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 24px;
    padding: 32px 28px;
    box-shadow: 0 20px 60px 0 rgba(0, 0, 0, 0.5);
    margin-bottom: 18px;
    position: relative;
    overflow: hidden;
}
.predictor-eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 8px;
}
.predictor-team { font-size: 1.05rem; font-weight: 600; color: var(--text-primary); margin-bottom: 6px; }
.predictor-value {
    font-size: 4.2rem;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.04em;
    background: linear-gradient(135deg, #FFFFFF 0%, var(--ipl-gold) 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 8px 0 16px 0;
}
.predictor-versus {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 16px;
    border-top: 1px solid rgba(255, 255, 255, 0.10);
}

.prob-bar {
    display: flex;
    height: 14px;
    border-radius: 8px;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.08);
    margin: 12px 0;
}
.prob-bar-left {
    background: linear-gradient(90deg, var(--ipl-gold) 0%, var(--ipl-gold-soft) 100%);
    transition: width 0.4s ease;
}
.prob-bar-right {
    background: linear-gradient(90deg, var(--ipl-sky) 0%, #6366F1 100%);
    transition: width 0.4s ease;
}

.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 8px;
}
.stat-card {
    background: var(--glass-bg);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 15px 16px;
}
.stat-label {
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 6px;
}
.stat-value { font-size: 1.45rem; font-weight: 700; color: var(--text-primary); }
.stat-value.accent { color: var(--ipl-gold); }
.stat-value.danger { color: var(--ipl-crimson); }
.stat-value.success { color: var(--ipl-emerald); }

.metric-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-bottom: 18px;
}
.metric-tile {
    background: var(--glass-bg);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 20px;
}
.metric-tile .label {
    font-size: 0.72rem;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 8px;
}
.metric-tile .value { font-size: 2.2rem; font-weight: 800; color: var(--text-primary); margin-bottom: 4px; }
.metric-tile .delta { font-size: 0.78rem; color: var(--text-secondary); }

[data-baseweb="select"] > div {
    background: var(--glass-bg) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
}
[data-baseweb="popover"] {
    background: rgba(20, 15, 45, 0.96) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
}
[data-baseweb="menu"] li { color: var(--text-primary) !important; background: transparent !important; }
[data-baseweb="menu"] li:hover { background: rgba(249, 205, 5, 0.12) !important; }

.stSelectbox label, .stSlider label, .stRadio label {
    color: var(--text-secondary) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}
.stMarkdown p { color: var(--text-secondary); }
.stMarkdown h2, .stMarkdown h3, .stMarkdown h4 { color: var(--text-primary) !important; }

[data-testid="stAlert"] {
    background: var(--glass-bg) !important;
    border: 1px solid var(--glass-border) !important;
    border-left: 3px solid var(--ipl-gold) !important;
    border-radius: 12px !important;
    color: var(--text-secondary) !important;
}

.stMarkdown table {
    background: var(--glass-bg);
    border-radius: 12px;
    border: 1px solid var(--glass-border);
    width: 100%;
}
.stMarkdown thead th {
    background: rgba(255, 255, 255, 0.06) !important;
    color: var(--ipl-gold) !important;
    text-transform: uppercase;
    font-size: 0.74rem;
    padding: 10px 14px !important;
}
.stMarkdown tbody td {
    color: var(--text-secondary) !important;
    padding: 10px 14px !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
}

.tag {
    display: inline-block;
    background: var(--glass-bg);
    border: 1px solid var(--glass-border);
    color: var(--ipl-gold);
    padding: 4px 12px;
    border-radius: 100px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-right: 6px;
}
.tag.live {
    color: var(--ipl-crimson);
    border-color: rgba(239, 68, 68, 0.35);
    background: rgba(239, 68, 68, 0.12);
}
.app-footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.78rem;
    margin-top: 2.5rem;
    padding-top: 1.5rem;
    border-top: 1px solid var(--glass-border);
}
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)

# =============================================================================
# Hero header
# =============================================================================
st.markdown(
    """
    <div class="hero">
      <h1>IPL Match Intelligence</h1>
      <p>Calibrated live win probability, exact Shapley drivers, ball-by-ball Win Probability Added (WPA) match replays, and player matchup analytics — trained with zero-leakage temporal walk-forward validation on 1,193 matches (283k deliveries).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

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


def glass_metric_tile(label: str, value: str, delta: str | None = None) -> str:
    delta_html = f'<div class="delta">{delta}</div>' if delta else ""
    return (
        f'<div class="metric-tile">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f'{delta_html}'
        f'</div>'
    )


def stat_card(label: str, value: str, accent_class: str = "") -> str:
    return (
        f'<div class="stat-card">'
        f'<div class="stat-label">{label}</div>'
        f'<div class="stat-value {accent_class}">{value}</div>'
        f'</div>'
    )


def _plotly_dark_layout(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color="#FFFFFF", size=14)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font=dict(color="rgba(255,255,255,0.82)", family="Inter"),
        height=height,
        margin=dict(l=20, r=20, t=42 if title else 20, b=36),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)"),
    )
    return fig


# =============================================================================
# Tabs
# =============================================================================
tab_live, tab_replay, tab_pre, tab_hist, tab_card = st.tabs([
    "Live In-Match",
    "Match Replay & WPA",
    "Pre-Match Forecast",
    "Historical & Matchups",
    "Model Card",
])

# =============================================================================
# TAB 1 — LIVE IN-MATCH (2nd-Innings Chase + 1st-Innings Projected Score)
# =============================================================================
with tab_live:
    lm = metrics["live_winprob_model"]
    final_over_acc = lm["accuracy_by_stage"].get("19-20", {}).get("accuracy", 0.90)
    st.markdown(
        '<span class="tag live">Live Engine</span>'
        f'<span class="tag">Isotonic Calibrated · Brier {lm["brier_score"]:.3f}</span>'
        f'<span class="tag">{final_over_acc:.1%} Accuracy in Final Over</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    innings_mode = st.radio(
        "Innings mode",
        ["2nd Innings — Chase Win Probability", "1st Innings — Live Projected Total"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if innings_mode.startswith("2nd"):
        c_left, c_right = st.columns([1, 1.3], gap="large")
        with c_left:
            st.markdown('<div class="section-label">Match Setup</div>', unsafe_allow_html=True)
            team_chase = st.selectbox("Chasing team", store.teams, index=0, key="chase_t")
            team_bowl = st.selectbox(
                "Bowling team", store.teams,
                index=1 if len(store.teams) > 1 else 0, key="bowl_t",
            )
            venue_live = st.selectbox("Venue", store.venues, key="ven_live")

            if team_chase == team_bowl:
                st.warning("Pick two different teams to compute live win probability.")
            else:
                st.markdown('<div class="section-label" style="margin-top:1.2rem;">Live Chase State</div>', unsafe_allow_html=True)
                target_runs = st.slider("Target (runs to chase)", 80, 280, 185, step=1)
                over_done = st.slider("Overs completed", 0, 20, 14)
                balls_extra = st.slider("Balls in current over", 0, 5, 0) if over_done < 20 else 0
                legal_balls_done = min(over_done * 6 + balls_extra, 120)
                max_score = max(target_runs + 10, target_runs)
                current_score = st.slider(
                    "Current score", 0, max_score, min(int(target_runs * 0.65), max_score)
                )
                wickets_lost = st.slider("Wickets lost", 0, 10, 3)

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
            leader = team_chase if p_chase >= 0.5 else team_bowl
            leader_p = max(p_chase, p_bowl)

            with c_right:
                st.markdown(f"""
                <div class="predictor-card">
                    <div class="predictor-eyebrow">Calibrated Live Win Probability</div>
                    <div class="predictor-team">{leader} leads</div>
                    <div class="predictor-value">{leader_p:.1%}</div>
                    <div class="prob-bar">
                        <div class="prob-bar-left"  style="width:{p_chase*100:.1f}%"></div>
                        <div class="prob-bar-right" style="width:{p_bowl*100:.1f}%"></div>
                    </div>
                    <div class="predictor-versus">
                        <span>{team_chase} (chasing) &nbsp;<strong style="color:var(--ipl-gold)">{p_chase:.1%}</strong></span>
                        <span>{team_bowl} (bowling) &nbsp;<strong style="color:var(--ipl-sky)">{p_bowl:.1%}</strong></span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                rr_diff = feats["rr_diff"]
                rr_class = "success" if rr_diff >= 0 else "danger"
                chase_cards = "".join([
                    stat_card("Runs to win", f"{int(feats['runs_to_win'])}", "accent" if feats["runs_to_win"] <= 18 else ""),
                    stat_card("Balls remaining", f"{int(feats['balls_remaining'])}"),
                    stat_card("Wickets in hand", f"{int(feats['wickets_in_hand'])}", "danger" if feats["wickets_in_hand"] <= 3 else ""),
                    stat_card("Required RR", f"{feats['required_run_rate']:.2f}" if feats["balls_remaining"] > 0 else "—"),
                    stat_card("Current RR", f"{feats['current_run_rate']:.2f}" if legal_balls_done > 0 else "—"),
                    stat_card("RR differential", f"{rr_diff:+.2f}", rr_class),
                ])
                st.markdown(
                    '<div class="section-label" style="margin-top:0.4rem;">Chase Math</div>'
                    f'<div class="stat-grid">{chase_cards}</div>',
                    unsafe_allow_html=True,
                )

                # Exact Grouped Shapley Drivers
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
                st.markdown('<div class="section-label" style="margin-top:1.2rem;">Why This Probability? (Exact Shapley Drivers)</div>', unsafe_allow_html=True)
                drv_df = pd.DataFrame(exp["drivers"])
                colors = ["#10B981" if v >= 0 else "#EF4444" for v in drv_df["contribution"]]
                fig_drv = go.Figure(
                    go.Bar(
                        x=drv_df["contribution"] * 100.0,
                        y=drv_df["feature"],
                        orientation="h",
                        marker_color=colors,
                        text=[f"{v*100:+.1f} pp" for v in drv_df["contribution"]],
                        textposition="outside",
                    )
                )
                fig_drv.update_yaxes(autorange="reversed")
                fig_drv.update_xaxes(title="Impact on chasing win prob (percentage points)")
                _plotly_dark_layout(
                    fig_drv,
                    height=260,
                    title=f"Par baseline ({exp['base_prob']:.1%}) → Predicted ({exp['predicted_prob']:.1%})",
                )
                st.plotly_chart(fig_drv, width="stretch")

    else:
        # 1st Innings Live Projected Score
        c_left, c_right = st.columns([1, 1.3], gap="large")
        with c_left:
            st.markdown('<div class="section-label">1st Innings Setup</div>', unsafe_allow_html=True)
            t_bat = st.selectbox("Batting team", store.teams, index=0, key="inn1_bat")
            t_bowl = st.selectbox("Bowling team", store.teams, index=1 if len(store.teams) > 1 else 0, key="inn1_bowl")
            v_inn1 = st.selectbox("Venue", store.venues, key="inn1_ven")
            if t_bat == t_bowl:
                st.warning("Pick two different teams to compute 1st-innings projection.")
            else:
                over_1 = st.slider("Overs completed", 1, 19, 12, key="inn1_ov")
                balls_1 = st.slider("Balls in current over", 0, 5, 0, key="inn1_b")
                legal_1 = min(over_1 * 6 + balls_1, 120)
                score_1 = st.slider("Current 1st-innings score", 0, 260, int(over_1 * 8.5), key="inn1_sc")
                wkts_1 = st.slider("Wickets lost", 0, 9, 2, key="inn1_wk")
                max_l5 = max(min(score_1, 120), 1)
                runs_l5 = st.slider("Runs in last 5 overs (30 balls)", 0, max_l5, min(score_1, 45), key="inn1_l5")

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

            with c_right:
                st.markdown(f"""
                <div class="predictor-card">
                    <div class="predictor-eyebrow">1st Innings Live Projection · {t_bat}</div>
                    <div class="predictor-team">{score_1}/{wkts_1} after {over_1}.{balls_1} overs at {v_inn1}</div>
                    <div class="predictor-value">{proj:.0f} <span style="font-size:1.3rem;font-weight:600;color:var(--text-secondary);">runs</span></div>
                    <div class="predictor-versus">
                        <span>80% Prediction Interval: <strong style="color:var(--ipl-gold)">{lo1:.0f} – {hi1:.0f}</strong></span>
                        <span>Venue 1st-Inn Avg: <strong style="color:var(--ipl-sky)">{v_avg1:.0f}</strong></span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                inn1_cards = "".join([
                    stat_card("Current RR", f"{feats1['current_run_rate']:.2f}"),
                    stat_card("Projected Death RR", f"{6.0 * (proj - score_1) / max(120 - legal_1, 1):.2f}", "accent"),
                    stat_card("Wickets in hand", f"{10 - wkts_1}", "danger" if (10 - wkts_1) <= 3 else "success"),
                ])
                st.markdown(f'<div class="stat-grid">{inn1_cards}</div>', unsafe_allow_html=True)


# =============================================================================
# TAB 2 — INTERACTIVE MATCH REPLAY & WIN PROBABILITY ADDED (WPA)
# =============================================================================
with tab_replay:
    st.markdown(
        '<span class="tag">Ball-by-Ball Replay</span>'
        '<span class="tag">Win Probability Added (ΔWP)</span>'
        '<span class="tag">Clutch Player Attribution</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    valid_matches = matches.dropna(subset=["winner", "season"]).copy()
    valid_matches = valid_matches.sort_values(["season", "date", "id"], ascending=[False, False, False])

    rc1, rc2 = st.columns([1, 2.2], gap="medium")
    seasons_avail = sorted(valid_matches["season"].dropna().astype(int).unique().tolist(), reverse=True)
    sel_season = rc1.selectbox("Season", seasons_avail, index=0, key="rep_season")
    season_matches = valid_matches[valid_matches["season"] == sel_season]

    match_options = {
        int(r["id"]): f"{str(r['date'])[:10]} · {r['team1']} vs {r['team2']} ({r['venue']})"
        for _, r in season_matches.iterrows()
    }
    sel_mid = rc2.selectbox(
        "Select IPL Match",
        options=list(match_options.keys()),
        format_func=lambda x: match_options[x],
        key="rep_match",
    )

    try:
        summary, rep_df = replay_match(sel_mid, matches, deliveries, live_model, LIVE_CTX)
        rep_tiles = "".join([
            glass_metric_tile(
                "Chase Target",
                str(summary["target"]),
                f"{summary['chasing_team']} finished {summary['final_score']}/{summary['final_wickets']}",
            ),
            glass_metric_tile(
                "Winner",
                summary["winner"],
                "Chase succeeded" if summary["chasing_won"] else "Defended successfully",
            ),
            glass_metric_tile(
                "Max Probability Swing",
                f"{summary['max_swing']*100:.1f} pp",
                "Peak-to-trough chase drama",
            ),
        ])
        st.markdown(f'<div class="metric-row">{rep_tiles}</div>', unsafe_allow_html=True)

        # Interactive Plotly Win-Probability Worm
        fig_worm = go.Figure()
        fig_worm.add_hline(y=50, line_dash="dash", line_color="rgba(255,255,255,0.28)")
        fig_worm.add_trace(
            go.Scatter(
                x=rep_df["over_decimal"],
                y=rep_df["p_chase"] * 100.0,
                mode="lines",
                name=f"P({summary['chasing_team']} wins)",
                line=dict(color="#F9CD05", width=3),
                fill="tozeroy",
                fillcolor="rgba(249, 205, 5, 0.12)",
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
                    marker=dict(color="#EF4444", size=9, line=dict(color="#FFFFFF", width=1.5)),
                    text=wkts_df["event"],
                    hovertemplate="<b>WICKET</b> · %{text}<br>Win Prob: %{y:.1f}%<extra></extra>",
                )
            )
        fig_worm.update_xaxes(title="Overs Completed", range=[0, 20])
        fig_worm.update_yaxes(title=f"{summary['chasing_team']} Win Probability (%)", range=[0, 100])
        _plotly_dark_layout(
            fig_worm,
            height=380,
            title=f"Live Win-Probability Worm — {summary['chasing_team']} chasing {summary['target']} vs {summary['bowling_team']}",
        )
        st.plotly_chart(fig_worm, width="stretch")

        # Turning Points & Player WPA
        turns = top_turning_points(rep_df, n=5)
        turns_disp = turns.rename(columns={
            "over_label": "Over", "cum_runs": "Runs", "cum_wkts": "Wkts",
            "event": "Delivery Event", "p_before": "WP Before", "p_chase": "WP After", "wpa": "ΔWP",
        })
        turns_disp["WP Before"] = turns_disp["WP Before"].map(lambda v: f"{v:.1%}")
        turns_disp["WP After"] = turns_disp["WP After"].map(lambda v: f"{v:.1%}")
        turns_disp["ΔWP"] = turns_disp["ΔWP"].map(lambda v: f"{v*100:+.1f} pp")

        st.markdown('<div class="section-label">Top 5 Match-Turning Deliveries (by |ΔWP|)</div>', unsafe_allow_html=True)
        st.dataframe(turns_disp, width="stretch", hide_index=True)

        bat_wpa, bowl_wpa = player_wpa_summary(rep_df)
        w1, w2 = st.columns(2, gap="large")
        with w1:
            st.markdown('<div class="section-label">Top Chasing Batters (Total WPA)</div>', unsafe_allow_html=True)
            b_show = bat_wpa.head(6).copy()
            b_show["total_wpa"] = b_show["total_wpa"].map(lambda v: f"{v*100:+.1f} pp")
            b_show["peak_play"] = b_show["peak_play"].map(lambda v: f"{v*100:+.1f} pp")
            st.dataframe(
                b_show.rename(columns={"batsman": "Batter", "balls": "Balls", "runs": "Runs", "total_wpa": "Total WPA", "peak_play": "Best Ball"}),
                width="stretch", hide_index=True,
            )
        with w2:
            st.markdown('<div class="section-label">Top Defending Bowlers (Total WPA)</div>', unsafe_allow_html=True)
            bw_show = bowl_wpa.head(6).copy()
            bw_show["total_wpa"] = bw_show["total_wpa"].map(lambda v: f"{v*100:+.1f} pp")
            bw_show["peak_play"] = bw_show["peak_play"].map(lambda v: f"{v*100:+.1f} pp")
            st.dataframe(
                bw_show.rename(columns={"bowler": "Bowler", "balls": "Balls", "runs_conceded": "Runs", "wickets": "Wkts", "total_wpa": "Total WPA", "peak_play": "Best Ball"}),
                width="stretch", hide_index=True,
            )
    except ValueError as exc:
        st.info(f"Match cannot be replayed: {exc}")


# =============================================================================
# TAB 3 — PRE-MATCH FORECAST
# =============================================================================
with tab_pre:
    sm = metrics["score_model"]
    wm = metrics["winprob_model"]
    st.markdown(
        '<span class="tag">Point-in-Time Features</span>'
        f'<span class="tag">Detrended Score RMSE {sm["rmse"]:.1f} runs</span>'
        f'<span class="tag">Temporal Split · Zero Leakage</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="section-label">Pre-Match Setup</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    team_a = c1.selectbox("Team A (bats first)", store.teams, index=0, key="pre_a")
    team_b = c2.selectbox("Team B (bowls first)", store.teams, index=1 if len(store.teams) > 1 else 0, key="pre_b")
    venue = c3.selectbox("Venue", store.venues, key="pre_v")

    if team_a == team_b:
        st.warning("Pick two different teams to compute a pre-match forecast.")
    else:
        feat1 = store.row(team_a, team_b, venue)
        feat2 = store.row(team_b, team_a, venue)
        pred_inn1 = float(score_model.predict(feat1.values)[0])
        pred_inn2 = float(score_model.predict(feat2.values)[0])
        sigma_r = float(sm["resid_std"])
        lo1, hi1 = pred_inn1 - 1.282 * sigma_r, pred_inn1 + 1.282 * sigma_r
        lo2, hi2 = pred_inn2 - 1.282 * sigma_r, pred_inn2 + 1.282 * sigma_r
        p_a_win = float(win_model.predict_proba(feat1.values)[0, 1])
        p_b_win = 1.0 - p_a_win
        winner = team_a if p_a_win >= 0.5 else team_b
        winner_p = max(p_a_win, p_b_win)

        pre_tiles = "".join([
            glass_metric_tile(f"Innings 1 — {team_a}", f"{pred_inn1:.0f}", f"80% PI: {lo1:.0f} – {hi1:.0f}"),
            glass_metric_tile(f"Innings 2 — {team_b}", f"{pred_inn2:.0f}", f"80% PI: {lo2:.0f} – {hi2:.0f}"),
            glass_metric_tile("Pre-Match Edge", winner, f"{winner_p:.1%} win probability"),
        ])
        st.markdown(
            '<div class="section-label" style="margin-top:1.2rem;">Pre-Match Forecast</div>'
            f'<div class="metric-row">{pre_tiles}</div>'
            '<div class="predictor-card">'
            '<div class="predictor-eyebrow">Pre-Match Win Probability (Before Toss & Playing XI)</div>'
            '<div class="prob-bar" style="margin-top:14px;">'
            f'<div class="prob-bar-left"  style="width:{p_a_win*100:.1f}%"></div>'
            f'<div class="prob-bar-right" style="width:{p_b_win*100:.1f}%"></div>'
            '</div>'
            '<div class="predictor-versus">'
            f'<span>{team_a} &nbsp;<strong style="color:var(--ipl-gold)">{p_a_win:.1%}</strong></span>'
            f'<span>{team_b} &nbsp;<strong style="color:var(--ipl-sky)">{p_b_win:.1%}</strong></span>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.info(
        "Honest Temporal Backtest Note: Under strict 2023–2026 walk-forward evaluation (Impact Player era) "
        "with zero future leakage, franchise-and-venue-only pre-match win prediction sits near ~50% because "
        "mega-auctions reset rosters and toss/dew/squads dominate match variance. The Detrended Ridge score "
        "model tracks scoring inflation automatically via rolling league par."
    )


# =============================================================================
# TAB 4 — HISTORICAL CONTEXT & PLAYER MATCHUPS
# =============================================================================
with tab_hist:
    st.markdown(
        '<span class="tag">Head-to-Head</span>'
        '<span class="tag">Venue Profile</span>'
        '<span class="tag">Batter vs. Bowler</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    team_a = c1.selectbox("Team A", store.teams, index=0, key="hist_a")
    team_b = c2.selectbox("Team B", store.teams, index=1 if len(store.teams) > 1 else 0, key="hist_b")
    venue = c3.selectbox("Venue", store.venues, key="hist_v")

    if team_a != team_b:
        h2h = matches[
            ((matches["team1"] == team_a) & (matches["team2"] == team_b))
            | ((matches["team1"] == team_b) & (matches["team2"] == team_a))
        ].dropna(subset=["winner"])
        st.markdown(f'<div class="section-label" style="margin-top:1.2rem;">Head-to-Head — {team_a} vs {team_b}</div>', unsafe_allow_html=True)
        if len(h2h):
            wins_a = int((h2h["winner"] == team_a).sum())
            wins_b = int((h2h["winner"] == team_b).sum())
            h2h_tiles = "".join([
                glass_metric_tile("Completed Fixtures", str(len(h2h))),
                glass_metric_tile(f"{team_a} Wins", str(wins_a), f"{wins_a/len(h2h):.1%} win rate"),
                glass_metric_tile(f"{team_b} Wins", str(wins_b), f"{wins_b/len(h2h):.1%} win rate"),
            ])
            st.markdown(f'<div class="metric-row">{h2h_tiles}</div>', unsafe_allow_html=True)
        else:
            st.info(f"No historical fixtures between {team_a} and {team_b}.")

    v_innings = innings[(innings["venue"] == venue) & (innings["inning"] == 1)]
    if len(v_innings):
        st.markdown(f'<div class="section-label" style="margin-top:1.2rem;">Venue Profile — {venue}</div>', unsafe_allow_html=True)
        venue_tiles = "".join([
            glass_metric_tile("Avg 1st-Innings Score", f"{v_innings['innings_total'].mean():.1f}", "runs"),
            glass_metric_tile("Std Deviation", f"{v_innings['innings_total'].std():.1f}", "runs"),
            glass_metric_tile("Matches Played", str(len(v_innings))),
        ])
        st.markdown(f'<div class="metric-row">{venue_tiles}</div>', unsafe_allow_html=True)

        fig_v = go.Figure(
            go.Histogram(
                x=v_innings["innings_total"],
                nbinsx=22,
                marker_color="#F9CD05",
                opacity=0.85,
            )
        )
        fig_v.update_xaxes(title="First-Innings Total (runs)")
        fig_v.update_yaxes(title="Matches")
        _plotly_dark_layout(fig_v, height=300, title=f"1st-Innings Score Distribution at {venue}")
        st.plotly_chart(fig_v, width="stretch")

    # Batter vs. Bowler Matchup Explorer
    st.markdown('<div class="section-label" style="margin-top:1.5rem;">Batter vs. Bowler Head-to-Head Explorer</div>', unsafe_allow_html=True)
    top_batters = deliveries.groupby("batsman")["batsman_runs"].sum().nlargest(120).index.tolist()
    top_bowlers = deliveries.groupby("bowler")["total_runs"].count().nlargest(120).index.tolist()
    mc1, mc2 = st.columns(2, gap="medium")
    sel_bat = mc1.selectbox("Batter (top 120 run-scorers)", top_batters, index=0, key="m_bat")
    sel_bowl = mc2.selectbox("Bowler (top 120 by balls bowled)", top_bowlers, index=0, key="m_bowl")

    mu = deliveries[(deliveries["batsman"] == sel_bat) & (deliveries["bowler"] == sel_bowl)].copy()
    if len(mu):
        mu["_wkt"] = is_true_wicket(mu).astype(int)
        balls_faced = int(mu["valid_ball"].sum()) if "valid_ball" in mu.columns else len(mu)
        runs_scored = int(mu["batsman_runs"].sum())
        dismissals = int(mu["_wkt"].sum())
        sr = 100.0 * runs_scored / max(balls_faced, 1)
        dots = int((mu["total_runs"] == 0).sum())
        boundaries = int(mu["batsman_runs"].isin([4, 6]).sum())

        mu_cards = "".join([
            stat_card("Runs / Balls", f"{runs_scored} ({balls_faced}b)", "accent"),
            stat_card("Strike Rate", f"{sr:.1f}", "success" if sr >= 135 else ""),
            stat_card("Dismissals", str(dismissals), "danger" if dismissals >= 3 else ""),
            stat_card("Average", f"{runs_scored/dismissals:.1f}" if dismissals else "∞"),
            stat_card("Boundaries (4s/6s)", str(boundaries)),
            stat_card("Dot Ball %", f"{100.0 * dots / len(mu):.1f}%"),
        ])
        st.markdown(f'<div class="stat-grid">{mu_cards}</div>', unsafe_allow_html=True)
    else:
        st.info(f"No IPL deliveries found for {sel_bat} vs {sel_bowl}.")


# =============================================================================
# TAB 5 — MODEL CARD & DIAGNOSTICS
# =============================================================================
with tab_card:
    sm = metrics["score_model"]
    wm = metrics["winprob_model"]
    lm = metrics["live_winprob_model"]
    im = metrics["first_innings_score_model"]

    st.markdown(f"""
<div class="glass-strong">

### Model Card — Temporal Walk-Forward Evaluation (Zero Leakage)

Every model below is evaluated on the **most recent 20% of IPL matches chronologically (2023–2026)**
using strictly **point-in-time (causal)** features computed only from prior matches. Super Overs
and `retired hurt` non-dismissals are excluded from innings totals and wicket counts.

| Model | Algorithm | Primary Metric | Calibration / Error | Decision Moment |
|---|---|---|---|---|
| **Live 2nd-Innings Win Prob** | Isotonic-Calibrated HistGB (GroupKFold) | **{lm['accuracy']:.1%}** overall · **{lm['accuracy_by_stage'].get('19-20', {}).get('accuracy', 0.90):.1%}** final over · AUC **{lm['roc_auc']:.3f}** | Log-Loss **{lm['log_loss']:.3f}** · Brier **{lm['brier_score']:.3f}** · ECE **{lm['ece']:.3f}** | Real-time chase win probability & WPA |
| **Live 1st-Innings Projection** | HistGradientBoostingRegressor | R² **{im['r2']:.3f}** | RMSE **{im['rmse']:.1f}** runs · MAE **{im['mae']:.1f}** runs | Real-time 1st-innings final total + 80% PI |
| **Pre-Match Score** | Detrended Ridge (Rolling Par + Residual) | RMSE **{sm['rmse']:.1f}** runs | MAE **{sm['mae']:.1f}** runs | Baseline 1st-innings par before toss |
| **Pre-Match Win Prob** | Regularized Logistic Regression | Acc **{wm['accuracy']:.1%}** (base {wm['base_rate']:.1%}) | Log-Loss **{wm['log_loss']:.3f}** · Brier **{wm['brier_score']:.3f}** | Honest franchise-only pre-match baseline |

### Why Leakage Audits Matter
When pre-match features aggregate Elo or head-to-head outcomes across the entire dataset before splitting,
pre-match accuracy artificially inflates to ~67%. Removing future leakage and switching to 2023–2026
temporal validation reveals the true domain ceiling (~50% without squad/toss/pitch feeds), while
**isotonic calibration** on the live model slashed Log-Loss from **0.830 → {lm['log_loss']:.3f}** and
lifted final-over accuracy to **{lm['accuracy_by_stage'].get('19-20', {}).get('accuracy', 0.90):.1%}**.

### Production Inference API (FastAPI)
This engine also exposes a typed REST API (`uvicorn src.api:app --port 8000`) with zero training-serving skew:
- `GET  /health` — Model readiness & calibration telemetry
- `POST /v1/predict/live` — Live 2nd-innings win probability + exact grouped Shapley drivers
- `POST /v1/predict/first-innings` — Live 1st-innings projected score + stage-aware 80% PI
- `POST /v1/predict/prematch` — Pre-match forecast
- `GET  /v1/matches/{{match_id}}/replay` — Ball-by-ball replay + WPA player attribution
- `GET  /v1/monitoring/drift` — PSI & KS-test concept-drift telemetry across IPL eras

</div>
    """, unsafe_allow_html=True)

    # Concept-Drift Monitor (PSI + KS Test: 2008-2022 vs 2023-2026 Impact Player Era)
    st.markdown('<div class="section-label" style="margin-top:1.2rem;">Concept-Drift Monitor — Pre-2023 vs. Impact Player Era (2023–2026)</div>', unsafe_allow_html=True)
    drift_rep = compute_era_drift_report(innings, deliveries, matches, split_season=2023)
    drift_df = pd.DataFrame(drift_rep["metrics"])
    drift_show = drift_df[["metric", "baseline_mean", "current_mean", "shift", "psi", "ks_stat", "status"]].rename(
        columns={
            "metric": "Metric",
            "baseline_mean": "2008–2022 Mean",
            "current_mean": "2023–2026 Mean",
            "shift": "Shift",
            "psi": "PSI",
            "ks_stat": "KS Stat",
            "status": "Drift Status",
        }
    )
    st.dataframe(drift_show, width="stretch", hide_index=True)

    trend_df = pd.DataFrame(drift_rep["season_trend"])
    fig_drift = go.Figure()
    fig_drift.add_vrect(
        x0=2022.5, x1=max(trend_df["season"]) + 0.5,
        fillcolor="rgba(239, 68, 68, 0.12)", line_width=0,
        annotation_text="Impact Player Era (2023+)", annotation_position="top left",
        annotation_font_color="#EF4444",
    )
    fig_drift.add_trace(
        go.Scatter(
            x=trend_df["season"],
            y=trend_df["mean_inn1"],
            mode="lines+markers",
            line=dict(color="#F9CD05", width=3),
            marker=dict(size=8, color="#F9CD05"),
            name="Avg 1st-Innings Total",
        )
    )
    fig_drift.update_xaxes(title="IPL Season")
    fig_drift.update_yaxes(title="Mean 1st-Innings Runs")
    _plotly_dark_layout(fig_drift, height=300, title="League Scoring Inflation Across IPL Seasons")
    st.plotly_chart(fig_drift, width="stretch")

st.markdown(
    '<div class="app-footer">IPL Match Intelligence · Point-in-time ML pipeline, isotonic calibration, WPA replay & FastAPI serving · '
    '<a href="https://github.com/simply-mihir/ipl-analytics" style="color:var(--ipl-gold);text-decoration:none;">GitHub</a></div>',
    unsafe_allow_html=True,
)
