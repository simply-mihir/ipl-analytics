"""
src.dashboard_tabs
==================
Render functions for the Streamlit dashboard's analytics tabs (next ball, player impact, phases)
and the extra Model Card sections. They take the shared UI helpers from ``app/streamlit_app.py``
through a ``UI`` object so styling stays in one place.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .branding import team_abbr, team_color
from .nextball import predict_next_ball, simulate_over
from .phases import PHASE_ORDER, over_by_over, phase_drift, summarize_phases

GOLD, SKY, RED, GREEN = "#F9CD05", "#38BDF8", "#EF4444", "#10B981"
CLASS_LABELS = ["Dot", "1 run", "2 runs", "3+ runs", "Four", "Six", "Wicket"]
CLASS_COLORS = ["#64748B", "#94A3B8", SKY, "#A78BFA", GREEN, GOLD, RED]


@dataclass
class UI:
    card: Callable
    howto: Callable
    dark_fig: Callable
    pad_axis: Callable
    teams: list
    venues: list
    venue_avg: dict
    bat_strength: dict
    bowl_strength: dict
    global_mean: float


def _grid(cards: list[str], n: int = 3) -> None:
    st.markdown(f'<div class="grid-{n}">{"".join(cards)}</div>', unsafe_allow_html=True)


def _sec(title: str, extra_style: str = "") -> None:
    st.markdown(f'<div class="sec-hdr" style="{extra_style}">{title}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------
# NEXT BALL & OVER
# ------------------------------------------------------------------------------------------------
def render_next_ball(ui: UI, nb_artifact, ratings, nb_metrics: dict | None) -> None:
    ui.howto(
        "What happens on the <b>next delivery</b>, and over the <b>next six</b>? A 7-class model "
        "(dot, 1, 2, 3+, four, six, wicket) learned from 270k IPL deliveries sees the match state, "
        "the venue and, optionally, <b>who is batting and bowling</b>. The over view re-runs the model "
        "ball by ball (2,000 simulated overs), updating score, wickets and recent form after each ball."
    )
    if nb_artifact is None:
        st.info("Next-ball model not found. Run `make train` to build it.")
        return

    mode = st.radio("Innings", ["2nd innings (chasing)", "1st innings (batting first)"],
                    horizontal=True, key="nb_mode", label_visibility="collapsed")
    chase = mode.startswith("2nd")

    left, right = st.columns([0.9, 1.5], gap="large")
    with left:
        _sec("Match state")
        bat_team = st.selectbox("Batting team", ui.teams, index=0, key="nb_bat")
        bowl_team = st.selectbox("Bowling team", ui.teams, index=1, key="nb_bowl")
        venue = st.selectbox("Venue", ui.venues, index=0, key="nb_venue")
        c1, c2 = st.columns(2)
        over_done = c1.slider("Completed overs", 0, 19, 15 if chase else 10, key="nb_ov")
        ball_in = c2.slider("Balls bowled in current over (0–5)", 0, 5, 0, key="nb_b")
        balls_done = over_done * 6 + ball_in
        target = None
        if chase:
            target = st.slider("Target (runs needed to win)", 80, 280, 186, key="nb_target")
            score = st.slider("Current Score (runs)", 0, int(target) + 6, min(int(target * balls_done / 120 * 0.95) + 4, int(target)), key="nb_score")
        else:
            score = st.slider("Current Score (runs)", 0, 260, int(balls_done * 1.45), key="nb_score1")
        wk = st.slider("Wickets Lost (so far)", 0, 9, 3 if chase else 2, key="nb_wk")
        last12 = st.slider("Runs scored in the last 2 overs", 0, 60, 16, key="nb_l12")

        top_bat = ratings.top_players("bat", 400, 150)
        top_bowl = ratings.top_players("bowl", 400, 150)
        batter = st.selectbox("Batter on strike (optional)", ["League average"] + top_bat, key="nb_batter")
        bowler = st.selectbox("Bowler (optional)", ["League average"] + top_bowl, key="nb_bowler")

    if bat_team == bowl_team:
        with right:
            st.warning("Select two different franchises.")
        return

    state = dict(
        is_chase=chase, over=min(balls_done // 6, 19), balls_done=balls_done, wickets_lost=wk, score=score,
        runs_last_12=last12, target=target,
        venue_avg=float(ui.venue_avg.get(venue, ui.global_mean)),
        bat_strength=float(ui.bat_strength.get(bat_team, ui.global_mean)),
        bowl_strength=float(ui.bowl_strength.get(bowl_team, ui.global_mean)),
        batter=None if batter == "League average" else ratings.batter(batter),
        bowler=None if bowler == "League average" else ratings.bowler(bowler),
    )
    p = predict_next_ball(nb_artifact, ratings=ratings, **state)
    league = np.asarray(nb_artifact["league"])
    runs_by_class = np.asarray(nb_artifact["runs_by_class"])
    exp_runs = float(p @ runs_by_class)
    p_bnd = float(p[4] + p[5])
    sims = simulate_over(nb_artifact, n_sims=2000, **state)
    over_runs, over_wk = sims["runs"], sims["wickets"]

    with right:
        who = f"{batter if batter != 'League average' else 'a league-average batter'} vs {bowler if bowler != 'League average' else 'a league-average bowler'}"
        st.markdown(
            f'<div class="howto" style="margin-top:0">{team_abbr(bat_team)} {score}/{wk} after {over_done}.{ball_in} ov · '
            f'<b>{who}</b></div>', unsafe_allow_html=True)
        _grid([
            ui.card("Expected runs, next ball", f"{exp_runs:.2f}", f"league avg {float(league @ runs_by_class):.2f}", "gold"),
            ui.card("Wicket chance", f"{p[6]:.1%}", f"league {league[6]:.1%}", "bad" if p[6] > league[6] * 1.25 else ""),
            ui.card("Boundary chance", f"{p_bnd:.1%}", f"league {league[4] + league[5]:.1%}", "good" if p_bnd > (league[4] + league[5]) * 1.25 else "sky"),
        ])

        fig = go.Figure()
        fig.add_bar(name="This situation", x=CLASS_LABELS, y=p * 100, marker_color=CLASS_COLORS,
                    text=[f"{v*100:.1f}%" for v in p], textposition="outside")
        fig.add_scatter(name="League average", x=CLASS_LABELS, y=league * 100, mode="markers",
                        marker=dict(symbol="line-ew", size=22, line=dict(width=3, color="#F8FAFC")))
        fig.update_yaxes(title="Probability (%)", range=[0, max(p.max(), league.max()) * 100 * 1.25])
        fig.update_layout(legend=dict(orientation="h", y=-0.28, x=0))
        ui.dark_fig(fig, height=330, title="Next delivery: outcome probabilities")
        st.plotly_chart(fig, width="stretch")

        _sec("Next over (2,000 simulated overs)")
        _grid([
            ui.card("Expected runs", f"{over_runs.mean():.1f}", f"80% range {np.percentile(over_runs, 10):.0f}–{np.percentile(over_runs, 90):.0f}", "gold"),
            ui.card("Wicket in the over", f"{(over_wk >= 1).mean():.0%}", f"2+ wickets {(over_wk >= 2).mean():.0%}", "bad"),
            ui.card("15+ runs", f"{(over_runs >= 15).mean():.0%}", f"under 6: {(over_runs < 6).mean():.0%}", "good"),
        ])
        counts = np.bincount(np.clip(over_runs, 0, 30), minlength=31) / len(over_runs) * 100
        fig_o = go.Figure(go.Bar(x=list(range(31)), y=counts, marker_color=SKY))
        fig_o.update_xaxes(title="Runs scored in the next over", dtick=2)
        fig_o.update_yaxes(title="Share of simulated overs (%)")
        ui.dark_fig(fig_o, height=280, title="Distribution of next-over runs")
        st.plotly_chart(fig_o, width="stretch")

    if nb_metrics:
        t = nb_metrics["test"]
        phase = t["Frequencies by innings and over"]["log_loss"]
        best = t["Boosted: state + batter/bowler ratings" if nb_metrics["selected"] == "state+players" else "Boosted: match state only"]["log_loss"]
        ci = nb_metrics["paired_vs_phase"]["ci95"]
        st.markdown(
            f'<div class="howto">Honest scale check: ball outcomes are mostly luck. On {nb_metrics["n_test_matches"]} held-out matches the model '
            f'scores log-loss <b>{best:.3f}</b> vs {phase:.3f} for "frequencies by over"; the paired gain is '
            f'{-nb_metrics["paired_vs_phase"]["mean_log_loss_diff"]:.3f} nats (95% CI {-ci[1]:.3f} to {-ci[0]:.3f}). '
            'Real but small, which is what you should expect from a single delivery.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------
# PLAYER IMPACT
# ------------------------------------------------------------------------------------------------
def render_players(ui: UI, impact: pd.DataFrame | None) -> None:
    ui.howto(
        "<b>Win probability added (WPA)</b> credits every delivery of every IPL chase to the batter and bowler "
        "involved, using the live win-probability model. A batter's WPA is the sum of the probability "
        "added for his side, a bowler's is the probability he took away. <b>pp</b> = percentage points (+10 pp: a 50% win chance "
        "became 60%). Chases only; a wicket is credited to the batter on strike."
    )
    if impact is None or impact.empty:
        st.info("Player impact table not found. Run `make train` to build it.")
        return

    seasons = sorted(impact["season"].unique())
    c1, c2, c3, c4 = st.columns([1.3, 1.0, 1.0, 1.0], gap="medium")
    scope = c1.selectbox("Seasons", ["Held-out era (2023+)", "All seasons"] + [str(s) for s in reversed(seasons)], key="pi_scope")
    role_lbl = c2.radio("Role", ["Batters", "Bowlers"], horizontal=True, key="pi_role")
    role = "bat" if role_lbl == "Batters" else "bowl"
    min_balls = c3.slider("Min balls", 30, 600, 120, step=30, key="pi_min")
    top_n = c4.slider("Show top", 8, 25, 15, key="pi_n")

    df = impact[impact["role"] == role]
    if scope.startswith("Held-out"):
        df = df[df["heldout"]]
    elif scope != "All seasons":
        df = df[df["season"] == int(scope)]

    agg = df.groupby("player", as_index=False).agg(
        team=("team", "last"), seasons=("season", "nunique"), matches=("matches", "sum"), balls=("balls", "sum"),
        runs=("runs", "sum"), wickets=("wickets", "sum"), total_wpa=("total_wpa", "sum"))
    agg = agg[agg["balls"] >= min_balls].copy()
    if agg.empty:
        st.info("No players meet the minimum-balls filter for this selection.")
        return
    agg["wpa_per_100"] = 100.0 * agg["total_wpa"] / agg["balls"]
    agg["wpa_pp"] = agg["total_wpa"] * 100.0
    top = agg.nlargest(top_n, "total_wpa")

    if not scope.startswith("Held-out") and scope != "All seasons" and int(scope) < int(impact.loc[impact["heldout"], "season"].min()):
        st.caption("Seasons before 2023 were part of the model's training data, so their WPA is in-sample.")
    elif scope == "All seasons":
        st.caption("Includes training-era seasons (in-sample for the model). Use the held-out era for an out-of-sample view.")

    best_row = agg.loc[agg["total_wpa"].idxmax()]
    rate_row = agg.loc[agg["wpa_per_100"].idxmax()]
    _grid([
        ui.card("Most total impact", str(best_row["player"]), f"{best_row['wpa_pp']:+.0f} pp over {int(best_row['balls'])} balls", "gold"),
        ui.card("Best impact per 100 balls", str(rate_row["player"]), f"{rate_row['wpa_per_100'] * 100:+.0f} pp / 100 balls", "sky"),
        ui.card("Players shown", f"{len(agg)}", f"min {min_balls} balls · {scope}", ""),
    ])

    g1, g2 = st.columns([1.1, 1.0], gap="large")
    with g1:
        t = top.iloc[::-1]
        fig = go.Figure(go.Bar(
            x=t["wpa_pp"], y=t["player"], orientation="h",
            marker_color=[team_color(tm, GOLD) for tm in t["team"]],
            text=[f"{v:+.0f} pp" for v in t["wpa_pp"]], textposition="outside"))
        fig.update_xaxes(title="Total win probability added (pp)", range=[0, float(t["wpa_pp"].max()) * 1.25])
        fig.update_traces(cliponaxis=False)
        ui.dark_fig(fig, height=max(300, 24 * len(t) + 110), title=f"Top {len(t)} {role_lbl.lower()} by total WPA")
        st.plotly_chart(fig, width="stretch")
    with g2:
        lab = agg.nlargest(8, "total_wpa")
        fig_s = go.Figure()
        fig_s.add_scatter(x=agg["balls"], y=agg["wpa_per_100"] * 100, mode="markers", name="Players",
                          marker=dict(size=8, color=[team_color(tm, SKY) for tm in agg["team"]], opacity=0.75),
                          text=agg["player"], hovertemplate="%{text}<br>%{x} balls<br>%{y:+.0f} pp / 100 balls<extra></extra>")
        fig_s.add_scatter(x=lab["balls"], y=lab["wpa_per_100"] * 100, mode="text", text=lab["player"],
                          textposition="top center", textfont=dict(size=10, color="#F8FAFC"), showlegend=False, hoverinfo="skip")
        fig_s.add_hline(y=0, line_color="rgba(148,163,184,0.5)", line_dash="dot")
        fig_s.update_xaxes(title="Balls (volume)")
        fig_s.update_yaxes(title="WPA per 100 balls (pp)")
        fig_s.update_layout(showlegend=False)
        ui.dark_fig(fig_s, height=max(300, 24 * min(len(top), top_n) + 110), title="Volume vs impact rate")
        st.plotly_chart(fig_s, width="stretch")

    _sec("Leaderboard")
    show = top.assign(
        Player=top["player"], Team=top["team"].map(team_abbr), Seasons=top["seasons"], Matches=top["matches"],
        Balls=top["balls"], **{"Runs" if role == "bat" else "Runs conceded": top["runs"]},
        **{"Dismissals" if role == "bat" else "Wickets": top["wickets"]},
        **{"WPA (pp)": top["wpa_pp"].map("{:+.1f}".format), "per 100 balls (pp)": (top["wpa_per_100"] * 100).map("{:+.1f}".format)},
    )
    cols = ["Player", "Team", "Seasons", "Matches", "Balls", "Runs" if role == "bat" else "Runs conceded",
            "Dismissals" if role == "bat" else "Wickets", "WPA (pp)", "per 100 balls (pp)"]
    st.dataframe(show[cols], hide_index=True, width="stretch")

    _sec("Player career view", "margin-top:0.8rem;")
    choices = agg.sort_values("total_wpa", ascending=False)["player"].tolist()
    pick = st.selectbox("Player", choices, key="pi_player")
    pl = impact[(impact["role"] == role) & (impact["player"] == pick)].sort_values("season")
    fig_p = go.Figure(go.Bar(
        x=pl["season"], y=pl["total_wpa"] * 100,
        marker_color=[GREEN if v >= 0 else RED for v in pl["total_wpa"]],
        text=[f"{v*100:+.0f}" for v in pl["total_wpa"]], textposition="outside"))
    fig_p.update_xaxes(title="Season", dtick=1)
    fig_p.update_yaxes(title="Season WPA (pp)")
    fig_p.update_traces(cliponaxis=False)
    ui.dark_fig(fig_p, height=290, title=f"{pick}: season-by-season impact in chases")
    st.plotly_chart(fig_p, width="stretch")


# ------------------------------------------------------------------------------------------------
# PHASE ANALYTICS
# ------------------------------------------------------------------------------------------------
def render_phases(ui: UI, phase_df: pd.DataFrame) -> None:
    ui.howto(
        "How does an innings change shape? Powerplay (overs 1-6), middle (7-15) and death (16-20), split by "
        "era. The <b>2023 Impact Player rule</b> inflated scoring, but not evenly: compare where the extra runs came from."
    )
    f1, f2, f3 = st.columns([1.0, 1.4, 1.4], gap="medium")
    inn = f1.radio("Innings", ["Both", "1st", "2nd"], horizontal=True, key="ph_inn")
    team = f2.selectbox("Batting team (optional)", ["All teams"] + ui.teams, key="ph_team")
    venue = f3.selectbox("Venue (optional)", ["All venues"] + ui.venues, key="ph_venue")

    d = phase_df
    if inn != "Both":
        d = d[d["inning"] == int(inn[0])]
    if team != "All teams":
        d = d[d["batting_team"] == team]
    if venue != "All venues":
        d = d[d["venue"] == venue]
    if len(d) < 600:
        st.info("Too few deliveries for this combination. Widen the filters.")
        return

    d = d.assign(era=np.where(d["season"] >= 2023, "2023+ (Impact Player)", "2008-2022"))
    eras = summarize_phases(d, ["era"])
    pre, post = eras[eras["era"] == "2008-2022"], eras[eras["era"] == "2023+ (Impact Player)"]

    cards = []
    for ph in PHASE_ORDER:
        a = pre.loc[pre["phase"] == ph, "runs_per_over"]
        b = post.loc[post["phase"] == ph, "runs_per_over"]
        if len(a) and len(b):
            cards.append(ui.card(ph, f"{float(b.iloc[0]):.2f} rpo", f"{float(b.iloc[0] - a.iloc[0]):+.2f} vs 2008-22",
                                 "good" if b.iloc[0] > a.iloc[0] else "bad"))
    if cards:
        _grid(cards)

    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig = go.Figure()
        for era, color in [("2008-2022", "#64748B"), ("2023+ (Impact Player)", GOLD)]:
            e = eras[eras["era"] == era]
            fig.add_bar(name=era, x=[str(p) for p in e["phase"]], y=e["runs_per_over"], marker_color=color,
                        text=[f"{v:.2f}" for v in e["runs_per_over"]], textposition="outside")
        fig.update_yaxes(title="Runs per over", range=[0, float(eras["runs_per_over"].max()) * 1.2])
        fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.25, x=0))
        fig.update_traces(cliponaxis=False)
        ui.dark_fig(fig, height=320, title="Scoring rate by phase and era")
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig_b = go.Figure()
        for era, color in [("2008-2022", "#64748B"), ("2023+ (Impact Player)", GOLD)]:
            e = eras[eras["era"] == era]
            fig_b.add_bar(name=era, x=[str(p) for p in e["phase"]], y=e["boundary_pct"], marker_color=color,
                          text=[f"{v:.1f}%" for v in e["boundary_pct"]], textposition="outside")
        fig_b.update_yaxes(title="Balls hit for 4 or 6 (%)", range=[0, float(eras["boundary_pct"].max()) * 1.25])
        fig_b.update_layout(barmode="group", legend=dict(orientation="h", y=-0.25, x=0))
        fig_b.update_traces(cliponaxis=False)
        ui.dark_fig(fig_b, height=320, title="Boundary rate by phase and era")
        st.plotly_chart(fig_b, width="stretch")

    obo = over_by_over(d)
    fig_o = go.Figure()
    for era, color in [("2008-2022", "#64748B"), ("2023+ (Impact Player)", GOLD)]:
        e = obo[obo["era"] == era]
        fig_o.add_scatter(name=era, x=e["over_no"], y=e["runs_per_over"], mode="lines+markers",
                          line=dict(color=color, width=3), marker=dict(size=6))
    for x0, x1 in [(0.5, 6.5), (14.5, 20.5)]:
        fig_o.add_vrect(x0=x0, x1=x1, fillcolor="rgba(56,189,248,0.07)", line_width=0)
    fig_o.update_xaxes(title="Over of the innings (shaded: powerplay and death)", dtick=1, range=[0.5, 20.5])
    fig_o.update_yaxes(title="Runs per over")
    fig_o.update_layout(legend=dict(orientation="h", y=-0.3, x=0))
    ui.dark_fig(fig_o, height=330, title="Over-by-over scoring: the shape of an IPL innings")
    st.plotly_chart(fig_o, width="stretch")

    h1, h2 = st.columns([1.0, 1.0], gap="large")
    with h1:
        _sec("Where did the drift come from?")
        dr = phase_drift(phase_df if inn == "Both" else phase_df[phase_df["inning"] == int(inn[0])])
        rows = "".join(
            f'<tr><td>{r.phase}</td><td>{r.baseline_mean:.1f} → {r.current_mean:.1f}</td><td>{r.shift:+.1f}</td>'
            f'<td>{r.psi:.2f}</td><td>{r.status}</td></tr>' for r in dr.itertuples())
        st.markdown('<table class="tbl"><tr><th>Phase</th><th>Runs per innings</th><th>Shift</th><th>PSI</th><th>Status</th></tr>'
                    + rows + '</table><div class="ci">PSI &lt; 0.10 stable · 0.10–0.25 moderate · &ge; 0.25 significant. '
                    'Computed on all teams and venues for the chosen innings.</div>', unsafe_allow_html=True)
    with h2:
        _sec("Team phase profile, 2023+")
        recent = summarize_phases(phase_df[(phase_df["season"] >= 2023)], ["batting_team"])
        piv = recent.pivot(index="batting_team", columns="phase", values="runs_per_over")
        piv = piv[[c for c in PHASE_ORDER if c in piv.columns]].dropna()
        piv = piv[piv.index.isin(ui.teams[:10])].sort_values(PHASE_ORDER[0], ascending=False)
        if len(piv):
            fig_h = go.Figure(go.Heatmap(
                z=piv.values, x=[str(c) for c in piv.columns], y=[team_abbr(t) for t in piv.index],
                colorscale=[[0, "#1E293B"], [0.5, "#92400E"], [1, "#D97706"]], text=np.round(piv.values, 1),
                texttemplate="%{text}", showscale=False))
            fig_h.update_yaxes(autorange="reversed")
            ui.dark_fig(fig_h, height=330, title="Runs per over by team and phase")
            st.plotly_chart(fig_h, width="stretch")


# ------------------------------------------------------------------------------------------------
# MODEL CARD EXTRAS
# ------------------------------------------------------------------------------------------------
def render_model_card_extras(metrics: dict) -> None:
    nb = metrics.get("nextball_model")
    if nb:
        with st.expander("Next-ball outcome model: evaluation and what the player ratings add"):
            rows = ""
            for name, m in nb["test"].items():
                hi = " class=\"hi\"" if (
                    (nb["selected"] == "state+players" and "ratings" in name) or
                    (nb["selected"] == "state" and "state only" in name)) else ""
                ci = m["log_loss_ci95"]
                rows += (f'<tr{hi}><td>{name}</td><td>{m["log_loss"]:.3f} <span class="ci">[{ci[0]:.3f}–{ci[1]:.3f}]</span></td>'
                         f'<td>{m["accuracy"]:.1%}</td><td>{m["expected_runs_rmse"]:.2f}</td><td>{m["wicket_log_loss"]:.3f}</td></tr>')
            st.markdown(
                '<table class="tbl"><tr><th>Model (hold-out 2023+)</th><th>7-class log-loss</th><th>Top-class acc</th>'
                f'<th>Expected-runs RMSE</th><th>Wicket log-loss</th></tr>{rows}</table>', unsafe_allow_html=True)
            d = nb["paired_vs_phase"]
            st.caption(
                f"Chosen on validation: {nb['selected']}. Paired gain over the by-over baseline: {-d['mean_log_loss_diff']:.3f} nats "
                f"(95% CI {-d['ci95'][1]:.3f} to {-d['ci95'][0]:.3f}, match-clustered). "
                f"{nb['n_test_matches']} test matches, {nb['n_test']:,} legal deliveries. Ratings are causal career strike-rate / "
                "economy / dismissal-rate estimates shrunk towards the league average.")
    pa = metrics.get("player_aware_live")
    if pa:
        with st.expander("Experiment: do batter and bowler identities improve the live win-probability model?"):
            rows = ""
            for name, m in pa["candidates"].items():
                ci = m["test_log_loss_ci95"]
                diff = m.get("paired_vs_shipped")
                d_txt = "baseline" if not diff else f'{diff["mean_diff"]:+.4f} [{diff["ci95"][0]:+.4f}, {diff["ci95"][1]:+.4f}]'
                hi = ' class="hi"' if name == pa["best_on_validation"] else ""
                rows += (f'<tr{hi}><td>{name}</td><td>{m["val_log_loss"]:.4f}</td><td>{m["test_log_loss"]:.4f} '
                         f'<span class="ci">[{ci[0]:.3f}–{ci[1]:.3f}]</span></td><td>{d_txt}</td></tr>')
            st.markdown('<table class="tbl"><tr><th>Candidate</th><th>Validation log-loss</th><th>Test log-loss</th>'
                        f'<th>Paired diff vs shipped (95% CI)</th></tr>{rows}</table>', unsafe_allow_html=True)
            st.caption(f"Verdict: {pa['verdict']}. The shipped model stays the simple chase-state logistic regression; "
                       "the extra features are not worth the complexity, and the result is reported anyway.")
