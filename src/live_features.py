"""
src.live_features
=================
Shared feature engineering for LIVE in-match prediction (both 1st-innings
projected score and 2nd-innings chase win probability).

Key engineering guarantees:
  1. Zero training-serving skew: Streamlit, FastAPI, Replay/WPA, and model
     training all call `compute_live_state_features` / `compute_first_innings_state_features`.
  2. Zero future leakage: venue and team context strengths are computed strictly
     point-in-time from prior matches during dataset construction.
  3. Cricket domain fidelity: excludes Super Overs (inning > 2), excludes
     'retired hurt' from wickets lost, and tracks legal balls (`valid_ball`).
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd

from .data_loader import build_innings_totals, is_true_wicket
from .features import DEFAULT_GLOBAL_MEAN, _smoothed_mean, _sort_matches_chronologically

# Columns in the exact order expected by live_winprob_model
LIVE_FEATURE_COLS = [
    "target",
    "current_score", "wickets_lost",
    "runs_to_win", "balls_remaining", "wickets_in_hand",
    "current_run_rate", "required_run_rate", "rr_diff",
    "venue_avg", "chasing_team_strength", "bowling_team_strength",
    "balls_used_frac", "score_frac_of_target", "pace_diff",
    "runs_per_ball_needed", "pressure_index",
    "log_runs_to_win", "log_balls_remaining",
    "effectively_won", "effectively_lost",
]

# Columns in the exact order expected by first_innings_score_model
FIRST_INNINGS_LIVE_COLS = [
    "current_score",
    "wickets_lost",
    "wickets_in_hand",
    "ball_no",
    "balls_remaining",
    "balls_used_frac",
    "current_run_rate",
    "projected_linear_score",
    "runs_last_30_balls",
    "wickets_last_30_balls",
    "venue_avg",
    "batting_team_strength",
    "bowling_team_strength",
]


def compute_live_state_features(
    *,
    target: int | float,
    current_score: int | float,
    wickets_lost: int,
    legal_balls_done: int,
    venue_avg: float = DEFAULT_GLOBAL_MEAN,
    chasing_team_strength: float = DEFAULT_GLOBAL_MEAN,
    bowling_team_strength: float = DEFAULT_GLOBAL_MEAN,
) -> dict[str, float]:
    """Single source of truth for 2nd-innings chase features (training + serving)."""
    legal_balls = int(np.clip(legal_balls_done, 0, 120))
    wkts_lost = int(np.clip(wickets_lost, 0, 10))
    runs_to_win = float(max(target - current_score, 0.0))
    balls_remaining = int(max(120 - legal_balls, 0))
    wickets_in_hand = int(max(10 - wkts_lost, 0))

    current_rr = (6.0 * current_score / legal_balls) if legal_balls > 0 else 0.0
    if balls_remaining > 0:
        required_rr = 6.0 * runs_to_win / balls_remaining
    else:
        required_rr = 99.0 if runs_to_win > 0 else 0.0

    rr_diff = current_rr - required_rr
    balls_used_frac = legal_balls / 120.0
    score_frac = float(current_score) / max(float(target), 1.0)
    pace_diff = score_frac - balls_used_frac
    runs_per_ball_needed = runs_to_win / max(balls_remaining, 1)
    pressure_index = runs_per_ball_needed * (1.0 + 0.15 * wkts_lost)

    effectively_won = int(runs_to_win <= 0)
    effectively_lost = int(wickets_in_hand == 0 and runs_to_win > 0)

    return {
        "target": float(target),
        "current_score": float(current_score),
        "wickets_lost": float(wkts_lost),
        "runs_to_win": runs_to_win,
        "balls_remaining": float(balls_remaining),
        "wickets_in_hand": float(wickets_in_hand),
        "current_run_rate": float(current_rr),
        "required_run_rate": float(required_rr),
        "rr_diff": float(rr_diff),
        "venue_avg": float(venue_avg),
        "chasing_team_strength": float(chasing_team_strength),
        "bowling_team_strength": float(bowling_team_strength),
        "balls_used_frac": float(balls_used_frac),
        "score_frac_of_target": float(score_frac),
        "pace_diff": float(pace_diff),
        "runs_per_ball_needed": float(runs_per_ball_needed),
        "pressure_index": float(pressure_index),
        "log_runs_to_win": float(np.log1p(runs_to_win)),
        "log_balls_remaining": float(np.log1p(balls_remaining)),
        "effectively_won": float(effectively_won),
        "effectively_lost": float(effectively_lost),
    }


def compute_first_innings_state_features(
    *,
    current_score: int | float,
    wickets_lost: int,
    legal_balls_done: int,
    runs_last_30_balls: float | None = None,
    wickets_last_30_balls: int = 1,
    venue_avg: float = DEFAULT_GLOBAL_MEAN,
    batting_team_strength: float = DEFAULT_GLOBAL_MEAN,
    bowling_team_strength: float = DEFAULT_GLOBAL_MEAN,
) -> dict[str, float]:
    """Single source of truth for 1st-innings live projected score features."""
    legal_balls = int(np.clip(legal_balls_done, 0, 120))
    wkts_lost = int(np.clip(wickets_lost, 0, 10))
    balls_remaining = int(max(120 - legal_balls, 0))
    wickets_in_hand = int(max(10 - wkts_lost, 0))
    balls_used_frac = legal_balls / 120.0
    current_rr = (6.0 * current_score / legal_balls) if legal_balls > 0 else 0.0

    if runs_last_30_balls is None:
        runs_last_30_balls = current_rr * 5.0 if legal_balls >= 30 else float(current_score)

    projected_linear = (current_score / balls_used_frac) if balls_used_frac > 0.05 else venue_avg

    return {
        "current_score": float(current_score),
        "wickets_lost": float(wkts_lost),
        "wickets_in_hand": float(wickets_in_hand),
        "ball_no": float(legal_balls),
        "balls_remaining": float(balls_remaining),
        "balls_used_frac": float(balls_used_frac),
        "current_run_rate": float(current_rr),
        "projected_linear_score": float(np.clip(projected_linear, 60.0, 320.0)),
        "runs_last_30_balls": float(runs_last_30_balls),
        "wickets_last_30_balls": float(wickets_last_30_balls),
        "venue_avg": float(venue_avg),
        "batting_team_strength": float(batting_team_strength),
        "bowling_team_strength": float(bowling_team_strength),
    }


def _compute_point_in_time_context(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    k_shrink: float = 5.0,
) -> pd.DataFrame:
    """For every match_id, compute causal (prior-only) venue_avg and team strengths."""
    m_sorted = _sort_matches_chronologically(matches)
    inn_tot = build_innings_totals(deliveries, m_sorted, include_super_overs=False)
    inn_by_match = {mid: grp for mid, grp in inn_tot.groupby("match_id", sort=False)}

    global_sum = 0.0
    global_n = 0
    v_sum: dict[str, float] = defaultdict(float)
    v_n: dict[str, int] = defaultdict(int)
    bat_sum: dict[str, float] = defaultdict(float)
    bat_n: dict[str, int] = defaultdict(int)
    bowl_sum: dict[str, float] = defaultdict(float)
    bowl_n: dict[str, int] = defaultdict(int)

    ctx_rows = []
    for _, mr in m_sorted.iterrows():
        mid = mr["id"]
        if mid not in inn_by_match:
            continue

        g_mean = (global_sum / global_n) if global_n > 0 else DEFAULT_GLOBAL_MEAN
        venue = mr.get("venue")
        v_avg = _smoothed_mean(v_sum[venue], v_n[venue], g_mean, k=k_shrink)

        grp = inn_by_match[mid]
        for _, ir in grp.iterrows():
            bt = ir["batting_team"]
            bwt = ir["bowling_team"]
            ctx_rows.append({
                "match_id": mid,
                "inning": int(ir["inning"]),
                "venue_avg": v_avg,
                "batting_team_strength": _smoothed_mean(bat_sum[bt], bat_n[bt], g_mean, k=k_shrink),
                "bowling_team_strength": _smoothed_mean(bowl_sum[bwt], bowl_n[bwt], g_mean, k=k_shrink),
            })

        # Update accumulators AFTER match concludes
        for _, ir in grp.iterrows():
            tot = float(ir["innings_total"])
            bt = ir["batting_team"]
            bwt = ir["bowling_team"]
            global_sum += tot
            global_n += 1
            bat_sum[bt] += tot
            bat_n[bt] += 1
            bowl_sum[bwt] += tot
            bowl_n[bwt] += 1
            if int(ir["inning"]) == 1:
                v_sum[venue] += tot
                v_n[venue] += 1

    return pd.DataFrame(ctx_rows)


def build_live_dataset(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    include_players: bool = False,
) -> pd.DataFrame:
    """One snapshot per ball of the 2nd innings, with strictly causal context features.

    ``include_players=True`` additionally carries the delivery's batter / bowler / runs / wicket
    columns so callers (player impact, player-aware experiments) can attribute each ball.
    """
    inn1 = (
        deliveries[deliveries["inning"] == 1]
        .groupby("match_id")["total_runs"].sum()
        .rename("inn1_total")
        .reset_index()
    )

    inn2 = deliveries[deliveries["inning"] == 2].copy()
    inn2 = inn2.sort_values(["match_id", "over", "ball"], kind="mergesort").reset_index(drop=True)
    inn2["delivery_no"] = inn2.groupby("match_id").cumcount() + 1

    if "valid_ball" in inn2.columns:
        inn2["ball_no"] = inn2.groupby("match_id")["valid_ball"].cumsum()
    else:
        inn2["ball_no"] = inn2["delivery_no"]
    inn2["ball_no"] = inn2["ball_no"].astype(int).clip(upper=120)

    inn2["cum_runs"] = inn2.groupby("match_id")["total_runs"].cumsum()
    inn2["is_wicket"] = is_true_wicket(inn2).astype(int)
    inn2["cum_wkts"] = inn2.groupby("match_id")["is_wicket"].cumsum().clip(upper=10)

    inn2 = inn2.merge(inn1, on="match_id", how="left")
    inn2["target"] = inn2["inn1_total"] + 1
    inn2["runs_to_win"] = (inn2["target"] - inn2["cum_runs"]).clip(lower=0)
    inn2["balls_remaining"] = (120 - inn2["ball_no"]).clip(lower=0)
    inn2["wickets_in_hand"] = (10 - inn2["cum_wkts"]).clip(lower=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        inn2["current_run_rate"] = np.where(
            inn2["ball_no"] > 0,
            6.0 * inn2["cum_runs"] / inn2["ball_no"],
            0.0,
        )
        inn2["required_run_rate"] = np.where(
            inn2["balls_remaining"] > 0,
            6.0 * inn2["runs_to_win"] / inn2["balls_remaining"],
            np.where(inn2["runs_to_win"] > 0, 99.0, 0.0),
        )
    inn2["rr_diff"] = inn2["current_run_rate"] - inn2["required_run_rate"]

    inn2["balls_used_frac"] = inn2["ball_no"] / 120.0
    inn2["score_frac_of_target"] = inn2["cum_runs"] / inn2["target"].clip(lower=1)
    inn2["pace_diff"] = inn2["score_frac_of_target"] - inn2["balls_used_frac"]
    inn2["runs_per_ball_needed"] = inn2["runs_to_win"] / inn2["balls_remaining"].clip(lower=1)
    inn2["pressure_index"] = inn2["runs_per_ball_needed"] * (1.0 + 0.15 * inn2["cum_wkts"])
    inn2["log_runs_to_win"] = np.log1p(inn2["runs_to_win"])
    inn2["log_balls_remaining"] = np.log1p(inn2["balls_remaining"])
    inn2["effectively_won"] = (inn2["runs_to_win"] <= 0).astype(int)
    inn2["effectively_lost"] = (
        (inn2["wickets_in_hand"] == 0) & (inn2["runs_to_win"] > 0)
    ).astype(int)

    # Strictly causal context features (prior matches only)
    ctx = _compute_point_in_time_context(matches, deliveries)
    ctx2 = ctx[ctx["inning"] == 2].rename(
        columns={"batting_team_strength": "chasing_team_strength"}
    )[["match_id", "venue_avg", "chasing_team_strength", "bowling_team_strength"]]

    meta_cols = [c for c in ("id", "date", "season", "venue", "winner") if c in matches.columns]
    m_lite = matches[meta_cols].rename(columns={"id": "match_id"})
    inn2 = inn2.merge(m_lite, on="match_id", how="left")
    inn2 = inn2.merge(ctx2, on="match_id", how="left")

    inn2["chasing_won"] = (inn2["batting_team"] == inn2["winner"]).astype(int)
    inn2 = inn2.dropna(subset=["winner", "target"])

    keep_meta = [c for c in ("match_id", "date", "season", "batting_team", "bowling_team", "venue", "ball_no") if c in inn2.columns]
    if include_players:
        keep_meta += [c for c in ("over", "ball", "batsman", "non_striker", "bowler", "batsman_runs",
                                  "total_runs", "valid_ball", "is_wicket", "extra_type") if c in inn2.columns]
    out = inn2.rename(columns={"cum_runs": "current_score", "cum_wkts": "wickets_lost"})
    return out[keep_meta + LIVE_FEATURE_COLS + ["chasing_won"]].copy()


def build_first_innings_live_dataset(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> pd.DataFrame:
    """One snapshot per ball of completed 1st innings for live projected-score regression."""
    inn1 = deliveries[deliveries["inning"] == 1].copy()
    inn1 = inn1.sort_values(["match_id", "over", "ball"], kind="mergesort").reset_index(drop=True)
    inn1["delivery_no"] = inn1.groupby("match_id").cumcount() + 1

    if "valid_ball" in inn1.columns:
        inn1["ball_no"] = inn1.groupby("match_id")["valid_ball"].cumsum()
    else:
        inn1["ball_no"] = inn1["delivery_no"]
    inn1["ball_no"] = inn1["ball_no"].astype(int).clip(upper=120)

    inn1["current_score"] = inn1.groupby("match_id")["total_runs"].cumsum()
    inn1["is_wicket"] = is_true_wicket(inn1).astype(int)
    inn1["wickets_lost"] = inn1.groupby("match_id")["is_wicket"].cumsum().clip(upper=10)
    inn1["wickets_in_hand"] = (10 - inn1["wickets_lost"]).clip(lower=0)
    inn1["balls_remaining"] = (120 - inn1["ball_no"]).clip(lower=0)
    inn1["balls_used_frac"] = inn1["ball_no"] / 120.0

    with np.errstate(divide="ignore", invalid="ignore"):
        inn1["current_run_rate"] = np.where(
            inn1["ball_no"] > 0,
            6.0 * inn1["current_score"] / inn1["ball_no"],
            0.0,
        )

    inn1["runs_last_30_balls"] = (
        inn1.groupby("match_id")["total_runs"]
        .transform(lambda s: s.rolling(30, min_periods=1).sum())
    )
    inn1["wickets_last_30_balls"] = (
        inn1.groupby("match_id")["is_wicket"]
        .transform(lambda s: s.rolling(30, min_periods=1).sum())
    )

    # Final 1st-innings totals & filter out rain-shortened matches (< 108 balls unless all out)
    totals = (
        inn1.groupby("match_id", as_index=False)
        .agg(
            final_total=("total_runs", "sum"),
            final_balls=("ball_no", "max"),
            final_wkts=("wickets_lost", "max"),
        )
    )
    full_matches = totals[(totals["final_balls"] >= 108) | (totals["final_wkts"] >= 10)]
    inn1 = inn1.merge(full_matches[["match_id", "final_total"]], on="match_id", how="inner")

    ctx = _compute_point_in_time_context(matches, deliveries)
    ctx1 = ctx[ctx["inning"] == 1][
        ["match_id", "venue_avg", "batting_team_strength", "bowling_team_strength"]
    ]
    meta_cols = [c for c in ("id", "date", "season", "venue") if c in matches.columns]
    m_lite = matches[meta_cols].rename(columns={"id": "match_id"})
    inn1 = inn1.merge(m_lite, on="match_id", how="left")
    inn1 = inn1.merge(ctx1, on="match_id", how="left")

    inn1["projected_linear_score"] = np.where(
        inn1["balls_used_frac"] > 0.05,
        (inn1["current_score"] / inn1["balls_used_frac"]).clip(60.0, 320.0),
        inn1["venue_avg"],
    )

    keep_meta = [c for c in ("match_id", "date", "season", "batting_team", "bowling_team", "venue") if c in inn1.columns]
    return inn1[keep_meta + FIRST_INNINGS_LIVE_COLS + ["final_total"]].copy()
