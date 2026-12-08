"""
src.replay
==========
Ball-by-ball Match Replay, Win Probability Added (WPA) player attribution,
and exact grouped Shapley live probability drivers.
"""
from __future__ import annotations

from itertools import permutations
import numpy as np
import pandas as pd

from .data_loader import is_true_wicket
from .features import DEFAULT_GLOBAL_MEAN
from .live_features import LIVE_FEATURE_COLS, compute_live_state_features


def build_live_context_lookup(
    innings: pd.DataFrame, matches: pd.DataFrame | None = None, deliveries: pd.DataFrame | None = None,
) -> dict[str, dict | float]:
    """Latest historical context averages for live serving and replay.

    When ``matches`` and ``deliveries`` are given, a ``causal`` table is added: for every historical match the
    venue / team context using only matches played *before* it, exactly as the live model was trained.
    Replays use it so they never see future averages and agree with the Player Impact leaderboard.
    """
    inn = innings[innings["inning"].isin([1, 2])]
    global_mean = float(inn["innings_total"].mean()) if len(inn) else DEFAULT_GLOBAL_MEAN
    venue_avg = (
        inn[inn["inning"] == 1].groupby("venue")["innings_total"].mean().to_dict()
    )
    batting_str = inn.groupby("batting_team")["innings_total"].mean().to_dict()
    bowling_str = inn.groupby("bowling_team")["innings_total"].mean().to_dict()
    causal: dict[int, tuple[float, float, float]] = {}
    if matches is not None and deliveries is not None:
        from .live_features import _compute_point_in_time_context
        pit = _compute_point_in_time_context(matches, deliveries)
        for r in pit[pit["inning"] == 2].itertuples(index=False):
            causal[int(r.match_id)] = (float(r.venue_avg), float(r.batting_team_strength), float(r.bowling_team_strength))
    return {
        "venue_avg": venue_avg,
        "chasing_strength": batting_str,
        "bowling_strength": bowling_str,
        "global_mean": global_mean,
        "causal": causal,
    }


def replay_match(
    match_id: int,
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    live_model,
    context: dict,
) -> tuple[dict, pd.DataFrame]:
    """Replay a historical IPL chase ball-by-ball with Win Probability Added (WPA)."""
    m_rows = matches[matches["id"] == match_id]
    if m_rows.empty:
        raise ValueError(f"match_id {match_id} not found in matches.")
    meta = m_rows.iloc[0].to_dict()

    m_del = deliveries[deliveries["match_id"] == match_id]
    inn1 = m_del[m_del["inning"] == 1]
    inn2 = m_del[m_del["inning"] == 2].sort_values(["over", "ball"], kind="mergesort").copy()

    if inn1.empty or inn2.empty:
        raise ValueError(f"match_id {match_id} does not have both innings.")

    target = int(inn1["total_runs"].sum()) + 1
    chasing_team = str(inn2["batting_team"].iloc[0])
    bowling_team = str(inn2["bowling_team"].iloc[0])
    venue = str(meta.get("venue", ""))

    g_mean = context.get("global_mean", DEFAULT_GLOBAL_MEAN)
    v_avg = float(context.get("venue_avg", {}).get(venue, g_mean))
    c_str = float(context.get("chasing_strength", {}).get(chasing_team, g_mean))
    b_str = float(context.get("bowling_strength", {}).get(bowling_team, g_mean))
    causal = context.get("causal", {}).get(int(match_id))
    if causal is not None:  # point-in-time context: only matches played before this one
        v_avg, c_str, b_str = causal

    if "valid_ball" in inn2.columns:
        inn2["ball_no"] = inn2["valid_ball"].cumsum().astype(int).clip(upper=120)
    else:
        inn2["ball_no"] = np.arange(1, len(inn2) + 1).clip(max=120)

    inn2["cum_runs"] = inn2["total_runs"].cumsum()
    inn2["is_wicket"] = is_true_wicket(inn2).astype(int)
    inn2["cum_wkts"] = inn2["is_wicket"].cumsum().clip(upper=10)

    # Initial pre-chase probability (0 balls, 0 runs, 0 wickets)
    init_feat = compute_live_state_features(
        target=target,
        current_score=0,
        wickets_lost=0,
        legal_balls_done=0,
        venue_avg=v_avg,
        chasing_team_strength=c_str,
        bowling_team_strength=b_str,
    )

    feat_rows = [init_feat]
    for _, r in inn2.iterrows():
        feat_rows.append(
            compute_live_state_features(
                target=target,
                current_score=int(r["cum_runs"]),
                wickets_lost=int(r["cum_wkts"]),
                legal_balls_done=int(r["ball_no"]),
                venue_avg=v_avg,
                chasing_team_strength=c_str,
                bowling_team_strength=b_str,
            )
        )

    X = pd.DataFrame(feat_rows)[LIVE_FEATURE_COLS].values
    probs = live_model.predict_proba(X)[:, 1]

    p_before = probs[:-1]
    p_after = probs[1:]
    wpa = p_after - p_before

    inn2 = inn2.reset_index(drop=True)
    inn2["target"] = target
    inn2["over_decimal"] = inn2["ball_no"] / 6.0
    inn2["over_label"] = inn2.apply(
        lambda r: f"{int(r['over'])}.{int(r['ball'])}", axis=1
    )
    inn2["p_before"] = p_before
    inn2["p_chase"] = p_after
    inn2["wpa"] = wpa
    inn2["abs_wpa"] = np.abs(wpa)

    def _event_desc(r) -> str:
        if r["is_wicket"]:
            kind = r.get("dismissal_kind") or "out"
            out_p = r.get("player_dismissed") or r.get("batsman", "Batter")
            return f"WICKET ({kind}) — {out_p} off {r.get('bowler', 'Bowler')}"
        runs = int(r["total_runs"])
        if runs == 6:
            return f"SIX — {r.get('batsman', 'Batter')} off {r.get('bowler', 'Bowler')}"
        if runs == 4:
            return f"FOUR — {r.get('batsman', 'Batter')} off {r.get('bowler', 'Bowler')}"
        return f"{runs} run(s) — {r.get('batsman', 'Batter')} off {r.get('bowler', 'Bowler')}"

    inn2["event"] = inn2.apply(_event_desc, axis=1)

    summary = {
        "match_id": int(match_id),
        "season": int(meta["season"]) if pd.notna(meta.get("season")) else None,
        "date": str(meta.get("date", "")),
        "venue": venue,
        "chasing_team": chasing_team,
        "bowling_team": bowling_team,
        "target": target,
        "final_score": int(inn2["cum_runs"].iloc[-1]),
        "final_wickets": int(inn2["cum_wkts"].iloc[-1]),
        "winner": str(meta.get("winner", "")),
        "chasing_won": bool(meta.get("winner") == chasing_team),
        "max_swing": float(inn2["p_chase"].max() - inn2["p_chase"].min()),
    }
    return summary, inn2


def top_turning_points(replay_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Return the top-n highest-leverage deliveries by |WPA|."""
    cols = [
        "over_label", "cum_runs", "cum_wkts", "event",
        "p_before", "p_chase", "wpa",
    ]
    cols = [c for c in cols if c in replay_df.columns]
    return replay_df.nlargest(n, "abs_wpa")[cols].reset_index(drop=True)


def player_wpa_summary(replay_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute batting WPA (positive = helped chaser) and bowling WPA (positive = helped bowler)."""
    bat = (
        replay_df.groupby("batsman", as_index=False)
        .agg(
            balls=("ball_no", "count"),
            runs=("batsman_runs", "sum"),
            total_wpa=("wpa", "sum"),
            peak_play=("wpa", "max"),
        )
        .sort_values("total_wpa", ascending=False)
        .reset_index(drop=True)
    )
    bowl = (
        replay_df.groupby("bowler", as_index=False)
        .agg(
            balls=("ball_no", "count"),
            runs_conceded=("total_runs", "sum"),
            wickets=("is_wicket", "sum"),
            total_wpa=("wpa", lambda s: -float(s.sum())),
            peak_play=("wpa", lambda s: -float(s.min())),
        )
        .sort_values("total_wpa", ascending=False)
        .reset_index(drop=True)
    )
    return bat, bowl


def explain_live_prediction(
    live_model,
    *,
    target: int | float,
    current_score: int | float,
    wickets_lost: int,
    legal_balls_done: int,
    venue_avg: float = DEFAULT_GLOBAL_MEAN,
    chasing_team_strength: float = DEFAULT_GLOBAL_MEAN,
    bowling_team_strength: float = DEFAULT_GLOBAL_MEAN,
) -> dict:
    """Exact grouped Shapley decomposition of live win probability across 5 domain drivers.

    Computes exact Shapley values over all 5! = 120 coalitions of 5 intuitive
    cricket state levers relative to a neutral par chase baseline:
      1. Target Difficulty (target vs. league par 170)
      2. Scoring Pace (current_score vs. par score for overs completed)
      3. Wickets in Hand (wickets_lost vs. par wickets for overs completed)
      4. Stage / Overs Remaining (legal_balls_done vs. mid-innings 60 balls)
      5. Venue & Team Strength (venue_avg, chasing_strength, bowling_strength vs. league avg)

    Guarantees exact efficiency: base_prob + sum(contributions) == predicted_prob.
    """
    par_target = 170.0
    par_balls = 60
    par_score = par_target * (par_balls / 120.0)
    par_wkts = 3

    actual_params = {
        "target": float(target),
        "score_ratio": float(current_score) / max(float(target), 1.0),
        "wickets": int(wickets_lost),
        "balls": int(legal_balls_done),
        "context": (float(venue_avg), float(chasing_team_strength), float(bowling_team_strength)),
    }
    base_params = {
        "target": par_target,
        "score_ratio": par_score / par_target,
        "wickets": par_wkts,
        "balls": par_balls,
        "context": (DEFAULT_GLOBAL_MEAN, DEFAULT_GLOBAL_MEAN, DEFAULT_GLOBAL_MEAN),
    }

    groups = ["target", "score_ratio", "wickets", "balls", "context"]
    labels = {
        "target": f"Target ({int(target)} runs)",
        "score_ratio": f"Scoring pace ({int(current_score)}/{int(wickets_lost)})",
        "wickets": f"Wickets in hand ({max(10 - int(wickets_lost), 0)} left)",
        "balls": f"Match stage ({int(legal_balls_done)//6}.{int(legal_balls_done)%6} ov)",
        "context": "Venue & team strength",
    }

    # Evaluate all 2^5 = 32 unique coalitions in ONE vectorized predict_proba call
    coalitions = []
    feat_rows = []
    for mask in range(32):
        active = {g for i, g in enumerate(groups) if (mask >> i) & 1}
        t = actual_params["target"] if "target" in active else base_params["target"]
        b = actual_params["balls"] if "balls" in active else base_params["balls"]
        w = actual_params["wickets"] if "wickets" in active else base_params["wickets"]
        if "score_ratio" in active:
            # Keep actual score relative to actual balls if both active, else scale cleanly
            if "balls" in active:
                sc = float(current_score)
            else:
                actual_pace = (float(current_score) / max(float(legal_balls_done), 1.0)) if legal_balls_done > 0 else (t / 120.0)
                sc = actual_pace * b
        else:
            sc = t * (b / 120.0)

        v_a, c_s, b_s = actual_params["context"] if "context" in active else base_params["context"]
        coalitions.append(mask)
        feat_rows.append(
            compute_live_state_features(
                target=t,
                current_score=sc,
                wickets_lost=w,
                legal_balls_done=b,
                venue_avg=v_a,
                chasing_team_strength=c_s,
                bowling_team_strength=b_s,
            )
        )

    X = pd.DataFrame(feat_rows)[LIVE_FEATURE_COLS].values
    probs = live_model.predict_proba(X)[:, 1]
    val = {mask: float(probs[idx]) for idx, mask in enumerate(coalitions)}

    # Exact Shapley values over all 5! = 120 permutations
    shap_vals = {g: 0.0 for g in groups}
    n_perm = 0
    for perm in permutations(range(len(groups))):
        mask = 0
        prev_v = val[0]
        for idx in perm:
            mask |= (1 << idx)
            curr_v = val[mask]
            shap_vals[groups[idx]] += (curr_v - prev_v)
            prev_v = curr_v
        n_perm += 1

    drivers = [
        {"feature": labels[g], "key": g, "contribution": shap_vals[g] / n_perm}
        for g in groups
    ]
    drivers.sort(key=lambda d: abs(d["contribution"]), reverse=True)

    return {
        "base_prob": val[0],
        "predicted_prob": val[31],
        "drivers": drivers,
    }
