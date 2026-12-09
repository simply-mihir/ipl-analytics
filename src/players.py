"""
src.players
===========
Player-level analytics built on top of the live win-probability model.

* ``compute_point_in_time_ratings`` -- causal batter / bowler ratings. The rating attached to a
  delivery uses only matches played *strictly before* that match, shrunk towards the league
  average so debutants and small samples do not produce wild values.
* ``PlayerRatings`` -- final career ratings used at serving time (dashboard / API).
* ``ball_level_wpa`` / ``build_player_impact`` -- win-probability added (WPA) for every delivery of
  every chase, aggregated into season-level batter and bowler leaderboards.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data_loader import is_batter_ball, is_bowler_wicket, is_true_wicket
from .features import _sort_matches_chronologically
from .live_features import LIVE_FEATURE_COLS, build_live_dataset, compute_live_state_features

K_BAT_BALLS = 60.0    # shrinkage pseudo-balls for strike rate
K_BAT_OUT = 120.0     # shrinkage pseudo-balls for dismissal rate
K_BOWL_BALLS = 120.0  # shrinkage pseudo-balls for economy
K_BOWL_WKT = 240.0    # shrinkage pseudo-balls for wicket rate

BAT_COLS = ["bat_sr", "bat_out_rate"]
BOWL_COLS = ["bowl_econ", "bowl_wkt_rate"]


def _delivery_flags(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d["inning"].isin([1, 2])].copy()
    valid = d["valid_ball"].astype(int) if "valid_ball" in d.columns else 1
    d["_valid"] = valid
    d["_bat_ball"] = is_batter_ball(d).astype(int)
    wk = is_true_wicket(d)
    d["_bat_out"] = (wk & (d["player_dismissed"] == d["batsman"])).astype(int)
    d["_bowl_wkt"] = is_bowler_wicket(d).astype(int)
    extra = d["extra_type"].fillna("").str.lower() if "extra_type" in d.columns else pd.Series("", index=d.index)
    pure_team_extra = extra.isin(["byes", "legbyes", "penalty"])
    noball_team_extra = extra.isin(["byes, noballs", "legbyes, noballs"])
    d["_bowl_runs"] = np.where(
        pure_team_extra,
        d["batsman_runs"],
        np.where(noball_team_extra, d["batsman_runs"] + 1, d["total_runs"]),
    )
    d["_bat_runs"] = d["batsman_runs"]
    return d


def _shrunk(num: float, den: float, prior_rate: float, k: float) -> float:
    return (num + k * prior_rate) / (den + k)


@dataclass
class PlayerRatings:
    """Career ratings after the last match; falls back to league averages for unknown players."""

    batters: pd.DataFrame = field(default_factory=pd.DataFrame)   # index=player, cols BAT_COLS + balls
    bowlers: pd.DataFrame = field(default_factory=pd.DataFrame)   # index=player, cols BOWL_COLS + balls
    league: dict = field(default_factory=dict)

    def batter(self, name: str | None) -> dict[str, float]:
        if name and name in self.batters.index:
            r = self.batters.loc[name]
            return {"bat_sr": float(r["bat_sr"]), "bat_out_rate": float(r["bat_out_rate"])}
        return {"bat_sr": self.league["bat_sr"], "bat_out_rate": self.league["bat_out_rate"]}

    def bowler(self, name: str | None) -> dict[str, float]:
        if name and name in self.bowlers.index:
            r = self.bowlers.loc[name]
            return {"bowl_econ": float(r["bowl_econ"]), "bowl_wkt_rate": float(r["bowl_wkt_rate"])}
        return {"bowl_econ": self.league["bowl_econ"], "bowl_wkt_rate": self.league["bowl_wkt_rate"]}

    def top_players(self, role: str, min_balls: int = 300, n: int = 120) -> list[str]:
        t = self.batters if role == "bat" else self.bowlers
        return t[t["balls"] >= min_balls].sort_values("balls", ascending=False).head(n).index.tolist()


def compute_point_in_time_ratings(
    matches: pd.DataFrame, deliveries: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, PlayerRatings]:
    """Return (batter_pit, bowler_pit, final_ratings).

    ``batter_pit`` has one row per (match_id, batsman) holding that batter's rating *before* the
    match
    ``bowler_pit`` likewise per (match_id, bowler). Nothing from the rated match, or any
    later one, is used.
    """
    d = _delivery_flags(deliveries)
    bat = d.groupby(["match_id", "batsman"], as_index=False).agg(
        balls=("_bat_ball", "sum"), runs=("_bat_runs", "sum"), outs=("_bat_out", "sum"))
    bowl = d.groupby(["match_id", "bowler"], as_index=False).agg(
        balls=("_valid", "sum"), runs=("_bowl_runs", "sum"), wkts=("_bowl_wkt", "sum"))
    bat_by = {k: g for k, g in bat.groupby("match_id", sort=False)}
    bowl_by = {k: g for k, g in bowl.groupby("match_id", sort=False)}

    order = _sort_matches_chronologically(matches)["id"].tolist()
    b_state: dict[str, list[float]] = {}   # player -> [balls, runs, outs]
    w_state: dict[str, list[float]] = {}   # player -> [balls, runs, wkts]
    lg = {"bb": 0.0, "br": 0.0, "bo": 0.0, "wb": 0.0, "wr": 0.0, "ww": 0.0}
    prior = {"bat_sr": 125.0, "bat_out_rate": 0.045, "bowl_econ": 1.35, "bowl_wkt_rate": 0.045}

    def league_rates() -> dict[str, float]:
        if lg["bb"] < 500:
            return dict(prior)
        return {
            "bat_sr": 100.0 * lg["br"] / lg["bb"], "bat_out_rate": lg["bo"] / lg["bb"],
            "bowl_econ": lg["wr"] / max(lg["wb"], 1.0), "bowl_wkt_rate": lg["ww"] / max(lg["wb"], 1.0),
        }

    bat_rows, bowl_rows = [], []
    for mid in order:
        if mid not in bat_by:
            continue
        lr = league_rates()
        gb = bat_by[mid]
        for player, balls, runs, outs in zip(gb["batsman"], gb["balls"], gb["runs"], gb["outs"]):
            s = b_state.get(player, [0.0, 0.0, 0.0])
            bat_rows.append((
                mid, player, s[0],
                100.0 * _shrunk(s[1], s[0], lr["bat_sr"] / 100.0, K_BAT_BALLS),
                _shrunk(s[2], s[0], lr["bat_out_rate"], K_BAT_OUT),
            ))
        gw = bowl_by[mid]
        for player, balls, runs, wkts in zip(gw["bowler"], gw["balls"], gw["runs"], gw["wkts"]):
            s = w_state.get(player, [0.0, 0.0, 0.0])
            bowl_rows.append((
                mid, player, s[0],
                _shrunk(s[1], s[0], lr["bowl_econ"], K_BOWL_BALLS),
                _shrunk(s[2], s[0], lr["bowl_wkt_rate"], K_BOWL_WKT),
            ))
        # update only after the match is complete
        for player, balls, runs, outs in zip(gb["batsman"], gb["balls"], gb["runs"], gb["outs"]):
            s = b_state.setdefault(player, [0.0, 0.0, 0.0])
            s[0] += balls
            s[1] += runs
            s[2] += outs
            lg["bb"] += balls
            lg["br"] += runs
            lg["bo"] += outs
        for player, balls, runs, wkts in zip(gw["bowler"], gw["balls"], gw["runs"], gw["wkts"]):
            s = w_state.setdefault(player, [0.0, 0.0, 0.0])
            s[0] += balls
            s[1] += runs
            s[2] += wkts
            lg["wb"] += balls
            lg["wr"] += runs
            lg["ww"] += wkts

    batter_pit = pd.DataFrame(bat_rows, columns=["match_id", "batsman", "bat_prior_balls", "bat_sr", "bat_out_rate"])
    bowler_pit = pd.DataFrame(bowl_rows, columns=["match_id", "bowler", "bowl_prior_balls", "bowl_econ", "bowl_wkt_rate"])

    lr = league_rates()
    fb = pd.DataFrame(
        [(p, s[0], 100.0 * _shrunk(s[1], s[0], lr["bat_sr"] / 100.0, K_BAT_BALLS),
          _shrunk(s[2], s[0], lr["bat_out_rate"], K_BAT_OUT)) for p, s in b_state.items()],
        columns=["player", "balls", "bat_sr", "bat_out_rate"]).set_index("player")
    fw = pd.DataFrame(
        [(p, s[0], _shrunk(s[1], s[0], lr["bowl_econ"], K_BOWL_BALLS),
          _shrunk(s[2], s[0], lr["bowl_wkt_rate"], K_BOWL_WKT)) for p, s in w_state.items()],
        columns=["player", "balls", "bowl_econ", "bowl_wkt_rate"]).set_index("player")
    return batter_pit, bowler_pit, PlayerRatings(batters=fb, bowlers=fw, league=lr)


def ball_level_wpa(matches: pd.DataFrame, deliveries: pd.DataFrame, live_model) -> pd.DataFrame:
    """Win-probability added for every 2nd-innings delivery (vectorised, same model as the replay)."""
    live = build_live_dataset(matches, deliveries, include_players=True)
    live = live.sort_values(["match_id", "over", "ball"], kind="mergesort").reset_index(drop=True)
    p_after = live_model.predict_proba(live[LIVE_FEATURE_COLS].values)[:, 1]

    # pre-chase probability for each match (0 runs, 0 wickets, 0 balls)
    first = live.groupby("match_id", sort=False).first()
    init = pd.DataFrame([
        compute_live_state_features(
            target=r["target"], current_score=0, wickets_lost=0, legal_balls_done=0,
            venue_avg=r["venue_avg"], chasing_team_strength=r["chasing_team_strength"],
            bowling_team_strength=r["bowling_team_strength"])
        for _, r in first.iterrows()
    ], index=first.index)
    p0 = pd.Series(live_model.predict_proba(init[LIVE_FEATURE_COLS].values)[:, 1], index=first.index)

    live["p_after"] = p_after
    live["p_before"] = live.groupby("match_id")["p_after"].shift(1)
    live["p_before"] = live["p_before"].fillna(live["match_id"].map(p0))
    live["wpa"] = live["p_after"] - live["p_before"]
    return live


def build_player_impact(live_wpa: pd.DataFrame, first_heldout_season: int) -> pd.DataFrame:
    """Season-level batter and bowler WPA leaderboards (long format)."""
    d = live_wpa.copy()
    d["season"] = pd.to_numeric(d["season"], errors="coerce").astype("Int64")
    d["_valid"] = d["valid_ball"].astype(int) if "valid_ball" in d.columns else 1
    d["_bat_ball"] = is_batter_ball(d).astype(int)
    d = d.dropna(subset=["season"])

    bat = d.groupby(["season", "batsman"], as_index=False).agg(
        team=("batting_team", lambda s: s.mode().iat[0]),
        matches=("match_id", "nunique"), balls=("_bat_ball", "sum"),
        runs=("batsman_runs", "sum"), wickets=("is_wicket", "sum"), total_wpa=("wpa", "sum"),
    ).rename(columns={"batsman": "player"})
    bat["role"] = "bat"

    bowl = d.groupby(["season", "bowler"], as_index=False).agg(
        team=("bowling_team", lambda s: s.mode().iat[0]),
        matches=("match_id", "nunique"), balls=("_valid", "sum"),
        runs=("total_runs", "sum"), wickets=("is_wicket", "sum"), total_wpa=("wpa", lambda s: -float(s.sum())),
    ).rename(columns={"bowler": "player"})
    bowl["role"] = "bowl"

    out = pd.concat([bat, bowl], ignore_index=True)
    out["season"] = out["season"].astype(int)
    out["heldout"] = out["season"] >= int(first_heldout_season)
    out["wpa_per_100_balls"] = 100.0 * out["total_wpa"] / out["balls"].clip(lower=1)
    return out[["season", "role", "player", "team", "matches", "balls", "runs", "wickets",
                "total_wpa", "wpa_per_100_balls", "heldout"]]
