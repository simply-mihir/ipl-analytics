"""
src.features
============
Point-in-time (leakage-free) feature engineering for PRE-MATCH prediction.

The user picks: (batting_team, bowling_team, venue) ONLY.
Every feature is computed strictly from matches PRIOR to the target match
during training/evaluation (zero future or target leakage), and from the
latest historical state at live inference time via TeamVenueFeatureStore.

Features (12):
    batting_team_strength : Bayesian-smoothed avg runs scored by batting_team
    bowling_team_strength : Bayesian-smoothed avg runs conceded by bowling_team
    venue_factor          : Bayesian-smoothed avg 1st-innings score at venue
    bat_at_venue          : Bayesian-smoothed batting_team avg at venue
    bowl_at_venue         : Bayesian-smoothed bowling_team avg conceded at venue
    h2h_bat_share         : Bayesian-smoothed head-to-head win share (prior 0.5)
    batting_elo           : Pre-match sequential Elo rating of batting_team
    bowling_elo           : Pre-match sequential Elo rating of bowling_team
    elo_diff              : batting_elo - bowling_elo
    batting_recent_form   : Mean runs scored in team's last 5 prior innings
    bowling_recent_form   : Mean runs conceded in team's last 5 prior innings
    bat_at_home_venue     : 1 if venue is batting team's historical home ground
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import numpy as np
import pandas as pd

DEFAULT_GLOBAL_MEAN = 165.0


def _smoothed_mean(group_sum: float, group_n: int, global_mean: float, k: float = 5.0) -> float:
    """Bayesian shrinkage toward global_mean."""
    return (group_sum + k * global_mean) / (group_n + k)


def _sort_matches_chronologically(matches: pd.DataFrame) -> pd.DataFrame:
    """Sort matches strictly by (date, id) so historical state never peeks forward."""
    m = matches.copy()
    if "date" in m.columns:
        m["_sort_date"] = pd.to_datetime(m["date"], errors="coerce")
        m = m.sort_values(["_sort_date", "id"], kind="mergesort").drop(columns=["_sort_date"])
    else:
        m = m.sort_values("id", kind="mergesort")
    return m.reset_index(drop=True)


def _compute_elo_history(
    matches: pd.DataFrame,
    k_factor: float = 24.0,
    init_rating: float = 1500.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return matches with strictly pre-match team1_elo_pre / team2_elo_pre and final ratings."""
    m = _sort_matches_chronologically(matches.dropna(subset=["winner"]))
    rating: dict[str, float] = defaultdict(lambda: init_rating)
    t1_pre, t2_pre = [], []
    prev_season = None

    for _, r in m.iterrows():
        season = r.get("season")
        if prev_season is not None and pd.notna(season) and season != prev_season:
            for t in list(rating.keys()):
                rating[t] = 0.75 * rating[t] + 0.25 * init_rating
        prev_season = season

        t1, t2 = r["team1"], r["team2"]
        r1, r2 = rating[t1], rating[t2]
        t1_pre.append(r1)
        t2_pre.append(r2)

        e1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        s1 = 1.0 if r["winner"] == t1 else 0.0
        rating[t1] = r1 + k_factor * (s1 - e1)
        rating[t2] = r2 + k_factor * ((1.0 - s1) - (1.0 - e1))

    m["team1_elo_pre"] = t1_pre
    m["team2_elo_pre"] = t2_pre
    return m, dict(rating)


def _infer_home_venues(matches: pd.DataFrame) -> dict[str, str]:
    """Infer each team's primary home venue from match venue frequency."""
    home: dict[str, str] = {}
    teams = set(matches["team1"].dropna()) | set(matches["team2"].dropna())
    for team in teams:
        sub_t1 = matches.loc[matches["team1"] == team, "venue"]
        sub_t2 = matches.loc[matches["team2"] == team, "venue"]
        all_v = pd.concat([sub_t1, sub_t2]).dropna()
        if len(all_v):
            home[team] = str(all_v.value_counts().idxmax())
    return home


def build_point_in_time_features(
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    k_shrink: float = 5.0,
    elo_k: float = 24.0,
    init_elo: float = 1500.0,
) -> pd.DataFrame:
    """Build strictly causal (point-in-time) pre-match features for every innings.

    For match M, all statistics (team strength, venue factor, team x venue,
    head-to-head, Elo, recent 5-match form, and home venue) are computed using
    ONLY matches that finished strictly BEFORE match M.
    """
    m_sorted = _sort_matches_chronologically(matches)
    inn_clean = innings[innings["inning"].isin([1, 2])].copy()
    inn_by_match = {mid: grp for mid, grp in inn_clean.groupby("match_id", sort=False)}

    # Running historical accumulators (updated AFTER emitting features for each match)
    global_runs_sum = 0.0
    global_inn_n = 0
    recent_league_inn1: deque[float] = deque(maxlen=40)

    bat_ewma: dict[str, float] = {}
    bowl_ewma: dict[str, float] = {}
    venue_ewma: dict[str, float] = {}
    ewma_alpha = 0.18

    bat_v_sum: dict[tuple[str, str], float] = defaultdict(float)
    bat_v_n: dict[tuple[str, str], int] = defaultdict(int)
    bowl_v_sum: dict[tuple[str, str], float] = defaultdict(float)
    bowl_v_n: dict[tuple[str, str], int] = defaultdict(int)

    h2h_wins_a: dict[tuple[str, str], int] = defaultdict(int)
    h2h_n: dict[tuple[str, str], int] = defaultdict(int)

    elo: dict[str, float] = defaultdict(lambda: init_elo)
    bat_recent: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=5))
    bowl_recent: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=5))
    venue_counts: dict[str, Counter] = defaultdict(Counter)

    rows: list[dict] = []
    prev_season = None

    for _, mr in m_sorted.iterrows():
        mid = mr["id"]
        if mid not in inn_by_match:
            continue

        season = mr.get("season")
        # Seasonal Elo mean-reversion toward 1500 to account for IPL squad auctions
        if prev_season is not None and pd.notna(season) and season != prev_season:
            for t in list(elo.keys()):
                elo[t] = 0.75 * elo[t] + 0.25 * init_elo
        prev_season = season

        g_mean = (global_runs_sum / global_inn_n) if global_inn_n > 0 else DEFAULT_GLOBAL_MEAN
        league_recent = float(np.mean(recent_league_inn1)) if len(recent_league_inn1) >= 5 else g_mean
        venue = mr.get("venue")
        winner = mr.get("winner")
        match_date = mr.get("date")

        match_inns = inn_by_match[mid]

        # 1. Emit pre-match features using ONLY prior state
        for _, ir in match_inns.iterrows():
            bat_t = ir["batting_team"]
            bowl_t = ir["bowling_team"]
            v = ir.get("venue", venue)

            b_str = bat_ewma.get(bat_t, league_recent)
            bw_str = bowl_ewma.get(bowl_t, league_recent)
            v_fac = venue_ewma.get(v, league_recent)
            b_at_v = _smoothed_mean(bat_v_sum[(bat_t, v)], bat_v_n[(bat_t, v)], b_str, k=k_shrink)
            bw_at_v = _smoothed_mean(bowl_v_sum[(bowl_t, v)], bowl_v_n[(bowl_t, v)], bw_str, k=k_shrink)

            a, b = sorted([bat_t, bowl_t])
            share_a = (h2h_wins_a[(a, b)] + 0.5 * k_shrink) / (h2h_n[(a, b)] + k_shrink)
            h2h_share = share_a if bat_t == a else (1.0 - share_a)

            b_elo = elo[bat_t]
            bw_elo = elo[bowl_t]

            b_form = float(np.mean(bat_recent[bat_t])) if len(bat_recent[bat_t]) else league_recent
            bw_form = float(np.mean(bowl_recent[bowl_t])) if len(bowl_recent[bowl_t]) else league_recent

            home_v = venue_counts[bat_t].most_common(1)[0][0] if venue_counts[bat_t] else None
            bat_home = int(home_v == v) if home_v is not None else 0

            rows.append({
                "batting_team_strength": b_str,
                "bowling_team_strength": bw_str,
                "venue_factor": v_fac,
                "bat_at_venue": b_at_v,
                "bowl_at_venue": bw_at_v,
                "h2h_bat_share": h2h_share,
                "batting_elo": b_elo,
                "bowling_elo": bw_elo,
                "elo_diff": b_elo - bw_elo,
                "batting_recent_form": b_form,
                "bowling_recent_form": bw_form,
                "bat_at_home_venue": bat_home,
                "recent_league_avg": league_recent,
                "match_id": mid,
                "season": season,
                "date": match_date,
                "inning": int(ir["inning"]),
                "innings_total": float(ir["innings_total"]),
                "wickets": int(ir["wickets"]) if "wickets" in ir else np.nan,
                "legal_balls": int(ir["legal_balls"]) if "legal_balls" in ir else 120,
                "winner": winner,
                "batting_team": bat_t,
                "bowling_team": bowl_t,
                "venue": v,
            })

        # 2. Update accumulators AFTER match concludes
        for _, ir in match_inns.iterrows():
            bat_t = ir["batting_team"]
            bowl_t = ir["bowling_team"]
            v = ir.get("venue", venue)
            tot = float(ir["innings_total"])

            global_runs_sum += tot
            global_inn_n += 1

            bat_ewma[bat_t] = ewma_alpha * tot + (1.0 - ewma_alpha) * bat_ewma.get(bat_t, league_recent)
            bowl_ewma[bowl_t] = ewma_alpha * tot + (1.0 - ewma_alpha) * bowl_ewma.get(bowl_t, league_recent)

            if int(ir["inning"]) == 1:
                recent_league_inn1.append(tot)
                venue_ewma[v] = ewma_alpha * tot + (1.0 - ewma_alpha) * venue_ewma.get(v, league_recent)

            bat_v_sum[(bat_t, v)] += tot
            bat_v_n[(bat_t, v)] += 1
            bowl_v_sum[(bowl_t, v)] += tot
            bowl_v_n[(bowl_t, v)] += 1

            bat_recent[bat_t].append(tot)
            bowl_recent[bowl_t].append(tot)

        t1, t2 = mr.get("team1"), mr.get("team2")
        if pd.notna(venue):
            if pd.notna(t1):
                venue_counts[t1][venue] += 1
            if pd.notna(t2):
                venue_counts[t2][venue] += 1

        if pd.notna(winner) and pd.notna(t1) and pd.notna(t2):
            a, b = sorted([t1, t2])
            h2h_n[(a, b)] += 1
            if winner == a:
                h2h_wins_a[(a, b)] += 1

            r1, r2 = elo[t1], elo[t2]
            e1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
            s1 = 1.0 if winner == t1 else 0.0
            elo[t1] = r1 + elo_k * (s1 - e1)
            elo[t2] = r2 + elo_k * ((1.0 - s1) - (1.0 - e1))

    return pd.DataFrame(rows)


class TeamVenueFeatureStore:
    """Stores latest historical state for live pre-match inference."""

    FEATURES = [
        "batting_team_strength", "bowling_team_strength",
        "venue_factor", "bat_at_venue", "bowl_at_venue",
        "h2h_bat_share",
        "batting_elo", "bowling_elo", "elo_diff",
        "batting_recent_form", "bowling_recent_form",
        "bat_at_home_venue",
        "recent_league_avg",
    ]

    def fit(self, matches: pd.DataFrame, innings: pd.DataFrame, k_shrink: float = 5.0):
        inn = innings[innings["inning"].isin([1, 2])].copy()
        m_sorted = _sort_matches_chronologically(matches)
        # Order innings chronologically by match order for accurate recent form & EWMA
        match_order = {mid: idx for idx, mid in enumerate(m_sorted["id"])}
        inn["_m_ord"] = inn["match_id"].map(match_order)
        inn = inn.sort_values(["_m_ord", "inning"], kind="mergesort").drop(columns=["_m_ord"])

        self._global_mean = float(inn["innings_total"].mean()) if len(inn) else DEFAULT_GLOBAL_MEAN
        self._k_shrink = k_shrink

        first_inn = inn[inn["inning"] == 1]
        self._recent_league_avg = (
            float(first_inn["innings_total"].tail(40).mean())
            if len(first_inn) >= 5 else self._global_mean
        )

        # Compute EWMA strengths matching build_point_in_time_features
        ewma_alpha = 0.18
        bat_ewma, bowl_ewma, venue_ewma = {}, {}, {}
        for _, ir in inn.iterrows():
            tot = float(ir["innings_total"])
            bt, bwt, v = ir["batting_team"], ir["bowling_team"], ir["venue"]
            bat_ewma[bt] = ewma_alpha * tot + (1.0 - ewma_alpha) * bat_ewma.get(bt, self._global_mean)
            bowl_ewma[bwt] = ewma_alpha * tot + (1.0 - ewma_alpha) * bowl_ewma.get(bwt, self._global_mean)
            if int(ir["inning"]) == 1:
                venue_ewma[v] = ewma_alpha * tot + (1.0 - ewma_alpha) * venue_ewma.get(v, self._global_mean)

        self._bat_strength = pd.Series(bat_ewma)
        self._bowl_strength = pd.Series(bowl_ewma)
        self._venue_factor = pd.Series(venue_ewma)

        agg = inn.groupby(["batting_team", "venue"])["innings_total"]
        bat_v = pd.DataFrame({"n": agg.count(), "sum": agg.sum()})
        bat_v["prior"] = [self._bat_strength.get(t, self._global_mean) for t, _ in bat_v.index]
        bat_v["mean_smoothed"] = _smoothed_mean(bat_v["sum"], bat_v["n"], bat_v["prior"], k=k_shrink)
        self._bat_at_venue = bat_v["mean_smoothed"]

        agg = inn.groupby(["bowling_team", "venue"])["innings_total"]
        bowl_v = pd.DataFrame({"n": agg.count(), "sum": agg.sum()})
        bowl_v["prior"] = [self._bowl_strength.get(t, self._global_mean) for t, _ in bowl_v.index]
        bowl_v["mean_smoothed"] = _smoothed_mean(bowl_v["sum"], bowl_v["n"], bowl_v["prior"], k=k_shrink)
        self._bowl_at_venue = bowl_v["mean_smoothed"]

        # Head-to-head
        m = m_sorted.dropna(subset=["winner"]).copy()
        pair = m[["team1", "team2", "winner"]].copy()
        pair["team_a"] = pair[["team1", "team2"]].min(axis=1)
        pair["team_b"] = pair[["team1", "team2"]].max(axis=1)
        pair["a_won"] = (pair["winner"] == pair["team_a"]).astype(int)
        h2h = pair.groupby(["team_a", "team_b"])["a_won"].agg(["sum", "count"]).reset_index()
        h2h["share_a"] = (h2h["sum"] + 0.5 * k_shrink) / (h2h["count"] + k_shrink)
        self._h2h = h2h.set_index(["team_a", "team_b"])["share_a"]

        # Final Elo after all observed matches (used for NEXT future match)
        _, final_elo = _compute_elo_history(m_sorted)
        self._elo = final_elo

        # Recent form (last 5 chronological innings)
        bat_recent, bowl_recent = {}, {}
        all_teams = set(inn["batting_team"].unique()) | set(inn["bowling_team"].unique())
        for team in all_teams:
            b_runs = inn.loc[inn["batting_team"] == team, "innings_total"].tail(5).mean()
            bw_runs = inn.loc[inn["bowling_team"] == team, "innings_total"].tail(5).mean()
            bat_recent[team] = float(b_runs) if pd.notna(b_runs) else self._global_mean
            bowl_recent[team] = float(bw_runs) if pd.notna(bw_runs) else self._global_mean
        self._bat_recent = bat_recent
        self._bowl_recent = bowl_recent

        self._home_venue = _infer_home_venues(m_sorted)

        self.teams = sorted(all_teams)
        self.venues = sorted(self._venue_factor.index)
        return self

    def row(self, batting_team: str, bowling_team: str, venue: str) -> pd.DataFrame:
        bat_strength = float(self._bat_strength.get(batting_team, self._global_mean))
        bowl_strength = float(self._bowl_strength.get(bowling_team, self._global_mean))
        venue_factor = float(self._venue_factor.get(venue, self._global_mean))
        bat_at_venue = float(self._bat_at_venue.get((batting_team, venue), bat_strength))
        bowl_at_venue = float(self._bowl_at_venue.get((bowling_team, venue), bowl_strength))

        a, b = sorted([batting_team, bowling_team])
        share_a = float(self._h2h.get((a, b), 0.5))
        h2h_share = share_a if batting_team == a else (1.0 - share_a)

        bat_elo = float(self._elo.get(batting_team, 1500.0))
        bowl_elo = float(self._elo.get(bowling_team, 1500.0))

        bat_form = float(self._bat_recent.get(batting_team, self._global_mean))
        bowl_form = float(self._bowl_recent.get(bowling_team, self._global_mean))

        bat_home = int(self._home_venue.get(batting_team) == venue)

        return pd.DataFrame([{
            "batting_team_strength": bat_strength,
            "bowling_team_strength": bowl_strength,
            "venue_factor": venue_factor,
            "bat_at_venue": bat_at_venue,
            "bowl_at_venue": bowl_at_venue,
            "h2h_bat_share": h2h_share,
            "batting_elo": bat_elo,
            "bowling_elo": bowl_elo,
            "elo_diff": bat_elo - bowl_elo,
            "batting_recent_form": bat_form,
            "bowling_recent_form": bowl_form,
            "bat_at_home_venue": bat_home,
            "recent_league_avg": getattr(self, "_recent_league_avg", self._global_mean),
        }])

    def transform(self, innings: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
        """Return strictly point-in-time historical features (leakage-free)."""
        return build_point_in_time_features(matches, innings, k_shrink=getattr(self, "_k_shrink", 5.0))
