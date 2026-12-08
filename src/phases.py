"""
src.phases
==========
Phase-of-innings analytics: powerplay (overs 1-6), middle (7-15) and death (16-20).

Everything is derived from the deliveries table, so the dashboard can slice it by season, team,
venue and innings without any model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import is_true_wicket
from .monitoring import population_stability_index

PHASES = {"Powerplay (1-6)": (0, 5), "Middle (7-15)": (6, 14), "Death (16-20)": (15, 19)}
PHASE_ORDER = list(PHASES)


def _phase_of_over(over: pd.Series) -> pd.Series:
    out = pd.Series("Death (16-20)", index=over.index)
    out[over <= 14] = "Middle (7-15)"
    out[over <= 5] = "Powerplay (1-6)"
    return out


def prepare_phase_frame(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    d = deliveries[deliveries["inning"].isin([1, 2])].copy()
    d["phase"] = _phase_of_over(d["over"])
    d["wicket"] = is_true_wicket(d).astype(int)
    d["legal"] = d["valid_ball"].astype(int) if "valid_ball" in d.columns else 1
    d["boundary"] = d["batsman_runs"].isin([4, 6]).astype(int) * d["legal"]
    d["dot"] = ((d["total_runs"] == 0) & (d["legal"] == 1)).astype(int)
    m = matches[["id", "season", "venue"]].rename(columns={"id": "match_id"})
    d = d.merge(m, on="match_id", how="left")
    d["season"] = pd.to_numeric(d["season"], errors="coerce")
    return d.dropna(subset=["season"]).assign(season=lambda x: x["season"].astype(int))


def summarize_phases(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Runs/over, wickets/over, boundary% and dot% per group, per phase."""
    g = df.groupby(by + ["phase"], as_index=False).agg(
        runs=("total_runs", "sum"), wickets=("wicket", "sum"), balls=("legal", "sum"),
        boundaries=("boundary", "sum"), dots=("dot", "sum"))
    b = g["balls"].clip(lower=1)
    g["runs_per_over"] = 6.0 * g["runs"] / b
    g["wickets_per_over"] = 6.0 * g["wickets"] / b
    g["boundary_pct"] = 100.0 * g["boundaries"] / b
    g["dot_pct"] = 100.0 * g["dots"] / b
    g["phase"] = pd.Categorical(g["phase"], PHASE_ORDER, ordered=True)
    return g.sort_values(by + ["phase"]).reset_index(drop=True)


def phase_drift(df: pd.DataFrame, split_season: int = 2023) -> pd.DataFrame:
    """Era-split drift (PSI, KS-free) of per-innings runs scored in each phase."""
    per = df.groupby(["match_id", "inning", "season", "phase"], as_index=False)["total_runs"].sum()
    rows = []
    for ph in PHASE_ORDER:
        s = per[per["phase"] == ph]
        base = s[s["season"] < split_season]["total_runs"].values
        cur = s[s["season"] >= split_season]["total_runs"].values
        psi = population_stability_index(base, cur)
        rows.append({
            "phase": ph, "baseline_mean": float(np.mean(base)), "current_mean": float(np.mean(cur)),
            "shift": float(np.mean(cur) - np.mean(base)), "psi": float(psi),
            "status": "significant" if psi >= 0.25 else "moderate" if psi >= 0.10 else "stable",
        })
    return pd.DataFrame(rows)


def over_by_over(df: pd.DataFrame, by_era: bool = True, split_season: int = 2023) -> pd.DataFrame:
    """Mean runs and wicket rate for each of the 20 overs, optionally split into the two eras."""
    d = df.copy()
    d["era"] = np.where(d["season"] >= split_season, f"{split_season}+ (Impact Player)", f"2008-{split_season - 1}")
    keys = ["era", "over"] if by_era else ["over"]
    g = d.groupby(keys, as_index=False).agg(runs=("total_runs", "sum"), balls=("legal", "sum"), wk=("wicket", "sum"))
    g["runs_per_over"] = 6.0 * g["runs"] / g["balls"].clip(lower=1)
    g["wickets_per_over"] = 6.0 * g["wk"] / g["balls"].clip(lower=1)
    g["over_no"] = g["over"] + 1
    return g
