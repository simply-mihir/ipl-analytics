"""
src.monitoring
==============
Quantitative concept-drift & distribution-shift monitoring using
Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) tests.

Compares the historical training baseline (seasons <= 2022) against the
modern Impact Player era (seasons >= 2023) to quantify scoring inflation and
covariate/target shift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between baseline and target arrays.

    Standard thresholds:
      < 0.10 : No significant shift
      0.10 - 0.25 : Moderate shift (monitor closely)
      >= 0.25 : Significant distribution shift (retraining / detrending required)
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, 1.0)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _drift_status(psi: float) -> str:
    if psi >= 0.25:
        return "SIGNIFICANT_DRIFT"
    if psi >= 0.10:
        return "MODERATE_DRIFT"
    return "STABLE"


def compute_era_drift_report(
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    split_season: int = 2023,
) -> dict:
    """Compare pre-split_season (2008-2022) vs post-split_season (2023-2026) metrics."""
    inn = innings[innings["inning"].isin([1, 2])].dropna(subset=["season"]).copy()
    inn["season"] = inn["season"].astype(int)

    inn1_base = inn[(inn["inning"] == 1) & (inn["season"] < split_season)]["innings_total"].values
    inn1_curr = inn[(inn["inning"] == 1) & (inn["season"] >= split_season)]["innings_total"].values

    inn2_base = inn[(inn["inning"] == 2) & (inn["season"] < split_season)]["innings_total"].values
    inn2_curr = inn[(inn["inning"] == 2) & (inn["season"] >= split_season)]["innings_total"].values

    # Powerplay (overs 0-5) and boundary rate per match-innings
    m_season = matches[["id", "season"]].dropna().rename(columns={"id": "match_id"})
    d = deliveries[deliveries["inning"].isin([1, 2])].merge(m_season, on="match_id", how="inner")
    d["season"] = d["season"].astype(int)

    pp = (
        d[d["over"] < 6]
        .groupby(["match_id", "inning", "season"], as_index=False)["total_runs"]
        .sum()
    )
    pp_base = pp[pp["season"] < split_season]["total_runs"].values
    pp_curr = pp[pp["season"] >= split_season]["total_runs"].values

    d["is_boundary"] = d["batsman_runs"].isin([4, 6]).astype(int)
    bnd = (
        d.groupby(["match_id", "inning", "season"], as_index=False)["is_boundary"]
        .mean()
    )
    bnd_base = bnd[bnd["season"] < split_season]["is_boundary"].values * 100.0
    bnd_curr = bnd[bnd["season"] >= split_season]["is_boundary"].values * 100.0

    def _summarize(name: str, base: np.ndarray, curr: np.ndarray, unit: str) -> dict:
        psi = population_stability_index(base, curr)
        ks_stat, ks_p = stats.ks_2samp(base, curr) if (len(base) > 1 and len(curr) > 1) else (0.0, 1.0)
        return {
            "metric": name,
            "unit": unit,
            "baseline_mean": round(float(np.mean(base)), 2) if len(base) else 0.0,
            "current_mean": round(float(np.mean(curr)), 2) if len(curr) else 0.0,
            "shift": round(float(np.mean(curr) - np.mean(base)), 2) if (len(base) and len(curr)) else 0.0,
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_p),
            "status": _drift_status(psi),
        }

    metrics_list = [
        _summarize("1st-Innings Total", inn1_base, inn1_curr, "runs"),
        _summarize("2nd-Innings Total", inn2_base, inn2_curr, "runs"),
        _summarize("Powerplay Runs (Ov 1-6)", pp_base, pp_curr, "runs"),
        _summarize("Boundary Rate (4s+6s)", bnd_base, bnd_curr, "% balls"),
    ]

    season_trend = (
        inn[inn["inning"] == 1]
        .groupby("season", as_index=False)
        .agg(mean_inn1=("innings_total", "mean"), matches=("match_id", "nunique"))
        .sort_values("season")
        .to_dict(orient="records")
    )

    return {
        "baseline_era": f"<= {split_season - 1}",
        "current_era": f">= {split_season} (Impact Player Era)",
        "metrics": metrics_list,
        "season_trend": season_trend,
    }
