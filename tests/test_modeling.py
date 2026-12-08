"""Tests for evaluation rigor: split hygiene, bootstrap CIs, baselines, and API input validation."""
from __future__ import annotations

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd

from src.api import app
from src.models import (
    cluster_bootstrap_ci,
    reliability_curve,
    temporal_three_way_split,
)


def _toy_frame(n_matches: int = 40, balls: int = 5) -> pd.DataFrame:
    rows = []
    for m in range(n_matches):
        for b in range(balls):
            rows.append({"match_id": m, "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=m), "ball": b})
    return pd.DataFrame(rows)


def test_three_way_split_is_chronological_and_disjoint():
    df = _toy_frame()
    fit, val, test = temporal_three_way_split(df, test_frac=0.2, val_frac=0.25)
    assert not (fit & val).any() and not (fit & test).any() and not (val & test).any()
    assert (fit | val | test).all()
    # No match straddles two blocks, and blocks are ordered fit < val < test
    ids = lambda m: set(df.loc[m, "match_id"])  # noqa: E731
    assert ids(fit).isdisjoint(ids(val)) and ids(val).isdisjoint(ids(test))
    assert max(ids(fit)) < min(ids(val)) <= max(ids(val)) < min(ids(test))


def test_cluster_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 10)
    vals = rng.binomial(1, 0.7, size=len(groups)).astype(float)
    lo, hi = cluster_bootstrap_ci(groups, {"acc": vals})["acc"]
    assert lo < vals.mean() < hi
    assert hi - lo < 0.2


def test_reliability_curve_counts_cover_all_rows():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    p = np.array([0.05, 0.9, 0.7, 0.2, 0.95, 0.5, 0.6, 1.0])
    rel = reliability_curve(y, p, n_bins=5)
    assert sum(r["n"] for r in rel) == len(y)


def test_saved_metrics_report_baselines_and_intervals():
    m = joblib.load("models/metrics.joblib")
    live = m["live_winprob_model"]
    assert {"Base rate"} <= set(live["baselines"])
    assert live["log_loss"] < live["baselines"]["Base rate"]["log_loss"]
    lo, hi = live["ci95"]["accuracy"]
    assert lo < live["accuracy"] < hi
    assert live["selection_split"] == "temporal_validation"
    assert m["score_model"]["baseline_rmse"] > 0
    assert m["meta"]["data_through"]
    assert len(m["dramatic_matches"]) > 0


def test_api_rejects_unknown_team_and_venue():
    client = TestClient(app)
    body = {
        "batting_team": "Mumbai Indians", "bowling_team": "Chennai Super Kings",
        "venue": "Nowhere Oval",
    }
    r = client.post("/v1/predict/prematch", json=body)
    assert r.status_code == 422
    assert "valid_venues" in r.json()["detail"]

    r = client.post("/v1/predict/prematch", json={**body, "venue": "Wankhede Stadium", "batting_team": "Atlantis XI"})
    assert r.status_code == 422
    assert "valid_teams" in r.json()["detail"]


def test_api_metadata_and_field_bounds():
    client = TestClient(app)
    meta = client.get("/v1/metadata").json()
    assert "Mumbai Indians" in meta["teams"] and meta["meta"]["data_through"]
    r = client.post("/v1/predict/live", json={
        "chasing_team": "Mumbai Indians", "bowling_team": "Chennai Super Kings",
        "venue": "Wankhede Stadium", "target": 500, "current_score": 0,
        "wickets_lost": 0, "legal_balls_done": 0,
    })
    assert r.status_code == 422  # target > 400


def test_full_training_pipeline_runs_end_to_end(tmp_path):
    """Retrains everything into a temp dir (~20 s) and checks the artifact contract."""
    from src.models import build_and_save_all

    build_and_save_all(out_dir=tmp_path)
    m = joblib.load(tmp_path / "metrics.joblib")
    live = m["live_winprob_model"]
    assert live["log_loss"] < live["baselines"]["Base rate"]["log_loss"]
    assert live["n_test_matches"] > 50
    assert set(m) >= {"score_model", "winprob_model", "live_winprob_model", "first_innings_score_model", "meta"}
    for name in ("live_winprob_model", "first_innings_score_model", "score_model", "winprob_model", "feature_store"):
        assert (tmp_path / f"{name}.joblib").exists()
