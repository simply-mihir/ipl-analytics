"""Tests for Match Replay/WPA, Shapley explainability, calibration bounds, and FastAPI."""
from __future__ import annotations

from fastapi.testclient import TestClient
import joblib
import pytest

from src.api import app
from src.data_loader import load_processed_or_build
from src.models import load_all
from src.replay import (
    build_live_context_lookup,
    explain_live_prediction,
    player_wpa_summary,
    replay_match,
    top_turning_points,
)


def test_saved_live_model_calibration_and_accuracy_bounds():
    metrics = joblib.load("models/metrics.joblib")
    lm = metrics["live_winprob_model"]
    assert lm["split"] == "temporal_walk_forward"
    assert lm["log_loss"] < 0.60, f"Live model poorly calibrated: log_loss={lm['log_loss']}"
    assert lm["brier_score"] < 0.20
    assert lm["roc_auc"] > 0.80
    assert lm["accuracy_by_stage"]["19-20"]["accuracy"] >= 0.85


def test_shapley_drivers_satisfy_exact_efficiency():
    _, _, live_model, _ = load_all("models")
    exp = explain_live_prediction(
        live_model,
        target=190,
        current_score=140,
        wickets_lost=3,
        legal_balls_done=90,
    )
    total = exp["base_prob"] + sum(d["contribution"] for d in exp["drivers"])
    assert total == pytest.approx(exp["predicted_prob"], abs=1e-6)
    assert len(exp["drivers"]) == 5


def test_replay_match_and_wpa_attribution():
    _, _, live_model, _ = load_all("models")
    matches, deliveries, innings = load_processed_or_build()
    ctx = build_live_context_lookup(innings, matches, deliveries)

    valid_mid = int(matches.dropna(subset=["winner"]).iloc[-1]["id"])
    summary, rep_df = replay_match(valid_mid, matches, deliveries, live_model, ctx)
    assert summary["match_id"] == valid_mid
    assert len(rep_df) > 0
    assert rep_df["p_chase"].between(0.0, 1.0).all()

    turns = top_turning_points(rep_df, n=5)
    assert len(turns) <= 5
    bat_wpa, bowl_wpa = player_wpa_summary(rep_df)
    assert len(bat_wpa) > 0 and len(bowl_wpa) > 0


def test_fastapi_endpoints():
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["live_log_loss"] < 0.60

    r_live = client.post(
        "/v1/predict/live",
        json={
            "chasing_team": "Mumbai Indians",
            "bowling_team": "Chennai Super Kings",
            "venue": "Wankhede Stadium",
            "target": 185,
            "current_score": 130,
            "wickets_lost": 3,
            "legal_balls_done": 84,
            "include_drivers": True,
        },
    )
    assert r_live.status_code == 200
    live_json = r_live.json()
    assert 0.0 <= live_json["p_chasing_win"] <= 1.0
    assert "drivers" in live_json

    r_inn1 = client.post(
        "/v1/predict/first-innings",
        json={
            "batting_team": "Royal Challengers Bengaluru",
            "bowling_team": "Kolkata Knight Riders",
            "venue": "M Chinnaswamy Stadium",
            "current_score": 105,
            "wickets_lost": 2,
            "legal_balls_done": 66,
            "runs_last_30_balls": 48,
        },
    )
    assert r_inn1.status_code == 200
    assert r_inn1.json()["projected_total"] >= 105

    r_pre = client.post(
        "/v1/predict/prematch",
        json={
            "batting_team": "Mumbai Indians",
            "bowling_team": "Chennai Super Kings",
            "venue": "Wankhede Stadium",
        },
    )
    assert r_pre.status_code == 200
    assert 0.0 <= r_pre.json()["p_batting_team_win"] <= 1.0

    # Validation guard: same team rejected
    r_bad = client.post(
        "/v1/predict/prematch",
        json={
            "batting_team": "Mumbai Indians",
            "bowling_team": "Mumbai Indians",
            "venue": "Wankhede Stadium",
        },
    )
    assert r_bad.status_code == 422

    # Replay endpoint
    matches, _, _ = load_processed_or_build()
    valid_mid = int(matches.dropna(subset=["winner"]).iloc[-1]["id"])
    r_rep = client.get(f"/v1/matches/{valid_mid}/replay")
    assert r_rep.status_code == 200
    assert len(r_rep.json()["timeline"]) > 0
    assert "x-process-time-ms" in {k.lower() for k in r_rep.headers.keys()}

    # Drift monitoring endpoint
    r_drift = client.get("/v1/monitoring/drift")
    assert r_drift.status_code == 200
    drift_json = r_drift.json()
    assert len(drift_json["metrics"]) == 4
    assert drift_json["metrics"][0]["psi"] > 0.10  # Impact Player era scoring shift


def test_cricsheet_zip_parser():
    import io
    import json
    import zipfile
    from scripts.sync_cricsheet import parse_cricsheet_zip

    sample_match = {
        "info": {
            "dates": ["2025-04-10"],
            "season": "2025",
            "venue": "Wankhede Stadium, Mumbai",
            "city": "Mumbai",
            "teams": ["Mumbai Indians", "Chennai Super Kings"],
            "toss": {"winner": "Mumbai Indians", "decision": "field"},
            "outcome": {"result": "tie", "eliminator": "Mumbai Indians"},
        },
        "innings": [
            {
                "team": "Chennai Super Kings",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "R Gaikwad",
                                "bowler": "J Bumrah",
                                "non_striker": "D Conway",
                                "runs": {"batter": 4, "extras": 0, "total": 4},
                            },
                            {
                                "batter": "R Gaikwad",
                                "bowler": "J Bumrah",
                                "non_striker": "D Conway",
                                "extras": {"legbyes": 1, "noballs": 1},
                                "runs": {"batter": 0, "extras": 2, "total": 2},
                            },
                        ],
                    }
                ],
            }
        ],
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("999999.json", json.dumps(sample_match))

    m_df, d_df = parse_cricsheet_zip(buf.getvalue())
    assert len(m_df) == 1
    assert m_df.iloc[0]["venue"] == "Wankhede Stadium"
    assert m_df.iloc[0]["winner"] == "Mumbai Indians"
    assert len(d_df) == 2
    assert d_df.iloc[0]["valid_ball"] == 1
    assert d_df.iloc[0]["extra_type"] is None
    assert d_df.iloc[1]["valid_ball"] == 0
    assert d_df.iloc[1]["extra_type"] == "legbyes, noballs"
