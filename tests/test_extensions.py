"""Tests for the player ratings, WPA attribution, next-ball model, phase analytics and their API."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest

from src.api import app
from src.data_loader import load_processed_or_build
from src.models import load_nextball, load_player_impact
from src.nextball import CLASSES, predict_next_ball, simulate_over
from src.phases import PHASE_ORDER, phase_drift, prepare_phase_frame, summarize_phases
from src.players import compute_point_in_time_ratings
from src.replay import build_live_context_lookup

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


@pytest.fixture(scope="module")
def data():
    return load_processed_or_build(raw_dir=ROOT / "data" / "raw", processed_dir=ROOT / "data" / "processed")


def test_ratings_are_point_in_time(data):
    matches, deliveries, _ = data
    bpit, wpit, _ = compute_point_in_time_ratings(matches, deliveries)
    ordered = matches.sort_values(["date", "id"])["id"].tolist()
    late = ordered[-5]
    mutated = deliveries.copy()
    mask = mutated["match_id"] == late
    mutated.loc[mask, "batsman_runs"] += 6
    mutated.loc[mask, "total_runs"] += 6
    b2, w2, _ = compute_point_in_time_ratings(matches, mutated)
    cols = ["match_id", "batsman", "bat_sr", "bat_out_rate"]
    # the mutated match and everything before it are bit-identical: nothing leaks backwards
    upto = set(ordered[: ordered.index(late) + 1])
    a = bpit[bpit["match_id"].isin(upto)][cols].reset_index(drop=True)
    b = b2[b2["match_id"].isin(upto)][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    # ...while a later match does see the change
    later = set(ordered[ordered.index(late) + 1:])
    assert not bpit[bpit["match_id"].isin(later)][cols].equals(b2[b2["match_id"].isin(later)][cols])


def test_debutants_get_league_average_rating(data):
    matches, deliveries, _ = data
    bpit, _, ratings = compute_point_in_time_ratings(matches, deliveries)
    debut = bpit[bpit["bat_prior_balls"] == 0]
    assert len(debut) > 100
    # shrinkage: with zero history the rating equals the running league rate (a sane cricket number)
    assert debut["bat_sr"].between(100, 160).all()
    assert ratings.batter("Nobody Real")["bat_sr"] == ratings.league["bat_sr"]


def test_player_impact_conserves_win_probability(data):
    matches, deliveries, _ = data
    impact = load_player_impact(ROOT / "models")
    assert set(impact["role"]) == {"bat", "bowl"}
    # per season, total batting WPA == -(total bowling WPA): every swing has exactly one winner side
    s = impact.groupby(["season", "role"])["total_wpa"].sum().unstack()
    assert np.allclose(s["bat"], -s["bowl"], atol=1e-6)
    assert impact["heldout"].any() and not impact["heldout"].all()


def test_nextball_probabilities_and_artifact_contract():
    artifact, ratings = load_nextball(ROOT / "models")
    p = predict_next_ball(artifact, ratings=ratings, is_chase=True, over=15, balls_done=90, wickets_lost=3,
                          score=130, runs_last_12=16, target=186)
    assert len(p) == len(CLASSES) and abs(p.sum() - 1) < 1e-6 and (p >= 0).all()
    # a set batter vs a tailender-heavy state must differ from the league default
    p2 = predict_next_ball(artifact, ratings=ratings, is_chase=True, over=15, balls_done=90, wickets_lost=3,
                           score=130, runs_last_12=16, target=186, batter=ratings.batter("V Kohli"),
                           bowler=ratings.bowler("JJ Bumrah"))
    assert not np.allclose(p, p2)
    # more pressure -> more wickets and fewer dots-of-no-risk: death over, 9 needed per ball > early overs
    p_early = predict_next_ball(artifact, ratings=ratings, is_chase=False, over=2, balls_done=14, wickets_lost=0,
                                score=20, runs_last_12=8)
    p_death = predict_next_ball(artifact, ratings=ratings, is_chase=False, over=18, balls_done=110, wickets_lost=4,
                                score=170, runs_last_12=22)
    assert p_death[4] + p_death[5] > p_early[4] + p_early[5]


def test_simulate_over_is_seeded_and_bounded():
    artifact, ratings = load_nextball(ROOT / "models")
    kw = dict(is_chase=False, over=10, balls_done=60, wickets_lost=2, score=80, runs_last_12=14)
    a = simulate_over(artifact, n_sims=500, **kw)
    b = simulate_over(artifact, n_sims=500, **kw)
    assert (a["runs"] == b["runs"]).all()
    assert a["runs"].min() >= 0 and a["runs"].max() <= 36 and a["wickets"].max() <= 6
    assert 4 < a["runs"].mean() < 12


def test_metrics_contract_for_new_models():
    m = joblib.load(ROOT / "models" / "metrics.joblib")
    nb = m["nextball_model"]
    assert nb["selected"] in {"state", "state+players"}
    base = nb["test"]["Frequencies by innings and over"]["log_loss"]
    league = nb["test"]["League frequencies"]["log_loss"]
    best = min(v["log_loss"] for k, v in nb["test"].items() if k.startswith("Boosted"))
    assert best < base < league            # each added piece of information helps on the hold-out
    assert nb["paired_vs_phase"]["ci95"][1] < 0
    pa = m["player_aware_live"]
    assert pa["best_on_validation"] in pa["candidates"] and "verdict" in pa


def test_phase_frame_conserves_balls_and_runs(data):
    matches, deliveries, _ = data
    f = prepare_phase_frame(matches, deliveries)
    t = summarize_phases(f, ["inning"])
    d12 = deliveries[deliveries["inning"].isin([1, 2])]
    assert int(t["runs"].sum()) == int(d12.merge(matches[["id", "season"]].rename(columns={"id": "match_id"}).dropna(),
                                                 on="match_id")["total_runs"].sum())
    dr = phase_drift(f)
    assert list(dr["phase"]) == PHASE_ORDER and (dr["shift"] > 0).all()


def test_new_api_endpoints():
    body = {"batting_team": "Mumbai Indians", "bowling_team": "Chennai Super Kings", "venue": "Wankhede Stadium",
            "innings": 2, "target": 186, "legal_balls_done": 84, "current_score": 134, "wickets_lost": 3,
            "batter": "V Kohli", "bowler": "JJ Bumrah"}
    r = client.post("/v1/predict/next-ball", json=body)
    assert r.status_code == 200, r.text
    j = r.json()
    assert abs(sum(j["probabilities"].values()) - 1) < 1e-3 and j["batter_known"] and "next_over" in j
    assert client.post("/v1/predict/next-ball", json={**body, "target": None}).status_code == 422
    assert client.post("/v1/predict/next-ball", json={**body, "batting_team": "Nope"}).status_code == 422
    assert client.post("/v1/predict/next-ball", json={**body, "legal_balls_done": 120}).status_code == 422

    r = client.get("/v1/players/impact", params={"role": "bowl", "heldout_only": True, "limit": 5})
    assert r.status_code == 200 and len(r.json()["players"]) == 5
    assert client.get("/v1/players/impact", params={"role": "umpire"}).status_code == 422

    r = client.get("/v1/analytics/phases")
    assert r.status_code == 200 and len(r.json()["drift"]) == 3


def test_frontend_support_endpoints():
    from fastapi.testclient import TestClient

    from src.api import app

    client = TestClient(app)
    demo = client.get("/v1/matches/demo").json()["matches"]
    assert demo and {"match_id", "label", "season"} <= set(demo[0])
    r = client.get("/v1/matches", params={"season": demo[0]["season"]}).json()
    assert r["matches"] and demo[0]["season"] in r["seasons"]
    replay = client.get(f"/v1/matches/{demo[0]['match_id']}/replay").json()
    assert "event" in replay["timeline"][0]

    h = client.get("/v1/analytics/h2h", params={"team_a": "Mumbai Indians", "team_b": "Chennai Super Kings", "venue": "Wankhede Stadium"})
    assert h.status_code == 200 and h.json()["wins_a"] + h.json()["wins_b"] == h.json()["matches"]
    assert "ties" in h.json()
    assert client.get("/v1/analytics/h2h", params={"team_a": "Nope", "team_b": "Chennai Super Kings", "venue": "Wankhede Stadium"}).status_code == 422

    meta = client.get("/v1/metadata").json()
    assert "V Kohli" in meta["top_batters"] and "Mohammed Shami" in meta["top_bowlers"]

    m = client.get("/v1/analytics/matchup", params={"batter": "V Kohli", "bowler": "RA Jadeja"}).json()
    assert m["balls"] > 0 and len(m["phases"]) == 3
    assert client.get("/v1/analytics/matchup", params={"batter": "Nobody", "bowler": "RA Jadeja"}).status_code == 404

    card = client.get("/v1/model-card").json()
    assert 0.7 < card["live"]["accuracy"] < 0.9 and len(card["stages"]) == 6


def test_simulate_over_stops_once_chase_is_won():
    artifact, _ = load_nextball(ROOT / "models")
    # 3 runs needed with 6 balls left: paths stop scoring the moment the target is reached,
    # so no path can add more than the runs that were needed plus one boundary's overshoot.
    kw = dict(is_chase=True, over=19, balls_done=114, wickets_lost=4, score=177, runs_last_12=15, target=180)
    out = simulate_over(artifact, n_sims=800, **kw)
    assert out["runs"].max() <= 3 + 5  # needs 3; the last scoring ball can overshoot by at most 5 (a six)


def test_simulate_over_never_passes_ball_120():
    artifact, _ = load_nextball(ROOT / "models")
    kw = dict(is_chase=False, over=19, balls_done=117, wickets_lost=2, score=150, runs_last_12=20)
    out = simulate_over(artifact, n_sims=500, **kw)
    assert out["runs"].max() <= 18  # only 3 balls remain, so at most 3 sixes


def test_live_projection_endpoint_and_causal_replay_context(data):
    body = {"chasing_team": "Mumbai Indians", "bowling_team": "Chennai Super Kings", "venue": "Wankhede Stadium",
            "target": 186, "current_score": 134, "wickets_lost": 3, "legal_balls_done": 84}
    r = client.post("/v1/predict/live/projection", json=body)
    assert r.status_code == 200
    sc = r.json()["scenarios"]
    assert len(sc) == 3 and all(s["points"][0]["balls"] == 84 for s in sc)
    assert all(0.0 <= p["p_chasing_win"] <= 1.0 for s in sc for p in s["points"])
    # scoring at the required rate wins the chase; losing wickets can only lower the current-rate path
    assert sc[0]["points"][-1]["p_chasing_win"] == 1.0
    assert sc[2]["points"][-1]["p_chasing_win"] <= sc[1]["points"][-1]["p_chasing_win"]
    # impossible chase (52 needed off 1 ball -> req_rate = 312/over): capped at 36/over so it cannot end at 100%
    imp = client.post("/v1/predict/live/projection", json={**body, "legal_balls_done": 119}).json()["scenarios"]
    assert "36/over" in imp[0]["name"] and imp[0]["points"][-1]["p_chasing_win"] == 0.0
    assert client.post("/v1/predict/live/projection", json={**body, "bowling_team": "Mumbai Indians"}).status_code == 422

    matches, deliveries, innings = data
    ctx = build_live_context_lookup(innings, matches, deliveries)
    mid = int(matches.dropna(subset=["winner"]).iloc[0]["id"])  # the earliest match: only a handful of prior matches exist
    assert mid in ctx["causal"]
    venue = matches[matches["id"] == mid].iloc[0]["venue"]
    assert ctx["causal"][mid][0] != pytest.approx(ctx["venue_avg"][venue])  # point-in-time, not the full-history average


def test_ties_resolved_and_matchup_excludes_runouts_and_super_overs(data):
    from src.data_loader import is_batter_ball, is_bowler_wicket

    matches, deliveries, _ = data
    assert "Unknown" not in set(matches["winner"].dropna())
    ties = matches[matches["result_type"] == "tie"]
    assert len(ties) >= 15 and ties["winner"].notna().all()
    assert ((ties["winner"] == ties["team1"]) | (ties["winner"] == ties["team2"])).all()

    # Check cricket ball & wicket helpers on synthetic edge cases
    sample = pd.DataFrame([
        {"player_dismissed": "B", "dismissal_kind": "run out", "extra_type": None, "valid_ball": 1},
        {"player_dismissed": "A", "dismissal_kind": "caught", "extra_type": "noballs", "valid_ball": 0},
        {"player_dismissed": None, "dismissal_kind": None, "extra_type": "wides", "valid_ball": 0},
    ])
    assert list(is_bowler_wicket(sample)) == [False, True, False]
    assert list(is_batter_ball(sample)) == [True, True, False]
