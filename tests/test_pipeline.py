"""Core data, feature-engineering, zero-leakage, and synthetic pipeline tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import build_innings_totals, is_true_wicket
from src.features import TeamVenueFeatureStore, build_point_in_time_features
from src.live_features import (
    FIRST_INNINGS_LIVE_COLS,
    LIVE_FEATURE_COLS,
    build_live_dataset,
    compute_first_innings_state_features,
    compute_live_state_features,
)
from src.models import expected_calibration_error, temporal_match_split


def test_is_true_wicket_excludes_retired_hurt():
    df = pd.DataFrame({
        "player_dismissed": [None, "Player A", "Player B", "Player C"],
        "dismissal_kind": [None, "caught", "retired hurt", "bowled"],
    })
    wkts = is_true_wicket(df)
    assert wkts.tolist() == [False, True, False, True]


def test_build_innings_totals_excludes_super_overs_and_retired_hurt():
    matches = pd.DataFrame({
        "id": [1],
        "date": ["2024-04-01"],
        "season": [2024],
        "venue": ["Wankhede Stadium"],
    })
    deliveries = pd.DataFrame({
        "match_id": [1, 1, 1, 1],
        "inning": [1, 1, 2, 3],  # inning 3 is a Super Over
        "batting_team": ["MI", "MI", "CSK", "MI"],
        "bowling_team": ["CSK", "CSK", "MI", "CSK"],
        "total_runs": [4, 6, 10, 12],
        "player_dismissed": ["A", "B", None, "C"],
        "dismissal_kind": ["caught", "retired hurt", None, "bowled"],
        "valid_ball": [1, 1, 1, 1],
    })
    inn = build_innings_totals(deliveries, matches)
    assert set(inn["inning"].unique()) == {1, 2}
    inn1 = inn[inn["inning"] == 1].iloc[0]
    assert inn1["innings_total"] == 10
    assert inn1["wickets"] == 1  # retired hurt excluded
    assert inn1["legal_balls"] == 2


def test_point_in_time_features_have_zero_future_leakage():
    """Changing match 2's outcome must NOT alter match 1's pre-match features."""
    matches_a = pd.DataFrame({
        "id": [10, 20],
        "date": ["2023-04-01", "2023-04-05"],
        "season": [2023, 2023],
        "team1": ["MI", "MI"],
        "team2": ["CSK", "CSK"],
        "venue": ["Wankhede Stadium", "Wankhede Stadium"],
        "winner": ["MI", "MI"],
    })
    innings_a = pd.DataFrame({
        "match_id": [10, 10, 20, 20],
        "inning": [1, 2, 1, 2],
        "batting_team": ["MI", "CSK", "MI", "CSK"],
        "bowling_team": ["CSK", "MI", "CSK", "MI"],
        "innings_total": [180, 170, 250, 120],
        "wickets": [5, 8, 2, 10],
        "legal_balls": [120, 120, 120, 95],
        "venue": ["Wankhede Stadium"] * 4,
    })

    matches_b = matches_a.copy()
    matches_b.loc[1, "winner"] = "CSK"
    innings_b = innings_a.copy()
    innings_b.loc[2, "innings_total"] = 90
    innings_b.loc[3, "innings_total"] = 95

    feat_a = build_point_in_time_features(matches_a, innings_a)
    feat_b = build_point_in_time_features(matches_b, innings_b)

    m1_a = feat_a[feat_a["match_id"] == 10][TeamVenueFeatureStore.FEATURES].reset_index(drop=True)
    m1_b = feat_b[feat_b["match_id"] == 10][TeamVenueFeatureStore.FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(m1_a, m1_b)


def test_live_state_features_edge_cases():
    # 0 balls bowled
    f0 = compute_live_state_features(target=180, current_score=0, wickets_lost=0, legal_balls_done=0)
    assert set(f0.keys()) == set(LIVE_FEATURE_COLS)
    assert f0["current_run_rate"] == 0.0
    assert f0["balls_remaining"] == 120.0
    assert f0["effectively_won"] == 0.0

    # Target already chased
    fwon = compute_live_state_features(target=180, current_score=181, wickets_lost=4, legal_balls_done=115)
    assert fwon["runs_to_win"] == 0.0
    assert fwon["effectively_won"] == 1.0
    assert fwon["effectively_lost"] == 0.0

    # All out with runs still needed
    flost = compute_live_state_features(target=180, current_score=150, wickets_lost=10, legal_balls_done=108)
    assert flost["wickets_in_hand"] == 0.0
    assert flost["effectively_lost"] == 1.0

    # 0 balls remaining and runs needed -> capped RRR = 99.0, no inf/nan
    fend = compute_live_state_features(target=180, current_score=175, wickets_lost=6, legal_balls_done=120)
    assert fend["required_run_rate"] == 99.0
    assert all(np.isfinite(list(fend.values())))


def test_first_innings_state_features_valid():
    f1 = compute_first_innings_state_features(current_score=95, wickets_lost=2, legal_balls_done=60)
    assert set(f1.keys()) == set(FIRST_INNINGS_LIVE_COLS)
    assert np.isclose(f1["current_run_rate"], 9.5)
    assert np.isclose(f1["projected_linear_score"], 190.0)


def test_temporal_match_split_is_chronological_and_disjoint():
    df = pd.DataFrame({
        "match_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        "date": [
            "2020-04-01", "2020-04-01",
            "2021-04-01", "2021-04-01",
            "2022-04-01", "2022-04-01",
            "2023-04-01", "2023-04-01",
            "2024-04-01", "2024-04-01",
        ],
    })
    mask, train_ids, test_ids = temporal_match_split(df, test_frac=0.2)
    assert train_ids.isdisjoint(test_ids)
    assert test_ids == {5}
    assert mask.sum() == 8


def test_ece_perfect_calibration():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_live_dataset_matches_serving_feature_fn():
    matches = pd.DataFrame({
        "id": [1],
        "date": ["2024-04-01"],
        "season": [2024],
        "team1": ["MI"],
        "team2": ["CSK"],
        "venue": ["Wankhede Stadium"],
        "winner": ["CSK"],
    })
    deliveries = pd.DataFrame({
        "match_id": [1] * 8,
        "inning": [1, 1, 2, 2, 2, 2, 2, 2],
        "batting_team": ["MI", "MI", "CSK", "CSK", "CSK", "CSK", "CSK", "CSK"],
        "bowling_team": ["CSK", "CSK", "MI", "MI", "MI", "MI", "MI", "MI"],
        "over": [0, 0, 0, 0, 0, 0, 0, 0],
        "ball": [1, 2, 1, 2, 3, 4, 5, 6],
        "total_runs": [4, 6, 1, 4, 0, 2, 1, 4],
        "player_dismissed": [None, None, None, None, "P1", None, None, None],
        "dismissal_kind": [None, None, None, None, "bowled", None, None, None],
        "valid_ball": [1] * 8,
    })
    live_df = build_live_dataset(matches, deliveries)
    last_row = live_df.iloc[-1]
    served = compute_live_state_features(
        target=float(last_row["target"]),
        current_score=float(last_row["current_score"]),
        wickets_lost=int(last_row["wickets_lost"]),
        legal_balls_done=int(last_row["ball_no"]),
        venue_avg=float(last_row["venue_avg"]),
        chasing_team_strength=float(last_row["chasing_team_strength"]),
        bowling_team_strength=float(last_row["bowling_team_strength"]),
    )
    for col in LIVE_FEATURE_COLS:
        assert float(last_row[col]) == pytest.approx(served[col], rel=1e-6)
