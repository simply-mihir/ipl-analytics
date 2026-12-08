"""
src.experiments
===============
Pre-registered experiments whose outcome is reported whether or not they help.

``evaluate_player_aware_live`` asks: does telling the live win-probability model *who* is batting
and bowling (causal career ratings) beat the shipped chase-state model on the chronological
hold-out? The answer is stored in ``metrics.joblib`` and shown on the Model Card tab.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .live_features import LIVE_FEATURE_COLS, build_live_dataset
from .models import _row_log_loss, cluster_bootstrap_ci, temporal_three_way_split
from .players import BAT_COLS, BOWL_COLS, compute_point_in_time_ratings


def _logit() -> Pipeline:
    return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=3000))])


def evaluate_player_aware_live(matches: pd.DataFrame, deliveries: pd.DataFrame) -> dict:
    live = build_live_dataset(matches, deliveries, include_players=True)
    live = live[live["ball_no"] >= 6].reset_index(drop=True)
    bpit, wpit, ratings = compute_point_in_time_ratings(matches, deliveries)
    live = live.merge(bpit[["match_id", "batsman"] + BAT_COLS], on=["match_id", "batsman"], how="left")
    live = live.merge(
        bpit[["match_id", "batsman"] + BAT_COLS].rename(
            columns={"batsman": "non_striker", "bat_sr": "ns_sr", "bat_out_rate": "ns_out_rate"}),
        on=["match_id", "non_striker"], how="left")
    live = live.merge(wpit[["match_id", "bowler"] + BOWL_COLS], on=["match_id", "bowler"], how="left")
    lg = ratings.league
    live["bat_sr"] = live["bat_sr"].fillna(lg["bat_sr"])
    live["bat_out_rate"] = live["bat_out_rate"].fillna(lg["bat_out_rate"])
    live["ns_sr"] = live["ns_sr"].fillna(lg["bat_sr"])
    live["ns_out_rate"] = live["ns_out_rate"].fillna(lg["bat_out_rate"])
    live["bowl_econ"] = live["bowl_econ"].fillna(lg["bowl_econ"])
    live["bowl_wkt_rate"] = live["bowl_wkt_rate"].fillna(lg["bowl_wkt_rate"])

    fit_m, val_m, test_m = temporal_three_way_split(live)
    train_m = fit_m | val_m
    y = live["chasing_won"].values
    groups = live.loc[test_m, "match_id"].values
    player_cols = BAT_COLS + ["ns_sr", "ns_out_rate"] + BOWL_COLS

    cands = {
        "Shipped: logistic on chase state": ("logit", LIVE_FEATURE_COLS),
        "Logistic + batter/bowler ratings": ("logit", LIVE_FEATURE_COLS + player_cols),
        "Boosted + batter/bowler ratings": ("hgb", LIVE_FEATURE_COLS + player_cols),
    }
    out, test_p = {}, {}
    for name, (kind, cols) in cands.items():
        make = _logit if kind == "logit" else (lambda: HistGradientBoostingClassifier(
            max_iter=120, max_depth=4, learning_rate=0.05, l2_regularization=3.0, min_samples_leaf=100,
            early_stopping=False, random_state=42))
        mv = make().fit(live.loc[fit_m, cols].values, y[fit_m])
        val_ll = float(log_loss(y[val_m], np.clip(mv.predict_proba(live.loc[val_m, cols].values)[:, 1], 1e-15, 1 - 1e-15)))
        mt = make().fit(live.loc[train_m, cols].values, y[train_m])
        p = np.clip(mt.predict_proba(live.loc[test_m, cols].values)[:, 1], 1e-15, 1 - 1e-15)
        test_p[name] = p
        rl = _row_log_loss(y[test_m], p)
        out[name] = {
            "val_log_loss": val_ll, "test_log_loss": float(rl.mean()),
            "test_log_loss_ci95": cluster_bootstrap_ci(groups, {"l": rl})["l"],
            "test_accuracy": float(accuracy_score(y[test_m], (p >= 0.5).astype(int))),
        }
    base = "Shipped: logistic on chase state"
    for name in out:
        if name == base:
            continue
        diff = _row_log_loss(y[test_m], test_p[name]) - _row_log_loss(y[test_m], test_p[base])
        out[name]["paired_vs_shipped"] = {
            "mean_diff": float(diff.mean()), "ci95": cluster_bootstrap_ci(groups, {"d": diff})["d"]}
    best_val = min(out, key=lambda k: out[k]["val_log_loss"])
    out_meta = {"candidates": out, "best_on_validation": best_val, "n_test_balls": int(test_m.sum()),
                "n_test_matches": int(len(np.unique(groups)))}
    out_meta["verdict"] = (
        "player ratings improve the live model" if best_val != base and
        out[best_val]["paired_vs_shipped"]["ci95"][1] < 0 else
        "no reliable gain over the shipped chase-state model")
    return out_meta
