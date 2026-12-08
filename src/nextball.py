"""
src.nextball
============
Next-ball outcome model: given the match state (and optionally who is batting / bowling), predict
the probability of each outcome of the next legal delivery.

Classes: dot, 1, 2, 3+, four, six, wicket.

Evaluation follows the rest of the project: chronological fit / validation / test, model choice on
validation only, multiclass log-loss with match-clustered bootstrap CIs, and honest baselines:
  * league class frequencies,
  * class frequencies by (innings, over)   <- the obvious "phase" baseline,
  * the same boosted model WITHOUT player ratings, to isolate what the player features add.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss

from .data_loader import is_true_wicket
from .features import DEFAULT_GLOBAL_MEAN
from .live_features import _compute_point_in_time_context
from .players import BAT_COLS, BOWL_COLS, PlayerRatings, compute_point_in_time_ratings

CLASSES = ["dot", "1", "2", "3+", "four", "six", "wicket"]
STATE_COLS = [
    "is_chase", "over", "balls_done", "balls_remaining", "wickets_lost", "score",
    "current_rr", "runs_last_12", "wkts_last_12", "runs_to_win", "required_rr",
    "venue_avg", "bat_team_strength", "bowl_team_strength",
]
PLAYER_COLS = BAT_COLS + BOWL_COLS
FEATURES_STATE = STATE_COLS
FEATURES_PLAYER = STATE_COLS + PLAYER_COLS


def _outcome_class(total_runs: np.ndarray, wicket: np.ndarray) -> np.ndarray:
    runs = np.asarray(total_runs)
    cls = np.select(
        [wicket == 1, runs == 0, runs == 1, runs == 2, runs == 4, runs >= 6],
        [6, 0, 1, 2, 4, 5], default=3,
    )
    return cls.astype(int)


def build_nextball_dataset(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """One row per legal delivery (innings 1 and 2) with the state *before* the ball is bowled."""
    d = deliveries[deliveries["inning"].isin([1, 2])].copy()
    d = d.sort_values(["match_id", "inning", "over", "ball"], kind="mergesort").reset_index(drop=True)
    valid = d["valid_ball"].astype(int) if "valid_ball" in d.columns else pd.Series(1, index=d.index)
    d["_valid"] = valid.values
    d["_wk"] = is_true_wicket(d).astype(int)
    g = d.groupby(["match_id", "inning"], sort=False)
    d["_cum_runs"] = g["total_runs"].cumsum()
    d["_cum_wk"] = g["_wk"].cumsum()
    d["_cum_balls"] = g["_valid"].cumsum()
    d["score"] = d["_cum_runs"] - d["total_runs"]
    d["wickets_lost"] = (d["_cum_wk"] - d["_wk"]).clip(0, 10)
    d["balls_done"] = (d["_cum_balls"] - d["_valid"]).clip(0, 119)
    d["runs_last_12"] = g["total_runs"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum()).fillna(0.0)
    d["wkts_last_12"] = g["_wk"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum()).fillna(0.0)

    inn1_tot = d[d["inning"] == 1].groupby("match_id")["total_runs"].sum().rename("inn1_total")
    d = d.merge(inn1_tot, on="match_id", how="left")
    d["is_chase"] = (d["inning"] == 2).astype(int)
    d["balls_remaining"] = 120 - d["balls_done"]
    d["runs_to_win"] = np.where(d["is_chase"] == 1, (d["inn1_total"] + 1 - d["score"]).clip(lower=0), 0.0)
    d["required_rr"] = np.where(
        (d["is_chase"] == 1) & (d["balls_remaining"] > 0), 6.0 * d["runs_to_win"] / d["balls_remaining"].clip(lower=1), 0.0)
    d["current_rr"] = np.where(d["balls_done"] > 0, 6.0 * d["score"] / d["balls_done"].clip(lower=1), 0.0)

    ctx = _compute_point_in_time_context(matches, deliveries)
    ctx = ctx.rename(columns={"batting_team_strength": "bat_team_strength"})
    d = d.merge(ctx[["match_id", "inning", "venue_avg", "bat_team_strength", "bowling_team_strength"]],
                on=["match_id", "inning"], how="left").rename(columns={"bowling_team_strength": "bowl_team_strength"})

    bpit, wpit, ratings = compute_point_in_time_ratings(matches, deliveries)
    d = d.merge(bpit[["match_id", "batsman"] + BAT_COLS], on=["match_id", "batsman"], how="left")
    d = d.merge(wpit[["match_id", "bowler"] + BOWL_COLS], on=["match_id", "bowler"], how="left")
    for c, v in [("bat_sr", ratings.league["bat_sr"]), ("bat_out_rate", ratings.league["bat_out_rate"]),
                 ("bowl_econ", ratings.league["bowl_econ"]), ("bowl_wkt_rate", ratings.league["bowl_wkt_rate"])]:
        d[c] = d[c].fillna(v)
    for c in ("venue_avg", "bat_team_strength", "bowl_team_strength"):
        d[c] = d[c].fillna(DEFAULT_GLOBAL_MEAN)

    meta = matches[["id", "date", "season"]].rename(columns={"id": "match_id"})
    d = d.merge(meta, on="match_id", how="left")
    d = d[d["_valid"] == 1].copy()
    d["y"] = _outcome_class(d["total_runs"].values, d["_wk"].values)
    d["over"] = d["over"].astype(int)
    keep = ["match_id", "date", "season", "inning", "y", "total_runs"] + FEATURES_PLAYER
    return d[keep].reset_index(drop=True), ratings


def _mlog(y: np.ndarray, proba: np.ndarray) -> float:
    return float(log_loss(y, np.clip(proba, 1e-12, 1.0), labels=list(range(len(CLASSES)))))


def _row_mlog(y: np.ndarray, proba: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0))


def _freq_baseline(fit: pd.DataFrame, by: list[str]):
    k = len(CLASSES)
    glob = np.bincount(fit["y"], minlength=k) + 1.0
    glob = glob / glob.sum()
    tab = {}
    for key, grp in fit.groupby(by):
        c = np.bincount(grp["y"], minlength=k).astype(float)
        tab[key] = (c + 30.0 * glob) / (c.sum() + 30.0)   # shrink towards league frequencies
    def predict(df: pd.DataFrame) -> np.ndarray:
        keys = list(zip(*[df[b].values for b in by])) if len(by) > 1 else df[by[0]].values
        return np.vstack([tab.get(kk, glob) for kk in keys])
    return predict


def _select_iter(model, X_fit, y_fit, X_val, y_val, min_iter: int = 40) -> int:
    model.fit(X_fit, y_fit)
    best_i, best = min_iter, float("inf")
    for i, p in enumerate(model.staged_predict_proba(X_val), start=1):
        if i < min_iter:
            continue
        s = _mlog(y_val, p)
        if s < best:
            best, best_i = s, i
    return int(best_i)


def _hgb(n_iter: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=n_iter, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=200,
        l2_regularization=3.0, early_stopping=False, random_state=42)


def train_nextball_model(matches: pd.DataFrame, deliveries: pd.DataFrame, cluster_bootstrap_ci, temporal_three_way_split):
    """Train + evaluate. Returns (artifact dict, metrics dict, PlayerRatings)."""
    ds, ratings = build_nextball_dataset(matches, deliveries)
    fit_m, val_m, test_m = temporal_three_way_split(ds)
    train_m = fit_m | val_m
    y = ds["y"].values

    # --- baselines ------------------------------------------------------------------------
    league = np.bincount(y[train_m], minlength=len(CLASSES)) + 1.0
    league = league / league.sum()
    phase_pred = _freq_baseline(ds[train_m], ["inning", "over"])
    p_league = np.tile(league, (int(test_m.sum()), 1))
    p_phase = phase_pred(ds[test_m])

    # --- boosted models: select iterations + feature set on VALIDATION only ----------------
    sel = {}
    for name, cols in [("state", FEATURES_STATE), ("state+players", FEATURES_PLAYER)]:
        n_it = _select_iter(_hgb(300), ds.loc[fit_m, cols].values, y[fit_m], ds.loc[val_m, cols].values, y[val_m])
        m = _hgb(n_it).fit(ds.loc[fit_m, cols].values, y[fit_m])
        sel[name] = {"n_iter": n_it, "val_log_loss": _mlog(y[val_m], m.predict_proba(ds.loc[val_m, cols].values))}
    val_phase = _mlog(y[val_m], _freq_baseline(ds[fit_m], ["inning", "over"])(ds[val_m]))
    best = min(sel, key=lambda k: sel[k]["val_log_loss"])
    print(f"  next-ball val log-loss: phase={val_phase:.4f} " +
          " ".join(f"{k}={v['val_log_loss']:.4f}" for k, v in sel.items()) + f" -> {best}")

    cols_best = FEATURES_PLAYER if best == "state+players" else FEATURES_STATE
    final = _hgb(sel[best]["n_iter"]).fit(ds.loc[train_m, cols_best].values, y[train_m])
    p_best = final.predict_proba(ds.loc[test_m, cols_best].values)
    state_only = _hgb(sel["state"]["n_iter"]).fit(ds.loc[train_m, FEATURES_STATE].values, y[train_m])
    p_state = state_only.predict_proba(ds.loc[test_m, FEATURES_STATE].values)

    y_te = y[test_m]
    groups = ds.loc[test_m, "match_id"].values
    runs_by_class = np.array([ds.loc[train_m & (y == k), "total_runs"].mean() for k in range(len(CLASSES))])
    exp_runs_true = ds.loc[test_m, "total_runs"].values.astype(float)

    def summarize(p: np.ndarray) -> dict:
        rl = _row_mlog(y_te, p)
        ci = cluster_bootstrap_ci(groups, {"log_loss": rl})["log_loss"]
        er = p @ runs_by_class
        return {
            "log_loss": float(rl.mean()), "log_loss_ci95": ci,
            "accuracy": float(accuracy_score(y_te, p.argmax(1))),
            "expected_runs_rmse": float(np.sqrt(np.mean((er - exp_runs_true) ** 2))),
            "wicket_log_loss": float(-np.mean(np.log(np.clip(np.where(y_te == 6, p[:, 6], 1 - p[:, 6]), 1e-12, 1)))),
        }

    rows = {
        "League frequencies": summarize(p_league),
        "Frequencies by innings and over": summarize(p_phase),
        "Boosted: match state only": summarize(p_state),
        "Boosted: state + batter/bowler ratings": summarize(
            final.predict_proba(ds.loc[test_m, FEATURES_PLAYER].values) if best == "state+players"
            else _hgb(sel["state+players"]["n_iter"]).fit(ds.loc[train_m, FEATURES_PLAYER].values, y[train_m])
            .predict_proba(ds.loc[test_m, FEATURES_PLAYER].values)),
    }
    # paired improvement of the selected model vs the phase baseline (match-clustered)
    diff = _row_mlog(y_te, p_best) - _row_mlog(y_te, p_phase)
    d_ci = cluster_bootstrap_ci(groups, {"d": diff})["d"]

    # calibration of P(wicket) and P(boundary) on the test block
    def calib(p_event: np.ndarray, truth: np.ndarray) -> list[dict]:
        edges = np.quantile(p_event, np.linspace(0, 1, 7))
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = (p_event >= lo) & (p_event <= hi)
            if mk.sum() > 50:
                out.append({"mean_pred": float(p_event[mk].mean()), "observed": float(truth[mk].mean()), "n": int(mk.sum())})
        return out

    metrics = {
        "selected": best,
        "classes": CLASSES,
        "n_train": int(train_m.sum()), "n_test": int(test_m.sum()),
        "n_test_matches": int(len(np.unique(groups))),
        "selection": {**sel, "phase_baseline_val_log_loss": val_phase},
        "test": rows,
        "paired_vs_phase": {"mean_log_loss_diff": float(diff.mean()), "ci95": d_ci},
        "runs_by_class": [float(v) for v in runs_by_class],
        "league_probs": [float(v) for v in league],
        "calibration": {
            "wicket": calib(p_best[:, 6], (y_te == 6).astype(float)),
            "boundary": calib(p_best[:, 4] + p_best[:, 5], np.isin(y_te, [4, 5]).astype(float)),
        },
    }
    artifact = {"model": final, "features": cols_best, "classes": CLASSES, "runs_by_class": runs_by_class,
                "league": league}
    return artifact, metrics, ratings


def predict_next_ball(artifact: dict, *, is_chase: bool, over: int, balls_done: int, wickets_lost: int,
                      score: int, runs_last_12: float, wkts_last_12: float = 0.0, target: int | None = None,
                      venue_avg: float = DEFAULT_GLOBAL_MEAN, bat_strength: float = DEFAULT_GLOBAL_MEAN,
                      bowl_strength: float = DEFAULT_GLOBAL_MEAN, batter: dict | None = None,
                      bowler: dict | None = None, ratings: PlayerRatings | None = None) -> np.ndarray:
    """Class probabilities (order = CLASSES) for the next legal delivery of a single state."""
    balls_done = int(np.clip(balls_done, 0, 119))
    rem = 120 - balls_done
    runs_to_win = max((target or 0) - score, 0) if is_chase else 0
    row = {
        "is_chase": int(is_chase), "over": int(over), "balls_done": balls_done, "balls_remaining": rem,
        "wickets_lost": int(wickets_lost), "score": float(score),
        "current_rr": 6.0 * score / balls_done if balls_done else 0.0,
        "runs_last_12": float(runs_last_12), "wkts_last_12": float(wkts_last_12),
        "runs_to_win": float(runs_to_win), "required_rr": 6.0 * runs_to_win / rem if is_chase else 0.0,
        "venue_avg": venue_avg, "bat_team_strength": bat_strength, "bowl_team_strength": bowl_strength,
    }
    lg = ratings.league if ratings is not None else {"bat_sr": 132.0, "bat_out_rate": 0.049, "bowl_econ": 1.37, "bowl_wkt_rate": 0.047}
    row.update(batter or {"bat_sr": lg["bat_sr"], "bat_out_rate": lg["bat_out_rate"]})
    row.update(bowler or {"bowl_econ": lg["bowl_econ"], "bowl_wkt_rate": lg["bowl_wkt_rate"]})
    X = pd.DataFrame([row])[artifact["features"]].values
    return artifact["model"].predict_proba(X)[0]


def simulate_over(artifact: dict, *, n_sims: int = 2000, seed: int = 7, **state) -> dict:
    """Monte-Carlo the next 6 legal balls, updating score / wickets / recent form after every ball."""
    rng = np.random.default_rng(seed)
    is_chase = state["is_chase"]
    score0, wk0, bd0 = state["score"], state["wickets_lost"], state["balls_done"]
    target = state.get("target")
    sc = np.full(n_sims, float(score0))
    wk = np.full(n_sims, float(wk0))
    recent = np.full(n_sims, float(state["runs_last_12"]))
    recent_w = np.full(n_sims, float(state.get("wkts_last_12", 0.0)))
    lg = {"bat_sr": 132.0, "bat_out_rate": 0.049, "bowl_econ": 1.37, "bowl_wkt_rate": 0.047}
    batter = state.get("batter") or {k: lg[k] for k in BAT_COLS}
    bowler = state.get("bowler") or {k: lg[k] for k in BOWL_COLS}
    gained = np.zeros(n_sims)
    lost = np.zeros(n_sims)
    for b in range(6):
        balls_done = min(bd0 + b, 119)
        rem = 120 - balls_done
        rtw = np.maximum((target or 0) - sc, 0) if is_chase else np.zeros(n_sims)
        X = pd.DataFrame({
            "is_chase": int(is_chase), "over": min(balls_done // 6, 19), "balls_done": balls_done, "balls_remaining": rem,
            "wickets_lost": wk, "score": sc, "current_rr": 6.0 * sc / max(balls_done, 1) if balls_done else 0.0,
            "runs_last_12": recent, "wkts_last_12": recent_w, "runs_to_win": rtw,
            "required_rr": 6.0 * rtw / rem if is_chase else 0.0,
            "venue_avg": state.get("venue_avg", DEFAULT_GLOBAL_MEAN),
            "bat_team_strength": state.get("bat_strength", DEFAULT_GLOBAL_MEAN),
            "bowl_team_strength": state.get("bowl_strength", DEFAULT_GLOBAL_MEAN),
            **{k: batter[k] for k in BAT_COLS}, **{k: bowler[k] for k in BOWL_COLS},
        })[artifact["features"]].values
        P = artifact["model"].predict_proba(X)
        u = rng.random(n_sims)[:, None]
        k = (P.cumsum(1) < u).sum(1).clip(0, len(CLASSES) - 1)
        r = np.where(k == 0, 0, np.where(k == 1, 1, np.where(k == 2, 2, np.where(k == 3, 3, np.where(k == 4, 4, np.where(k == 5, 6, 0))))))
        w = (k == 6)
        # a path stops scoring once all out, the innings is over (120 balls), or the chase is already won
        alive = (wk < 10) & ((bd0 + b) < 120)
        if is_chase and target:
            alive &= sc < target
        sc = sc + np.where(alive, r, 0)
        gained += np.where(alive, r, 0)
        wk = np.minimum(wk + (w & alive), 10)
        lost += (w & alive)
        recent = np.maximum(recent * (11 / 12) + np.where(alive, r, 0), 0)
        recent_w = np.maximum(recent_w * (11 / 12) + (w & alive), 0)
    return {"runs": gained.astype(int), "wickets": lost.astype(int)}
