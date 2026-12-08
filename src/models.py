"""
src.models
==========
Four saved models under models/:

  score_model.joblib                -- Pre-match 1st-innings score regression
  winprob_model.joblib              -- Pre-match win-probability classifier
  live_winprob_model.joblib         -- LIVE 2nd-innings win-probability classifier
                                       (model family chosen on a temporal validation block;
                                       currently plain logistic regression)
  first_innings_score_model.joblib  -- LIVE 1st-innings projected score regressor

Evaluation methodology:
  * Strictly point-in-time (causal) features — zero future/target leakage.
  * Chronological (temporal) train/test split — trains on older seasons/matches,
    evaluates on the most recent 20% of matches.
  * Full probability calibration metrics: ROC-AUC, Log-Loss, Brier Score, ECE.

Re-train with:
    python -c "from src.models import build_and_save_all; build_and_save_all()"
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_loader import load_processed_or_build
from .features import TeamVenueFeatureStore, build_point_in_time_features
from .branding import team_abbr
from .replay import build_live_context_lookup, replay_match
from .live_features import (
    FIRST_INNINGS_LIVE_COLS,
    LIVE_FEATURE_COLS,
    build_first_innings_live_dataset,
    build_live_dataset,
)

MODELS_DIR = Path("models")


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def temporal_match_split(
    df: pd.DataFrame,
    test_frac: float = 0.2,
    id_col: str = "match_id",
) -> tuple[np.ndarray, set, set]:
    """Chronological split by match_id: earliest (1-test_frac) train, latest test_frac test."""
    meta = df.drop_duplicates(subset=[id_col]).copy()
    if "date" in meta.columns and meta["date"].notna().any():
        meta["_dt"] = pd.to_datetime(meta["date"], errors="coerce")
        meta = meta.sort_values(["_dt", id_col], kind="mergesort")
    elif "season" in meta.columns and meta["season"].notna().any():
        meta = meta.sort_values(["season", id_col], kind="mergesort")
    else:
        meta = meta.sort_values(id_col, kind="mergesort")

    ordered_ids = meta[id_col].tolist()
    n_train = max(1, int((1.0 - test_frac) * len(ordered_ids)))
    train_ids = set(ordered_ids[:n_train])
    test_ids = set(ordered_ids[n_train:])
    train_mask = df[id_col].isin(train_ids).values
    return train_mask, train_ids, test_ids


class DetrendedScoreRegressor(BaseEstimator, RegressorMixin):
    """Predicts innings total as recent_league_avg + regularized residual.

    Handles IPL scoring inflation (e.g. the 2023+ Impact Player era) without
    leaking future data, since recent_league_avg is strictly causal.
    """

    def __init__(self, alpha: float = 500.0, baseline_col_idx: int = -1):
        self.alpha = alpha
        self.baseline_col_idx = baseline_col_idx

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        baseline = X_arr[:, self.baseline_col_idx]
        self.pipe_ = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=self.alpha, random_state=42)),
        ])
        self.pipe_.fit(X_arr, y_arr - baseline)
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        baseline = X_arr[:, self.baseline_col_idx]
        return baseline + self.pipe_.predict(X_arr)


# ---------------------------------------------------------------------------
# Evaluation helpers: 3-way temporal split, cluster bootstrap, reliability
# ---------------------------------------------------------------------------
def temporal_three_way_split(
    df: pd.DataFrame,
    test_frac: float = 0.2,
    val_frac: float = 0.15,
    id_col: str = "match_id",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological fit / validation / test masks.

    The test block (latest ``test_frac`` of matches) is touched exactly once, for the
    final report. Model selection and early-stopping-style tuning use the validation
    block, which sits between fit and test in time.
    """
    train_mask, _, _ = temporal_match_split(df, test_frac=test_frac, id_col=id_col)
    test_mask = ~train_mask
    sub = df.loc[train_mask]
    inner_train, _, _ = temporal_match_split(sub, test_frac=val_frac, id_col=id_col)
    fit_mask = np.zeros(len(df), dtype=bool)
    val_mask = np.zeros(len(df), dtype=bool)
    idx = np.flatnonzero(train_mask)
    fit_mask[idx[inner_train]] = True
    val_mask[idx[~inner_train]] = True
    return fit_mask, val_mask, test_mask


def _row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cluster_bootstrap_ci(
    groups: np.ndarray,
    stats: dict[str, np.ndarray],
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, list[float]]:
    """95% CI of per-row means, resampling whole matches (cluster bootstrap).

    ``stats`` maps metric name -> per-row value (e.g. correct, log-loss, Brier).
    """
    codes, uniq = pd.factorize(np.asarray(groups))
    m = len(uniq)
    if m < 2:
        return {k: [float("nan"), float("nan")] for k in stats}
    n_rows = np.bincount(codes, minlength=m).astype(float)
    sums = {k: np.bincount(codes, weights=np.asarray(v, dtype=float), minlength=m) for k, v in stats.items()}
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot).astype(float)
    denom = counts @ n_rows
    out = {}
    for k, sv in sums.items():
        boot = (counts @ sv) / np.maximum(denom, 1.0)
        out[k] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return out


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Equal-width reliability table: mean predicted vs observed frequency per bin."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if mask.any():
            rows.append({
                "bin_lo": float(lo), "bin_hi": float(hi),
                "mean_pred": float(y_prob[mask].mean()),
                "observed": float(y_true[mask].mean()),
                "n": int(mask.sum()),
            })
    return rows


def _prob_metrics(y: np.ndarray, p: np.ndarray, groups: np.ndarray | None = None) -> dict:
    """Accuracy / AUC / log-loss / Brier / ECE, plus match-clustered 95% CIs when groups given."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    yhat = (p >= 0.5).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, yhat)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }
    if groups is not None:
        ci = cluster_bootstrap_ci(
            groups,
            {
                "accuracy": (yhat == y).astype(float),
                "log_loss": _row_log_loss(y, p),
                "brier_score": (p - y) ** 2,
            },
        )
        out["ci95"] = ci
    return out


def _select_n_iter(clf, X_fit, y_fit, X_val, y_val, *, regression: bool, min_iter: int = 30) -> int:
    """Pick the boosting-iteration count on the temporal validation block (no random splits)."""
    clf.fit(X_fit, y_fit)
    best_i, best = min_iter, float("inf")
    staged = clf.staged_predict if regression else clf.staged_predict_proba
    for i, pred in enumerate(staged(X_val), start=1):
        if i < min_iter:
            continue
        if regression:
            score = float(np.sqrt(mean_squared_error(y_val, pred)))
        else:
            score = float(log_loss(y_val, np.clip(pred[:, 1], 1e-15, 1 - 1e-15), labels=[0, 1]))
        if score < best:
            best, best_i = score, i
    return int(best_i)


class LeagueParRegressor(BaseEstimator, RegressorMixin):
    """Naive benchmark: predict the causal rolling league par (no learning)."""

    def __init__(self, baseline_col_idx: int = -1):
        self.baseline_col_idx = baseline_col_idx

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, self.baseline_col_idx]


def train_score_model(features_df: pd.DataFrame):
    """Pre-match 1st-innings score regressor (excludes Super Overs & rain-shortened games).

    Candidate selection uses a temporal validation block; the 2023+ test block is only used
    for the final report. The chosen model is then refit on fit + validation data.
    """
    fi = features_df[features_df["inning"] == 1].copy()
    if "legal_balls" in fi.columns and "wickets" in fi.columns:
        fi = fi[(fi["legal_balls"] >= 108) | (fi["wickets"] >= 10)].copy()

    feat_cols = TeamVenueFeatureStore.FEATURES
    baseline_idx = feat_cols.index("recent_league_avg")
    fit_m, val_m, test_m = temporal_three_way_split(fi)
    train_m = fit_m | val_m

    X, y = fi[feat_cols].values, fi["innings_total"].values
    X_fit, y_fit, X_val, y_val = X[fit_m], y[fit_m], X[val_m], y[val_m]
    X_tr, y_tr, X_te, y_te = X[train_m], y[train_m], X[test_m], y[test_m]

    candidates = {
        "league_par": LeagueParRegressor(baseline_col_idx=baseline_idx),
        "detrended_ridge": DetrendedScoreRegressor(alpha=500.0, baseline_col_idx=baseline_idx),
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0, random_state=42))]),
        "histgb": HistGradientBoostingRegressor(
            max_iter=300, max_depth=3, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=25, random_state=42,
        ),
    }

    val_rmse = {}
    for name, est in candidates.items():
        est.fit(X_fit, y_fit)
        val_rmse[name] = float(np.sqrt(mean_squared_error(y_val, est.predict(X_val))))
    best_name = min(val_rmse, key=val_rmse.get)
    # Parsimony rule: a learned model must beat the no-learning league-par benchmark by >=1%
    if val_rmse[best_name] > 0.99 * val_rmse["league_par"]:
        best_name = "league_par"

    # Honest PI width: residual spread of the fit-only model on the validation block
    resid_std = float(np.std(y_val - candidates[best_name].predict(X_val), ddof=1))

    pipe = clone(candidates[best_name]).fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
    baseline_pred = X_te[:, baseline_idx]
    baseline_rmse = float(np.sqrt(mean_squared_error(y_te, baseline_pred)))
    pi_cov = float(np.mean(np.abs(y_te - y_pred) <= 1.282 * resid_std))
    ci = cluster_bootstrap_ci(
        np.arange(len(y_te)),
        {"sq_err": (y_te - y_pred) ** 2},
    )
    print(f"  selected score model: {best_name} (val RMSE = {val_rmse[best_name]:.2f}; test RMSE = {rmse:.2f})")

    return pipe, {
        "selected": best_name,
        "selection_split": "temporal_validation",
        "split": "temporal_walk_forward",
        "val_rmse_by_candidate": val_rmse,
        "r2": float(r2_score(y_te, y_pred)),
        "rmse": rmse,
        "rmse_ci95": [float(np.sqrt(ci["sq_err"][0])), float(np.sqrt(ci["sq_err"][1]))],
        "mae": float(mean_absolute_error(y_te, y_pred)),
        "baseline_name": "rolling 40-match league par",
        "baseline_rmse": baseline_rmse,
        "pi80_coverage": pi_cov,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "resid_std": resid_std,
    }


def train_winprob_model(features_df: pd.DataFrame):
    """Pre-match win-probability classifier (causal features, temporal split + validation selection)."""
    fi = features_df[features_df["inning"] == 1].dropna(subset=["winner"]).copy()
    fi["target"] = (fi["batting_team"] == fi["winner"]).astype(int)

    feat_cols = TeamVenueFeatureStore.FEATURES
    fit_m, val_m, test_m = temporal_three_way_split(fi)
    train_m = fit_m | val_m
    X, y = fi[feat_cols].values, fi["target"].values
    X_fit, y_fit, X_val, y_val = X[fit_m], y[fit_m], X[val_m], y[val_m]
    X_tr, y_tr, X_te, y_te = X[train_m], y[train_m], X[test_m], y[test_m]

    candidates = {
        "logistic": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42, C=0.05)),
        ]),
        "histgb": HistGradientBoostingClassifier(
            max_iter=250, max_depth=3, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=25, random_state=42,
        ),
    }
    val_ll = {}
    for name, est in candidates.items():
        est.fit(X_fit, y_fit)
        val_ll[name] = float(log_loss(y_val, est.predict_proba(X_val)[:, 1]))
    best_name = min(val_ll, key=val_ll.get)

    pipe = clone(candidates[best_name]).fit(X_tr, y_tr)
    p_pred = pipe.predict_proba(X_te)[:, 1]
    pm = _prob_metrics(y_te, p_pred, groups=np.arange(len(y_te)))
    prior = float(y_tr.mean())
    base_ll = float(log_loss(y_te, np.full(len(y_te), prior)))
    print(
        f"  selected pre-match win model: {best_name} "
        f"(val LL = {val_ll[best_name]:.4f}; test Acc = {pm['accuracy']:.4f}, LL = {pm['log_loss']:.4f})"
    )

    return pipe, {
        "selected": best_name,
        "selection_split": "temporal_validation",
        "split": "temporal_walk_forward",
        "val_log_loss_by_candidate": val_ll,
        **pm,
        "accuracy_ci95": pm["ci95"]["accuracy"],
        "baseline_log_loss": base_ll,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "base_rate": float(y_te.mean()),
    }


class BlendClassifier(BaseEstimator, ClassifierMixin):
    """Equal-weight probability average of fitted sub-models (e.g. logistic + boosted trees)."""

    def __init__(self, models=None):
        self.models = models

    def predict_proba(self, X):
        p1 = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def classes_(self):
        return np.array([0, 1])


STAGE_BINS = [0, 5, 10, 15, 18, 19, 20]
STAGE_LABELS = ["0-5", "5-10", "10-15", "15-18", "18-19", "19-20"]
BASELINE_FEATURES = ["runs_to_win", "balls_remaining", "wickets_in_hand", "runs_per_ball_needed"]


def _stage_breakdown(test_df: pd.DataFrame, p_col: str, y_col: str = "chasing_won") -> dict:
    out = {}
    stages = pd.cut(test_df["ball_no"] / 6.0, bins=STAGE_BINS, labels=STAGE_LABELS)
    for stage in STAGE_LABELS:
        d = test_df[stages == stage]
        if len(d) == 0:
            continue
        yhat = (d[p_col] >= 0.5).astype(int)
        entry = {
            "accuracy": float((yhat == d[y_col]).mean()),
            "roc_auc": float(roc_auc_score(d[y_col], d[p_col])) if d[y_col].nunique() > 1 else float("nan"),
            "brier": float(brier_score_loss(d[y_col], d[p_col])),
            "n_balls": int(len(d)),
        }
        out[stage] = entry
    return out


def train_live_winprob_model(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Live 2nd-innings win-probability classifier (temporal + group-aware).

    Candidates (logistic, boosted raw / isotonic / sigmoid, blend) compete on a temporal validation block;
    the winner is stored in ``metrics["model"]`` (currently plain logistic regression).

    * Boosting iterations are chosen on a temporal validation block (no random ball-level splits,
      so no ball from a validation match ever leaks into fitting).
    * Isotonic calibration uses match-grouped folds.
    * Reported against simple baselines, with match-clustered bootstrap 95% CIs.
    """
    live = build_live_dataset(matches, deliveries)
    live = live[live["ball_no"] >= 6].reset_index(drop=True)

    fit_m, val_m, test_m = temporal_three_way_split(live)
    train_m = fit_m | val_m
    train_ids = set(live.loc[train_m, "match_id"])
    test_ids = set(live.loc[test_m, "match_id"])

    X_all = live[LIVE_FEATURE_COLS].values
    y_all = live["chasing_won"].values
    X_tr, y_tr, groups_tr = X_all[train_m], y_all[train_m], live.loc[train_m, "match_id"].values
    X_te, y_te = X_all[test_m], y_all[test_m]
    groups_te = live.loc[test_m, "match_id"].values

    def _make(n_iter: int):
        return HistGradientBoostingClassifier(
            max_iter=n_iter, max_depth=5, learning_rate=0.04, l2_regularization=2.0,
            min_samples_leaf=50, early_stopping=False, random_state=42,
        )

    def _logit():
        return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=2000))])

    def _fit_candidate(kind: str, n_iter: int, X, y, groups):
        if kind == "logistic":
            return _logit().fit(X, y)
        if kind == "hgb_raw":
            return _make(n_iter).fit(X, y)
        if kind in ("hgb_isotonic", "hgb_sigmoid"):
            folds = list(GroupKFold(n_splits=max(2, min(5, len(np.unique(groups))))).split(X, y, groups=groups))
            cal = CalibratedClassifierCV(
                estimator=_make(n_iter), method=kind.split("_")[1], cv=folds
            )
            return cal.fit(X, y)
        if kind == "blend":
            return BlendClassifier([_logit().fit(X, y), _make(n_iter).fit(X, y)])
        raise ValueError(kind)

    n_iter = _select_n_iter(
        _make(400), X_all[fit_m], y_all[fit_m], X_all[val_m], y_all[val_m], regression=False
    )

    kinds = ["logistic", "hgb_raw", "hgb_isotonic", "hgb_sigmoid", "blend"]
    groups_all = live["match_id"].values
    val_ll: dict[str, float] = {}
    for kind in kinds:
        m_fit = _fit_candidate(kind, n_iter, X_all[fit_m], y_all[fit_m], groups_all[fit_m])
        pv = np.clip(m_fit.predict_proba(X_all[val_m])[:, 1], 1e-15, 1 - 1e-15)
        val_ll[kind] = float(log_loss(y_all[val_m], pv))
    best_kind = min(val_ll, key=val_ll.get)
    print(f"  live candidates (val log-loss): { {k: round(v, 4) for k, v in val_ll.items()} } -> {best_kind}")

    model = _fit_candidate(best_kind, n_iter, X_tr, y_tr, groups_tr)
    p_pred = model.predict_proba(X_te)[:, 1]

    # Report the alternatives on the test block too (transparency, not used for selection)
    candidate_test = {}
    for kind in kinds:
        mk = model if kind == best_kind else _fit_candidate(kind, n_iter, X_tr, y_tr, groups_tr)
        pk = mk.predict_proba(X_te)[:, 1]
        candidate_test[kind] = {
            "val_log_loss": val_ll[kind],
            "test_log_loss": float(log_loss(y_te, np.clip(pk, 1e-15, 1 - 1e-15))),
            "test_accuracy": float(accuracy_score(y_te, (pk >= 0.5).astype(int))),
        }
    raw_ll = candidate_test["hgb_raw"]["test_log_loss"]

    test_df = live.loc[test_m].copy()
    test_df["p_pred"] = p_pred

    # Baselines: (1) always back the base rate, (2) logistic on four obvious chase variables
    prior = float(y_tr.mean())
    bcols = [LIVE_FEATURE_COLS.index(c) for c in BASELINE_FEATURES]
    base_lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500))])
    base_lr.fit(X_tr[:, bcols], y_tr)
    test_df["p_lr"] = base_lr.predict_proba(X_te[:, bcols])[:, 1]
    test_df["p_const"] = prior

    baselines = {}
    for name, col, desc in [
        ("Base rate", "p_const", "Always predict the training chase-win rate"),
        ("Logistic (runs, balls, wickets, RPB)", "p_lr", "4-variable logistic regression on chase state"),
    ]:
        bm = _prob_metrics(y_te, test_df[col].values, groups=groups_te)
        bm["description"] = desc
        bm["accuracy_by_stage"] = _stage_breakdown(test_df, col)
        baselines[name] = bm

    metrics = _prob_metrics(y_te, p_pred, groups=groups_te)
    metrics.update({
        "model": best_kind,
        "split": "temporal_walk_forward",
        "selection_split": "temporal_validation",
        "n_iter_selected": int(n_iter),
        "candidates": candidate_test,
        "raw_log_loss": raw_ll,
        "n_train_balls": int(train_m.sum()),
        "n_test_balls": int(test_m.sum()),
        "n_train_matches": int(len(train_ids)),
        "n_test_matches": int(len(test_ids)),
        "base_rate": float(y_te.mean()),
        "baselines": baselines,
        "reliability": reliability_curve(y_te, p_pred),
    })
    metrics["accuracy_by_stage"] = _stage_breakdown(test_df, "p_pred")

    # CI for final-over accuracy (match-clustered)
    stages = pd.cut(test_df["ball_no"] / 6.0, bins=STAGE_BINS, labels=STAGE_LABELS)
    final = test_df[stages == "19-20"]
    if len(final):
        ci = cluster_bootstrap_ci(
            final["match_id"].values,
            {"accuracy": ((final["p_pred"] >= 0.5).astype(int) == final["chasing_won"]).astype(float).values},
        )
        metrics["accuracy_by_stage"]["19-20"]["accuracy_ci95"] = ci["accuracy"]
    return model, metrics


def train_first_innings_score_model(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Live 1st-innings projected total regressor with stage-wise residual std (from validation)."""
    ds = build_first_innings_live_dataset(matches, deliveries)
    ds = ds[ds["ball_no"] >= 6].reset_index(drop=True)

    fit_m, val_m, test_m = temporal_three_way_split(ds)
    train_m = fit_m | val_m
    X_all = ds[FIRST_INNINGS_LIVE_COLS].values
    y_all = ds["final_total"].values
    X_tr, y_tr, X_te, y_te = X_all[train_m], y_all[train_m], X_all[test_m], y_all[test_m]

    def _make(n_iter: int):
        return HistGradientBoostingRegressor(
            max_iter=n_iter, max_depth=5, learning_rate=0.04, l2_regularization=2.0,
            min_samples_leaf=40, early_stopping=False, random_state=42,
        )

    n_iter = _select_n_iter(
        _make(400), X_all[fit_m], y_all[fit_m], X_all[val_m], y_all[val_m], regression=True
    )

    # Stage-wise residual spread comes from the fit-only model on validation matches
    fit_only = _make(n_iter).fit(X_all[fit_m], y_all[fit_m])
    val_df = ds.loc[val_m].copy()
    val_df["resid"] = y_all[val_m] - fit_only.predict(X_all[val_m])
    bins = [0, 5, 10, 15, 20]
    labels = ["0-5", "5-10", "10-15", "15-20"]
    val_df["over_bucket"] = pd.cut(val_df["ball_no"] / 6.0, bins=bins, labels=labels)
    stage_std = {
        str(k): float(v)
        for k, v in val_df.groupby("over_bucket", observed=False)["resid"].std().dropna().items()
    }
    resid_std = float(val_df["resid"].std(ddof=1))

    model = _make(n_iter).fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    test_df = ds.loc[test_m].copy()
    test_df["over_bucket"] = pd.cut(test_df["ball_no"] / 6.0, bins=bins, labels=labels)
    sig = test_df["over_bucket"].astype(str).map(stage_std).fillna(resid_std).values
    pi_cov = float(np.mean(np.abs(y_te - y_pred) <= 1.282 * sig))

    lin = test_df["projected_linear_score"].values
    base_rmse = float(np.sqrt(mean_squared_error(y_te, lin)))
    ci = cluster_bootstrap_ci(test_df["match_id"].values, {"sq_err": (y_te - y_pred) ** 2})

    metrics = {
        "model": "HistGradientBoostingRegressor",
        "split": "temporal_walk_forward",
        "selection_split": "temporal_validation",
        "n_iter_selected": int(n_iter),
        "r2": float(r2_score(y_te, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred))),
        "rmse_ci95": [float(np.sqrt(ci["sq_err"][0])), float(np.sqrt(ci["sq_err"][1]))],
        "mae": float(mean_absolute_error(y_te, y_pred)),
        "baseline_name": "linear run-rate extrapolation",
        "baseline_rmse": base_rmse,
        "baseline_r2": float(r2_score(y_te, lin)),
        "pi80_coverage": pi_cov,
        "resid_std": resid_std,
        "stage_resid_std": stage_std,
        "n_train_matches": int(ds.loc[train_m, "match_id"].nunique()),
        "n_test_matches": int(ds.loc[test_m, "match_id"].nunique()),
    }
    return model, metrics


def find_dramatic_matches(matches, deliveries, innings, live_model, min_season: int, top_k: int = 6) -> list[dict]:
    """Rank held-out chases by the largest win-probability swing (used for 1-click demo replays)."""
    ctx = build_live_context_lookup(innings, matches, deliveries)
    cand = matches.dropna(subset=["winner", "season"])
    cand = cand[cand["season"] >= min_season]
    rows = []
    for mid in cand["id"].tolist():
        try:
            summary, _ = replay_match(int(mid), matches, deliveries, live_model, ctx)
        except ValueError:
            continue
        rows.append(summary)
    rows.sort(key=lambda r: r["max_swing"], reverse=True)
    out = []
    for r in rows[:top_k]:
        out.append({
            "match_id": r["match_id"],
            "label": f"{team_abbr(r['chasing_team'])} v {team_abbr(r['bowling_team'])} {r['season']} "
                     f"· {r['max_swing'] * 100:.0f}pp swing",
            "max_swing": r["max_swing"],
            "season": r["season"],
        })
    return out


def build_and_save_all(
    force_rebuild_data: bool = False,
    out_dir: Path = MODELS_DIR,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
):
    """End-to-end leakage-free training pipeline for all four models."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    load_kwargs = {"force_rebuild": force_rebuild_data}
    if raw_dir is not None:
        load_kwargs["raw_dir"] = Path(raw_dir)
    if processed_dir is not None:
        load_kwargs["processed_dir"] = Path(processed_dir)
    matches, deliveries, innings = load_processed_or_build(**load_kwargs)
    print(f"  {len(matches)} matches | {len(deliveries):,} deliveries | {len(innings)} innings rows")

    print("\nBuilding point-in-time (leakage-free) pre-match features...")
    feats = build_point_in_time_features(matches, innings)
    store = TeamVenueFeatureStore().fit(matches, innings)

    print("\nTraining pre-match score regression (1st innings, temporal split)...")
    score_model, score_metrics = train_score_model(feats)

    print("\nTraining pre-match win-probability classifier (temporal split)...")
    win_model, win_metrics = train_winprob_model(feats)

    print("\nTraining LIVE 2nd-innings win-probability classifier (best candidate on temporal validation)...")
    live_model, live_metrics = train_live_winprob_model(matches, deliveries)

    print("\nTraining LIVE 1st-innings projected score regressor...")
    inn1_model, inn1_metrics = train_first_innings_score_model(matches, deliveries)

    print("\nRanking held-out matches by win-probability swing (demo replays)...")
    first_test_season = int(pd.to_numeric(matches.sort_values("date")["season"]).iloc[int(0.8 * len(matches))])
    dramatic = find_dramatic_matches(matches, deliveries, innings, live_model, first_test_season)

    # Lazy imports: these modules import helpers from this one.
    from .experiments import evaluate_player_aware_live
    from .nextball import train_nextball_model
    from .players import ball_level_wpa, build_player_impact

    print("\nTraining next-ball outcome model (7 classes, temporal split)...")
    nb_artifact, nb_metrics, ratings = train_nextball_model(
        matches, deliveries, cluster_bootstrap_ci, temporal_three_way_split)

    print("\nExperiment: does knowing the batter/bowler improve the live win-probability model?")
    pa_live = evaluate_player_aware_live(matches, deliveries)
    print(f"  verdict: {pa_live['verdict']}")

    print("\nComputing ball-level WPA and player impact leaderboards...")
    wpa_df = ball_level_wpa(matches, deliveries, live_model)
    impact = build_player_impact(wpa_df, first_test_season)

    # Save all artifacts
    joblib.dump({"artifact": nb_artifact, "ratings": ratings}, out_dir / "nextball_model.joblib")
    impact.to_parquet(out_dir / "player_impact.parquet", index=False)
    joblib.dump(score_model, out_dir / "score_model.joblib")
    joblib.dump(win_model, out_dir / "winprob_model.joblib")
    joblib.dump(live_model, out_dir / "live_winprob_model.joblib")
    joblib.dump(inn1_model, out_dir / "first_innings_score_model.joblib")
    joblib.dump(store, out_dir / "feature_store.joblib")
    dates = pd.to_datetime(matches["date"], errors="coerce") if "date" in matches.columns else pd.Series(dtype="datetime64[ns]")
    metrics = {
        "score_model": score_metrics,
        "winprob_model": win_metrics,
        "live_winprob_model": live_metrics,
        "first_innings_score_model": inn1_metrics,
        "dramatic_matches": dramatic,
        "nextball_model": nb_metrics,
        "player_aware_live": pa_live,
        "meta": {
            "n_matches": int(len(matches)),
            "n_deliveries": int(len(deliveries)),
            "data_through": str(dates.max().date()) if dates.notna().any() else "",
            "first_season": int(matches["season"].min()),
            "last_season": int(matches["season"].max()),
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "sklearn_version": sklearn.__version__,
        },
    }
    joblib.dump(metrics, out_dir / "metrics.joblib")

    print()
    print("=" * 64)
    print("== FINAL METRICS (Temporal Walk-Forward, Zero Leakage) ==")
    print("=" * 64)
    print("Pre-match SCORE model (1st innings):")
    print(f"   R²       = {score_metrics['r2']:.4f} | RMSE = {score_metrics['rmse']:.2f} | MAE = {score_metrics['mae']:.2f} ({score_metrics['selected']})")
    print("Pre-match WIN-PROB model:")
    print(f"   Acc      = {win_metrics['accuracy']:.4f} | AUC = {win_metrics['roc_auc']:.4f} | LogLoss = {win_metrics['log_loss']:.4f} | Brier = {win_metrics['brier_score']:.4f} ({win_metrics['selected']})")
    print(f"LIVE 2nd-innings WIN-PROB model (selected: {live_metrics['model']}):")
    print(f"   Acc      = {live_metrics['accuracy']:.4f} | AUC = {live_metrics['roc_auc']:.4f} | LogLoss = {live_metrics['log_loss']:.4f} | Brier = {live_metrics['brier_score']:.4f} | ECE = {live_metrics['ece']:.4f}")
    for stage, vals in live_metrics["accuracy_by_stage"].items():
        print(f"     overs {stage:>5s}: acc = {vals['accuracy']:.3f}, AUC = {vals['roc_auc']:.3f}, Brier = {vals['brier']:.3f}, n={vals['n_balls']:,}")
    for bname, bm in live_metrics["baselines"].items():
        print(f"   baseline [{bname}]: Acc = {bm['accuracy']:.4f} | LogLoss = {bm['log_loss']:.4f} | Brier = {bm['brier_score']:.4f}")
    print(f"   raw (uncalibrated) LogLoss = {live_metrics['raw_log_loss']:.4f} | iters = {live_metrics['n_iter_selected']}")
    print("LIVE 1st-innings PROJECTED SCORE model:")
    print(f"   R²       = {inn1_metrics['r2']:.4f} | RMSE = {inn1_metrics['rmse']:.2f} | MAE = {inn1_metrics['mae']:.2f}")
    print(f"\nSaved to: {out_dir.resolve()}")

    return score_model, win_model, live_model, store, metrics


def load_all(models_dir: Path = MODELS_DIR):
    """Load the core artifacts (backwards-compatible 4-tuple)."""
    models_dir = Path(models_dir)
    return (
        joblib.load(models_dir / "score_model.joblib"),
        joblib.load(models_dir / "winprob_model.joblib"),
        joblib.load(models_dir / "live_winprob_model.joblib"),
        joblib.load(models_dir / "feature_store.joblib"),
    )


def load_nextball(models_dir: Path = MODELS_DIR):
    """Return (next-ball artifact dict, PlayerRatings)."""
    blob = joblib.load(Path(models_dir) / "nextball_model.joblib")
    return blob["artifact"], blob["ratings"]


def load_player_impact(models_dir: Path = MODELS_DIR) -> pd.DataFrame:
    return pd.read_parquet(Path(models_dir) / "player_impact.parquet")


def load_first_innings_model(models_dir: Path = MODELS_DIR):
    """Load the live 1st-innings projected score regressor."""
    return joblib.load(Path(models_dir) / "first_innings_score_model.joblib")
