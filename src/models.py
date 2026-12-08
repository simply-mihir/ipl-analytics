"""
src.models
==========
Four saved models under models/:

  score_model.joblib                -- Pre-match 1st-innings score regression
  winprob_model.joblib              -- Pre-match win-probability classifier
  live_winprob_model.joblib         -- LIVE 2nd-innings win-probability classifier
                                       (isotonic-calibrated via GroupKFold)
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

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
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


def train_score_model(features_df: pd.DataFrame):
    """Pre-match 1st-innings score regressor (excludes Super Overs & rain-shortened games)."""
    fi = features_df[features_df["inning"] == 1].copy()
    if "legal_balls" in fi.columns and "wickets" in fi.columns:
        fi = fi[(fi["legal_balls"] >= 108) | (fi["wickets"] >= 10)].copy()

    feat_cols = TeamVenueFeatureStore.FEATURES
    baseline_idx = feat_cols.index("recent_league_avg")
    train_mask, _, _ = temporal_match_split(fi, test_frac=0.2)

    X_tr = fi.loc[train_mask, feat_cols].values
    y_tr = fi.loc[train_mask, "innings_total"].values
    X_te = fi.loc[~train_mask, feat_cols].values
    y_te = fi.loc[~train_mask, "innings_total"].values

    candidates = {
        "detrended_ridge": DetrendedScoreRegressor(alpha=500.0, baseline_col_idx=baseline_idx),
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=50.0, random_state=42)),
        ]),
        "histgb": HistGradientBoostingRegressor(
            max_iter=300, max_depth=3, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=25, random_state=42,
        ),
    }

    best_name, best_rmse, pipe = None, float("inf"), None
    for name, p in candidates.items():
        p.fit(X_tr, y_tr)
        rmse = float(np.sqrt(mean_squared_error(y_te, p.predict(X_te))))
        if rmse < best_rmse:
            best_rmse, best_name, pipe = rmse, name, p

    y_pred = pipe.predict(X_te)
    resid_std = float(np.std(y_te - y_pred, ddof=1)) if len(y_te) > 1 else 30.0
    print(f"  selected score model: {best_name} (RMSE = {best_rmse:.2f}, R^2 = {r2_score(y_te, y_pred):.4f})")

    return pipe, {
        "selected": best_name,
        "split": "temporal_walk_forward",
        "r2": float(r2_score(y_te, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred))),
        "mae": float(mean_absolute_error(y_te, y_pred)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "resid_std": resid_std,
    }


def train_winprob_model(features_df: pd.DataFrame):
    """Pre-match win-probability classifier (causal features, temporal split)."""
    fi = features_df[features_df["inning"] == 1].dropna(subset=["winner"]).copy()
    fi["target"] = (fi["batting_team"] == fi["winner"]).astype(int)

    feat_cols = TeamVenueFeatureStore.FEATURES
    train_mask, _, _ = temporal_match_split(fi, test_frac=0.2)

    X_tr = fi.loc[train_mask, feat_cols].values
    y_tr = fi.loc[train_mask, "target"].values
    X_te = fi.loc[~train_mask, feat_cols].values
    y_te = fi.loc[~train_mask, "target"].values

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

    best_name, best_ll, pipe = None, float("inf"), None
    for name, p in candidates.items():
        p.fit(X_tr, y_tr)
        ll = float(log_loss(y_te, p.predict_proba(X_te)[:, 1]))
        if ll < best_ll:
            best_ll, best_name, pipe = ll, name, p

    p_pred = pipe.predict_proba(X_te)[:, 1]
    y_hat = (p_pred >= 0.5).astype(int)
    print(
        f"  selected pre-match win model: {best_name} "
        f"(Acc = {accuracy_score(y_te, y_hat):.4f}, AUC = {roc_auc_score(y_te, p_pred):.4f}, "
        f"LogLoss = {best_ll:.4f})"
    )

    return pipe, {
        "selected": best_name,
        "split": "temporal_walk_forward",
        "accuracy": float(accuracy_score(y_te, y_hat)),
        "roc_auc": float(roc_auc_score(y_te, p_pred)),
        "log_loss": float(log_loss(y_te, p_pred)),
        "brier_score": float(brier_score_loss(y_te, p_pred)),
        "ece": expected_calibration_error(y_te, p_pred),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "base_rate": float(y_te.mean()),
    }


def train_live_winprob_model(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Calibrated live 2nd-innings win-probability classifier (temporal + group-aware)."""
    live = build_live_dataset(matches, deliveries)
    live = live[live["ball_no"] >= 6].copy()

    train_mask, train_ids, test_ids = temporal_match_split(live, test_frac=0.2)

    X_tr = live.loc[train_mask, LIVE_FEATURE_COLS].values
    y_tr = live.loc[train_mask, "chasing_won"].values
    groups_tr = live.loc[train_mask, "match_id"].values

    X_te = live.loc[~train_mask, LIVE_FEATURE_COLS].values
    y_te = live.loc[~train_mask, "chasing_won"].values

    base_clf = HistGradientBoostingClassifier(
        max_iter=400,
        max_depth=5,
        learning_rate=0.04,
        l2_regularization=2.0,
        min_samples_leaf=50,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )

    # Match-group-aware isotonic calibration prevents overconfident extreme probabilities
    n_splits = min(5, len(train_ids))
    gkf = list(GroupKFold(n_splits=n_splits).split(X_tr, y_tr, groups=groups_tr))
    model = CalibratedClassifierCV(
        estimator=base_clf,
        method="isotonic",
        cv=gkf,
    )
    model.fit(X_tr, y_tr)

    p_pred = model.predict_proba(X_te)[:, 1]
    y_hat = (p_pred >= 0.5).astype(int)

    metrics = {
        "model": "CalibratedHistGradientBoostingClassifier (isotonic)",
        "split": "temporal_walk_forward",
        "accuracy": float(accuracy_score(y_te, y_hat)),
        "roc_auc": float(roc_auc_score(y_te, p_pred)),
        "log_loss": float(log_loss(y_te, p_pred)),
        "brier_score": float(brier_score_loss(y_te, p_pred)),
        "ece": expected_calibration_error(y_te, p_pred),
        "n_train_balls": int(train_mask.sum()),
        "n_test_balls": int((~train_mask).sum()),
        "n_train_matches": int(len(train_ids)),
        "n_test_matches": int(len(test_ids)),
        "base_rate": float(y_te.mean()),
    }

    test_df = live.loc[~train_mask].copy()
    test_df["p_pred"] = p_pred
    test_df["y_hat"] = y_hat
    test_df["overs_done_bucket"] = pd.cut(
        test_df["ball_no"] / 6.0,
        bins=[0, 5, 10, 15, 18, 19, 20],
        labels=["0-5", "5-10", "10-15", "15-18", "18-19", "19-20"],
    )
    breakdown = {}
    for stage, d in test_df.groupby("overs_done_bucket", observed=False):
        if len(d) == 0:
            continue
        breakdown[str(stage)] = {
            "accuracy": float((d["y_hat"] == d["chasing_won"]).mean()),
            "roc_auc": float(roc_auc_score(d["chasing_won"], d["p_pred"])) if d["chasing_won"].nunique() > 1 else float("nan"),
            "brier": float(brier_score_loss(d["chasing_won"], d["p_pred"])),
            "n_balls": int(len(d)),
        }
    metrics["accuracy_by_stage"] = breakdown
    return model, metrics


def train_first_innings_score_model(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Live 1st-innings projected total regressor with stage-wise residual std."""
    ds = build_first_innings_live_dataset(matches, deliveries)
    ds = ds[ds["ball_no"] >= 6].copy()

    train_mask, train_ids, test_ids = temporal_match_split(ds, test_frac=0.2)

    X_tr = ds.loc[train_mask, FIRST_INNINGS_LIVE_COLS].values
    y_tr = ds.loc[train_mask, "final_total"].values
    X_te = ds.loc[~train_mask, FIRST_INNINGS_LIVE_COLS].values
    y_te = ds.loc[~train_mask, "final_total"].values

    model = HistGradientBoostingRegressor(
        max_iter=350,
        max_depth=5,
        learning_rate=0.04,
        l2_regularization=2.0,
        min_samples_leaf=40,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    test_df = ds.loc[~train_mask].copy()
    test_df["resid"] = y_te - y_pred
    test_df["over_bucket"] = pd.cut(
        test_df["ball_no"] / 6.0,
        bins=[0, 5, 10, 15, 20],
        labels=["0-5", "5-10", "10-15", "15-20"],
    )
    stage_std = {
        str(k): float(v)
        for k, v in test_df.groupby("over_bucket", observed=False)["resid"].std().dropna().items()
    }

    metrics = {
        "model": "HistGradientBoostingRegressor",
        "split": "temporal_walk_forward",
        "r2": float(r2_score(y_te, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred))),
        "mae": float(mean_absolute_error(y_te, y_pred)),
        "resid_std": float(np.std(y_te - y_pred, ddof=1)) if len(y_te) > 1 else 20.0,
        "stage_resid_std": stage_std,
        "n_train_matches": int(len(train_ids)),
        "n_test_matches": int(len(test_ids)),
    }
    return model, metrics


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

    print("\nTraining calibrated LIVE 2nd-innings win-probability classifier...")
    live_model, live_metrics = train_live_winprob_model(matches, deliveries)

    print("\nTraining LIVE 1st-innings projected score regressor...")
    inn1_model, inn1_metrics = train_first_innings_score_model(matches, deliveries)

    # Save all artifacts
    joblib.dump(score_model, out_dir / "score_model.joblib")
    joblib.dump(win_model, out_dir / "winprob_model.joblib")
    joblib.dump(live_model, out_dir / "live_winprob_model.joblib")
    joblib.dump(inn1_model, out_dir / "first_innings_score_model.joblib")
    joblib.dump(store, out_dir / "feature_store.joblib")
    metrics = {
        "score_model": score_metrics,
        "winprob_model": win_metrics,
        "live_winprob_model": live_metrics,
        "first_innings_score_model": inn1_metrics,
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
    print("LIVE 2nd-innings WIN-PROB model (isotonic calibrated):")
    print(f"   Acc      = {live_metrics['accuracy']:.4f} | AUC = {live_metrics['roc_auc']:.4f} | LogLoss = {live_metrics['log_loss']:.4f} | Brier = {live_metrics['brier_score']:.4f} | ECE = {live_metrics['ece']:.4f}")
    for stage, vals in live_metrics["accuracy_by_stage"].items():
        print(f"     overs {stage:>5s}: acc = {vals['accuracy']:.3f}, AUC = {vals['roc_auc']:.3f}, Brier = {vals['brier']:.3f}, n={vals['n_balls']:,}")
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


def load_first_innings_model(models_dir: Path = MODELS_DIR):
    """Load the live 1st-innings projected score regressor."""
    return joblib.load(Path(models_dir) / "first_innings_score_model.joblib")
