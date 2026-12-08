"""
src.api
=======
FastAPI inference service for IPL Analytics.

Endpoints:
  GET  /health                     - Service health & loaded model metadata
  POST /v1/predict/live            - Live 2nd-innings win probability + Shapley drivers
  POST /v1/predict/first-innings   - Live 1st-innings projected score + 80% PI
  POST /v1/predict/prematch        - Pre-match score & win probability forecast
  GET  /v1/matches/{match_id}/replay - Ball-by-ball replay + Win Probability Added (WPA)

Run locally:
    uvicorn src.api:app --reload --port 8000
"""
from __future__ import annotations

from functools import lru_cache
import json
import logging
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from .data_loader import load_processed_or_build
from .live_features import (
    FIRST_INNINGS_LIVE_COLS,
    LIVE_FEATURE_COLS,
    compute_first_innings_state_features,
    compute_live_state_features,
)
from .models import load_all, load_first_innings_model
from .monitoring import compute_era_drift_report
from .replay import (
    build_live_context_lookup,
    explain_live_prediction,
    player_wpa_summary,
    replay_match,
    top_turning_points,
)

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("ipl_analytics.api")

app = FastAPI(
    title="IPL Analytics Inference API",
    version="2.1.0",
    description="Calibrated live win-probability, 1st-innings projection, pre-match forecasting, drift monitoring, and WPA match replay API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Attach X-Process-Time-Ms header and emit structured JSON latency logs."""
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info(
        json.dumps({
            "event": "http_request",
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": round(elapsed_ms, 2),
        })
    )
    return response


@lru_cache(maxsize=1)
def _artifacts():
    score_model, win_model, live_model, store = load_all(ROOT / "models")
    inn1_model = load_first_innings_model(ROOT / "models")
    metrics = joblib.load(ROOT / "models" / "metrics.joblib")
    matches, deliveries, innings = load_processed_or_build(
        raw_dir=ROOT / "data" / "raw",
        processed_dir=ROOT / "data" / "processed",
    )
    context = build_live_context_lookup(innings)
    return {
        "score_model": score_model,
        "win_model": win_model,
        "live_model": live_model,
        "inn1_model": inn1_model,
        "store": store,
        "metrics": metrics,
        "matches": matches,
        "deliveries": deliveries,
        "innings": innings,
        "context": context,
    }


class LiveChaseRequest(BaseModel):
    chasing_team: str
    bowling_team: str
    venue: str
    target: int = Field(..., ge=1, le=400)
    current_score: int = Field(..., ge=0, le=450)
    wickets_lost: int = Field(..., ge=0, le=10)
    legal_balls_done: int = Field(..., ge=0, le=120)
    include_drivers: bool = True


class FirstInningsRequest(BaseModel):
    batting_team: str
    bowling_team: str
    venue: str
    current_score: int = Field(..., ge=0, le=400)
    wickets_lost: int = Field(..., ge=0, le=10)
    legal_balls_done: int = Field(..., ge=1, le=120)
    runs_last_30_balls: Optional[float] = Field(None, ge=0, le=180)
    wickets_last_30_balls: int = Field(1, ge=0, le=10)


class PreMatchRequest(BaseModel):
    batting_team: str
    bowling_team: str
    venue: str


class ChaseState(BaseModel):
    runs_to_win: int
    balls_remaining: int
    wickets_in_hand: int
    current_run_rate: float
    required_run_rate: float


class Driver(BaseModel):
    feature: str
    key: str
    contribution: float


class Drivers(BaseModel):
    base_prob: float
    predicted_prob: float
    drivers: list[Driver]


class LiveResponse(BaseModel):
    chasing_team: str
    bowling_team: str
    venue: str
    p_chasing_win: float
    p_bowling_win: float
    chase_state: ChaseState
    drivers: Optional[Drivers] = None


class FirstInningsResponse(BaseModel):
    batting_team: str
    bowling_team: str
    venue: str
    projected_total: float
    pi_80_low: float
    pi_80_high: float
    pi_80_empirical_coverage: Optional[float] = None
    current_run_rate: float
    balls_remaining: int


class PreMatchResponse(BaseModel):
    batting_team: str
    bowling_team: str
    venue: str
    projected_innings_1: float
    innings_1_pi_80: list[float]
    projected_innings_2: float
    p_batting_team_win: float
    p_bowling_team_win: float


def _validate_names(art, *, teams: list[str], venue: str) -> None:
    """Reject unknown franchises/venues instead of silently falling back to league averages."""
    store = art["store"]
    bad_teams = [t for t in teams if t not in store.teams]
    if bad_teams:
        raise HTTPException(
            status_code=422,
            detail={"error": "unknown team", "got": bad_teams, "valid_teams": sorted(store.teams)},
        )
    if venue not in store.venues:
        raise HTTPException(
            status_code=422,
            detail={"error": "unknown venue", "got": venue, "valid_venues": sorted(store.venues)},
        )


@app.get("/v1/metadata")
def metadata():
    """Valid team / venue names and model provenance (data freshness, training time)."""
    art = _artifacts()
    return {
        "teams": sorted(art["store"].teams),
        "venues": sorted(art["store"].venues),
        "meta": art["metrics"].get("meta", {}),
    }


@app.get("/health")
def health():
    art = _artifacts()
    return {
        "status": "ok",
        "version": app.version,
        "models_loaded": [
            "score_model",
            "winprob_model",
            "live_winprob_model",
            "first_innings_score_model",
        ],
        "teams_count": len(art["store"].teams),
        "venues_count": len(art["store"].venues),
        "live_log_loss": round(art["metrics"]["live_winprob_model"]["log_loss"], 4),
        "live_brier": round(art["metrics"]["live_winprob_model"]["brier_score"], 4),
        "live_model": art["metrics"]["live_winprob_model"].get("model"),
        "data_through": art["metrics"].get("meta", {}).get("data_through"),
        "trained_at": art["metrics"].get("meta", {}).get("trained_at"),
    }


@app.post("/v1/predict/live", response_model=LiveResponse, response_model_exclude_none=True)
def predict_live(req: LiveChaseRequest):
    if req.chasing_team == req.bowling_team:
        raise HTTPException(status_code=422, detail="chasing_team and bowling_team must differ.")

    art = _artifacts()
    _validate_names(art, teams=[req.chasing_team, req.bowling_team], venue=req.venue)
    ctx = art["context"]
    g_mean = ctx["global_mean"]
    v_avg = float(ctx["venue_avg"].get(req.venue, g_mean))
    c_str = float(ctx["chasing_strength"].get(req.chasing_team, g_mean))
    b_str = float(ctx["bowling_strength"].get(req.bowling_team, g_mean))

    feats = compute_live_state_features(
        target=req.target,
        current_score=req.current_score,
        wickets_lost=req.wickets_lost,
        legal_balls_done=req.legal_balls_done,
        venue_avg=v_avg,
        chasing_team_strength=c_str,
        bowling_team_strength=b_str,
    )
    X = pd.DataFrame([feats])[LIVE_FEATURE_COLS].values
    p_chase = float(art["live_model"].predict_proba(X)[0, 1])

    resp = {
        "chasing_team": req.chasing_team,
        "bowling_team": req.bowling_team,
        "venue": req.venue,
        "p_chasing_win": round(p_chase, 4),
        "p_bowling_win": round(1.0 - p_chase, 4),
        "chase_state": {
            "runs_to_win": int(feats["runs_to_win"]),
            "balls_remaining": int(feats["balls_remaining"]),
            "wickets_in_hand": int(feats["wickets_in_hand"]),
            "current_run_rate": round(feats["current_run_rate"], 2),
            "required_run_rate": round(feats["required_run_rate"], 2),
        },
    }
    if req.include_drivers:
        resp["drivers"] = explain_live_prediction(
            art["live_model"],
            target=req.target,
            current_score=req.current_score,
            wickets_lost=req.wickets_lost,
            legal_balls_done=req.legal_balls_done,
            venue_avg=v_avg,
            chasing_team_strength=c_str,
            bowling_team_strength=b_str,
        )
    return resp


@app.post("/v1/predict/first-innings", response_model=FirstInningsResponse)
def predict_first_innings(req: FirstInningsRequest):
    if req.batting_team == req.bowling_team:
        raise HTTPException(status_code=422, detail="batting_team and bowling_team must differ.")

    art = _artifacts()
    _validate_names(art, teams=[req.batting_team, req.bowling_team], venue=req.venue)
    ctx = art["context"]
    g_mean = ctx["global_mean"]
    v_avg = float(ctx["venue_avg"].get(req.venue, g_mean))
    bat_str = float(ctx["chasing_strength"].get(req.batting_team, g_mean))
    bowl_str = float(ctx["bowling_strength"].get(req.bowling_team, g_mean))

    feats = compute_first_innings_state_features(
        current_score=req.current_score,
        wickets_lost=req.wickets_lost,
        legal_balls_done=req.legal_balls_done,
        runs_last_30_balls=req.runs_last_30_balls,
        wickets_last_30_balls=req.wickets_last_30_balls,
        venue_avg=v_avg,
        batting_team_strength=bat_str,
        bowling_team_strength=bowl_str,
    )
    X = pd.DataFrame([feats])[FIRST_INNINGS_LIVE_COLS].values
    proj = max(float(req.current_score), float(art["inn1_model"].predict(X)[0]))

    overs_done = req.legal_balls_done / 6.0
    stage_stds = art["metrics"]["first_innings_score_model"].get("stage_resid_std", {})
    bucket = "0-5" if overs_done <= 5 else "5-10" if overs_done <= 10 else "10-15" if overs_done <= 15 else "15-20"
    sigma = float(stage_stds.get(bucket, art["metrics"]["first_innings_score_model"]["resid_std"]))
    lo = max(float(req.current_score), proj - 1.282 * sigma)
    hi = proj + 1.282 * sigma

    return {
        "batting_team": req.batting_team,
        "bowling_team": req.bowling_team,
        "venue": req.venue,
        "projected_total": round(proj, 1),
        "pi_80_low": round(lo, 1),
        "pi_80_high": round(hi, 1),
        "pi_80_empirical_coverage": art["metrics"]["first_innings_score_model"].get("pi80_coverage"),
        "current_run_rate": round(feats["current_run_rate"], 2),
        "balls_remaining": int(feats["balls_remaining"]),
    }


@app.post("/v1/predict/prematch", response_model=PreMatchResponse)
def predict_prematch(req: PreMatchRequest):
    if req.batting_team == req.bowling_team:
        raise HTTPException(status_code=422, detail="batting_team and bowling_team must differ.")

    art = _artifacts()
    _validate_names(art, teams=[req.batting_team, req.bowling_team], venue=req.venue)
    store = art["store"]
    f1 = store.row(req.batting_team, req.bowling_team, req.venue)
    f2 = store.row(req.bowling_team, req.batting_team, req.venue)

    pred1 = float(art["score_model"].predict(f1.values)[0])
    pred2 = float(art["score_model"].predict(f2.values)[0])
    sigma = float(art["metrics"]["score_model"]["resid_std"])
    p_bat_win = float(art["win_model"].predict_proba(f1.values)[0, 1])

    return {
        "batting_team": req.batting_team,
        "bowling_team": req.bowling_team,
        "venue": req.venue,
        "projected_innings_1": round(pred1, 1),
        "innings_1_pi_80": [round(pred1 - 1.282 * sigma, 1), round(pred1 + 1.282 * sigma, 1)],
        "projected_innings_2": round(pred2, 1),
        "p_batting_team_win": round(p_bat_win, 4),
        "p_bowling_team_win": round(1.0 - p_bat_win, 4),
    }


@app.get("/v1/matches/{match_id}/replay")
def get_match_replay(match_id: int, top_n: int = Query(5, ge=1, le=50)):
    art = _artifacts()
    try:
        summary, df = replay_match(
            match_id,
            art["matches"],
            art["deliveries"],
            art["live_model"],
            art["context"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    turns = top_turning_points(df, n=top_n)
    bat_wpa, bowl_wpa = player_wpa_summary(df)
    return {
        "summary": summary,
        "turning_points": turns.to_dict(orient="records"),
        "top_batters_wpa": bat_wpa.head(5).to_dict(orient="records"),
        "top_bowlers_wpa": bowl_wpa.head(5).to_dict(orient="records"),
        "timeline": df[["over_label", "over_decimal", "cum_runs", "cum_wkts", "p_chase", "wpa"]].to_dict(orient="records"),
    }


@app.get("/v1/monitoring/drift")
def get_drift_report(split_season: int = 2023):
    """Return PSI and KS-test concept-drift telemetry across IPL eras."""
    art = _artifacts()
    return compute_era_drift_report(
        art["innings"],
        art["deliveries"],
        art["matches"],
        split_season=split_season,
    )
