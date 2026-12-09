"""
src.api
=======
FastAPI inference service for IPL Analytics.

Endpoints:
  GET  /health                     - Service health & loaded model metadata
  POST /v1/predict/live            - Live 2nd-innings win probability + Shapley drivers
  POST /v1/predict/first-innings   - Live 1st-innings projected score + 80% PI
  POST /v1/predict/prematch        - Pre-match score & win probability forecast
  POST /v1/predict/next-ball       - Next-delivery outcome probabilities (+ simulated next over)
  GET  /v1/players/impact          - Batter / bowler win-probability-added leaderboards
  GET  /v1/analytics/phases        - Powerplay / middle / death scoring by era
  GET  /v1/matches/{match_id}/replay - Ball-by-ball replay + Win Probability Added (WPA)
  GET  /v1/matches                 - Completed matches for a season (id, date, teams, venue); /v1/matches/demo = dramatic held-out chases
  GET  /v1/analytics/h2h           - Franchise head-to-head + venue scoring profile
  GET  /v1/analytics/matchup       - Batter vs bowler record with phase breakdown
  POST /v1/predict/live/projection - Win-probability path over the remaining overs under three scoring scenarios
  GET  /v1/model-card              - Headline hold-out metrics, baselines and stage accuracy

Run locally:
    uvicorn src.api:app --reload --port 8000
"""
from __future__ import annotations

from functools import lru_cache
import json
import logging
from pathlib import Path
import time
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from .data_loader import is_batter_ball, is_bowler_wicket, load_processed_or_build
from .live_features import (
    FIRST_INNINGS_LIVE_COLS,
    LIVE_FEATURE_COLS,
    compute_first_innings_state_features,
    compute_live_state_features,
)
from .models import load_all, load_first_innings_model, load_nextball, load_player_impact
from .nextball import CLASSES, predict_next_ball, simulate_over
from .phases import phase_drift, prepare_phase_frame, summarize_phases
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
    title="IPL Match Intelligence API",
    version="2.2.0",
    description=(
        "Zero-leakage IPL match intelligence API: live chase win probability with exact grouped "
        "Shapley drivers, what-if chase projections, 7-class next-ball & over Monte-Carlo, "
        "ball-by-ball WPA replay, player impact, phase analytics, and PSI/KS concept-drift monitoring."
    ),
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
    context = build_live_context_lookup(innings, matches, deliveries)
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


class NextBallRequest(BaseModel):
    batting_team: str
    bowling_team: str
    venue: str
    innings: Literal[1, 2] = 2
    legal_balls_done: int = Field(..., ge=0, le=119)
    current_score: int = Field(..., ge=0, le=450)
    wickets_lost: int = Field(..., ge=0, le=9)
    target: Optional[int] = Field(None, ge=1, le=400, description="Required for innings 2")
    runs_last_12_balls: Optional[float] = Field(None, ge=0, le=100, description="Defaults to current run rate x 2 overs")
    batter: Optional[str] = Field(None, description="Striker; unknown or omitted = league average")
    bowler: Optional[str] = Field(None, description="Bowler; unknown or omitted = league average")
    simulate_over: bool = True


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
    """Valid team / venue names, top players, and model provenance (data freshness, training time)."""
    art = _artifacts()
    top_batters: list[str] = []
    top_bowlers: list[str] = []
    try:
        _, ratings, _ = _extras()
        top_batters = ratings.top_players("bat", min_balls=150, n=200)
        top_bowlers = ratings.top_players("bowl", min_balls=150, n=200)
    except HTTPException:
        pass
    return {
        "teams": sorted(art["store"].teams),
        "venues": sorted(art["store"].venues),
        "top_batters": top_batters,
        "top_bowlers": top_bowlers,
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


@app.post("/v1/predict/live/projection")
def predict_live_projection(req: LiveChaseRequest):
    """Win probability at every remaining over boundary under three simple what-if scoring paths.

    The paths are illustrative, not forecasts: (1) score at exactly the required rate, (2) keep the current
    run rate, (3) keep the current run rate but lose a wicket every second over.
    """
    if req.chasing_team == req.bowling_team:
        raise HTTPException(status_code=422, detail="chasing_team and bowling_team must differ.")
    art = _artifacts()
    _validate_names(art, teams=[req.chasing_team, req.bowling_team], venue=req.venue)
    ctx = art["context"]
    g_mean = ctx["global_mean"]
    v_avg = float(ctx["venue_avg"].get(req.venue, g_mean))
    c_str = float(ctx["chasing_strength"].get(req.chasing_team, g_mean))
    b_str = float(ctx["bowling_strength"].get(req.bowling_team, g_mean))

    b0, s0, w0 = req.legal_balls_done, req.current_score, req.wickets_lost
    rem = 120 - b0
    need = max(req.target - s0, 0)
    cur_rate = (6.0 * s0 / b0) if b0 else 8.0  # runs per over; 8.0 is a neutral T20 pace before the first ball
    req_rate = 6.0 * need / rem if rem else 0.0
    steps = list(range(0, rem + 1, 6))
    if steps[-1] != rem:
        steps.append(rem)
    capped_req = min(req_rate, 36.0)
    req_label = (
        "Scores at the required rate"
        if req_rate <= 36.0
        else "Scores at max legal pace (36/over)"
    )
    scenarios = [
        (req_label, capped_req, 0),
        ("Keeps the current run rate", cur_rate, 0),
        ("Current run rate, wicket every 2 overs", cur_rate, 12),
    ]
    rows, meta = [], []
    for name, rate, wk_every in scenarios:
        for k in steps:
            runs = s0 + int(round(rate * k / 6.0))
            wk = min(10, w0 + (k // wk_every if wk_every else 0))
            meta.append((name, b0 + k, runs, wk))
            rows.append(compute_live_state_features(
                target=req.target, current_score=runs, wickets_lost=wk, legal_balls_done=b0 + k,
                venue_avg=v_avg, chasing_team_strength=c_str, bowling_team_strength=b_str))
    probs = art["live_model"].predict_proba(pd.DataFrame(rows)[LIVE_FEATURE_COLS].values)[:, 1]
    out: dict[str, list] = {name: [] for name, *_ in scenarios}
    for (name, balls, runs, wk), p in zip(meta, probs):
        p = 1.0 if runs >= req.target else (0.0 if wk >= 10 or (balls >= 120 and runs < req.target) else float(p))
        out[name].append({"balls": int(balls), "over": round(balls / 6.0, 2), "score": int(runs), "wickets": int(wk), "p_chasing_win": round(p, 4)})
    return {"scenarios": [{"name": n, "points": pts} for n, pts in out.items()], "required_rate": round(req_rate, 2), "current_rate": round(cur_rate, 2)}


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
        "timeline": df[["over_label", "over_decimal", "cum_runs", "cum_wkts", "p_chase", "wpa", "event"]].to_dict(orient="records"),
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


@lru_cache(maxsize=1)
def _extras():
    try:
        artifact, ratings = load_nextball(ROOT / "models")
        impact = load_player_impact(ROOT / "models")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Next-ball artifacts missing; run `make train`.") from exc
    return artifact, ratings, impact


@app.post("/v1/predict/next-ball")
def predict_next(req: NextBallRequest):
    """Probability of each outcome of the next legal delivery, plus a Monte-Carlo next over."""
    if req.batting_team == req.bowling_team:
        raise HTTPException(status_code=422, detail="batting_team and bowling_team must differ.")
    if req.innings == 2 and req.target is None:
        raise HTTPException(status_code=422, detail="target is required for innings 2.")
    art = _artifacts()
    _validate_names(art, teams=[req.batting_team, req.bowling_team], venue=req.venue)
    artifact, ratings, _ = _extras()
    ctx = art["context"]
    g = ctx["global_mean"]
    runs12 = req.runs_last_12_balls
    if runs12 is None:
        runs12 = 12.0 * req.current_score / max(req.legal_balls_done, 1) if req.legal_balls_done else 0.0
    state = dict(
        is_chase=req.innings == 2, over=req.legal_balls_done // 6, balls_done=req.legal_balls_done,
        wickets_lost=req.wickets_lost, score=req.current_score, runs_last_12=float(runs12), target=req.target,
        venue_avg=float(ctx["venue_avg"].get(req.venue, g)),
        bat_strength=float(ctx["chasing_strength"].get(req.batting_team, g)),
        bowl_strength=float(ctx["bowling_strength"].get(req.bowling_team, g)),
        batter=ratings.batter(req.batter) if req.batter else None,
        bowler=ratings.bowler(req.bowler) if req.bowler else None,
    )
    p = predict_next_ball(artifact, ratings=ratings, **state)
    out = {
        "probabilities": {c: round(float(v), 4) for c, v in zip(CLASSES, p)},
        "expected_runs": round(float(p @ artifact["runs_by_class"]), 3),
        "p_wicket": round(float(p[6]), 4),
        "p_boundary": round(float(p[4] + p[5]), 4),
        "batter_known": bool(req.batter and req.batter in ratings.batters.index),
        "bowler_known": bool(req.bowler and req.bowler in ratings.bowlers.index),
    }
    if req.simulate_over:
        sims = simulate_over(artifact, n_sims=1500, **state)
        r, w = sims["runs"], sims["wickets"]
        out["next_over"] = {
            "expected_runs": round(float(r.mean()), 2),
            "runs_p10": int(pd.Series(r).quantile(0.1)), "runs_p90": int(pd.Series(r).quantile(0.9)),
            "p_wicket": round(float((w >= 1).mean()), 3), "p_15_plus": round(float((r >= 15).mean()), 3),
        }
    return out


@app.get("/v1/players/impact")
def players_impact(
    role: Literal["bat", "bowl"] = "bat",
    season: Optional[int] = Query(None, ge=2008, le=2100, description="Omit for all seasons"),
    heldout_only: bool = False,
    min_balls: int = Query(120, ge=0, le=5000),
    limit: int = Query(20, ge=1, le=100),
):
    """Leaderboard of total win probability added (WPA) in chases; fractions, not percent."""
    _, _, impact = _extras()
    d = impact[impact["role"] == role]
    if heldout_only:
        d = d[d["heldout"]]
    if season is not None:
        d = d[d["season"] == season]
    agg = d.groupby("player", as_index=False).agg(
        team=("team", "last"), matches=("matches", "sum"), balls=("balls", "sum"),
        runs=("runs", "sum"), wickets=("wickets", "sum"), total_wpa=("total_wpa", "sum"))
    agg = agg[agg["balls"] >= min_balls].sort_values("total_wpa", ascending=False).head(limit)
    agg["wpa_per_100_balls"] = 100.0 * agg["total_wpa"] / agg["balls"].clip(lower=1)
    return {"role": role, "season": season, "heldout_only": heldout_only,
            "players": agg.round(4).to_dict(orient="records")}


@app.get("/v1/matches/demo")
def demo_matches():
    """The most dramatic held-out chases (ranked at training time) for one-click replays."""
    return {"matches": _artifacts()["metrics"].get("dramatic_matches", [])}


@app.get("/v1/matches")
def list_matches(season: int = Query(..., ge=2007, le=2100)):
    """Completed matches in a season, newest first (for the replay picker)."""
    m = _artifacts()["matches"].dropna(subset=["winner", "season"])
    m = m[m["season"].astype(int) == season].sort_values(["date", "id"], ascending=False)
    rows = [{"match_id": int(r["id"]), "date": str(r["date"])[:10], "team1": r["team1"], "team2": r["team2"], "venue": r["venue"]}
            for _, r in m.iterrows()]
    seasons = sorted(_artifacts()["matches"]["season"].dropna().astype(int).unique().tolist(), reverse=True)
    return {"season": season, "seasons": seasons, "matches": rows}


@app.get("/v1/analytics/h2h")
def head_to_head(team_a: str, team_b: str, venue: str):
    """Head-to-head record between two franchises plus the venue's first-innings scoring profile."""
    art = _artifacts()
    _validate_names(art, teams=[team_a, team_b], venue=venue)
    m = art["matches"]
    h = m[((m["team1"] == team_a) & (m["team2"] == team_b)) | ((m["team1"] == team_b) & (m["team2"] == team_a))]
    h = h[h["winner"].isin([team_a, team_b])]
    ties = int((h["result_type"].fillna("") == "tie").sum()) if "result_type" in h.columns else 0
    out = {"team_a": team_a, "team_b": team_b, "matches": int(len(h)),
           "wins_a": int((h["winner"] == team_a).sum()), "wins_b": int((h["winner"] == team_b).sum()),
           "ties": ties}
    v = art["innings"]
    v = v[(v["venue"] == venue) & (v["inning"] == 1)]["innings_total"]
    out["venue"] = {"name": venue, "matches": int(len(v)),
                    "mean": round(float(v.mean()), 1) if len(v) else None,
                    "std": round(float(v.std()), 1) if len(v) > 1 else None}
    if len(v):
        counts, edges = pd.cut(v, bins=12, retbins=True)
        vc = counts.value_counts(sort=False)
        out["venue"]["histogram"] = [{"lo": round(float(e0), 0), "hi": round(float(e1), 0), "n": int(n)}
                                     for e0, e1, n in zip(edges[:-1], edges[1:], vc.values)]
    return out


@app.get("/v1/analytics/matchup")
def matchup(batter: str, bowler: str):
    """Batter-vs-bowler record over regular IPL innings, with a powerplay/middle/death split."""
    d = _artifacts()["deliveries"]
    mu = d[d["inning"].isin([1, 2]) & (d["batsman"] == batter) & (d["bowler"] == bowler)].copy()
    if mu.empty:
        raise HTTPException(status_code=404, detail=f"No deliveries found for {batter} against {bowler}.")
    mu["_wkt"] = (is_bowler_wicket(mu) & (mu["player_dismissed"] == mu["batsman"])).astype(int)
    faced = is_batter_ball(mu)
    balls = int(faced.sum())
    runs = int(mu["batsman_runs"].sum())
    wk = int(mu["_wkt"].sum())
    dots = int((faced & (mu["batsman_runs"] == 0) & (mu["extra_runs"] == 0)).sum())
    mu["phase"] = pd.cut(mu["over"], bins=[-1, 5, 14, 25], labels=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"])
    mu["_faced"] = faced.astype(int)
    ph = mu.groupby("phase", observed=False).agg(balls=("_faced", "sum"), runs=("batsman_runs", "sum"), wkts=("_wkt", "sum")).reset_index()
    ph["sr"] = (100.0 * ph["runs"] / ph["balls"].where(ph["balls"] > 0)).fillna(0.0).round(1)
    ph["phase"] = ph["phase"].astype(str)
    return {"batter": batter, "bowler": bowler, "balls": balls, "runs": runs, "dismissals": wk,
            "strike_rate": round(100.0 * runs / max(balls, 1), 1),
            "boundaries": int(mu["batsman_runs"].isin([4, 6]).sum()),
            "dot_pct": round(100.0 * dots / max(balls, 1), 1),
            "phases": ph.to_dict(orient="records")}


@app.get("/v1/model-card")
def model_card():
    """Headline hold-out metrics for the live model, baselines and per-stage accuracy."""
    m = _artifacts()["metrics"]
    lm = m["live_winprob_model"]
    stages = lm.get("accuracy_by_stage") or {}
    return {
        "live": {k: lm.get(k) for k in ("accuracy", "roc_auc", "log_loss", "brier_score", "ece", "n_test_matches", "n_test_balls", "ci95", "baselines")},
        "stages": stages,
        "first_innings": {k: m["first_innings_score_model"].get(k) for k in ("rmse", "rmse_ci95", "r2", "baseline_name", "baseline_rmse")},
        "pre_match": {
            "win": {k: m.get("winprob_model", {}).get(k) for k in ("accuracy", "accuracy_ci95", "base_rate", "log_loss", "baseline_log_loss", "n_test")},
            "score": {k: m.get("score_model", {}).get(k) for k in ("selected", "rmse", "rmse_ci95", "baseline_name", "baseline_rmse")},
        },
        "nextball": {
            "test": {k: {"log_loss": v.get("log_loss"), "accuracy": v.get("accuracy")} for k, v in m.get("nextball_model", {}).get("test", {}).items()},
            "paired_vs_phase": m.get("nextball_model", {}).get("paired_vs_phase"),
            "n_test": m.get("nextball_model", {}).get("n_test"),
        },
        "player_aware_live": {
            "verdict": m.get("player_aware_live", {}).get("verdict"),
            "paired_vs_shipped": {k: v.get("paired_vs_shipped") for k, v in m.get("player_aware_live", {}).get("candidates", {}).items() if v.get("paired_vs_shipped")},
        },
        "meta": {k: m.get("meta", {}).get(k) for k in ("n_matches", "n_deliveries", "data_through", "first_season", "last_season")},
    }


@lru_cache(maxsize=1)
def _phase_frame():
    art = _artifacts()
    return prepare_phase_frame(art["matches"], art["deliveries"])


@app.get("/v1/analytics/phases")
def phases(split_season: int = 2023):
    """Runs/over, wickets/over, boundary% by phase and era, plus per-phase drift (PSI)."""
    f = _phase_frame()
    f = f.assign(era=(f["season"] >= split_season).map({True: f">= {split_season}", False: f"< {split_season}"}))
    table = summarize_phases(f, ["era"]).round(3)
    table["phase"] = table["phase"].astype(str)
    return {"by_phase": table[["era", "phase", "runs_per_over", "wickets_per_over", "boundary_pct", "dot_pct"]].to_dict(orient="records"),
            "drift": phase_drift(f, split_season).round(4).to_dict(orient="records")}
