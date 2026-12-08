# IPL Match Intelligence — Live Win Probability, WPA Replay & Forecasting

[![CI](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Web app](https://img.shields.io/badge/Web%20app-GitHub%20Pages-0ea5e9.svg)](https://simply-mihir.github.io/ipl-analytics/)
[![Live Dashboard](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B.svg)](https://ipl-analytics-20.streamlit.app/)
[![API smoke test](https://github.com/simply-mihir/ipl-analytics/actions/workflows/api-smoke-test.yml/badge.svg)](https://github.com/simply-mihir/ipl-analytics/actions/workflows/api-smoke-test.yml)
[![Live API](https://img.shields.io/badge/API-Hugging%20Face-FFD21E.svg)](https://simply-mihir-ipl-analytics-api.hf.space/docs)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live ball-by-ball win probability for IPL run chases, a replay engine that scores every delivery by win-probability added (WPA), and a drift monitor for the 2023 Impact Player scoring jump.** Built on 1,193 matches and 283,678 deliveries (2008–2026), evaluated with a strictly chronological hold-out and reported against simple baselines with confidence intervals.

### Web app walkthrough (GitHub Pages frontend)

![Web app demo: team theming, live chase what-if, replay, player impact, phases, matchups, pre-match, model card and the legend](reports/figures/demo_web_app.gif)

All 8 tabs of the [web app](https://simply-mihir.github.io/ipl-analytics/), recorded on the live site: the page re-colours for the chosen IPL team, the Live chart and result react to the sliders (including a finished chase), then Replay with auto-play, Next Ball, Player Impact, Phases, Matchups, Pre-Match, Model Card and the legend. Full-resolution video: [`docs/web_app_walkthrough.webm`](docs/web_app_walkthrough.webm) (48 s).

### Streamlit dashboard walkthrough

![Streamlit dashboard demo: live chase, replay, next ball, player impact, phases, matchups, pre-match and model card](reports/figures/demo_streamlit.gif)

The [Streamlit dashboard](https://ipl-analytics-20.streamlit.app/), recorded on the hosted app, one tab after another. Full-resolution video: [`docs/streamlit_walkthrough.webm`](docs/streamlit_walkthrough.webm) (29 s).

### Original dashboard demo

![Dashboard demo: live chase, then a ball-by-ball replay of KKR v GT 2023](reports/figures/demo_dashboard.gif)

**Try it:** [Web app](https://simply-mihir.github.io/ipl-analytics/) (lightweight frontend on the API) · [Live dashboard](https://ipl-analytics-20.streamlit.app/) · [Live API docs](https://simply-mihir-ipl-analytics-api.hf.space/docs) (free Hugging Face Space, may take about a minute to wake) · [Demo video (under 3 min, captioned)](docs/demo_walkthrough.mp4) · [Web app video](docs/web_app_walkthrough.webm) · [Streamlit video](docs/streamlit_walkthrough.webm) · [narration script](docs/DEMO_SCRIPT.md) · [Model card](docs/MODEL_CARD.md)

### Try the API in one line

```bash
curl -s -X POST https://simply-mihir-ipl-analytics-api.hf.space/v1/predict/live \
  -H 'content-type: application/json' \
  -d '{"chasing_team":"Mumbai Indians","bowling_team":"Chennai Super Kings","venue":"Wankhede Stadium",
       "target":186,"current_score":134,"wickets_lost":3,"legal_balls_done":84}'
```

Returns the chasing side's win probability (about 0.83 here: 52 needed off 36 balls with 7 wickets in hand), the chase state, and the Shapley drivers behind the number. Unknown teams or venues get an HTTP 422 listing the valid names. Run it locally with `uvicorn src.api:app --port 8000`.

## Headline results (2023+ hold-out, 237 matches, 26,212 chase states)

| Task | Result | Beats the obvious baseline? |
|---|---|---|
| **Live chase win probability** | Acc **79.9%** (95% CI 76.4–83.5), log-loss **0.418**, Brier 0.136, ECE 0.013 | Yes, modestly: a 4-variable logistic gets 79.3% / 0.441 |
| Final-over accuracy | **93.4%** (CI 89.9–96.3) | Largely arithmetic: late states are nearly decided by runs and balls left |
| **Live 1st-innings projection** | RMSE **24.9** runs (CI 22.8–26.8), R² 0.49 | Yes: run-rate extrapolation RMSE is 32.6 |
| **Next-ball outcome** (7 classes) | Log-loss **1.482** (1.473-1.491) vs 1.506 for "frequencies by over", 1.536 for league average | Yes, by a small but significant margin (paired gain 0.024 nats, CI 0.021-0.027); one delivery is mostly luck |
| Pre-match 1st-innings score | RMSE 35.7 (rolling league par) | No learned model beat the par benchmark on validation |
| Pre-match win probability | 50.2% (CI 43.9–56.1), base rate 49.4% | No signal from franchise + venue alone |

CIs are match-clustered bootstrap intervals. The full story, including what did **not** work, is in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

**Negative result worth knowing:** adding batter and bowler identities (causal career ratings) to the live win-probability model gave no reliable gain (paired log-loss difference -0.001, 95% CI -0.005 to +0.002), so the simpler chase-state logistic regression stays. Details in the [model card](docs/MODEL_CARD.md).

### What I learned the hard way
1. **Random splits and global Elo/H2H features inflated pre-match accuracy to ~67%.** Point-in-time features plus a chronological split show the true level is ~50%.
2. **My first live model "needed" isotonic calibration (log-loss 0.830 → 0.515). That was an artefact.** Early stopping used a random ball-level validation split, so balls from the same match sat on both sides and the booster overfit. After switching to a temporal validation block, the raw booster scores 0.446 and calibration does not help. A plain logistic regression won on validation (0.412) and on the hold-out (0.418), so that is what ships. The model went from a 9.6 MB boosted ensemble to a 2 KB logistic regression with better log-loss.
3. **Model selection happens on a validation block, never on the test set.** The 2023+ block is touched once, for reporting.

## Screenshots

| Live in-match | Replay & WPA |
|---|---|
| ![Live tab](reports/figures/hero_dashboard_preview.png) | ![Replay tab](reports/figures/dashboard_replay.png) |
| **Next ball & over** | **Player impact** |
| ![Next ball tab](reports/figures/dashboard_next_ball.png) | ![Player impact tab](reports/figures/dashboard_player_impact.png) |
| **Phase analytics** | **Model card** (with the negative result) |
| ![Phases tab](reports/figures/dashboard_phases.png) | ![Model card tab](reports/figures/dashboard_model_card.png) |

## Two front ends, one API

| | Streamlit dashboard | Web app (`web/`) |
|---|---|---|
| Purpose | Deep analysis: 8 tabs, replay, player impact, phases, model card | Fast, shareable demo with all 8 tabs (live chase, replay, next ball, player impact, phases, matchups, pre-match, model card) and shareable links |
| Stack | Python, Streamlit, Plotly | Plain HTML, CSS and JavaScript, no build step |
| Data | Loads models in-process | Calls the hosted FastAPI service over HTTPS (CORS enabled) |
| Hosting | Streamlit Cloud | GitHub Pages, deployed by `deploy-web.yml` |

The web app is themed to the IPL team you pick (the whole page re-colours), spells out cricket and statistics terms with a built-in legend (hover or tap any underlined term), and its **Share report** button copies a link to the exact view: tab, team, match situation and the selections on the Replay, Matchups, Pre-Match, Player Impact and Phases tabs. Headline numbers (match counts, hold-out sizes, model metrics) are read from `/v1/model-card`, so they stay current after the weekly retrain. It handles the free API host's cold start (it polls `/health` and shows a "waking up" status), cancels stale requests while you drag sliders, and works at phone width. Run it locally with `make web` and open http://localhost:8700 (add `?api=http://localhost:8000` to use a local API).

## Features

- **Live tab:** pick a chase situation (or a one-click scenario) and get win probability, exact grouped Shapley drivers, a what-if panel for the next ball and next over, and a chart of win probability over the remaining overs under three scoring paths (required rate, current rate, current rate losing a wicket every two overs; illustrative, not forecasts). Finished chases show the result (won by N wickets, lost by N runs, tie).
- **Next Ball tab:** probabilities of dot / 1 / 2 / 3+ / four / six / wicket for the next delivery, optionally for a chosen batter and bowler, plus 2,000 simulated next overs (expected runs, wicket chance, 15+ runs).
- **Player Impact tab:** batter and bowler leaderboards by win probability added (WPA) over every chase, filterable by season and held-out era, with a volume-vs-rate scatter and season-by-season career view.
- **Phases tab:** powerplay / middle / death scoring by era, over-by-over shape, a team-by-phase heatmap, and where the 2023 drift came from (death overs barely moved).
- **Replay tab:** scrub or auto-play any historical chase; every delivery gets a win-probability delta, with top turning points and WPA leaderboards for batters and bowlers. Demo matches are the most dramatic *held-out* chases, ranked at training time. Replays use point-in-time context (only matches played before the one being replayed), the same as the live model was trained on.
- **Matchups tab:** franchise head-to-head with the venue's first-innings scoring profile, and any batter-vs-bowler record with a phase breakdown.
- **Pre-Match tab:** the league-par first-innings benchmark (the same for every team and venue, because no learned model beat it), the venue's historical average, head-to-head record, and a weak win-probability prior.
- **Model Card tab:** model vs baselines with CIs, reliability curve, accuracy by chase stage, the PSI/KS drift audit, and data provenance.
- **Monitoring log:** a scheduled job appends a drift snapshot to [`reports/drift_history.csv`](reports/drift_history.csv) after every data sync; the Model Card tab shows it.
- **FastAPI service:** `/v1/predict/next-ball`, `/v1/players/impact`, `/v1/analytics/phases`, `/v1/analytics/h2h`, `/v1/analytics/matchup`, `/v1/matches` (+ `/demo`, `/{id}/replay`), `/v1/model-card` (these power every tab of the web app) plus the live (and `/v1/predict/live/projection`, the what-if win-probability paths on the Live tab), first-innings and pre-match endpoints; typed responses, unknown teams/venues rejected with HTTP 422 plus the valid names, `GET /v1/metadata`, latency header on every response.

## Architecture

### 1. System overview

Three public surfaces sit on one set of trained artifacts and one feature library. Nothing outside the repository is required at run time except the free hosting each surface uses.

```mermaid
flowchart TB
    subgraph Data["Data (offline)"]
        CS["Cricsheet IPL archive<br/>ball-by-ball, weekly"] --> SYNC["scripts/sync_cricsheet.py"]
        SYNC --> RAW["data/raw/IPL.csv"]
        RAW --> LOAD["src/data_loader.py<br/>canonical matches / deliveries / innings"]
        LOAD --> PQ[("data/processed/*.parquet")]
    end
    subgraph Train["Training (offline, about 90 s)"]
        PQ --> FEAT["Point-in-time features<br/>features.py · live_features.py · players.py"]
        FEAT --> FIT["Chronological fit / validation / test<br/>models.py · nextball.py · experiments.py"]
        FIT --> ART[("models/*.joblib<br/>metrics.joblib · player_impact.parquet<br/>about 1.5 MB total")]
    end
    subgraph Serve["Serving"]
        ART --> API["FastAPI service<br/>src/api.py"]
        ART --> ST["Streamlit dashboard<br/>app/streamlit_app.py · dashboard_tabs.py"]
        PQ --> API
        PQ --> ST
    end
    API -->|"HTTPS + CORS"| WEB["Static web app<br/>web/ on GitHub Pages"]
    API --> HF["Hugging Face Space"]
    ST --> SC["Streamlit Community Cloud"]
    ART --> MON["Drift monitor<br/>monitoring.py · drift_snapshot.py"]
    MON --> LOG[("reports/drift_history.csv")]
```

| Surface | What it is | Where it runs | Data source |
|---|---|---|---|
| **Web app** (`web/`) | Static HTML, CSS and JavaScript, no build step, 8 tabs | GitHub Pages (deployed by `deploy-web.yml`) | Calls the hosted API over HTTPS |
| **API** (`src/api.py`) | FastAPI service, typed request and response models, OpenAPI docs at `/docs` | Hugging Face Space (free tier, sleeps when idle) | Loads models and parquet files into memory once |
| **Dashboard** (`app/streamlit_app.py`) | Streamlit app, 8 tabs, Plotly charts | Streamlit Community Cloud | Loads the same models in-process, no API call |

### 2. Data and training pipeline

1. **Ingest.** `scripts/sync_cricsheet.py` downloads the latest Cricsheet archive into `data/raw/`. `src/data_loader.py` is the only place that reads raw files. It accepts either one combined `IPL.csv` or the legacy `matches.csv` + `deliveries.csv`, and always returns three frames with the same schema: `matches` (one row per match), `deliveries` (one row per ball) and `innings` (one row per innings total). Cleaned copies are cached as parquet in `data/processed/`.
2. **Features, strictly point-in-time.** For every match, venue and team scoring averages use only matches played earlier, shrunk towards the league mean so a thin history cannot dominate. Player ratings (strike rate, dismissal rate, economy, wicket rate) follow the same rule, so a debutant starts at the league average. Tests mutate a late match and assert that every earlier feature row is bit-identical.
3. **Split.** Chronological by match: the latest 20% of matches (2023 onward, 237 matches) are the test block, the 15% before them form a validation block, and everything earlier is the fit block. Models are selected on validation, reported once on test, then refit on fit plus validation.
4. **Models.** Six artifacts, each reported against a naive baseline with match-clustered bootstrap 95% confidence intervals:

   | Artifact | Task | Shipped model | Why that one |
   |---|---|---|---|
   | `live_winprob_model.joblib` | Chasing side's win probability after every ball (21 chase-state features) | Logistic regression (2 KB) | Won on temporal validation against boosted, calibrated and blended candidates |
   | `first_innings_score_model.joblib` | Projected final score during the first innings | HistGradientBoostingRegressor | Beats run-rate extrapolation (average error 24.9 vs 32.6 runs) |
   | `score_model.joblib` | Pre-match first-innings score | Rolling 40-match league par | No learned model beat par by the required 1% on validation |
   | `winprob_model.joblib` | Pre-match win probability | Logistic regression | Kept as a weak prior; reported as no real signal (50.2% accuracy) |
   | `nextball_model.joblib` | Next-delivery outcome, 7 classes (dot, 1, 2, 3+, four, six, wicket) | Gradient-boosted classifier on match state plus causal batter and bowler ratings | Small but real gain over a by-over baseline (paired CI excludes zero) |
   | `feature_store.joblib` | Latest team and venue context for serving | Lookup tables | Lets the API build features for a live state without the raw data |

   Two further files are produced alongside: `player_impact.parquet` (win probability added for every batter and bowler over every chase) and `metrics.joblib` (every metric, confidence interval, baseline, calibration curve and demo-match list shown in the UIs).
5. **Selection rule.** A learned model ships only if it beats a no-learning benchmark on validation. The player-aware live model was run as an experiment and not shipped, because its paired confidence interval against the simpler model includes zero ([`docs/DECISIONS.md`](docs/DECISIONS.md)).

### 3. Shared feature library (no training-serving skew)

`src/live_features.py` holds `compute_live_state_features` and `compute_first_innings_state_features`. Training, the API, the Streamlit dashboard and the replay engine all call these same functions, so a number shown in any surface is computed the same way it was trained. Parity is covered by tests.

| Module | Responsibility |
|---|---|
| `data_loader.py` | Read and clean raw data, canonical schema, parquet cache |
| `features.py` | Point-in-time pre-match features, Elo history, `TeamVenueFeatureStore` |
| `live_features.py` | Chase-state and first-innings features, causal venue and team context |
| `players.py` | Causal shrunk player ratings, ball-level WPA, player impact table |
| `nextball.py` | Next-ball classifier, single-ball prediction, 2,000-path Monte-Carlo over the next six balls (stops at the target, all out or ball 120) |
| `replay.py` | Ball-by-ball replay with WPA, exact grouped Shapley drivers, point-in-time context lookup |
| `phases.py` | Powerplay / middle / death scoring by era and phase drift |
| `monitoring.py` | Population Stability Index and KS drift report for the 2023 Impact Player era |
| `models.py` | Training orchestration, selection, bootstrap CIs, artifact save and load |
| `experiments.py` | Experiments that are reported but not shipped (player-aware live model) |
| `api.py` | FastAPI app, request and response models, validation, latency middleware |
| `dashboard_tabs.py` | Streamlit renderers for Next Ball, Player Impact, Phases and Model Card |
| `branding.py` | Team colours and short names shared by the surfaces |

### 4. API service

`src/api.py` loads every artifact once into an `lru_cache`d dictionary at first use (models, parquet frames, the context lookup, point-in-time replay context) and serves requests from memory. Typical latency is 5 to 10 ms per prediction; every response carries an `X-Process-Time-Ms` header and a structured JSON log line. CORS is open so the static web app can call it from another origin. Unknown teams or venues return HTTP 422 with the valid names instead of silently falling back to league averages.

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /v1/metadata` | Liveness, versions, valid teams and venues, data freshness |
| `POST /v1/predict/live` | Chase win probability with optional exact grouped Shapley drivers |
| `POST /v1/predict/live/projection` | Win probability at each remaining over under three illustrative scoring paths |
| `POST /v1/predict/first-innings` | Projected first-innings score with an 80% interval |
| `POST /v1/predict/prematch` | League-par score benchmark and a weak win-probability prior |
| `POST /v1/predict/next-ball` | Seven-class next-ball probabilities, optional batter and bowler, optional next-over simulation |
| `GET /v1/matches`, `/v1/matches/demo`, `/v1/matches/{id}/replay` | Match picker, demo chases, ball-by-ball replay with WPA and turning points |
| `GET /v1/players/impact` | Batter and bowler WPA leaderboards by season and era |
| `GET /v1/analytics/phases`, `/h2h`, `/matchup` | Phase scoring and drift, franchise head-to-head with venue profile, batter-vs-bowler record |
| `GET /v1/monitoring/drift` | Era drift report (PSI and KS per metric) |
| `GET /v1/model-card` | Hold-out metrics, baselines, stage accuracy and dataset facts used by the web app |

A prediction request flows as: validate names, look up venue and team context, build features with the shared library, call the in-memory model, optionally compute Shapley drivers, return a typed response.

```mermaid
sequenceDiagram
    participant U as Browser (web app)
    participant A as FastAPI (Hugging Face)
    participant M as In-memory artifacts
    U->>A: GET /health (polled while the free Space wakes)
    A-->>U: status ok
    U->>A: POST /v1/predict/live, /predict/next-ball, /predict/live/projection
    A->>A: validate teams and venue (422 if unknown)
    A->>M: context lookup, shared feature functions
    M-->>A: probabilities, Shapley drivers, paths
    A-->>U: typed JSON + X-Process-Time-Ms
    U->>U: abort stale requests, redraw cards and charts
```

### 5. Frontends

**Web app (`web/`).** `index.html` (structure and the legend), `style.css` (team-themed liquid-glass design) and `app.js` (one script, no framework, no build step).
- *Theming:* ten IPL team palettes are applied as CSS custom properties, so the whole page re-colours when a team is picked; the choice is saved in `localStorage`.
- *Data:* every number comes from the API. Headline figures (match and delivery counts, hold-out sizes, metrics) are read from `/v1/model-card`, so they stay correct after the weekly retrain.
- *Resilience:* polls `/health` and shows a "waking up" status during the free host's cold start, cancels stale requests while sliders move, handles finished chases (won, lost, tie), and works at phone width.
- *Tabs:* Live In-Match, Replay & WPA, Next Ball, Player Impact, Phases, Matchups, Pre-Match, Model Card. Tab data loads lazily on first open.
- *Sharing:* **Share report** copies a link carrying the tab, team, match situation and each tab's own selections (query string plus hash); opening it restores the same view.
- *Legend:* one glossary drives both the legend card and hover or tap definitions on every short form; only changed regions are re-annotated.
- *Deploy:* `deploy-web.yml` syntax-checks `app.js`, appends the commit SHA to the CSS and JS URLs (cache-busting), and publishes to GitHub Pages.

**Streamlit dashboard (`app/streamlit_app.py`).** Eight tabs with deeper analysis (Plotly charts, auto-play replay, season filters, drift audit). It loads the models in-process and caches heavy work (`st.cache_data`) so reruns are fast.

### 6. Monitoring

`monitoring.py` computes the Population Stability Index and a KS test between the 2008–2022 and 2023+ eras for first-innings totals, second-innings totals, powerplay runs and boundary rate. `scripts/drift_snapshot.py` appends a row to [`reports/drift_history.csv`](reports/drift_history.csv) after every data sync, and the dashboards display it. A nightly workflow also smoke-tests the hosted API.

### 7. Build, test and deployment topology

```mermaid
flowchart LR
    DEV["git push to main"] --> CI["ci.yml<br/>ruff · node --check · pytest + coverage<br/>Python 3.11 and 3.12"]
    DEV --> WEBD["deploy-web.yml"] --> GHP["GitHub Pages"]
    DEV --> HFD["deploy-hf-space.yml<br/>bundles src, models, data"] --> HFS["Hugging Face Space"]
    DEV --> STC["Streamlit Cloud<br/>auto-redeploys from main"]
    CRON["sync-data.yml<br/>weekly, Mondays 04:00 UTC"] --> RETRAIN["sync, retrain, drift snapshot, pytest, commit"] --> DEV
    NIGHT["api-smoke-test.yml<br/>nightly"] --> HFS
```

- **Tests** (`tests/`): zero-leakage and split hygiene, calibration, model contracts, API contract tests including 422 paths, replay and WPA conservation, next-ball simulation bounds, dashboard smoke tests (`streamlit.testing`), script tests.
- **Containers:** `Dockerfile` (non-root, health check) runs the dashboard by default or the API when the command is overridden; `docker-compose.yml` starts both.
- **Artifacts are committed** (about 1.5 MB) because Streamlit Cloud and the Space need them in the repository; the weekly job commits the refreshed files.

### 8. Design principles

- One source of truth for features, so training and serving cannot disagree.
- Time only moves forward: features, ratings, splits and replays use data from before the event.
- Report against simple baselines with honest intervals, and keep negative results visible.
- Prefer the simpler model unless the paired confidence interval shows a real gain.
- Fail loudly on unknown inputs (HTTP 422) rather than return confident nonsense.
- Free-tier friendly: small artifacts, in-memory serving, cold-start handling in the client.

### 9. Limits and known failure modes

Scoring rose by about 24 runs per innings from 2023, so intervals under-cover and the 2023+ sample is small. Final-over states are easy to call, so high accuracy there is not evidence of skill beyond arithmetic. Impact Player substitutions, injuries, weather and DLS-shortened games are not modelled. The pre-match models carry little signal and are labelled that way in every surface. The hosted API sleeps when idle and can take about a minute to wake. Full detail: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Engineering practices

- **Zero-leakage tests:** mutating future matches leaves earlier feature rows bit-identical ([`tests/test_pipeline.py`](tests/test_pipeline.py)).
- **Player-rating leakage test:** rewriting a late match leaves every earlier rating bit-identical, and a debutant starts at the league average ([`tests/test_extensions.py`](tests/test_extensions.py)); WPA credits are checked to conserve (batting total = minus bowling total).
- **Split hygiene tests:** fit/validation/test blocks are chronological and match-disjoint; bootstrap CI and reliability helpers are unit-tested ([`tests/test_modeling.py`](tests/test_modeling.py)).
- **Dashboard smoke tests** with `streamlit.testing` ([`tests/test_dashboard.py`](tests/test_dashboard.py)); API contract tests include 422 paths.
- **CI:** ruff + pytest with coverage on Python 3.11 and 3.12. Weekly Cricsheet sync/retrain workflow.
- **Containers:** non-root image with a health check, `docker-compose.yml` for dashboard + API.
- **Developer experience:** `Makefile`, pre-commit (ruff), split `requirements.txt` / `requirements-dev.txt`.

### Automation

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | every push / PR | ruff, pytest with coverage on Python 3.11 and 3.12 |
| [`api-smoke-test.yml`](.github/workflows/api-smoke-test.yml) | nightly | wakes the hosted Space, checks `/health`, a live prediction, a 422 case and the drift endpoint; a failure emails the owner |
| [`sync-data.yml`](.github/workflows/sync-data.yml) | weekly (Mondays) | pulls new Cricsheet matches, retrains, runs tests, appends a drift snapshot, commits |
| [`deploy-hf-space.yml`](.github/workflows/deploy-hf-space.yml) | pushes touching code/models | redeploys the API to Hugging Face |
| [`deploy-web.yml`](.github/workflows/deploy-web.yml) | pushes touching `web/` | syntax-checks and publishes the web app to GitHub Pages |

### API latency (`python scripts/benchmark_api.py --n 100`, local, sequential)

| Endpoint | p50 | p95 | p99 | Throughput |
|---|---:|---:|---:|---:|
| `POST /v1/predict/live` | 5.0 ms | 8.7 ms | 10.1 ms | 181 req/s |
| `POST /v1/predict/live` (+ exact Shapley drivers) | 7.5 ms | 9.7 ms | 10.4 ms | 129 req/s |
| `POST /v1/predict/first-innings` | 8.4 ms | 14.8 ms | 42.0 ms | 97 req/s |
| `POST /v1/predict/prematch` | 6.9 ms | 12.8 ms | 13.6 ms | 129 req/s |

### Concept drift: 2008–2022 vs the 2023+ Impact Player era

| Metric | Before | After | Shift | PSI | Status |
|---|---:|---:|---:|---:|---|
| 1st-innings total | 162.4 | 186.7 | +24.3 | 0.60 | significant |
| 2nd-innings total | 149.3 | 173.0 | +23.8 | 0.58 | significant |
| Powerplay runs | 45.9 | 55.9 | +10.0 | 0.57 | significant |
| Boundary rate (%) | 16.1 | 20.0 | +3.9 | 0.60 | significant |

The drift is also why prediction intervals under-cover on the hold-out (nominal 80%, empirical 74–75%): the dashboard shows the empirical figure next to every interval.

## Limitations

- The live model uses chase-state and team/venue scoring averages only; no player-level, pitch or dew information.
- The improvement over the 4-variable logistic baseline is modest (log-loss −0.024). I did not run a paired significance test on that difference.
- 237 hold-out matches give wide intervals, especially for the final-over bucket (708 states).
- Models are pickles tied to the scikit-learn version recorded in `metrics.joblib`; retrain after upgrading.
- Data comes from Cricsheet.org and Kaggle; check their licences before redistributing the raw data. Only derived parquet tables are committed.

## Quick start

```bash
git clone https://github.com/simply-mihir/ipl-analytics.git && cd ipl-analytics
make install            # pip install -e ".[dev]"
make demo               # dashboard at :8501
make api                # API at :8000/docs
make test               # lint-free, 37+ tests
make train              # retrain everything (about 90 s)
make sync               # pull latest Cricsheet data and retrain
make smoke              # smoke-test the hosted API
make drift              # append a drift-monitoring snapshot
docker compose up --build
```

## Project structure

```text
src/            data_loader · features · live_features · models · replay · monitoring · api · branding
                players (causal ratings, WPA) · nextball · phases · experiments · dashboard_tabs
app/            streamlit_app.py (8-tab dashboard; tab renderers in src/dashboard_tabs.py)
tests/          leakage, split hygiene, calibration, API, dashboard smoke
web/            static web app, all 8 tabs (index.html, style.css, app.js), calling the API
scripts/        sync_cricsheet · benchmark_api · smoke_test_api · drift_snapshot · make_synthetic_data
docs/           MODEL_CARD.md · DECISIONS.md · DEMO_SCRIPT.md
notebooks/      01–06 EDA → hypothesis tests → modelling → live model (re-executed against current models)
models/         trained artifacts + metrics.joblib (about 1.5 MB)
```

## License

MIT — see [LICENSE](LICENSE).
