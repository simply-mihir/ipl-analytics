<div align="center">

# IPL Match Intelligence

**Live win probability for every ball of an IPL chase, a replay engine that scores every delivery by win-probability added, and a drift monitor for the 2023 Impact Player scoring jump.**

[![CI](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml)
[![API smoke test](https://github.com/simply-mihir/ipl-analytics/actions/workflows/api-smoke-test.yml/badge.svg)](https://github.com/simply-mihir/ipl-analytics/actions/workflows/api-smoke-test.yml)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

### Live preview: open it, no install needed

| | Web app | Streamlit dashboard |
|---|---|---|
| **Open** | [**simply-mihir.github.io/ipl-analytics**](https://simply-mihir.github.io/ipl-analytics/) | [**ipl-analytics-20.streamlit.app**](https://ipl-analytics-20.streamlit.app/) |
| **Best for** | A quick, themed look: pick your IPL team, drag the sliders, share a link to your view | The deeper analysis: auto-play replay, season filters, drift audit |
| **First load** | Instant; the model API behind it may need about a minute to wake | The app may take a few seconds to start if it was idle |

[API docs](https://simply-mihir-ipl-analytics-api.hf.space/docs) · [Model card](docs/MODEL_CARD.md) · [Demo video](docs/demo_walkthrough.mp4)

<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" /> <img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" /> <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" /> <img alt="SciPy" src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" /> <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" /> <img alt="Apache Parquet" src="https://img.shields.io/badge/Parquet-50ABF1?style=for-the-badge&logo=apacheparquet&logoColor=white" /> <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
<br />
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" /> <img alt="Pydantic" src="https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white" /> <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" /> <img alt="Plotly" src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" /> <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" /> <img alt="HTML5" src="https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white" /> <img alt="CSS" src="https://img.shields.io/badge/CSS-1572B6?style=for-the-badge&logo=css&logoColor=white" />
<br />
<img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" /> <img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" /> <img alt="GitHub Pages" src="https://img.shields.io/badge/GitHub_Pages-222222?style=for-the-badge&logo=githubpages&logoColor=white" /> <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" /> <img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" /> <img alt="Ruff" src="https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black" /> <img alt="pre-commit" src="https://img.shields.io/badge/pre--commit-FAB040?style=for-the-badge&logo=precommit&logoColor=black" /> <img alt="Mermaid" src="https://img.shields.io/badge/Mermaid-FF3670?style=for-the-badge&logo=mermaid&logoColor=white" />

</div>

## Contents

[Overview](#overview) · [Demo](#demo) · [Results](#key-results) · [Features](#features) · [Tech stack](#tech-stack) · [Project structure](#project-structure) · [Architecture](#architecture) · [API reference](#api-reference) · [Getting started](#getting-started) · [Testing and quality](#testing-and-quality) · [CI/CD and automation](#cicd-and-automation) · [Performance](#performance) · [Monitoring and drift](#monitoring-and-drift) · [Deployment](#deployment) · [Limitations](#limitations) · [Roadmap](#roadmap) · [Data and license](#data-and-license)

## Overview

**The problem.** During an IPL chase, "who is winning?" is usually answered by gut feel or a rough required-run-rate comparison. This project answers it with a calibrated probability after every ball, explains what is driving the number, and says plainly where the model has no skill.

**What it is.** An end-to-end analytics system built on 1,193 matches and 283,678 deliveries (2008–2026):

- **Live win probability** for any chase situation, with exact grouped Shapley drivers and a what-if chart of where the chase could go.
- **Replay and win probability added (WPA):** any historical chase is replayed ball by ball, and every delivery's change in win probability is credited to the batter and bowler.
- **Next-ball model:** seven outcome probabilities for the next delivery, and a Monte-Carlo of the next over.
- **Player impact, phase analytics, matchups and a pre-match view** built from the same pipeline.
- **A drift monitor** that quantifies the 2023 Impact Player rule change and logs it after every weekly data sync.
- **Three public surfaces on one model library:** a static web app, a Streamlit dashboard and a typed FastAPI service, all deployed automatically.

**What makes it different.**

- **Evaluation done properly.** Chronological split, model selection on a separate validation block, match-clustered bootstrap confidence intervals, and every result reported against a naive baseline.
- **Leakage prevented and tested.** Features, player ratings and replays use only data from before the event; tests mutate a future match and assert earlier rows are bit-identical.
- **Honest about negative results.** Pre-match prediction has no signal, and adding player identities did not help. Both are shown in the product, not hidden.
- **Production habits.** One shared feature library for training and serving, typed API with input validation, CI, scheduled retraining, drift logging, containers and a latency benchmark.

## Demo

### Web app

[Live site](https://simply-mihir.github.io/ipl-analytics/): the page re-colours for the IPL team you pick, the Live chart and result react to the sliders (including a finished chase), then Replay with auto-play, Next Ball, Player Impact, Phases, Matchups, Pre-Match, Model Card and the legend. Full-resolution video: [`docs/web_app_walkthrough.webm`](docs/web_app_walkthrough.webm) (48 s).

<img alt="Web app walkthrough: team theming, live chase what-if, replay, player impact, phases, matchups, pre-match, model card and the legend" src="reports/figures/demo_web_app.gif" width="860" />

### Streamlit dashboard

[Live app](https://ipl-analytics-20.streamlit.app/): the same eight tabs with deeper analysis. Full-resolution video: [`docs/streamlit_walkthrough.webm`](docs/streamlit_walkthrough.webm) (29 s).

<img alt="Streamlit dashboard demo: live chase, replay, next ball, player impact, phases, matchups, pre-match and model card" src="reports/figures/demo_streamlit.gif" width="860" />

<details>
<summary><b>More screenshots and the original captioned demo</b></summary>

| Live in-match | Replay & WPA |
|---|---|
| ![Live tab](reports/figures/hero_dashboard_preview.png) | ![Replay tab](reports/figures/dashboard_replay.png) |
| **Next ball & over** | **Player impact** |
| ![Next ball tab](reports/figures/dashboard_next_ball.png) | ![Player impact tab](reports/figures/dashboard_player_impact.png) |
| **Phase analytics** | **Model card** (with the negative result) |
| ![Phases tab](reports/figures/dashboard_phases.png) | ![Model card tab](reports/figures/dashboard_model_card.png) |

![Dashboard demo: live chase, then a ball-by-ball replay of KKR v GT 2023](reports/figures/demo_dashboard.gif)

Captioned walkthrough (under 3 min): [`docs/demo_walkthrough.mp4`](docs/demo_walkthrough.mp4), narration script in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).

</details>

### Try the API in one line

```bash
curl -s -X POST https://simply-mihir-ipl-analytics-api.hf.space/v1/predict/live \
  -H 'content-type: application/json' \
  -d '{"chasing_team":"Mumbai Indians","bowling_team":"Chennai Super Kings","venue":"Wankhede Stadium",
       "target":186,"current_score":134,"wickets_lost":3,"legal_balls_done":84}'
```

Returns the chasing side's win probability (about 0.83 here: 52 needed off 36 balls with 7 wickets in hand), the chase state, and the Shapley drivers behind the number. Unknown teams or venues get an HTTP 422 listing the valid names. The API runs on a free Hugging Face Space that sleeps when idle, so the first request can take about a minute.

## Key results

Evaluated on the 2023+ hold-out (237 matches, 26,212 chase states). Intervals are match-clustered bootstrap 95% confidence intervals.

| Task | Result | Beats the obvious baseline? |
|---|---|---|
| **Live chase win probability** | Accuracy **79.8%** (95% CI 76.5–83.2), log-loss **0.419**, Brier 0.136, calibration error (ECE) 0.013 | Yes, modestly: a 4-variable logistic gets 79.5% / 0.439 |
| Final-over accuracy | **92.7%** (CI 88.9–95.9) | Largely arithmetic: late states are nearly decided by runs and balls left |
| **Live 1st-innings projection** | RMSE **24.9** runs (CI 22.8–26.8), R² 0.49 | Yes: run-rate extrapolation RMSE is 32.6 |
| **Next-ball outcome** (7 classes) | Log-loss **1.482** (1.474–1.491) vs 1.506 for "frequencies by over" and 1.536 for the league average | Yes, by a small but significant margin (paired gain 0.024 nats, CI 0.021–0.026); one delivery is mostly luck |
| Pre-match 1st-innings score | RMSE 35.7 (rolling league par) | No learned model beat the par benchmark on validation |
| Pre-match win probability | 49.4% (CI 43.4–55.3), base rate 49.8% | No signal from franchise and venue alone |

**Negative result worth knowing.** Adding batter and bowler identities (causal career ratings) to the live win-probability model gave no reliable gain (paired log-loss difference −0.001, 95% CI −0.005 to +0.003), so the simpler chase-state logistic regression stays. The full story, including what did not work, is in the [model card](docs/MODEL_CARD.md).

### What I learned the hard way

1. **Random splits and global Elo/H2H features inflated pre-match accuracy to about 67%.** Point-in-time features plus a chronological split show the true level is about 50%.
2. **My first live model "needed" isotonic calibration (log-loss 0.830 → 0.515). That was an artefact.** Early stopping used a random ball-level validation split, so balls from the same match sat on both sides and the booster overfit. After switching to a temporal validation block, the raw booster scores 0.448 and calibration does not help. A plain logistic regression won on validation (0.414) and on the hold-out (0.419), so that is what ships. The model went from a 9.6 MB boosted ensemble to a 2 KB logistic regression with better log-loss.
3. **Model selection happens on a validation block, never on the test set.** The 2023+ block is touched once, for reporting.

## Features

- **Live tab:** pick a chase situation (or a one-click scenario) and get win probability, exact grouped Shapley drivers, a what-if panel for the next ball and next over, and a chart of win probability over the remaining overs under three scoring paths (required rate, current rate, current rate losing a wicket every two overs; illustrative, not forecasts). Finished chases show the result (won by N wickets, lost by N runs, tie).
- **Replay tab:** scrub or auto-play any historical chase; every delivery gets a win-probability delta, with top turning points and WPA leaderboards for batters and bowlers. Demo matches are the most dramatic *held-out* chases, ranked at training time. Replays use point-in-time context (only matches played before the one being replayed), the same as the live model was trained on.
- **Next Ball tab:** probabilities of dot / 1 / 2 / 3+ / four / six / wicket for the next delivery, optionally for a chosen batter and bowler, plus 2,000 simulated next overs (expected runs, wicket chance, 15+ runs).
- **Player Impact tab:** batter and bowler leaderboards by WPA over every chase, filterable by season and held-out era, with a volume-vs-rate scatter and season-by-season career view.
- **Phases tab:** powerplay / middle / death scoring by era, over-by-over shape, a team-by-phase heatmap, and where the 2023 drift came from (death overs barely moved).
- **Matchups tab:** franchise head-to-head (including Super Over tie breakdown) with the venue's first-innings scoring profile, and any regular-innings batter-vs-bowler record (bowler-credited dismissals and balls faced) with a phase breakdown.
- **Pre-Match tab:** the league-par first-innings benchmark (the same for every team and venue, because no learned model beat it), the venue's historical average, head-to-head record, and a weak win-probability prior.
- **Model Card tab:** model vs baselines with confidence intervals, reliability curve, accuracy by chase stage, the PSI/KS drift audit, and data provenance.
- **Monitoring log:** a scheduled job appends a drift snapshot to [`reports/drift_history.csv`](reports/drift_history.csv) after every data sync; the Model Card tab shows it.

**Web app extras.** The whole page is themed to the IPL team you pick. A built-in legend spells out every short form (hover or tap any underlined term). **Share report** copies a link to the exact view: tab, team, match situation and the selections on the Replay, Matchups, Pre-Match, Player Impact and Phases tabs. Headline numbers are read from the API, so they stay current after the weekly retrain.

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Language | Python 3.11+ | Data pipeline, modelling, API, dashboard |
| Data | pandas, NumPy, SciPy, PyArrow (Parquet) | Cleaning, point-in-time feature building, statistics (PSI, KS, bootstrap) |
| Modelling | scikit-learn, joblib | Logistic regression, gradient boosting, calibration experiments, artifact storage |
| Explainability | Exact grouped Shapley values (own implementation) | Drivers behind each live probability |
| Notebooks | Jupyter, matplotlib, seaborn | EDA, hypothesis tests, modelling narrative (`notebooks/01–06`) |
| API | FastAPI, Pydantic, Uvicorn | Typed prediction and analytics endpoints with OpenAPI docs |
| Dashboard | Streamlit, Plotly | Eight-tab analysis app |
| Web app | Vanilla JavaScript, HTML5, CSS (no framework, no build step) | Themed, shareable frontend that calls the API |
| Testing and quality | pytest, pytest-cov, `streamlit.testing`, ruff, pre-commit, `node --check` | Leakage, calibration, API contract and dashboard smoke tests; linting |
| DevOps | Docker, Docker Compose, GitHub Actions | Containers, CI, scheduled retraining, deployments |
| Hosting (free tiers) | GitHub Pages, Hugging Face Spaces, Streamlit Community Cloud | Web app, API, dashboard |
| Docs | Markdown, Mermaid | Model card, decision log, architecture diagrams |

## Project structure

```text
ipl-analytics/
├── src/                        # Shared ML, analytics, API & UI rendering package
│   ├── data_loader.py          # Canonical schema, team/venue maps, Super Over & wicket/ball helpers
│   ├── features.py             # Point-in-time pre-match features, Elo history, TeamVenueFeatureStore
│   ├── live_features.py        # Shared chase-state & 1st-innings feature library (training + serving)
│   ├── players.py              # Causal shrunk batter/bowler ratings, ball-level WPA, player impact
│   ├── nextball.py             # 7-class next-ball model & seeded 2,000-path next-over Monte-Carlo
│   ├── replay.py               # Ball-by-ball match replay, WPA turning points, exact grouped Shapley
│   ├── phases.py               # Powerplay / middle / death analytics and phase-level drift
│   ├── monitoring.py           # PSI & KS-test concept-drift report across IPL eras (2023+ shift)
│   ├── models.py               # Temporal fit/val/test orchestration, bootstrap CIs, artifact I/O
│   ├── experiments.py          # Player-aware live win-probability ablation experiment
│   ├── api.py                  # FastAPI service, Pydantic contracts, 422 validation, latency logs
│   ├── dashboard_tabs.py       # Streamlit renderers for Next Ball, Player Impact, Phases, Model Card
│   ├── branding.py             # Franchise colours and abbreviations
│   └── viz.py                  # Shared matplotlib styling helpers for notebooks
├── app/
│   └── streamlit_app.py        # 8-tab interactive Streamlit dashboard
├── web/                        # Dependency-free static web app (GitHub Pages)
│   ├── index.html              # 8 tabs, interactive controls, glossary legend
│   ├── style.css               # Team-themed liquid-glass responsive UI
│   └── app.js                  # API client, SVG charts, shareable URLs, cold-start handling
├── scripts/
│   ├── sync_cricsheet.py       # Automated Cricsheet IPL JSON archive ETL + optional retrain
│   ├── drift_snapshot.py       # Appends PSI/KS drift telemetry to reports/drift_history.csv
│   ├── smoke_test_api.py       # Production health, prediction, 422 & drift smoke checks
│   ├── benchmark_api.py        # p50 / p95 / p99 latency & throughput benchmark
│   └── make_synthetic_data.py  # Offline synthetic IPL data generator
├── tests/                      # 38+ pytest tests (leakage, splits, API, replay, simulation, UI smoke)
├── deploy/hf/                  # Hugging Face Space entry point (app.py, pinned requirements, README)
├── data/processed/             # Canonical cleaned Parquet tables (matches, deliveries, innings)
├── models/                     # Trained artifacts (*.joblib, player_impact.parquet, metrics.joblib)
├── notebooks/                  # 01–06 walkthroughs: EDA → distributions → tests → models → live WP
├── docs/                       # MODEL_CARD.md · DECISIONS.md · DEMO_SCRIPT.md · walkthrough videos
├── reports/                    # drift_history.csv, summary CSV tables, diagnostic plots & demo GIFs
├── .github/workflows/          # ci.yml · deploy-web.yml · deploy-hf-space.yml · sync-data.yml · api-smoke-test.yml
├── Dockerfile                  # Non-root Python 3.11 runtime image with dual-mode healthcheck
├── docker-compose.yml          # Launches Streamlit (:8501) and FastAPI (:8000) together
├── Makefile                    # One-word developer shortcuts (install, test, lint, train, demo, api, web)
└── pyproject.toml              # Package metadata, dependencies, ruff & pytest configuration
```

## Architecture

### 1. System overview

Three public surfaces sit on one set of trained artifacts and one feature library. Nothing outside the repository is required at run time except the free hosting each surface uses.

```mermaid
flowchart TB
    subgraph Data["Data (offline)"]
        CS["Cricsheet IPL JSON archive<br/>ball-by-ball, weekly"] --> SYNC["scripts/sync_cricsheet.py"]
        RAW["data/raw/IPL.csv<br/>(or matches + deliveries CSV)"] --> LOAD["src/data_loader.py<br/>canonical matches / deliveries / innings"]
        SYNC --> PQ[("data/processed/*.parquet")]
        LOAD --> PQ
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

1. **Ingest.** Two paths produce the same three canonical Parquet tables in `data/processed/` (`matches_clean.parquet`, `deliveries_clean.parquet`, `innings_totals.parquet`): `scripts/sync_cricsheet.py` streams and parses the official Cricsheet IPL JSON zip archive in memory, while `src/data_loader.py` reads local raw CSV exports (`data/raw/IPL.csv` or the legacy `matches.csv` + `deliveries.csv`). Both share the same team/venue canonicalisation maps, Super Over tie resolution, and innings aggregation (`build_innings_totals`).
2. **Features, strictly point-in-time.** For every match, venue and team scoring averages use only matches played earlier, shrunk towards the league mean so a thin history cannot dominate. Player ratings (strike rate, dismissal rate, economy, wicket rate) follow the same rule, so a debutant starts at the league average. Tests mutate a late match and assert that every earlier feature row is bit-identical.
3. **Split.** Chronological by match: the latest 20% of matches (2023 onward, 237 matches) are the test block, the 15% before them form a validation block, and everything earlier is the fit block. Models are selected on validation, reported once on test, then refit on fit plus validation.
4. **Models.** Six artifacts, each reported against a naive baseline with match-clustered bootstrap 95% confidence intervals:

   | Artifact | Task | Shipped model | Why that one |
   |---|---|---|---|
   | `live_winprob_model.joblib` | Chasing side's win probability after every ball (21 chase-state features) | Logistic regression (2 KB) | Won on temporal validation against boosted, calibrated and blended candidates |
   | `first_innings_score_model.joblib` | Projected final score during the first innings | HistGradientBoostingRegressor | Beats run-rate extrapolation (average error 24.9 vs 32.6 runs) |
   | `score_model.joblib` | Pre-match first-innings score | Rolling 40-match league par | No learned model beat par by the required 1% on validation |
   | `winprob_model.joblib` | Pre-match win probability | Logistic regression | Kept as a weak prior; reported as no real signal (49.4% accuracy) |
   | `nextball_model.joblib` | Next-delivery outcome, 7 classes (dot, 1, 2, 3+, four, six, wicket) | Gradient-boosted classifier on match state plus causal batter and bowler ratings | Small but real gain over a by-over baseline (paired CI excludes zero) |
   | `feature_store.joblib` | Latest team and venue context for serving | Lookup tables | Lets the API build features for a live state without the raw data |

   Two further files are produced alongside: `player_impact.parquet` (WPA for every batter and bowler over every chase) and `metrics.joblib` (every metric, confidence interval, baseline, calibration curve and demo-match list shown in the UIs).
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
| `viz.py` | Plot helpers used by the notebooks |

### 4. Frontends

**Web app (`web/`).** `index.html` (structure and the legend), `style.css` (team-themed liquid-glass design) and `app.js` (one script, no framework, no build step).

- *Theming:* ten IPL team palettes are applied as CSS custom properties, so the whole page re-colours when a team is picked; the choice is saved in `localStorage`.
- *Data:* every number comes from the API. Headline figures (match and delivery counts, hold-out sizes, metrics) are read from `/v1/model-card`, so they stay correct after the weekly retrain.
- *Resilience:* polls `/health` and shows a "waking up" status during the free host's cold start, cancels stale requests while sliders move, handles finished chases (won, lost, tie), and works at phone width.
- *Tabs:* Live In-Match, Replay & WPA, Next Ball, Player Impact, Phases, Matchups, Pre-Match, Model Card. Tab data loads lazily on first open.
- *Sharing:* **Share report** copies a link carrying the tab, team, match situation and each tab's own selections (query string plus hash); opening it restores the same view. Add `?api=http://localhost:8000` to point it at a local API.
- *Legend:* one glossary drives both the legend card and hover or tap definitions on every short form; only changed regions are re-annotated.
- *Deploy:* `deploy-web.yml` syntax-checks `app.js`, appends the commit SHA to the CSS and JS URLs (cache-busting), and publishes to GitHub Pages.

**Streamlit dashboard (`app/streamlit_app.py`).** Eight tabs with deeper analysis (Plotly charts, auto-play replay, season filters, drift audit). It loads the models in-process and caches heavy work (`st.cache_data`) so reruns are fast.

### 5. Design principles

- One source of truth for features, so training and serving cannot disagree.
- Time only moves forward: features, ratings, splits and replays use data from before the event.
- Report against simple baselines with honest intervals, and keep negative results visible.
- Prefer the simpler model unless the paired confidence interval shows a real gain.
- Fail loudly on unknown inputs (HTTP 422) rather than return confident nonsense.
- Free-tier friendly: small artifacts, in-memory serving, cold-start handling in the client.

The reasoning behind each choice is logged in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## API reference

`src/api.py` loads every artifact once into an `lru_cache`d dictionary at first use (models, parquet frames, the context lookup, point-in-time replay context) and serves requests from memory. Every response carries an `X-Process-Time-Ms` header and a structured JSON log line. CORS is open so the static web app can call it from another origin. Interactive docs: [`/docs`](https://simply-mihir-ipl-analytics-api.hf.space/docs).

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /v1/metadata` | Liveness, versions, valid teams and venues, top batters/bowlers, data freshness |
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

A prediction request flows as: validate names, look up venue and team context, build features with the shared library, call the in-memory model, optionally compute Shapley drivers, return a typed response. Unknown teams or venues return HTTP 422 with the valid names instead of silently falling back to league averages.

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

## Getting started

**Prerequisites:** Python 3.11 or newer. Node.js is only needed if you want to syntax-check the web app (`node --check web/app.js`). Docker is optional.

```bash
git clone https://github.com/simply-mihir/ipl-analytics.git && cd ipl-analytics
make install            # pip install -e ".[dev]"
```

Trained models and cleaned parquet data are committed, so you can run everything immediately:

```bash
make demo               # Streamlit dashboard at http://localhost:8501
make api                # FastAPI at http://localhost:8000/docs
make web                # web app at http://localhost:8700 (add ?api=http://localhost:8000 to use your local API)
make test               # pytest (38+ tests)
make lint               # ruff
docker compose up --build   # dashboard on :8501 and API on :8000
```

Reproduce or refresh the results:

```bash
make train              # retrain every model and rewrite models/ (about 90 s)
make sync               # pull the latest Cricsheet data, then retrain
make drift              # append a drift-monitoring snapshot
make bench              # latency benchmark against the API
make smoke              # smoke-test the hosted API
```

A shorter walkthrough is in [`QUICKSTART.md`](QUICKSTART.md). The notebooks in `notebooks/` (01–06) walk through cleaning and EDA, probability and distributions, hypothesis tests, predictive modelling, the insights storyboard and the live win-probability model.

## Testing and quality

- **Zero-leakage tests:** mutating future matches leaves earlier feature rows bit-identical ([`tests/test_pipeline.py`](tests/test_pipeline.py)).
- **Player-rating leakage test:** rewriting a late match leaves every earlier rating bit-identical, and a debutant starts at the league average ([`tests/test_extensions.py`](tests/test_extensions.py)); WPA credits are checked to conserve (batting total = minus bowling total).
- **Split hygiene tests:** fit, validation and test blocks are chronological and match-disjoint; bootstrap CI and reliability helpers are unit-tested ([`tests/test_modeling.py`](tests/test_modeling.py)).
- **API contract tests:** typed responses, 422 paths, replay and projection endpoints ([`tests/test_replay_and_api.py`](tests/test_replay_and_api.py), [`tests/test_extensions.py`](tests/test_extensions.py)).
- **Simulation tests:** the next-over Monte-Carlo is seeded, bounded, and stops once a chase is won or the innings ends.
- **Dashboard smoke tests** with `streamlit.testing` ([`tests/test_dashboard.py`](tests/test_dashboard.py)) and script tests ([`tests/test_scripts.py`](tests/test_scripts.py)).
- **Static checks:** `ruff check .` across Python modules and notebooks, `node --check web/app.js`, and pre-commit hooks (ruff, whitespace, large-file guard).
- **Developer experience:** `Makefile`, split `requirements.txt` / `requirements-dev.txt`, non-root Docker image with a health check.

## CI/CD and automation

```mermaid
flowchart LR
    DEV["git push to main"] --> CI["ci.yml<br/>ruff · node --check · pytest + coverage<br/>Python 3.11 and 3.12"]
    DEV --> WEBD["deploy-web.yml"] --> GHP["GitHub Pages"]
    DEV --> HFD["deploy-hf-space.yml<br/>bundles src, models, data"] --> HFS["Hugging Face Space"]
    DEV --> STC["Streamlit Cloud<br/>auto-redeploys from main"]
    CRON["sync-data.yml<br/>weekly, Mondays 04:00 UTC"] --> RETRAIN["sync, retrain, drift snapshot, pytest, commit"]
    RETRAIN --> STC
    RETRAIN -->|"workflow_call"| HFD
    NIGHT["api-smoke-test.yml<br/>nightly"] --> HFS
```

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | every push and PR | ruff, `node --check`, pytest with coverage on Python 3.11 and 3.12 |
| [`api-smoke-test.yml`](.github/workflows/api-smoke-test.yml) | nightly | wakes the hosted Space, checks `/health`, a live prediction, a 422 case and the drift endpoint; a failure emails the owner |
| [`sync-data.yml`](.github/workflows/sync-data.yml) | weekly (Mondays) | pulls new Cricsheet matches, retrains, runs tests, appends a drift snapshot, commits, and calls `deploy-hf-space.yml` |
| [`deploy-hf-space.yml`](.github/workflows/deploy-hf-space.yml) | pushes touching `src/`, `models/`, `data/processed/`, `deploy/hf/` (or `workflow_call`) | redeploys the API to Hugging Face |
| [`deploy-web.yml`](.github/workflows/deploy-web.yml) | pushes touching `web/` | syntax-checks and publishes the web app to GitHub Pages |

Model artifacts are committed (about 1.5 MB) because Streamlit Cloud and the Space need them in the repository; the weekly job commits the refreshed files.

## Performance

`python scripts/benchmark_api.py --n 100`, local, sequential requests through the FastAPI test client (numbers vary by machine):

| Endpoint | p50 | p95 | p99 | Throughput |
|---|---:|---:|---:|---:|
| `POST /v1/predict/live` | 6.0 ms | 8.9 ms | 9.8 ms | 158 req/s |
| `POST /v1/predict/live` (+ exact Shapley drivers) | 8.2 ms | 9.9 ms | 11.1 ms | 118 req/s |
| `POST /v1/predict/first-innings` | 6.6 ms | 9.8 ms | 12.4 ms | 142 req/s |
| `POST /v1/predict/prematch` | 6.4 ms | 7.9 ms | 8.3 ms | 153 req/s |

Training the whole model set takes about 90 seconds on a laptop; the committed artifacts total about 1.5 MB.

## Monitoring and drift

`monitoring.py` computes the Population Stability Index and a KS test between the 2008–2022 and 2023+ eras. `scripts/drift_snapshot.py` appends a row to [`reports/drift_history.csv`](reports/drift_history.csv) after every data sync, and the dashboards display it. A nightly workflow also smoke-tests the hosted API.

| Metric | Before | After | Shift | PSI | Status |
|---|---:|---:|---:|---:|---|
| 1st-innings total | 162.4 | 186.7 | +24.3 | 0.60 | significant |
| 2nd-innings total | 149.3 | 173.0 | +23.8 | 0.58 | significant |
| Powerplay runs | 45.9 | 55.9 | +10.0 | 0.57 | significant |
| Boundary rate (%) | 16.1 | 20.0 | +3.9 | 0.60 | significant |

The Phases tab shows the shift is uneven: powerplay and middle overs jumped by about 10 runs per innings, death overs by only about 3.5. The drift is also why prediction intervals under-cover on the hold-out (nominal 80%, empirical 74–75%): the dashboard shows the empirical figure next to every interval.

## Deployment

| Surface | Host | How it deploys | What you need |
|---|---|---|---|
| API | Hugging Face Space (Gradio-SDK entry point `deploy/hf/app.py` serving FastAPI) | `deploy-hf-space.yml` bundles `src/`, `models/` and `data/processed/` and uploads them | Repository variable `HF_SPACE` and secret `HF_TOKEN` (write access) |
| Web app | GitHub Pages | `deploy-web.yml` on pushes touching `web/` | Pages source set to GitHub Actions |
| Dashboard | Streamlit Community Cloud | Auto-redeploys on every push to `main` | App pointed at `app/streamlit_app.py` |
| Anything, locally | Docker | `docker compose up --build` | Docker |

The container runs as a non-root user and has a health check; the default command starts the dashboard, and `docker-compose.yml` also starts the API.

## Limitations

- The live model uses chase-state and team/venue scoring averages only; no player-level, pitch, weather or dew information.
- The improvement over the 4-variable logistic baseline is modest (log-loss −0.020), and 237 hold-out matches give wide intervals, especially for the final-over bucket (708 states).
- Scoring rose by about 24 runs per innings from 2023, so intervals under-cover and the 2023+ sample is small.
- Final-over states are easy to call, so high accuracy there is not evidence of skill beyond arithmetic.
- Impact Player substitutions, injuries and DLS-shortened games are not modelled.
- The pre-match models carry little signal and are labelled that way in every surface.
- The hosted API runs on a free tier that sleeps when idle; the web app shows a "waking up" status.
- The web app is checked for syntax in CI but has no automated browser tests yet.
- Models are pickles tied to the scikit-learn version recorded in `metrics.joblib`; retrain after upgrading.

Full detail on protocol and failure modes: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Roadmap

Ideas, not commitments:

- Conformal or era-aware prediction intervals so coverage holds through the 2023 shift.
- Player-aware live features that include the current batting pair and bowler, if a larger sample shows a real gain.
- Browser-level tests for the web app (Playwright) alongside the existing syntax check.
- Model and data versioning, so a deployed API reports exactly which training run it serves.
- An always-on API host to remove the cold start.

## Data and license

- **Data:** ball-by-ball IPL data from [Cricsheet](https://cricsheet.org/), fetched by `scripts/sync_cricsheet.py`. Check Cricsheet's terms before redistributing the raw data; only derived parquet tables are committed here.
- **Code:** MIT, see [LICENSE](LICENSE).
- **Author:** [@simply-mihir](https://github.com/simply-mihir). Issues and suggestions are welcome through GitHub issues.
