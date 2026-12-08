# IPL Match Intelligence — Live Win Probability, WPA Replay & Forecasting

[![CI](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Web app](https://img.shields.io/badge/Web%20app-GitHub%20Pages-0ea5e9.svg)](https://simply-mihir.github.io/ipl-analytics/)
[![Live Dashboard](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B.svg)](https://ipl-analytics-20.streamlit.app/)
[![API smoke test](https://github.com/simply-mihir/ipl-analytics/actions/workflows/api-smoke-test.yml/badge.svg)](https://github.com/simply-mihir/ipl-analytics/actions/workflows/api-smoke-test.yml)
[![Live API](https://img.shields.io/badge/API-Hugging%20Face-FFD21E.svg)](https://simply-mihir-ipl-analytics-api.hf.space/docs)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live ball-by-ball win probability for IPL run chases, a replay engine that scores every delivery by win-probability added (WPA), and a drift monitor for the 2023 Impact Player scoring jump.** Built on 1,193 matches and 283,678 deliveries (2008–2026), evaluated with a strictly chronological hold-out and reported against simple baselines with confidence intervals.

![Dashboard demo: live chase, then a ball-by-ball replay of KKR v GT 2023](reports/figures/demo_dashboard.gif)

**Try it:** [Web app](https://simply-mihir.github.io/ipl-analytics/) (lightweight frontend on the API) · [Live dashboard](https://ipl-analytics-20.streamlit.app/) · [Live API docs](https://simply-mihir-ipl-analytics-api.hf.space/docs) (free Hugging Face Space, may take about a minute to wake) · [Demo video (under 3 min, captioned)](docs/demo_walkthrough.mp4) · [narration script](docs/DEMO_SCRIPT.md) · [Model card](docs/MODEL_CARD.md)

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

```mermaid
flowchart LR
    A["Cricsheet / Kaggle data"] --> B["Canonical loader<br/>src/data_loader.py"]
    B --> C["Point-in-time features<br/>src/features.py · live_features.py"]
    C --> D["Chronological fit / validation / test<br/>src/models.py"]
    D --> E["Artifacts<br/>models/*.joblib + metrics.joblib"]
    E --> F["FastAPI<br/>src/api.py"]
    E --> G["Streamlit dashboard<br/>app/streamlit_app.py"]
    E --> H["Drift monitor<br/>src/monitoring.py"]
```

Training, the API, the dashboard and the replay engine all call the same feature functions (`compute_live_state_features`), which removes training-serving skew; parity is covered by tests.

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
models/         trained artifacts + metrics.joblib (about 0.6 MB)
```

## License

MIT — see [LICENSE](LICENSE).
