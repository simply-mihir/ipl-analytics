# IPL Match Intelligence — Live Win Probability, WPA Replay & Forecasting

[![CI](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/simply-mihir/ipl-analytics/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Live Dashboard](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B.svg)](https://ipl-analytics-20.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> An end-to-end production sports analytics engine built on **1,193 IPL matches and 283,678 ball-by-ball deliveries (2008–2026)** — featuring strictly causal point-in-time feature engineering, isotonic-calibrated live win probability (**92.1% accuracy in the final over**, **0.515 Log-Loss**), exact grouped Shapley probability drivers, interactive **Win Probability Added ($\Delta\text{WP}$)** match replays, and a typed **FastAPI** inference service.

---

## Live Demo & API

- **Interactive Dashboard:** [ipl-analytics-20.streamlit.app](https://ipl-analytics-20.streamlit.app/) · or run locally with `streamlit run app/streamlit_app.py`
- **REST Inference API:** `uvicorn src.api:app --port 8000` (OpenAPI docs at `/docs`, includes `X-Process-Time-Ms` latency telemetry)

![IPL Match Intelligence Preview](reports/figures/hero_dashboard_preview.png)

---

## System Architecture

```mermaid
flowchart LR
    A["Data Sources<br/>(Kaggle IPL.csv / Cricsheet.org ETL)"] --> B["Canonical Loader<br/>(src/data_loader.py)<br/>Rebrands · 59→36 Venues · True Wickets"]
    B --> C["Causal Feature Store<br/>(src/features.py & live_features.py)<br/>Zero Future Leakage · EWMA · Rolling Par"]
    C --> D["Temporal Walk-Forward Training<br/>(src/models.py)<br/>2008–2022 Train · 2023–2026 Holdout"]
    D --> E["Versioned Artifacts<br/>4 Models (.joblib) · Parquet Cache"]
    E --> F["FastAPI Service<br/>(src/api.py)<br/>Pydantic · Latency Middleware"]
    E --> G["Streamlit Dashboard<br/>(app/streamlit_app.py)<br/>Live · WPA Replay · Shapley · Drift"]
    E --> H["Concept-Drift Monitor<br/>(src/monitoring.py)<br/>PSI + KS-Test (Impact Player Era)"]
```

---

## Latency Benchmarks & Concept-Drift Telemetry

### FastAPI Inference Latency (`scripts/benchmark_api.py`, `n=100`)

| Endpoint / Workload | p50 | p95 | p99 | Throughput |
|---|---:|---:|---:|---:|
| `POST /v1/predict/prematch` | **8.6 ms** | 16.3 ms | 28.3 ms | **103.4 req/s** |
| `POST /v1/predict/first-innings` | **11.0 ms** | 18.0 ms | 19.7 ms | **84.5 req/s** |
| `POST /v1/predict/live` (calibrated 5-fold ensemble) | **34.6 ms** | 51.2 ms | 64.1 ms | **26.7 req/s** |
| `POST /v1/predict/live` (+ exact 32-coalition Shapley drivers) | **63.4 ms** | 91.9 ms | 128.2 ms | **14.4 req/s** |

### Quantitative Concept-Drift Audit (2008–2022 vs. 2023–2026 Impact Player Era)

Exposed live via `GET /v1/monitoring/drift` and visualized in the dashboard's **Model Card** tab (`src/monitoring.py`):

| Metric | 2008–2022 Mean | 2023–2026 Mean | Shift | PSI | KS p-value | Status |
|---|---:|---:|---:|---:|---:|---|
| **1st-Innings Total** | 162.4 runs | **186.7 runs** | **+24.3** | **0.598** | 4.8e-19 | `SIGNIFICANT_DRIFT` |
| **2nd-Innings Total** | 149.3 runs | **173.0 runs** | **+23.8** | **0.583** | 2.1e-17 | `SIGNIFICANT_DRIFT` |
| **Powerplay Runs (Ov 1–6)** | 45.9 runs | **55.9 runs** | **+10.0** | **0.571** | 2.5e-38 | `SIGNIFICANT_DRIFT` |
| **Boundary Rate (4s + 6s)** | 16.1% | **20.0%** | **+3.9 pp** | **0.601** | 1.0e-31 | `SIGNIFICANT_DRIFT` |

---

## Key Engineering Decisions & Tradeoffs

| Decision | Tradeoff / Alternative Rejected | Why This Approach Wins |
|---|---|---|
| **Chronological walk-forward split + causal features** | Random 80/20 split with global Elo/H2H | Eliminates future leakage that artificially inflated pre-match accuracy from ~50% to 67%. |
| **Detrended Ridge (`rolling par + residual`)** | Raw target Ridge / GBDT | Directly mitigates the +24.3 run Impact Player regime shift (`PSI = 0.598`), cutting RMSE from 39.6 → 36.7. |
| **Match-group-aware Isotonic Calibration** | Raw `HistGradientBoostingClassifier` probabilities | Slashes live Log-Loss from **0.830 → 0.515** without leaking balls across calibration folds. |
| **Grouped exact Shapley ($2^5$ vectorized coalitions)** | Raw TreeSHAP on 21 collinear features | Works natively on `CalibratedClassifierCV`, avoids splitting credit across collinear features (`balls_remaining`, `log_balls_remaining`), and satisfies exact efficiency in ~30 ms. |
| **Shared `src/live_features.py` serving contract** | Separate feature formulas in Streamlit/API | Guarantees zero training-serving skew, enforced by automated parity tests in CI. |

---

## Key Capabilities & Model Performance

All models are evaluated using **chronological walk-forward validation** (trained on historical seasons, tested on the most recent 20% of matches: **2023–2026 Impact Player era**) with **zero future or target leakage**.

| Model | Algorithm | Held-Out Temporal Metric | Calibration / Error | Decision Moment |
|---|---|---|---|---|
| **Live 2nd-Innings Win Prob** | Isotonic-Calibrated HistGB (`GroupKFold`) | **75.8%** overall · **92.1%** final over · **0.851** ROC-AUC | Log-Loss **0.515** · Brier **0.163** · ECE **0.072** | Real-time chase win probability & WPA |
| **Live 1st-Innings Projection** | `HistGradientBoostingRegressor` | **R² 0.451** | RMSE **25.9** runs · MAE **19.4** runs | Live 1st-innings final score + stage-aware 80% PI |
| **Pre-Match 1st-Inn Score** | `DetrendedScoreRegressor` (Rolling Par + Ridge) | RMSE **36.7** runs | MAE **29.3** runs | Pre-toss par baseline robust to scoring inflation |
| **Pre-Match Win Prob** | Regularized Logistic Regression | **50.2%** (base rate 49.4%) | Log-Loss **0.710** · Brier **0.258** | Honest franchise-and-venue-only baseline |

### Headline Result: Calibrated Accuracy by Stage of Chase

![Live model accuracy by stage](reports/figures/live_01_accuracy_by_stage.png)

Accuracy rises monotonically from **68.6%** in the powerplay to **92.1% in the final over** (ROC-AUC **0.946**, Brier **0.064**) on unseen 2023–2026 matches. Wrapping `HistGradientBoostingClassifier` in match-group-aware **isotonic calibration** cut test Log-Loss from `0.830` → **`0.515`**.

![Win-probability replay](reports/figures/live_03_replay.png)

---

## Engineering Highlights

1. **Zero Future / Target Leakage (`src/features.py`, `src/live_features.py`):**
   - Every pre-match and live context feature (EWMA team strength, venue factor, head-to-head share, seasonal mean-reverting Elo, last-5 form, and rolling 40-match league par) is computed **strictly point-in-time** from matches that finished *before* the target match.
   - Automated leakage-invariance tests in [`tests/test_pipeline.py`](tests/test_pipeline.py) verify that mutating future matches leaves earlier feature rows bit-for-bit identical.
   - **Cricket domain fidelity:** Excludes Super Overs (`inning > 2`) from innings totals, excludes `retired hurt` non-dismissals from wicket counts, and tracks legal balls (`valid_ball`) for exact chase run-rate math.

2. **Honest Evaluation Under Concept Drift (Impact Player Era):**
   - Naive random splits with global Elo/H2H aggregations inflate pre-match accuracy to ~67%. Switching to strict point-in-time features + 2023–2026 temporal backtesting exposes the true franchise-only ceiling (~50% without live squad/toss/pitch feeds), while detrending the score model against rolling league par handles the 2023+ Impact Player scoring jump.

3. **Zero Training-Serving Skew + Explainability (`src/replay.py`, `src/api.py`):**
   - Training, Streamlit, FastAPI, and Match Replay all call the same shared feature functions (`compute_live_state_features`, `compute_first_innings_state_features`).
   - **Exact Grouped Shapley Drivers:** Evaluates all $2^5 = 32$ coalitions of 5 domain levers in a single vectorized `predict_proba` batch and computes exact Shapley contributions across all $5! = 120$ permutations ($\text{base} + \sum \phi_i = P(\text{win})$).
   - **Win Probability Added ($\Delta\text{WP}$) Replay Engine:** Replays any historical IPL match ball-by-ball, highlights the top match-turning deliveries, and ranks batters/bowlers by clutch WPA impact.

---

## Statistical & Strategic Insights

### League-Wide First-Innings Distribution & Team × Venue Matrix

![First-innings distribution](reports/figures/eda_01_first_innings_distribution.png)

![Team x Venue heatmap](reports/figures/story_01_team_venue_heatmap.png)

### Hypothesis Tests on Conventional IPL Wisdom

Five tests run at $\alpha = 0.05$ (full derivations in [`notebooks/03_hypothesis_testing.ipynb`](notebooks/03_hypothesis_testing.ipynb)):

![Hypothesis testing summary](reports/figures/hyp_01_pvalue_summary.png)

- Mean 1st-innings score significantly exceeds 160 runs ($p \approx 5 \times 10^{-14}$; mean $\approx 167.4$).
- 1st-innings totals differ significantly from 2nd-innings totals ($p \approx 2.7 \times 10^{-22}$).
- Toss decision (bat vs. field) significantly affects outcome ($p = 0.0076$), whereas winning the toss alone is **not** statistically significant overall ($p = 0.21$).
- Across the top-6 highest-volume venues, mean 1st-innings totals do not differ significantly in one-way ANOVA ($p = 0.38$); venue variance is driven primarily by smaller/high-altitude grounds (e.g., Dharamsala, Ahmedabad).

---

## Project Structure

```text
ipl-analytics/
├── .github/workflows/ci.yml  # Automated ruff lint + pytest CI
├── Dockerfile                # Container image for Streamlit or FastAPI
├── pyproject.toml            # Installable package & tool config
├── requirements.txt
├── src/
│   ├── data_loader.py        # Dual-format loader, venue/team canonicalization, wicket & Super Over rules
│   ├── features.py           # Point-in-time causal feature engineering + TeamVenueFeatureStore
│   ├── live_features.py      # Shared 1st- and 2nd-innings live state feature builders
│   ├── models.py             # Temporal walk-forward training, isotonic calibration & DetrendedScoreRegressor
│   ├── replay.py             # Ball-by-ball WPA replay engine + exact grouped Shapley drivers
│   ├── api.py                # FastAPI inference service
│   └── viz.py                # Shared plotting theme
├── app/
│   └── streamlit_app.py      # 5-tab interactive dashboard (Plotly + Glassmorphism UI)
├── tests/
│   ├── test_pipeline.py      # Data contracts, zero-leakage, edge-case & serving-parity tests
│   └── test_replay_and_api.py# Calibration bounds, Shapley efficiency, WPA & FastAPI tests
├── notebooks/                # End-to-end statistical & modeling walkthrough (01–06)
├── models/                   # Versioned trained artifacts (.joblib)
├── data/processed/           # Cached cleaned Parquet tables
└── reports/                  # Figures & summary CSVs
```

---

## Quick Start

### Local Setup
```bash
git clone https://github.com/simply-mihir/ipl-analytics.git
cd ipl-analytics
pip install -e ".[dev]"
```

### Run Dashboard, API & Tests
```bash
# Launch interactive Streamlit dashboard
streamlit run app/streamlit_app.py

# Launch FastAPI inference service (Swagger UI at http://localhost:8000/docs)
uvicorn src.api:app --reload --port 8000

# Run full test & lint suite
ruff check src app tests
pytest -v
```

### Retrain or Sync Latest Data from Cricsheet.org
```bash
# Option 1: Automated ETL directly from official Cricsheet.org IPL JSON archive + retrain
python scripts/sync_cricsheet.py --retrain

# Option 2: Local Kaggle CSV (drop IPL.csv or matches.csv + deliveries.csv in data/raw/)
python -c "from src.models import build_and_save_all; build_and_save_all(force_rebuild_data=True)"

# Benchmark FastAPI p50/p95/p99 latency
python scripts/benchmark_api.py --n 100
```

### Docker
```bash
docker build -t ipl-analytics .
# Streamlit UI
docker run -p 8501:8501 ipl-analytics
# Or FastAPI service
docker run -p 8000:8000 ipl-analytics uvicorn src.api:app --host 0.0.0.0 --port 8000
```

---

## License

MIT — see [LICENSE](LICENSE).
