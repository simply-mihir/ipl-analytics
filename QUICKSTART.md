# Quick Start (≤ 5 minutes)

## 1. Install
```bash
pip install -e ".[dev]"
```

## 2. Run the Dashboard or REST API Immediately
Pre-trained model artifacts (`models/*.joblib`) and cleaned Parquet data (`data/processed/*.parquet`) are already tracked in Git, so you can launch immediately:

```bash
# Interactive 5-tab Streamlit dashboard (http://localhost:8501)
streamlit run app/streamlit_app.py

# FastAPI inference service (Swagger UI at http://localhost:8000/docs)
uvicorn src.api:app --reload --port 8000
```

## 3. Run Tests, Linter & Latency Benchmark
```bash
ruff check src app tests scripts
pytest -v
python scripts/benchmark_api.py --n 100
```

## 4. Sync Latest Data or Retrain Models
**Option A — Official Cricsheet.org ETL (recommended):**
```bash
python scripts/sync_cricsheet.py --retrain
```

**Option B — Local Kaggle CSV:**
Drop either `IPL.csv` (combined) or `matches.csv` + `deliveries.csv` (legacy split) into `data/raw/`, then run:
```bash
python -c "from src.models import build_and_save_all; build_and_save_all(force_rebuild_data=True)"
```

Expected temporal walk-forward metrics (2023–2026 holdout):
```text
LIVE 2nd-innings WIN-PROB (isotonic calibrated):
  Acc = 0.758 overall (~92.1% final over) | AUC = 0.851 | LogLoss = 0.515 | Brier = 0.163
LIVE 1st-innings PROJECTED SCORE:
  R² = 0.451 | RMSE = 25.9 runs | MAE = 19.4 runs
Pre-match SCORE (detrended_ridge):
  RMSE = 36.7 runs | MAE = 29.3 runs
Pre-match WIN-PROB (logistic, zero leakage):
  Acc = 0.502 (base rate 0.494) | LogLoss = 0.710
```

## 5. Docker
```bash
docker build -t ipl-analytics .
docker run -p 8501:8501 ipl-analytics
# Or run FastAPI:
docker run -p 8000:8000 ipl-analytics uvicorn src.api:app --host 0.0.0.0 --port 8000
```
