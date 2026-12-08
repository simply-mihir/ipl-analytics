# Model card

All numbers are read from `models/metrics.joblib`, produced by `python -c "from src.models import build_and_save_all; build_and_save_all()"`.

## Protocol
- **Split:** chronological by match. Latest 20% of matches (2023-04 onward, 237 matches) are the test block. The 15% of matches before it form a validation block used for model selection and boosting-iteration choice. Final models are refit on fit + validation.
- **Features:** strictly point-in-time. Venue average and team scoring strengths use only earlier matches.
- **Uncertainty:** 95% intervals come from a cluster bootstrap that resamples whole matches (balls within a match are not independent).
- **Baselines:** every task is reported against a naive benchmark.

## Live 2nd-innings win probability (selected: logistic regression, 21 chase-state features)
| Model | Val LL | Test LL | Test acc |
|---|---:|---:|---:|
| **Logistic (selected)** | 0.412 | 0.418 | 79.9% |
| Blend (logistic + HGB) | 0.423 | 0.423 | 80.7% |
| HGB raw | 0.454 | 0.446 | 80.2% |
| HGB + sigmoid | 0.443 | 0.448 | 80.0% |
| HGB + isotonic | 0.452 | 0.451 | 80.2% |
| 4-variable logistic baseline | | 0.441 | 79.3% |
| Base rate | | 0.696 | 47.6% |

Accuracy by stage of chase (overs completed): 0–5 73%, 5–10 77%, 10–15 82%, 15–18 87%, 18–19 90%, 19–20 93%.
Calibration: ECE 0.013 on the hold-out (reliability curve in the dashboard).

## Live 1st-innings projection
HistGradientBoostingRegressor (iterations picked on validation): RMSE 24.9 (CI 22.8–26.8), R² 0.49 vs 32.6 for run-rate extrapolation. The nominal 80% interval covers 74% on the hold-out.

## Pre-match models
- Score: no learned model beat the rolling 40-match league par on validation by the required 1%, so par is shipped (hold-out RMSE 35.7).
- Win probability: logistic regression, 50.2% accuracy (CI 43.9–56.1), ROC-AUC 0.47, log-loss 0.710 vs 0.699 for a constant. Treat as no signal.

## Known failure modes
- Distribution shift: scoring rose by about 24 runs from 2023; intervals under-cover and 2023+ is a small sample.
- Extreme states (e.g. final over) are easy; headline accuracy there is not evidence of skill beyond arithmetic.
- Impact Player substitutions, injuries, weather and DLS-shortened games are not modelled.
