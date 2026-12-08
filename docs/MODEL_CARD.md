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

## Next-ball outcome model (7 classes: dot, 1, 2, 3+, four, six, wicket)
- Inputs: innings, over, balls done, score, wickets, runs/wickets in the last 12 deliveries, chase target and required rate, venue and team scoring context, and optionally causal career ratings of the striker (strike rate, dismissal rate) and the bowler (economy, wicket rate). Ratings use only matches played before the rated match and are shrunk towards the league average (60-240 pseudo-balls), so debutants start at the league rate.
- Selection: gradient-boosted classifier, iteration count and feature set chosen on a validation block that sits between fit and test in time. The feature set with batter/bowler ratings won (validation log-loss 1.4355 vs 1.4392 without).
- Hold-out (2023+, 239 matches, 54,206 legal deliveries), multiclass log-loss with match-clustered 95% CIs:

| Model | Log-loss | Top-class accuracy |
|---|---:|---:|
| League class frequencies | 1.536 (1.527-1.546) | 39.6% |
| Frequencies by innings and over | 1.506 (1.496-1.516) | 42.6% |
| Boosted, match state only | 1.486 (1.477-1.495) | 42.8% |
| **Boosted, state + batter/bowler ratings (shipped)** | **1.482 (1.473-1.491)** | **42.9%** |

- The paired gain over the by-over baseline is 0.024 nats (95% CI 0.021-0.027): real but small, as expected for a single delivery that is mostly luck. The player ratings add about 0.005 nats on top of match state.
- The what-if "next over" view Monte-Carlos six deliveries from this model (2,000 paths), updating score, wickets and recent form after each ball. It carries the one-ball model's errors forward and ignores batter changes after a wicket, so treat it as an illustration of the spread, not a forecast.

## Experiment: player identities in the live win-probability model
Question: does telling the live model who is batting (striker and non-striker) and bowling improve it? Result on the 2023+ hold-out (237 matches): **no reliable gain.** Logistic + ratings is 0.0013 nats better than the shipped logistic (paired 95% CI -0.0048 to +0.0022, includes zero); a boosted model with ratings is significantly *worse* (+0.027, CI 0.003 to 0.053). Validation also prefers the shipped model, so it stays. The chase state already carries almost all of the signal.

## Player impact (WPA) and phase analytics
- Player impact credits every delivery's change in win probability to the batter on strike (positive = helped the chasing side) and the bowler (positive = helped the defending side). Chases only; a wicket is credited to the striker even for run-outs of the non-striker; seasons before 2023 were in the model's training data, so the dashboard defaults to the held-out era.
- Phase analytics are descriptive (no model). The 2023 scoring jump is uneven: powerplay +10.0 runs per innings (PSI 0.57), middle overs +10.3 (0.38), death overs only +3.5 (0.10, moderate).

## Known failure modes
- Distribution shift: scoring rose by about 24 runs from 2023; intervals under-cover and 2023+ is a small sample.
- Extreme states (e.g. final over) are easy; headline accuracy there is not evidence of skill beyond arithmetic.
- Impact Player substitutions, injuries, weather and DLS-shortened games are not modelled.
