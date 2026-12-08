# Design decisions

| Decision | Alternative | Why |
|---|---|---|
| Chronological fit/val/test split | Random split | Random splits leak future form and inflated pre-match accuracy to ~67%. |
| Select models on validation, report once on test | Pick the best test score | Selecting on the test set makes the reported number optimistic. |
| Boosting iterations from a temporal validation block | `early_stopping=True` (random split) | A random ball-level split puts balls of one match on both sides and overfits. This was the real cause of the earlier "calibration gain". |
| Parsimony rule vs a no-learning benchmark | Always ship the best-looking candidate | A learned model must beat league par by 1% on validation to be shipped. |
| Match-clustered bootstrap CIs | Row-level CIs | Balls in a match are correlated; row-level intervals are too narrow. |
| Shared `live_features` functions | Per-surface formulas | Zero training-serving skew, tested. |
| Exact grouped Shapley (5 groups, 32 coalitions) | TreeSHAP on 21 collinear features | Works for any `predict_proba` model and satisfies efficiency exactly. |
| Reject unknown team/venue with 422 | Fall back to league averages | Silent fallbacks return confident-looking nonsense. |
| Commit small artifacts (~1.5 MB) | Git LFS / Releases | Streamlit Cloud needs them in the repo; after the model shrank, history bloat is no longer a concern. |
| Causal, shrunk player ratings (matches before the rated match only) | Career-to-date or whole-dataset averages | Whole-dataset averages leak the future into every delivery; shrinkage stops a debutant's 2 balls from setting his rating. Tested by mutating a late match. |
| Report the player-aware live model as an experiment and keep the simpler model | Ship whatever scored best on the test set | The paired CI against the shipped model includes zero; the extra inputs also make serving harder. |
| Next-ball model scored against "frequencies by over" | Scored against the league average only | The league average is a strawman; the by-over baseline is what a sensible analyst would use. |
| Player WPA from the existing live model | A separate player-value model | Reuses the calibrated, tested model; credits are exactly conserved (batting total = minus bowling total), which is tested. |
