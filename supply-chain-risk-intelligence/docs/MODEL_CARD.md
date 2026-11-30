# Model card

All numbers below are produced by the code in `backend/scrip/models` and stored in
`artifacts/reports/*.json`; the dashboard's *Models & Explainability* view renders the same files.
Each model was evaluated **once** on data it never saw during training or model selection.

## 1. Shipment late-delivery classifier and delay distribution — REAL data

**Data.** DataCo SMART Supply Chain (Kaggle), 180,519 order lines, Jan 2015 – Jan 2018. Canceled
orders (no delivery outcome) excluded from training/evaluation.

**Target.** `Late_delivery_risk` (real shipping days > scheduled days) and delay days (real − scheduled, −2…+4).

**Splits (chronological).** train 2015-01→2016-09 (109k) · validation 2016-10→2017-03 (31k, early
stopping + isotonic calibration) · test 2017-04→2017-09 (31k) · regime-shift 2017-10→2018-01 (8.6k;
catalogue/volume change, reported separately).

**Leakage controls** (unit-tested in `tests/test_features.py`):
* all post-order columns are namespaced `y_*` and excluded from features;
* rolling lane statistics (late rate / mean delay over 90 days by mode, region, mode×market,
  department) only use shipments whose outcome was known **before the order day**;
* World Bank indicators joined with a one-year publication lag (point-in-time);
* basket features use only same-order information available at checkout.

**Results (test).** LightGBM ROC-AUC 0.776 (bootstrap 95% CI 0.770–0.781) vs 0.739 (0.733–0.743) for
the point-in-time shipping-mode late-rate baseline; XGBoost 0.774. Brier 0.175 vs 0.189; log-loss
0.502 vs 0.539; ECE 0.008 after isotonic calibration. Regime-shift window: AUC 0.775 (baseline 0.747).
Delay distribution (LightGBM multiclass): RPS 0.1071 vs 0.1081, log-loss 1.300 vs 1.317, all pinball
losses lower than the per-mode empirical baseline. Discrete quantile intervals over-cover (99.7%) because
delays are integers — RPS/log-loss are the proper scores.

**Explainability.** SHAP TreeExplainer: global importance, dependence plots, and per-order
explanations via `GET /api/shipments/{id}/explain` and `POST /api/shipments/predict`.

**Caveats.**
* The lift over the baseline is real but moderate: shipping mode explains most of the signal.
* SHAP shows a sharp step in risk for orders placed after 12:00. This is very likely an artefact of
  how the DataCo dataset was generated, not a real operational effect; do not act on it without
  validating on your own data.
* Probabilities above 0.995 are displayed as ">99%" — the isotonic map is flat at the extremes.

## 2. Demand forecast — REAL data
Weekly units per department. Direct multi-horizon (h=1..4) LightGBM quantile models that learn the
log-ratio to the trailing 4-week moving average, using only lags ≥ h.

| Window | Model | WAPE | Pinball P10 / P50 / P90 | 80% coverage |
|---|---|---|---|---|
| test | LightGBM quantile | 7.0% | **4.01** / 7.93 / **3.25** | **86%** |
| test | 4-week moving average | 7.0% | 4.46 / 7.91 / 3.46 | 81% |
| test | seasonal naive | 10.8% | 9.08 / 12.22 / 5.71 | 75% |
| shift | LightGBM quantile | 226% | — | 34% |

Point accuracy ties the moving average (the series is very stable); the model improves the
uncertainty estimate. All models fail in the regime-shift window (DataCo's catalogue shrinks from 24
to ~10 categories) — this is surfaced, not hidden, and argues for drift monitoring + retraining
(weekly Airflow DAG).

## 3. Causal drivers of late delivery — REAL data
DML partially linear model, LightGBM nuisances, 3-fold cross-fitting, 40,000 shipments.

| Driver | θ (pp of P(late)) | 95% CI | Verdict |
|---|---|---|---|
| First vs Standard Class | +59.9 | 59.2 – 60.6 | robust causal driver |
| Second vs Standard Class | +39.5 | 38.4 – 40.6 | robust causal driver |
| Same Day vs Standard Class | +6.7 | 4.7 – 8.8 | robust causal driver |
| +1 point destination LPI | −0.1 | −8.8 – 8.7 | no material effect |
| +1 destination political stability | +2.9 | −2.8 – 8.6 | no material effect |
| Weekend order | +0.1 | −0.8 – 1.0 | no material effect |
| 3+ line items | +0.3 | −0.7 – 1.4 | no material effect |
| +10 pp discount | −0.1 | −0.7 – 0.5 | no material effect |

All drivers pass the placebo, random-common-cause and subset refutations. Identification assumes
no unobserved confounding given the listed covariates. Interpretation: in this dataset lateness is
about the **promise** (scheduled days per mode), not geography.

## 4. Country risk index — REAL data, not a trained model
Percentile-rank composite (weights: logistics 0.35, political 0.35, macro 0.20, openness 0.10) with
up to 30% weight from live NLP/weather signals once ingested. Requires ≥70% indicator coverage, so
territories with no World Bank data show "No data" instead of a misleading score. There is no
ground-truth label for "country risk"; weights are explicit configuration in `services/risk.py`.

## 5. Supplier disruption probability — documented prior
Logistic hazard: `logit p90 = −3.6 + 1.8·country_index + 1.4·(1−financial_health) + 0.8·(1−quality) +
1.0·live_signals`, mean ≈ 9%/quarter. **Not trained on observed supplier failures** — no such public
dataset exists. Replace with a fitted model (same interface) once your organisation's incident history
is loaded.

## 6. Monte Carlo exposure engine — SYNTHETIC network, real anchors
10,000 scenarios in ~0.2 s. Assumptions (all exposed as what-if parameters): Gaussian copula loadings
global 0.05 / region 0.15 / country 0.30; outage medians 21 d (tier-1) / 28 d (tier-2), log-σ 0.8; raw
buffer 10 d, WIP 5 d, DC safety stock 21 d; surge capacity 1.25×; lost-margin rate 45%; expediting 3%;
chokepoint 90-day closure priors (Red Sea 20%, Panama 8%, Hormuz 4%, Malacca 2%, Taiwan 2%).
Chokepoint priors are configurable assumptions, not forecasts. Scenario comparisons use common random
numbers and report a CI for the mean difference. Unit tests check determinism, monotonicity, VaR ≤
CVaR, and that dual-sourcing / safety stock never increase loss.

## 7. Graph neural networks
**(a) Propagation surrogate — SYNTHETIC labels.** GATv2 ×3 with edge features (share, transit,
chokepoints, single-sourcing). Trained on 160 randomised networks (real geography + real country risk),
labelled by 3,000-draw Monte Carlo; evaluated on 40 unseen networks: R² 0.988 overall (tier-1 0.977,
plants 0.922, DCs 0.901) vs an independent-failure approximation (R² −0.96). At run time the API
cross-checks it against MC (`POST /api/network/propagate`, typical MAE ≈ 0.01). It approximates the
simulator — it inherits all of the simulator's assumptions.

**(b) Real-data lane GNN — negative result.** GraphSAGE on the DataCo country→region→market graph,
5-fold CV over 44 countries: weighted MAE 0.032 vs 0.021 for the global mean. Not used in production;
kept for transparency.

## 8. RL sourcing agent — SYNTHETIC environment, real demand
PPO, 400k steps, MultiDiscrete action (supplier × order multiplier × route for 3 components).
300 held-out episodes: mean cost $1.005M vs $1.049M for the best heuristic (paired Δ −$44K, 95% CI
−$56K…−$33K), cheapest-supplier $1.167M, lowest-risk $1.309M. **Trade-off:** 5th-percentile fill
rate 78.7% vs 83.3% for the heuristic. Presented as decision support beside the heuristic.

## 9. NLP risk extractor
Rule extractor: 40 author-written fixture headlines → category micro-F1 0.94, detection 100%, country
attribution 100%. The rules were tuned while writing the fixture, so this is a regression test, not
field accuracy. To measure field accuracy, label ~300 ingested GDELT headlines and run
`scrip.models.nlp_risk.evaluate(path)`. With `SCRIP_ANTHROPIC_API_KEY` set, a Claude extractor with
the same schema is used (falls back to rules on any error).

## Monitoring & reproducibility
* MLflow (SQLite backend `mlruns/mlflow.db`) logs params, metrics, artifacts per run; `artifacts/models/registry.json` is what the API serves.
* Fixed seeds everywhere. Verified: re-running the pipeline from scratch into a clean directory reproduces the delay-model AUC and demand WAPE exactly. `--fast` cuts GNN/RL budgets (60k RL steps, 40 GNN graphs) for smoke tests – the fast RL agent does **not** beat the heuristic; the shipped agent used 400k steps.
* The regime-shift window acts as a built-in drift test; weekly retraining DAG re-evaluates every model.
