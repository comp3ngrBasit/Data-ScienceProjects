# SCRIP — Supply Chain Risk Intelligence Platform

An end-to-end platform that predicts supply-chain disruptions, quantifies financial exposure and
recommends mitigations, with an interactive command-center dashboard.

| Capability | Implementation | Trained / evaluated on |
|---|---|---|
| Shipment delay forecasting | LightGBM (calibrated) + XGBoost + multiclass delay distribution, SHAP | **Real** DataCo order history (180,519 order lines), chronological splits |
| Demand forecasting | Direct multi-horizon LightGBM quantile models (P10/P50/P90) | **Real** DataCo weekly demand |
| Causal drivers | Double/debiased ML (partially linear, cross-fitted) + 3 refutation tests | **Real** DataCo shipments + World Bank indicators |
| Country risk | Composite index from World Bank LPI, WGI political stability, inflation, GDP growth, trade openness + live NLP/weather signals | **Real** |
| NLP risk extraction | Gazetteer + taxonomy rule extractor with negation/de-escalation; optional Claude LLM extractor | Live GDELT + NOAA text (fixture-tested) |
| Graph neural networks | GATv2 disruption-propagation surrogate of the Monte Carlo engine; GraphSAGE on the real lane graph | Synthetic MC labels / real DataCo graph |
| Monte Carlo exposure | Vectorised, Gaussian-copula correlated failures, Leontief BOM propagation, chokepoints, VaR/CVaR | Synthetic network on real geography & revenue mix |
| Reinforcement learning | PPO (Stable-Baselines3) sourcing / order-quantity / routing agent | Synthetic environment, real demand replay |

**Real vs synthetic is never mixed silently.** Every synthetic entity carries `is_synthetic=true`, every
real file is listed with SHA-256 in `data/raw/PROVENANCE.json`, and the UI badges each view
(`REAL DATA` / `SYNTHETIC` / `REAL + SYNTHETIC`). See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Measured results (held-out data)

| Model | Metric (test window / held-out set) | Model | Baseline |
|---|---|---|---|
| Late-delivery classifier | ROC-AUC (95% CI) | **0.776** (0.770–0.781) | 0.739 (0.733–0.743) — trailing shipping-mode late rate |
| | Brier · log-loss · ECE | **0.175 · 0.502 · 0.008** | 0.189 · 0.539 · 0.007 |
| | ROC-AUC on regime-shift window (Oct-17→Jan-18) | **0.775** | 0.747 |
| Delay-days distribution | Ranked probability score | **0.1071** | 0.1081 — per-mode empirical distribution |
| Weekly demand (P50) | WAPE | 7.0% | 7.0% — 4-week moving average (tie) |
| Weekly demand (intervals) | 80% interval coverage · P90 pinball | **86% · 3.25** | 81% · 3.46 |
| GNN surrogate | R² vs Monte Carlo, 40 unseen networks | **0.988** | −0.96 — independent-failure approximation |
| Real-data lane GNN | Weighted MAE, country late rate | 0.032 | **0.021** — global mean (*negative result*) |
| PPO sourcing agent | Mean 26-week cost, 300 held-out episodes | **$1.005M** | $1.049M risk-aware heuristic (paired Δ −$44K, CI −$56K…−$33K) |
| | 5th-percentile fill rate | 78.7% | **83.3%** (agent trades tail service for cost) |

Causal finding (real data): shipping mode is the only robust driver of lateness
(First vs Standard Class **+59.9 pp**, CI 59.2–60.6); destination LPI, political stability, weekend
orders, basket size and discounts have **no material effect** once confounders are adjusted for.
Full details and caveats: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

**What these numbers do not show:** production readiness for any specific company. The supplier
network is synthetic, supplier failure probabilities are a documented prior (no public failure
labels exist), and DataCo is a single retailer's history. Treat this as a working platform to plug
your own supplier master, incident history and ERP data into.

## Quick start

### Option A — Docker (PostGIS, Redis, API, dashboard, MLflow)
```bash
cp .env.example .env            # optionally add Comtrade / Anthropic / Kaggle keys
docker compose up -d --build    # first build ~10 min
# dashboard  http://localhost:8080      API docs  http://localhost:8000/docs
# MLflow     http://localhost:5000      Airflow: docker compose --profile orchestration up -d  -> :8081
```
The `bootstrap` service loads the shipped real snapshots and trained-model outputs into PostGIS, then
pulls live NOAA, GDELT and World Bank data (failures are logged, never faked).

### Option B — Local (no Docker; SQLite + in-process cache)
Windows PowerShell:
```powershell
.\scripts\run_local.ps1
```
macOS / Linux:
```bash
./scripts/run_local.sh
```
Both create a virtualenv, install pinned dependencies, load data into `data/scrip.db`, and serve the
API **and** the built dashboard at http://localhost:8000.

### Re-train everything from scratch
```bash
cd backend
python -m scrip.pipelines.cli all            # live ingestion + features + all models + seed (~40 min CPU)
python -m scrip.pipelines.cli all --offline --fast   # shipped snapshots, reduced budgets (~10 min)
python -m scrip.pipelines.cli train --only delay,demand   # selected models
python -m pytest                              # 34 tests
```

## Repository layout
```
backend/scrip/
  ingestion/    World Bank, UN Comtrade, NOAA, GDELT, OSM Overpass, UN/LOCODE, DataCo/Kaggle clients
  features/     leakage-safe, point-in-time feature engineering + chronological splits
  models/       delay, demand, causal, gnn, nlp_risk, montecarlo, rl, tracking (MLflow), metrics
  synthetic/    enterprise network generator (synthetic, anchored on real data)
  services/     risk index, recommendations, executive reports, cache, app state
  api/          FastAPI app + routers (OpenAPI at /docs)
  pipelines/    CLI: ingest | features | train | seed | all
backend/tests/  pytest suite (features/leakage, parsers, simulation, NLP, RL, risk, API)
frontend/       React + TypeScript + Plotly command center (11 views)
airflow/dags/   live signals (2-hourly), reference data (daily), retraining (weekly)
db/schema.sql   PostgreSQL + PostGIS schema
data/raw        real source snapshots + PROVENANCE.json      data/synthetic  synthetic network
artifacts/      trained models, evaluation reports, registry  mlruns/  MLflow tracking DB
docs/           ARCHITECTURE, MODEL_CARD, DATA_SOURCES, DEPLOYMENT, API
```
