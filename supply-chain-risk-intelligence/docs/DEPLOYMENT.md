# Deployment

## 1. Docker Compose (recommended)
Requirements: Docker Desktop (Windows/macOS) or Docker Engine + Compose v2, ~8 GB RAM, ~12 GB disk.

```bash
cp .env.example .env        # edit secrets/keys (all optional except POSTGRES_PASSWORD in production)
docker compose up -d --build
docker compose logs -f bootstrap     # watch data load + live ingestion
```
| Service | URL | Purpose |
|---|---|---|
| web | http://localhost:8080 | dashboard (nginx, proxies /api) |
| api | http://localhost:8000 · /docs | FastAPI (also serves the dashboard) |
| db | localhost:5432 | PostgreSQL 16 + PostGIS 3.4 (schema `db/schema.sql`) |
| redis | internal | response cache |
| mlflow | http://localhost:5000 | experiment tracking UI |
| airflow | http://localhost:8081 (`--profile orchestration`) | scheduled ingestion & retraining; login printed in `docker compose logs airflow` |

Retrain inside the stack: `docker compose run --rm api python -m scrip.pipelines.cli train`.

## 2. Local without Docker
Python 3.11–3.13 and (only to rebuild the UI) Node 20+.
```powershell
# Windows
.\scripts\run_local.ps1            # add -Live to pull live APIs on first run
```
```bash
./scripts/run_local.sh             # LIVE=1 ./scripts/run_local.sh for live APIs
```
To use PostgreSQL locally set `SCRIP_DATABASE_URL=postgresql+psycopg://user:pass@host:5432/scrip`.

Dashboard development with hot reload: `cd frontend && npm install && npm run dev` (proxies /api to :8000).

## 3. Configuration (`.env`, prefix `SCRIP_`)
| Variable | Default | Notes |
|---|---|---|
| `SCRIP_DATABASE_URL` | SQLite file `data/scrip.db` | PostgreSQL in Docker |
| `SCRIP_REDIS_URL` | unset → in-process cache | |
| `SCRIP_COMTRADE_API_KEY` | unset → preview API | free key at comtradedeveloper.un.org |
| `SCRIP_NOAA_USER_AGENT` | generic | NOAA asks for contact info |
| `SCRIP_ANTHROPIC_API_KEY` | unset → rules + template | enables LLM extraction and report prose |
| `SCRIP_KAGGLE_USERNAME/KEY` | unset → mirror | only if `data/raw/dataco` is missing |
| `SCRIP_MLFLOW_TRACKING_URI` | `sqlite:///mlruns/mlflow.db` | |

## 4. Production hardening checklist (not done for you)
This build is a complete, working platform, but it has **not** been load-tested, penetration-tested or
reviewed for your compliance needs. Before production use:
* put the API behind your SSO / API gateway (no authentication is built in);
* set a strong `POSTGRES_PASSWORD`, restrict `SCRIP_API_CORS_ORIGINS`, use managed Postgres/Redis;
* replace the synthetic network and supplier hazard prior with your own supplier master and incident history;
* label a sample of real GDELT headlines to measure NLP field accuracy;
* add alerting on ingestion-run failures and on model drift (the weekly DAG re-evaluates; wire its metrics to your monitoring).
