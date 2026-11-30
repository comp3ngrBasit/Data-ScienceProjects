# Architecture

```mermaid
flowchart LR
  subgraph Sources[Real sources]
    WB[World Bank API] --- CT[UN Comtrade] --- NOAA[NOAA NWS] --- GD[GDELT DOC] --- OSM[OSM Overpass] --- KG[Kaggle DataCo] --- LOC[UN/LOCODE]
  end
  Sources --> ING[Ingestion clients<br/>retry · cache · provenance · run log]
  ING --> DB[(PostgreSQL + PostGIS)]
  ING --> NLP[NLP risk extractor<br/>rules / Claude]
  NLP --> DB
  DB --> FE[Point-in-time features<br/>chronological splits]
  FE --> DELAY[Delay models<br/>LightGBM · XGBoost · SHAP]
  FE --> DEM[Demand quantiles]
  FE --> CAU[Causal DML]
  DB --> RISK[Country risk index<br/>supplier hazard]
  RISK --> NET[Enterprise network<br/>synthetic, real anchors]
  NET --> MC[Monte Carlo engine<br/>copula · BOM · chokepoints]
  MC --> GNN[GNN surrogate]
  MC --> REC[Recommendations]
  DEM --> RL[PPO sourcing agent]
  DELAY & DEM & CAU & GNN & RL --> REG[MLflow + registry]
  MC & REC & RL & DELAY & RISK --> API[FastAPI + Redis cache]
  API --> UI[React / TypeScript / Plotly<br/>command center]
  AF[Airflow DAGs] -.schedules.-> ING & FE & REG
```

## Components
* **API** (`scrip/api`) — FastAPI, pydantic validation (422 on bad input), global error handler
  returning structured JSON, gzip, timing header, CORS, OpenAPI at `/docs`. Serves the built dashboard
  from the same origin.
* **State** (`services/state.py`) — process-wide, lazily built: network, risk scores, simulator,
  loaded models; refreshed after ingestion. Expensive results (recommendations, risk map) cached in
  Redis with in-process fallback.
* **Database** — SQLAlchemy 2 models (`db/models.py`), works on PostgreSQL/PostGIS and SQLite. On
  PostGIS, generated `geography(Point,4326)` columns + GiST indexes are added for spatial queries.
  Bulk loads use SQLAlchemy Core (JSON-safe on both dialects). Tested end-to-end on PostgreSQL 16;
  the PostGIS DDL itself is exercised by the Docker stack.
* **Orchestration** — Airflow DAGs call the same CLI as local runs (`scrip.pipelines.cli`).

## Key design decisions
* **Real/synthetic separation** is structural (columns, files, UI badges), not a footnote.
* **Point-in-time correctness** is enforced in one module and unit-tested.
* **Every recommendation is priced by simulation** with common random numbers, so "loss avoided"
  is a paired difference with a confidence interval rather than a heuristic score.
* **GNN as a surrogate**, cross-checked against Monte Carlo at request time.
* **Graceful degradation** — no LLM key → rule extractor + template report; no Redis → in-process
  cache; API unreachable → stale real cache, run logged as failed; no PostGIS → lat/lon columns.

## API surface (see `/docs` for schemas)
`GET /api/health · /api/overview · /api/risk/countries · /api/risk/map · /api/suppliers[/{id}]`
`GET /api/shipments/predictions · /api/shipments/summary · /api/shipments/{id}/explain · POST /api/shipments/predict`
`GET /api/demand/forecast · /api/scenarios/presets · /api/simulations · POST /api/simulate · /api/simulate/compare · /api/network/propagate`
`GET /api/recommendations · POST /api/rl/recommend · GET /api/signals · POST /api/nlp/extract · GET /api/causal`
`POST /api/reports/executive · GET /api/reports · GET /api/models · /api/models/{name}/report`
`POST /api/ingest/{source} · GET /api/ingestion/runs · /api/data/provenance`
