from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException

from scrip.api.schemas import IngestIn, ReportIn, RLIn, TextIn
from scrip.api.util import clean
from scrip.config import get_settings
from scrip.db import models as m
from scrip.db.session import get_engine, session_scope
from scrip.services import cache
from scrip.services.state import get_state, refresh_state

router = APIRouter(prefix="/api", tags=["intelligence"])


def _recs() -> dict:
    key = "scrip:recs"
    v = cache.get(key)
    if v is None:
        from scrip.services.recommend import alternative_routes, alternative_suppliers
        st = get_state()
        v = clean({"suppliers": alternative_suppliers(st), "routes": alternative_routes(st)})
        cache.set(key, v, ttl=1800)
    return v


@router.get("/recommendations")
def recommendations():
    return _recs()


@router.post("/rl/recommend")
def rl_recommend(body: RLIn):
    st = get_state()
    if st.advisor is None:
        raise HTTPException(503, "RL agent not trained")
    return clean(st.advisor.recommend(body.disrupted, body.chokepoint_closed, body.seed))


@router.get("/signals")
def signals(category: str | None = None, iso3: str | None = None, limit: int = 300):
    q, p = "SELECT * FROM risk_signal WHERE 1=1", {}
    if category:
        q += " AND category = :c"; p["c"] = category
    if iso3:
        q += " AND iso3 = :i"; p["i"] = iso3
    q += f" ORDER BY published_at DESC LIMIT {int(limit)}"
    from sqlalchemy import text
    with get_engine().connect() as c:
        df = pd.read_sql(text(q), c, params=p)
    return clean(df)


@router.post("/nlp/extract")
def nlp_extract(body: TextIn):
    from scrip.models.nlp_risk import get_extractor
    ex = get_extractor()
    return clean([{"text": t, "risks": [asdict(e) for e in ex.extract(t)]} for t in body.texts])


@router.get("/causal")
def causal():
    p = get_settings().reports_dir / "causal_drivers.json"
    if not p.exists():
        raise HTTPException(404, "causal analysis not run")
    return json.loads(p.read_text())


@router.post("/reports/executive")
def executive_report(body: ReportIn):
    from scrip.services.reports import generate
    st = get_state()
    r = _recs()
    rep = generate(st, r["suppliers"], r["routes"], use_llm=body.use_llm)
    with session_scope() as s:
        row = m.ExecutiveReport(title=rep["title"], markdown=rep["markdown"], generator=rep["generator"],
                                payload=clean(rep["facts"]))
        s.add(row); s.flush(); rep["id"] = row.id
    return clean(rep)


@router.get("/reports")
def reports(limit: int = 20):
    with get_engine().connect() as c:
        df = pd.read_sql(f"SELECT id, created_at, title, generator, markdown FROM executive_report ORDER BY id DESC "
                         f"LIMIT {int(limit)}", c)
    return clean(df)


# ------------------------------------------------------------------------------------- data ops
INGEST_JOBS = {"worldbank", "ports", "dataco", "noaa", "gdelt", "comtrade", "osm_ports"}


def _run_ingest(source: str, params: dict):
    from scrip.pipelines import ingest, seed
    getattr(ingest, source)(**params)
    cache.clear()
    refresh_state()
    seed.network_and_risk()


@router.post("/ingest/{source}", status_code=202)
def trigger_ingest(source: str, body: IngestIn, bg: BackgroundTasks):
    if source not in INGEST_JOBS:
        raise HTTPException(400, f"source must be one of {sorted(INGEST_JOBS)}")
    bg.add_task(_run_ingest, source, body.params)
    return {"accepted": True, "source": source}


@router.get("/ingestion/runs")
def ingestion_runs(limit: int = 100):
    with get_engine().connect() as c:
        df = pd.read_sql(f"SELECT * FROM ingestion_run ORDER BY id DESC LIMIT {int(limit)}", c)
    return clean(df)


@router.get("/data/provenance")
def provenance():
    s = get_settings()
    real = json.loads((s.raw_dir / "PROVENANCE.json").read_text())
    return {"real_files": real, "synthetic": {
        "enterprise_network": "data/synthetic/enterprise_network.json – suppliers, BOM links, shares, spend, quality, "
                              "financial health (is_synthetic=true). Anchored on real UN/LOCODE coordinates, real World "
                              "Bank country indicators and real DataCo revenue mix.",
        "gnn_training_graphs": "Randomised networks labelled by the Monte Carlo engine.",
        "rl_environment": "Synthetic supplier economics/dynamics; demand replayed from real DataCo series."}}
