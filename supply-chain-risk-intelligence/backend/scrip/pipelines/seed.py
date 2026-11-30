"""Persist the network, risk scores and model outputs to the database (idempotent)."""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from scrip.config import get_settings
from scrip.db import models as m
from scrip.pipelines.ingest import _replace
from scrip.services.state import refresh_state

log = logging.getLogger(__name__)


def network_and_risk() -> dict:
    st = refresh_state()
    net = st.network
    sup = net.suppliers.copy()
    sup_cols = [c.name for c in m.Supplier.__table__.columns]
    _replace(m.Supplier.__table__, sup[[c for c in sup_cols if c in sup.columns]])
    fac = net.facilities[["id", "name", "kind", "iso3", "city", "lat", "lon", "market", "is_synthetic"]]
    _replace(m.Facility.__table__, fac)
    e = net.edges.copy()
    e = e.assign(share=e.share, mode=e["mode"])[["src_id", "dst_id", "share", "mode", "origin_port", "dest_port",
                                                  "transit_days", "is_synthetic"]]
    _replace(m.NetworkEdge.__table__, e)
    today = date.today()
    cr = st.country_risk.dropna(subset=["index01"])
    rows = [{"entity_type": "country", "entity_id": r.iso3, "as_of": today, "p_disruption_90d": float(r.index01),
             "risk_score": float(r.risk_score),
             "components": {k: (None if pd.isna(getattr(r, k)) else float(getattr(r, k)))
                            for k in ("logistics", "political", "macro", "openness", "live")},
             "model_version": "country_index_v1"} for r in cr.itertuples()]
    mc = st.baseline_mc
    for r in st.supplier_risk.itertuples():
        rows.append({"entity_type": "supplier", "entity_id": r.id, "as_of": today, "p_disruption_90d": float(r.p90),
                     "risk_score": float(min(100, 100 * r.p90 / 0.25)),
                     "components": {"country": r.country, "financial": r.financial, "quality": r.quality,
                                    "live_signals": r.live_signals,
                                    "expected_loss_usd": mc["supplier_expected_loss"].get(r.id, 0.0),
                                    "p_effective_outage": mc["supplier_p_effective_outage"].get(r.id, 0.0)},
                     "model_version": "supplier_hazard_v1"})
    _replace(m.RiskScore.__table__, pd.DataFrame(rows), m.RiskScore.as_of == today)
    return {"suppliers": len(sup), "facilities": len(fac), "edges": len(e), "risk_scores": len(rows)}


def model_outputs() -> dict:
    s = get_settings()
    out = {}
    p = s.processed_dir / "shipment_predictions.parquet"
    if p.exists():
        pr = pd.read_parquet(p)
        out["shipment_predictions"] = _replace(m.ShipmentPrediction.__table__, pr[
            ["order_item_id", "model_version", "p_late", "delay_q10", "delay_q50", "delay_q90"]])
    p = s.processed_dir / "demand_forecasts.parquet"
    if p.exists():
        fc = pd.read_parquet(p)
        fc["week"] = pd.to_datetime(fc["week"]).dt.date
        out["demand_forecasts"] = _replace(m.DemandForecast.__table__, fc)
    from scrip.models import tracking
    reg = tracking.load_registry()
    rows = [{"name": k, "version": v["version"], "path": str(v["path"]), "metrics": v["metrics"],
             "data_kind": v["data_kind"], "is_active": True} for k, v in reg.items()]
    out["model_versions"] = _replace(m.ModelVersion.__table__, pd.DataFrame(rows)) if rows else 0
    return out
