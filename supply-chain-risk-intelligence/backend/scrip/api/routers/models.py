from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException

from scrip.config import get_settings
from scrip.models import tracking

router = APIRouter(prefix="/api/models", tags=["models"])
REPORTS = {"delay_model": "delay_model", "demand_model": "demand_model", "gnn_surrogate": "gnn_surrogate",
           "gnn_lane_real": "gnn_lane_real", "causal_dml": "causal_drivers", "rl_sourcing_ppo": "rl_agent",
           "nlp_extractor": "nlp_extractor"}


@router.get("")
def list_models():
    reg = tracking.load_registry()
    out = []
    for name, e in reg.items():
        out.append({"name": name, "version": e["version"], "data_kind": e["data_kind"], "registered_at": e["registered_at"],
                    "has_report": (get_settings().reports_dir / f"{REPORTS.get(name, name)}.json").exists()})
    p = get_settings().reports_dir / "nlp_extractor.json"
    if p.exists() and "nlp_extractor" not in reg:
        out.append({"name": "nlp_extractor", "version": "rules_v1", "data_kind": "fixture", "registered_at": None,
                    "has_report": True})
    return out


@router.get("/{name}/report")
def model_report(name: str):
    p = get_settings().reports_dir / f"{REPORTS.get(name, name)}.json"
    if not p.exists():
        raise HTTPException(404, f"no report for {name}")
    return json.loads(p.read_text())
