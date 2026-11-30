from __future__ import annotations

import time

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from scrip.api.schemas import CompareIn, GnnIn, ScenarioIn, SimulateIn
from scrip.api.util import clean
from scrip.db import models as m
from scrip.db.session import get_engine, session_scope
from scrip.models.montecarlo import Scenario, compare
from scrip.services.state import get_state

router = APIRouter(prefix="/api", tags=["simulation"])

PRESETS = {
    "red_sea_closure": {"name": "Red Sea / Suez closure (90 days)", "chokepoint_prob": {"Suez Canal / Red Sea": 1.0}},
    "taiwan_strait_blockade": {"name": "Taiwan Strait blockade", "chokepoint_prob": {"Taiwan Strait": 1.0},
                               "chokepoint_extra_days": {"Taiwan Strait": 10}, "country_force_outage_days": {"TWN": 45}},
    "china_lockdown": {"name": "China regional lockdowns (45 days)", "country_force_outage_days": {"CHN": 45}},
    "panama_drought": {"name": "Panama Canal drought restrictions", "chokepoint_prob": {"Panama Canal": 1.0},
                       "chokepoint_extra_days": {"Panama Canal": 12}},
    "south_asia_floods": {"name": "South Asia monsoon floods", "country_p_multiplier": {"BGD": 4, "IND": 2.5, "PAK": 3}},
    "global_demand_surge": {"name": "Demand surge +30%", "demand_multiplier": 1.3},
    "resilience_program": {"name": "Resilience program: +14d safety stock, surge 1.4x", "safety_stock_days": 35,
                           "surge_capacity": 1.4},
}


def _scenario(s: ScenarioIn | None) -> dict | None:
    return s.model_dump() if s else None


def _slim(r: dict) -> dict:
    keep = ["scenario", "n", "seed", "expected_loss", "std_loss", "p_any_loss", "median_loss", "p90_loss", "var95", "var99",
            "cvar95", "expected_lost_revenue", "horizon_revenue", "expected_fill_rate", "histogram",
            "chokepoint_expected_loss", "chokepoint_p_closed", "dc_expected_loss", "dc_p_stockout", "plant_p_shortage",
            "country_expected_loss"]
    out = {k: r[k] for k in keep if k in r}
    out["top_suppliers"] = sorted(r["supplier_expected_loss"].items(), key=lambda kv: -kv[1])[:15]
    return out


@router.get("/scenarios/presets")
def presets():
    return PRESETS


@router.post("/simulate")
def simulate(body: SimulateIn):
    st = get_state()
    t = time.time()
    r = st.simulator.run(_scenario(body.scenario), n=body.n, seed=body.seed)
    out = _slim(r)
    out["runtime_s"] = round(time.time() - t, 3)
    if body.save:
        with session_scope() as s:
            row = m.SimulationRun(name=body.scenario.name, scenario=clean(body.scenario.model_dump()), n_scenarios=body.n,
                                  seed=body.seed, summary=clean({k: out[k] for k in ("expected_loss", "var95", "cvar95",
                                                                                      "expected_fill_rate", "p_any_loss")}))
            s.add(row); s.flush(); out["run_id"] = row.id
    return clean(out)


@router.post("/simulate/compare")
def simulate_compare(body: CompareIn):
    st = get_state()
    t = time.time()
    r = compare(st.simulator, _scenario(body.baseline), _scenario(body.scenario), n=body.n, seed=body.seed)
    return clean({"baseline": _slim(r["baseline"]), "scenario": _slim(r["scenario"]), "delta": r["delta"],
                  "runtime_s": round(time.time() - t, 3)})


@router.get("/simulations")
def simulations(limit: int = 50):
    with get_engine().connect() as c:
        df = pd.read_sql(f"SELECT id, created_at, name, n_scenarios, seed, summary, scenario FROM simulation_run "
                         f"ORDER BY id DESC LIMIT {int(limit)}", c)
    return clean(df)


@router.post("/network/propagate")
def gnn_propagate(body: GnnIn):
    """Instant risk propagation with the GNN surrogate, optionally validated against Monte Carlo."""
    import torch

    from scrip.models.gnn import network_to_graph
    st = get_state()
    if st.gnn is None:
        raise HTTPException(503, "GNN surrogate not trained")
    sc = Scenario.from_dict(body.scenario.model_dump())
    p = st.simulator.p90.copy()
    for iso, mult in sc.country_p_multiplier.items():
        mask = st.simulator.iso == iso
        p[mask] = 1 - (1 - p[mask]) ** mult
    ci = dict(zip(st.country_risk.iso3, st.country_risk.index01.fillna(st.country_risk.index01.median())))
    t = time.time()
    g = network_to_graph(st.network, p, ci, sc)
    with torch.no_grad():
        pred = torch.sigmoid(st.gnn(g)).numpy()
    gnn_ms = (time.time() - t) * 1000
    out = {"gnn_ms": round(gnn_ms, 1), "nodes": [{"id": k, "p_gnn": float(v)} for k, v in zip(g.node_ids, pred)]}
    if body.validate_with_mc:
        sim = st.simulator
        saved = sim.p90
        sim.p90 = p
        try:
            t = time.time()
            r = sim.run({k: v for k, v in body.scenario.model_dump().items() if k != "country_p_multiplier"}, n=4000, seed=5)
            out["mc_ms"] = round((time.time() - t) * 1000, 1)
        finally:
            sim.p90 = saved
        y = {**r["supplier_p_effective_outage"], **r["plant_p_shortage"], **r["dc_p_stockout"]}
        for n in out["nodes"]:
            n["p_mc"] = y.get(n["id"])
        a = np.array([[n["p_gnn"], n["p_mc"]] for n in out["nodes"] if n["p_mc"] is not None])
        out["agreement"] = {"mae": float(np.abs(a[:, 0] - a[:, 1]).mean()),
                            "corr": float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])}
    return clean(out)
