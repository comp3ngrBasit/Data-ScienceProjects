"""Process-wide application state: the enterprise network, risk model outputs, simulator and loaded models.
Built lazily from the database / artifacts and refreshed after ingestion or retraining."""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from scrip.config import get_settings
from scrip.db.session import get_engine

log = logging.getLogger(__name__)
_lock = threading.Lock()
_state: "AppState | None" = None


@dataclass
class AppState:
    network: object
    country_risk: pd.DataFrame
    supplier_risk: pd.DataFrame
    region_of: dict

    @cached_property
    def simulator(self):
        from scrip.models.montecarlo import Simulator
        return Simulator(self.network, self.supplier_risk.set_index("id").loc[self.network.suppliers.id, "p90"].values,
                         self.region_of)

    @cached_property
    def delay_predictor(self):
        from scrip.models.delay import DelayPredictor
        try:
            return DelayPredictor()
        except FileNotFoundError:
            return None

    @cached_property
    def gnn(self):
        from scrip.models.gnn import load_surrogate
        return load_surrogate()

    @cached_property
    def advisor(self):
        try:
            from scrip.models.rl import SourcingAdvisor
            return SourcingAdvisor()
        except Exception as e:  # noqa: BLE001
            log.warning("RL advisor unavailable: %s", e)
            return None

    @cached_property
    def baseline_mc(self) -> dict:
        return self.simulator.run(None, n=get_settings().mc_default_scenarios, seed=get_settings().random_seed)


def live_signals() -> pd.DataFrame:
    from scrip.models.nlp_risk import country_intensity
    try:
        sig = pd.read_sql("SELECT * FROM risk_signal", get_engine())
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    return country_intensity(sig)


def build_state() -> AppState:
    from scrip.ingestion import dataco, worldbank as wb
    from scrip.services import risk
    from scrip.synthetic import network as N
    s = get_settings()
    net_path = s.synthetic_dir / "enterprise_network.json"
    if net_path.exists():
        net = load_network(net_path)
    else:
        rev = N.annual_revenue_by_market_dept(dataco.load_clean())
        net = N.build_enterprise_network(rev)
        save_network(net, net_path)
    cr = risk.country_risk(risk.latest_indicators(), live_signals())
    sr = risk.supplier_disruption_prob(net.suppliers, cr)
    meta = wb.load_country_metadata()
    return AppState(net, cr, sr.components, dict(zip(meta.iso3, meta.region)))


def get_state() -> AppState:
    global _state
    with _lock:
        if _state is None:
            _state = build_state()
        return _state


def refresh_state() -> AppState:
    global _state
    with _lock:
        _state = build_state()
    return _state


# --------------------------------------------------------------------------- network (de)serialisation
def save_network(net, path) -> None:
    payload = {"suppliers": net.suppliers.to_dict("records"), "facilities": net.facilities.to_dict("records"),
               "edges": net.edges.to_dict("records"), "revenue_daily": net.revenue_daily.to_dict("records"),
               "meta": {**net.meta, "is_synthetic": True,
                        "note": "Synthetic enterprise network anchored on real UN/LOCODE geography and real DataCo revenue mix."}}
    path.write_text(json.dumps(payload, default=lambda o: o.item() if isinstance(o, np.generic) else str(o), indent=1))


def load_network(path):
    from scrip.synthetic.network import Network
    p = json.loads(path.read_text())
    return Network(pd.DataFrame(p["suppliers"]), pd.DataFrame(p["facilities"]), pd.DataFrame(p["edges"]),
                   pd.DataFrame(p["revenue_daily"]), p["meta"])
