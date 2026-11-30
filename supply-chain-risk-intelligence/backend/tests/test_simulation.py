import numpy as np
import pandas as pd
import pytest

from scrip.models.montecarlo import Scenario, Simulator, compare
from scrip.synthetic.network import build_enterprise_network, route_chokepoints


@pytest.fixture(scope="module")
def sim():
    rev = pd.DataFrame([{"market": m, "department": d, "annual_sales": 1e6}
                        for m in ("USCA", "Europe", "LATAM", "Pacific Asia", "Africa")
                        for d in ("Apparel", "Technology", "Golf", "Footwear")])
    net = build_enterprise_network(rev, seed=1, scale=1.0)
    p = np.full(len(net.suppliers), 0.08)
    return Simulator(net, p, {})


def test_deterministic_with_seed(sim):
    a, b = sim.run(n=2000, seed=3), sim.run(n=2000, seed=3)
    assert a["expected_loss"] == b["expected_loss"]


def test_risk_monotonicity(sim):
    base = sim.run(n=4000, seed=1)["expected_loss"]
    worse = sim.run({"country_p_multiplier": {c: 3 for c in sim.countries}}, n=4000, seed=1)["expected_loss"]
    assert worse > base


def test_chokepoint_closure_and_buffers(sim):
    r = compare(sim, None, {"chokepoint_prob": {"Suez Canal / Red Sea": 1.0}}, n=3000, seed=2)
    assert r["delta"]["expected_loss"] >= 0
    more_stock = compare(sim, None, {"safety_stock_days": 45}, n=3000, seed=2)
    assert more_stock["delta"]["expected_loss"] <= 0


def test_dual_sourcing_reduces_loss(sim):
    top = max(sim.run(n=3000, seed=4)["supplier_expected_loss"].items(), key=lambda kv: kv[1])[0]
    r = compare(sim, None, {"dual_source": [top]}, n=3000, seed=4)
    assert r["delta"]["expected_loss"] <= 0
    lo, hi = r["delta"]["expected_loss_95ci"]
    assert lo <= r["delta"]["expected_loss"] <= hi


def test_risk_metrics_consistent(sim):
    r = sim.run(n=5000, seed=9)
    assert r["var95"] <= r["cvar95"] and r["median_loss"] <= r["var95"] <= r["var99"]
    assert 0 <= r["expected_fill_rate"] <= 1


def test_routing_rules():
    assert "Suez Canal / Red Sea" in route_chokepoints(31.2, 121.5, 51.9, 4.5)      # Shanghai -> Rotterdam
    assert "Panama Canal" in route_chokepoints(31.2, 121.5, 32.08, -81.09)          # Shanghai -> Savannah
    assert route_chokepoints(34.05, -118.25, 31.2, 121.5) == []                     # LA -> Shanghai (transpacific)
    assert Scenario.from_dict({"safety_stock_days": 3, "bogus": 1}).safety_stock_days == 3
