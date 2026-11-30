import numpy as np
import pandas as pd

from scrip.models import rl
from scrip.services import risk


def test_country_risk_bounds():
    cr = risk.country_risk(risk.latest_indicators())
    s = cr.risk_score.dropna()
    assert len(s) > 100 and s.between(0, 100).all()
    # a high-LPI, politically stable economy should score below a fragile one
    r = cr.set_index("iso3").risk_score
    assert r["SGP"] < r["YEM"]


def test_supplier_probabilities_valid():
    cr = risk.country_risk(risk.latest_indicators())
    sup = pd.DataFrame({"iso3": ["SGP", "YEM"], "financial_health": [0.9, 0.9], "quality_score": [0.9, 0.9], "id": ["a", "b"]})
    p = risk.supplier_disruption_prob(sup, cr).p90
    assert ((p > 0) & (p < 1)).all() and p[0] < p[1]


def test_rl_env_and_heuristics():
    from gymnasium.utils.env_checker import check_env
    demand = np.ones(120)
    env = rl.SourcingEnv(rl.default_config(), demand, seed=0)
    check_env(env, skip_render_check=True)
    a = rl.rollout(env, rl.policy_risk_aware, range(20)).cost.mean()
    rnd = rl.rollout(env, lambda e: e.action_space.sample(), range(20)).cost.mean()
    assert a < rnd
