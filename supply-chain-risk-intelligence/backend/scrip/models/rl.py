"""Reinforcement-learning sourcing / inventory / routing agent (Stable-Baselines3 PPO).

Environment (`SourcingEnv`, weekly steps, 26-week episodes) for one plant's bill of materials:
  * per component: 3 candidate suppliers (different countries -> cost, lead time, disruption hazard
    from the risk model, chokepoint exposure) and 2 routes (primary sea lane / alternate lane that
    avoids chokepoints at a cost premium)
  * demand: REAL DataCo weekly department demand, replayed from random start weeks (scaled)
  * disruptions: supplier outages (weekly hazard from 90-day probability, region-correlated shocks,
    geometric recovery) and chokepoint closures that add transit weeks on exposed primary lanes
Action per component: (supplier, order multiplier on the base-stock gap, route) -> MultiDiscrete.
Reward: -(purchase + route premium + holding + stock-out penalty + order fixed cost) / scale.
The agent is evaluated against three heuristics on held-out seeds with paired confidence intervals.
Data provenance: demand real; supplier economics and the environment dynamics are SYNTHETIC.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from scrip.config import get_settings
from scrip.models import tracking

log = logging.getLogger(__name__)
MULTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
H = 26


@dataclass
class Candidate:
    supplier_id: str
    label: str
    iso3: str
    region: str
    unit_cost: float
    lead_weeks: int
    p90: float
    choke_exposed: bool


def default_config(seed: int = 3) -> dict:
    """Candidates for plant P01 (electronics) built from the enterprise network + risk model when available."""
    rng = np.random.default_rng(seed)
    comps = {
        "PCB assemblies": [("CNSNZ", "CHN", "East Asia & Pacific", 1.00, 4, .07, True),
                           ("TWHSZ", "TWN", "East Asia & Pacific", 1.08, 4, .05, True),
                           ("MYPEN", "MYS", "East Asia & Pacific", 1.12, 5, .04, False)],
        "Li-ion cells": [("CNNBO", "CHN", "East Asia & Pacific", 1.00, 5, .08, True),
                         ("KRUSN", "KOR", "East Asia & Pacific", 1.15, 5, .035, False),
                         ("JPOSA", "JPN", "East Asia & Pacific", 1.25, 6, .03, False)],
        "Packaging": [("CNCQI", "CHN", "East Asia & Pacific", 1.00, 3, .06, False),
                      ("MXTIJ", "MEX", "Latin America & Caribbean", 1.10, 4, .05, False),
                      ("PLLOD", "POL", "Europe & Central Asia", 1.20, 5, .03, True)],
    }
    base_cost = {"PCB assemblies": 18.0, "Li-ion cells": 9.0, "Packaging": 1.5}
    cfg = {"components": {}, "demand_scale": 1.0, "holding_rate": 0.006, "stockout_mult": 3.0,
           "route_premium": 0.12, "order_fixed": 150.0, "alt_route_extra_weeks": 0,
           "choke_p_week": 0.02, "choke_extra_weeks": 2, "recovery_mean_weeks": 3.0, "region_shock_p": 0.01}
    for comp, cands in comps.items():
        cfg["components"][comp] = [Candidate(f"{comp[:3].upper()}-{lc}", f"{lc} ({iso})", iso, reg,
                                             round(base_cost[comp] * c * rng.uniform(0.97, 1.03), 2), lw, p, ch).__dict__
                                   for lc, iso, reg, c, lw, p, ch in cands]
    return cfg


def load_demand_series() -> np.ndarray:
    """Real weekly units (Technology+Fan Shop+Discs Shop departments) from DataCo, normalised to mean 1."""
    p = get_settings().processed_dir / "demand_history.parquet"
    w = pd.read_parquet(p)
    s = w[w.department.isin(["Fan Shop", "Technology", "Discs Shop", "Fitness"])].groupby("week")["units"].sum()
    s = s[s > 0]
    return (s / s.mean()).values.astype(float)


class SourcingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: dict | None = None, demand: np.ndarray | None = None, base_units: float = 1000.0,
                 seed: int | None = None):
        super().__init__()
        self.cfg = cfg or default_config()
        self.comps = list(self.cfg["components"])
        self.C, self.K = len(self.comps), 3
        self.cand = [[Candidate(**c) for c in self.cfg["components"][k]] for k in self.comps]
        self.demand_series = demand if demand is not None else load_demand_series()
        self.base = base_units
        self.max_lead = max(c.lead_weeks for cc in self.cand for c in cc) + self.cfg["choke_extra_weeks"] + 2
        self.action_space = spaces.MultiDiscrete([self.K, len(MULTS), 2] * self.C)
        obs_dim = self.C * (3 + 3 * self.K) + 3
        self.observation_space = spaces.Box(-5, 50, shape=(obs_dim,), dtype=np.float32)
        self.scale = self.base * 20
        self._rng = np.random.default_rng(seed)
        if seed is not None:
            super().reset(seed=seed)
            self._rng, self._seeded = self.np_random, True

    # ---------------------------------------------------------------- helpers
    def _hazard(self, p90):
        return 1 - (1 - p90) ** (1 / 13)

    def _forecast(self):
        hist = self.demand_series[max(0, self.t0 + self.t - 4): self.t0 + self.t]
        return float(np.mean(hist) if len(hist) else 1.0) * self.base

    def base_stock_gap(self, c: int, k: int, route: int) -> float:
        L = self.cand[c][k].lead_weeks + (self.cfg["choke_extra_weeks"] if (self.choke and route == 0 and
                                                                            self.cand[c][k].choke_exposed) else 0)
        f = self._forecast()
        target = f * (L + 1) + 1.3 * f * np.sqrt(L + 1) * 0.25
        position = self.inv[c] + self.pipe[c].sum()
        return max(0.0, target - position)

    def _obs(self):
        f = self._forecast()
        o = []
        for c in range(self.C):
            o += [self.inv[c] / f, self.pipe[c].sum() / f, self.backlog[c] / f]
            for k, cd in enumerate(self.cand[c]):
                o += [float(self.down[c, k] > 0), self._hazard(cd.p90) * 13, float(self.choke and cd.choke_exposed)]
        o += [self.t / H, f / self.base, float(self.choke)]
        return np.clip(np.array(o, dtype=np.float32), -5, 50)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None or not hasattr(self, "_seeded"):
            self._rng = self.np_random
            self._seeded = True
        r = self._rng
        self.t = 0
        self.t0 = int(r.integers(4, len(self.demand_series) - H - 1))
        f = self.demand_series[self.t0 - 4:self.t0].mean() * self.base
        self.inv = np.full(self.C, f * 3.0)
        self.pipe = np.zeros((self.C, self.max_lead + 1))
        self.backlog = np.zeros(self.C)
        self.down = np.zeros((self.C, self.K))
        self.choke = False
        self.stats = {"cost": 0.0, "demand": 0.0, "served": 0.0, "stockout_units": 0.0, "orders_to_down": 0}
        return self._obs(), {}

    def step(self, action):
        r, cfg = self._rng, self.cfg
        a = np.asarray(action).reshape(self.C, 3)
        cost = 0.0
        for c in range(self.C):
            k, m, route = int(a[c, 0]), MULTS[int(a[c, 1])], int(a[c, 2])
            cd = self.cand[c][k]
            q = m * self.base_stock_gap(c, k, route)
            if q <= 0:
                continue
            if self.down[c, k] > 0:   # disrupted supplier cannot ship; order is lost (cost of expediting the decision)
                self.stats["orders_to_down"] += 1
                cost += cfg["order_fixed"]
                continue
            L = cd.lead_weeks + (cfg["choke_extra_weeks"] if (self.choke and route == 0 and cd.choke_exposed) else 0)
            L += cfg["alt_route_extra_weeks"] if route == 1 else 0
            self.pipe[c, min(L, self.max_lead)] += q
            cost += q * cd.unit_cost * (1 + (cfg["route_premium"] if route == 1 else 0)) + cfg["order_fixed"]
        # arrivals, demand
        d = self.demand_series[self.t0 + self.t] * self.base * r.lognormal(0, 0.1)
        self.stats["demand"] += d
        served_frac = 1.0
        for c in range(self.C):
            self.inv[c] += self.pipe[c, 0]
            self.pipe[c] = np.roll(self.pipe[c], -1); self.pipe[c, -1] = 0
            need = d + self.backlog[c]
            served = min(self.inv[c], need)
            served_frac = min(served_frac, served / max(need, 1e-9))   # BOM: output limited by scarcest part
            self.inv[c] -= served
        for c in range(self.C):
            short = (d + self.backlog[c]) * (1 - served_frac)
            self.backlog[c] = 0.3 * short          # 30% of unmet demand backorders, rest lost
        lost = d * (1 - served_frac)
        self.stats["served"] += d * served_frac
        self.stats["stockout_units"] += lost
        unit_val = sum(cc[0].unit_cost for cc in self.cand)
        cost += lost * unit_val * cfg["stockout_mult"]
        cost += sum(self.inv[c] * self.cand[c][0].unit_cost * cfg["holding_rate"] for c in range(self.C))
        # disruption dynamics (next week)
        regions = {cd.region for cc in self.cand for cd in cc}
        shocked = {g for g in regions if r.random() < cfg["region_shock_p"]}
        for c in range(self.C):
            for k, cd in enumerate(self.cand[c]):
                if self.down[c, k] > 0:
                    self.down[c, k] -= 1
                elif r.random() < self._hazard(cd.p90) or (cd.region in shocked and r.random() < 0.5):
                    self.down[c, k] = r.geometric(1 / cfg["recovery_mean_weeks"])
        if self.choke:
            self.choke = r.random() > 0.25        # closures last ~4 weeks
        else:
            self.choke = r.random() < cfg["choke_p_week"]
        self.stats["cost"] += cost
        self.t += 1
        done = self.t >= H
        return self._obs(), -cost / self.scale, done, False, dict(self.stats) if done else {}


# ------------------------------------------------------------------------ heuristic policies
def policy_cheapest(env: SourcingEnv) -> np.ndarray:
    act = []
    for c in range(env.C):
        k = int(np.argmin([cd.unit_cost for cd in env.cand[c]]))
        act += [k, 2, 0]
    return np.array(act)


def policy_lowest_risk(env: SourcingEnv) -> np.ndarray:
    act = []
    for c in range(env.C):
        k = int(np.argmin([cd.p90 for cd in env.cand[c]]))
        act += [k, 2, 0]
    return np.array(act)


def policy_risk_aware(env: SourcingEnv) -> np.ndarray:
    """Expert heuristic: cheapest *available* supplier on a risk-adjusted cost; reroute when chokepoint closed."""
    act = []
    for c in range(env.C):
        best, bk = 1e18, 0
        for k, cd in enumerate(env.cand[c]):
            if env.down[c, k] > 0:
                continue
            adj = cd.unit_cost * (1 + 4 * cd.p90) + (0.5 if env.choke and cd.choke_exposed else 0)
            if adj < best:
                best, bk = adj, k
        route = 1 if env.choke and env.cand[c][bk].choke_exposed else 0
        act += [bk, 2, route]
    return np.array(act)


def rollout(env: SourcingEnv, policy, seeds) -> pd.DataFrame:
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done, info = False, {}
        while not done:
            a = policy(env) if callable(policy) else policy.predict(obs, deterministic=True)[0]
            obs, _, done, _, info = env.step(a)
        rows.append({"seed": s, "cost": info["cost"], "fill_rate": info["served"] / info["demand"],
                     "orders_to_down": info["orders_to_down"]})
    return pd.DataFrame(rows)


def train(timesteps: int = 300_000, seed: int = 42, n_eval: int = 300) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    s = get_settings()
    demand = load_demand_series()
    cfg = default_config()
    venv = make_vec_env(lambda: SourcingEnv(cfg, demand), n_envs=8, seed=seed)
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                ent_coef=0.005, clip_range=0.2, policy_kwargs={"net_arch": [128, 128]}, seed=seed, verbose=0,
                device="cpu")
    model.learn(total_timesteps=timesteps)
    path = s.models_dir / "rl_sourcing_ppo.zip"
    model.save(path)
    env = SourcingEnv(cfg, demand)
    seeds = np.arange(10_000, 10_000 + n_eval)   # held-out seeds never used in training
    res = {"ppo": rollout(env, model, seeds), "risk_aware_heuristic": rollout(env, policy_risk_aware, seeds),
           "cheapest_supplier": rollout(env, policy_cheapest, seeds), "lowest_risk_supplier": rollout(env, policy_lowest_risk, seeds)}
    summ = {}
    for k, df in res.items():
        d = df["cost"] - res["risk_aware_heuristic"]["cost"]
        summ[k] = {"mean_cost": float(df.cost.mean()), "cost_95ci": [float(df.cost.mean() - 1.96 * df.cost.std() / np.sqrt(len(df))),
                                                                   float(df.cost.mean() + 1.96 * df.cost.std() / np.sqrt(len(df)))],
                   "mean_fill_rate": float(df.fill_rate.mean()), "p5_fill_rate": float(df.fill_rate.quantile(0.05)),
                   "paired_diff_vs_risk_aware": float(d.mean()),
                   "paired_diff_95ci": [float(d.mean() - 1.96 * d.std() / np.sqrt(len(d))),
                                        float(d.mean() + 1.96 * d.std() / np.sqrt(len(d)))]}
    version = tracking.version_tag()
    rep = {"version": version, "timesteps": timesteps, "eval_episodes": n_eval, "policies": summ,
           "config": {k: v for k, v in cfg.items()},
           "data": "demand: real DataCo weekly units (replayed); suppliers/dynamics: synthetic"}
    (s.reports_dir / "rl_agent.json").write_text(json.dumps(rep, indent=1, default=float))
    with tracking.run("rl_ppo", {"timesteps": timesteps}) as rec:
        rec["metrics"] = {f"{k}_mean_cost": v["mean_cost"] for k, v in summ.items()}
    tracking.register("rl_sourcing_ppo", version, str(path), summ, "synthetic")
    return rep


class SourcingAdvisor:
    """Loads the trained PPO policy and turns its action into a human-readable recommendation."""

    def __init__(self):
        from stable_baselines3 import PPO
        self.model = PPO.load(get_settings().models_dir / "rl_sourcing_ppo.zip", device="cpu")
        self.env = SourcingEnv(default_config(), load_demand_series())

    def recommend(self, disrupted: dict[str, list[int]] | None = None, chokepoint_closed: bool = False,
                  seed: int = 0) -> dict:
        obs, _ = self.env.reset(seed=seed)
        for comp, ks in (disrupted or {}).items():
            if comp in self.env.comps:
                for k in ks:
                    self.env.down[self.env.comps.index(comp), k] = 4
        self.env.choke = chokepoint_closed
        obs = self.env._obs()
        a = self.model.predict(obs, deterministic=True)[0].reshape(self.env.C, 3)
        h = policy_risk_aware(self.env).reshape(self.env.C, 3)
        out = []
        for c, comp in enumerate(self.env.comps):
            k, m, route = map(int, a[c])
            cd = self.env.cand[c][k]
            qty = round(MULTS[m] * self.env.base_stock_gap(c, k, route))
            decision = (f"Order {qty:,} units from {cd.label} via {'alternate' if route else 'primary'} route" if qty > 0
                        else "Hold – no order this week (inventory + pipeline cover the lead time)")
            out.append({"component": comp, "decision": decision, "supplier": cd.label, "supplier_id": cd.supplier_id,
                        "order_qty": qty,
                        "route": "alternate (avoids chokepoints)" if route else "primary",
                        "unit_cost": cd.unit_cost, "p_disruption_90d": cd.p90,
                        "heuristic_choice": self.env.cand[c][int(h[c, 0])].label,
                        "candidates": [{"supplier": x.label, "unit_cost": x.unit_cost, "lead_weeks": x.lead_weeks,
                                        "p90": x.p90, "choke_exposed": x.choke_exposed,
                                        "disrupted": bool(self.env.down[c, j] > 0)} for j, x in enumerate(self.env.cand[c])]})
        return {"recommendations": out, "chokepoint_closed": chokepoint_closed}
