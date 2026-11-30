"""Vectorised Monte Carlo simulation of supply-chain disruptions and financial exposure (90-day horizon).

Per scenario draw:
1. Supplier failures – Gaussian copula with global / region / country factors, so disruptions cluster
   geographically (one factor loading per level, see `Correlation`).
2. Outage durations – log-normal per tier.
3. Propagation – Leontief bill of materials: tier-2 outages starve tier-1 suppliers (after raw-material
   buffers); a plant's lost production days are set by its binding (worst) component; surviving
   sources can surge to cover part of a failed source's share.
4. Logistics – chokepoint closures add transit days to every lane that transits them.
5. Exposure – shortage days at each DC beyond safety stock x real revenue rate x lost-margin rate,
   plus expediting cost on delayed-but-covered lanes.
Common random numbers: the same seed gives identical draws, so baseline-vs-scenario deltas are
pure scenario effects, not sampling noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from scrip.synthetic.network import CHOKEPOINTS, Network


@dataclass
class Correlation:
    global_: float = 0.05
    region: float = 0.15
    country: float = 0.30


@dataclass
class Scenario:
    name: str = "baseline"
    country_p_multiplier: dict[str, float] = field(default_factory=dict)   # iso3 -> x
    country_force_outage_days: dict[str, float] = field(default_factory=dict)  # iso3 -> days (certain)
    supplier_force_outage_days: dict[str, float] = field(default_factory=dict)
    chokepoint_prob: dict[str, float] = field(default_factory=dict)        # override 90d closure prob
    chokepoint_extra_days: dict[str, float] = field(default_factory=dict)
    dual_source: list[str] = field(default_factory=list)                   # supplier ids given a qualified backup
    safety_stock_days: float = 21.0
    raw_buffer_days: float = 10.0
    wip_buffer_days: float = 5.0
    demand_multiplier: float = 1.0
    surge_capacity: float = 1.25
    lost_margin_rate: float = 0.45
    expedite_rate: float = 0.03
    duration_multiplier: float = 1.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Scenario":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class Simulator:
    def __init__(self, net: Network, p90: np.ndarray, region_of_iso3: dict[str, str],
                 corr: Correlation | None = None):
        self.net, self.corr = net, corr or Correlation()
        sup = net.suppliers.reset_index(drop=True)
        self.sup = sup
        self.sid = {s: i for i, s in enumerate(sup["id"])}
        self.p90 = np.clip(np.asarray(p90, float), 1e-5, 0.999)
        self.tier = sup["tier"].values
        self.iso = sup["iso3"].values
        self.countries = sorted(set(self.iso))
        self.c_idx = np.array([self.countries.index(c) for c in self.iso])
        regions = [region_of_iso3.get(c, "Other") for c in self.iso]
        self.regions = sorted(set(regions))
        self.r_idx = np.array([self.regions.index(r) for r in regions])
        e = net.edges
        # groups: consumer -> component -> [(supplier_idx, share)]
        self.t1_inputs: dict[int, list[tuple[int, float]]] = {}
        self.plant_groups: dict[str, dict[str, list[tuple[int, float]]]] = {}
        for _, r in e.iterrows():
            if r.src_id in self.sid and r.dst_id in self.sid:
                self.t1_inputs.setdefault(self.sid[r.dst_id], []).append((self.sid[r.src_id], r.share))
            elif r.src_id in self.sid:
                self.plant_groups.setdefault(r.dst_id, {}).setdefault(r.component, []).append((self.sid[r.src_id], r.share))
        self.plants = sorted(self.plant_groups)
        lanes = e[e.component == "finished goods"].merge(
            net.revenue_daily, left_on=["src_id", "dst_id"], right_on=["plant", "dc"], how="inner")
        self.lanes = lanes.reset_index(drop=True)
        self.chokes = list(CHOKEPOINTS)
        self.lane_choke = np.array([[c in (cp or []) for c in self.chokes] for cp in self.lanes["chokepoints"]], float)
        self.lane_plant = np.array([self.plants.index(p) for p in self.lanes["plant"]])

    # ------------------------------------------------------------------ core
    def run(self, scenario: Scenario | dict | None = None, n: int = 10_000, seed: int = 42,
            keep_samples: bool = False) -> dict:
        sc = scenario if isinstance(scenario, Scenario) else Scenario.from_dict(scenario)
        rng = np.random.default_rng(seed)
        S, cr = len(self.sup), self.corr
        idio = 1 - cr.global_ - cr.region - cr.country
        Z = (np.sqrt(cr.global_) * rng.standard_normal((n, 1))
             + np.sqrt(cr.region) * rng.standard_normal((n, len(self.regions)))[:, self.r_idx]
             + np.sqrt(cr.country) * rng.standard_normal((n, len(self.countries)))[:, self.c_idx]
             + np.sqrt(idio) * rng.standard_normal((n, S)))
        U_dur = rng.standard_normal((n, S))
        U_choke = rng.random((n, len(self.chokes)))

        p = self.p90.copy()
        for iso, m in sc.country_p_multiplier.items():
            p[self.iso == iso] = 1 - (1 - p[self.iso == iso]) ** m   # hazard scaling keeps p in [0,1]
        fail = norm.cdf(Z) < p
        med = np.where(self.tier == 2, 28.0, 21.0) * sc.duration_multiplier
        days = np.minimum(np.exp(np.log(med) + 0.8 * U_dur), 90.0) * fail
        for iso, d in sc.country_force_outage_days.items():
            days[:, self.iso == iso] = np.maximum(days[:, self.iso == iso], d)
        for sid, d in sc.supplier_force_outage_days.items():
            if sid in self.sid:
                days[:, self.sid[sid]] = np.maximum(days[:, self.sid[sid]], d)
        mitig = np.zeros(S)
        for sid in sc.dual_source:
            if sid in self.sid:
                mitig[self.sid[sid]] = 0.6   # qualified backup covers 60% of the lost share
        own_days = days.copy()

        # tier-2 -> tier-1 propagation
        eff = own_days.copy()
        upstream_cause = np.zeros_like(own_days)
        for t1, inputs in self.t1_inputs.items():
            idx = np.array([i for i, _ in inputs]); sh = np.array([s for _, s in inputs])
            d_in = own_days[:, idx] * (1 - mitig[idx])
            up = d_in > 0
            short_frac = np.clip(1 - sc.surge_capacity * (sh * ~up).sum(1), 0, 1)
            up_days = np.clip(short_frac * d_in.max(1) - sc.raw_buffer_days, 0, None)
            upstream_cause[:, t1] = up_days
            eff[:, t1] = np.maximum(own_days[:, t1], up_days)

        # tier-1 -> plant (binding component)
        P = len(self.plants)
        plant_days = np.zeros((n, P))
        contrib = np.zeros((n, S))  # supplier contribution to plant shortage days (for attribution)
        for j, plant in enumerate(self.plants):
            best = np.zeros(n); best_c = None
            comp_days = {}
            for comp, srcs in self.plant_groups[plant].items():
                idx = np.array([i for i, _ in srcs]); sh = np.array([s for _, s in srcs])
                d_in = eff[:, idx] * (1 - mitig[idx])
                out = d_in > 0
                short_frac = np.clip(1 - sc.surge_capacity * (sh * ~out).sum(1), 0, 1)
                cd = np.clip(short_frac * d_in.max(1) - sc.wip_buffer_days, 0, None)
                comp_days[comp] = (cd, idx, sh, out)
                best = np.maximum(best, cd)
            plant_days[:, j] = best
            for comp, (cd, idx, sh, out) in comp_days.items():
                binding = (cd >= best) & (cd > 0)
                w = (sh * out) / np.maximum((sh * out).sum(1, keepdims=True), 1e-9)
                contrib[:, idx] += w * (cd * binding)[:, None]

        # lanes
        cp = np.array([sc.chokepoint_prob.get(c, CHOKEPOINTS[c]["p90_prior"]) for c in self.chokes])
        ex = np.array([sc.chokepoint_extra_days.get(c, CHOKEPOINTS[c]["extra_days"]) for c in self.chokes])
        closed = U_choke < cp
        lane_delay = (closed * ex) @ self.lane_choke.T                     # n x L
        rev = self.lanes["revenue_day"].values * sc.demand_multiplier
        pdays = plant_days[:, self.lane_plant]
        shortage = np.clip(pdays + lane_delay - sc.safety_stock_days, 0, None)
        lost_rev = shortage * rev
        expedite = np.where(shortage == 0, lane_delay, 0) * rev * sc.expedite_rate
        loss = (lost_rev * sc.lost_margin_rate + expedite).sum(1)

        # attribution: lane loss split between supply-side days and chokepoint days
        tot = np.maximum(pdays + lane_delay, 1e-9)
        lane_loss = lost_rev * sc.lost_margin_rate
        supply_part = lane_loss * pdays / tot
        choke_part = lane_loss * lane_delay / tot + expedite
        plant_loss = np.zeros((n, P))
        np.add.at(plant_loss.T, self.lane_plant, supply_part.T)
        sup_loss = np.zeros(S)
        for j, plant in enumerate(self.plants):
            members = [i for srcs in self.plant_groups[plant].values() for i, _ in srcs]
            c = contrib[:, members]
            frac = c / np.maximum(c.sum(1, keepdims=True), 1e-9)
            sup_loss[members] += (frac * plant_loss[:, [j]]).mean(0)
        # pass tier-1 attribution upstream when the tier-1 outage was caused by tier-2
        for t1, inputs in self.t1_inputs.items():
            share_up = np.mean(np.where(eff[:, t1] > 0, upstream_cause[:, t1] / np.maximum(eff[:, t1], 1e-9), 0) *
                               (upstream_cause[:, t1] >= own_days[:, t1]))
            moved = sup_loss[t1] * share_up
            sup_loss[t1] -= moved
            idx = np.array([i for i, _ in inputs]); sh = np.array([s for _, s in inputs])
            sup_loss[idx] += moved * sh / sh.sum()
        choke_loss = {}
        for k, c in enumerate(self.chokes):
            share = (closed[:, [k]] * ex[k] * self.lane_choke[:, k][None, :]) / np.maximum(lane_delay, 1e-9)
            choke_loss[c] = float((choke_part * share).sum(1).mean())

        horizon_rev = rev.sum() * 90
        q = np.quantile(loss, [0.5, 0.9, 0.95, 0.99])
        var95 = q[2]
        hist_counts, hist_edges = np.histogram(loss, bins=40)
        res = {
            "scenario": sc.__dict__, "n": n, "seed": seed,
            "expected_loss": float(loss.mean()), "std_loss": float(loss.std()),
            "p_any_loss": float((loss > 0).mean()), "median_loss": float(q[0]), "p90_loss": float(q[1]),
            "var95": float(var95), "var99": float(q[3]),
            "cvar95": float(loss[loss >= var95].mean()) if (loss >= var95).any() else float(var95),
            "expected_lost_revenue": float(lost_rev.sum(1).mean()),
            "horizon_revenue": float(horizon_rev),
            "expected_fill_rate": float(1 - lost_rev.sum(1).mean() / horizon_rev),
            "histogram": {"counts": hist_counts.tolist(), "edges": hist_edges.tolist()},
            "supplier_p_fail": dict(zip(self.sup["id"], fail.mean(0).round(5).tolist())),
            "supplier_p_effective_outage": dict(zip(self.sup["id"], (eff > 0).mean(0).round(5).tolist())),
            "supplier_expected_loss": dict(zip(self.sup["id"], sup_loss.round(2).tolist())),
            "plant_p_shortage": dict(zip(self.plants, (plant_days > 0).mean(0).round(5).tolist())),
            "plant_expected_days": dict(zip(self.plants, plant_days.mean(0).round(3).tolist())),
            "dc_expected_loss": self.lanes.assign(l=(lost_rev * sc.lost_margin_rate + expedite).mean(0))
                                    .groupby("dc")["l"].sum().round(2).to_dict(),
            "dc_p_stockout": self.lanes.assign(s=(shortage > 0).mean(0)).groupby("dc")["s"].max().round(5).to_dict(),
            "chokepoint_expected_loss": choke_loss,
            "chokepoint_p_closed": dict(zip(self.chokes, closed.mean(0).round(5).tolist())),
        }
        by_country = pd.Series(sup_loss, index=self.iso).groupby(level=0).sum()
        res["country_expected_loss"] = by_country.round(2).to_dict()
        if keep_samples:
            res["_loss_samples"] = loss
        return res


def compare(sim: Simulator, base: dict | Scenario | None, alt: dict | Scenario, n: int = 10_000, seed: int = 42) -> dict:
    a = sim.run(base, n=n, seed=seed, keep_samples=True)
    b = sim.run(alt, n=n, seed=seed, keep_samples=True)
    d = b.pop("_loss_samples") - a.pop("_loss_samples")
    return {"baseline": a, "scenario": b,
            "delta": {"expected_loss": float(d.mean()),
                      "expected_loss_95ci": [float(d.mean() - 1.96 * d.std() / np.sqrt(n)),
                                             float(d.mean() + 1.96 * d.std() / np.sqrt(n))],
                      "per_scenario_p2_5_p97_5": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                      "se_expected_loss": float(d.std() / np.sqrt(n)),
                      "var95": b["var95"] - a["var95"], "cvar95": b["cvar95"] - a["cvar95"],
                      "fill_rate": b["expected_fill_rate"] - a["expected_fill_rate"]}}
