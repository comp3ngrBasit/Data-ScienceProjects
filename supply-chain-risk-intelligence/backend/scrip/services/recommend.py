"""Mitigation recommendations: alternative suppliers, alternative routes, and the RL sourcing advice.

Every recommendation is quantified with the Monte Carlo engine using common random numbers, so the
"expected loss avoided" is a paired difference against the current baseline, with a 95% interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scrip.ingestion import geo
from scrip.models.montecarlo import compare
from scrip.synthetic.network import CHOKEPOINTS, COMPONENTS, RAW, route_chokepoints

ROUTE_OPTIONS = {
    "Suez Canal / Red Sea": [("Re-route via Cape of Good Hope", 12, 0.18), ("Sea-air via Dubai/Jebel Ali", -6, 0.9)],
    "Panama Canal": [("US West Coast + intermodal rail", 4, 0.25), ("Suez routing (Asia -> US East Coast)", 7, 0.10)],
    "Strait of Malacca": [("Sunda / Lombok Strait routing", 3, 0.05)],
    "Taiwan Strait": [("East-of-Taiwan routing", 1, 0.03)],
    "Strait of Hormuz": [("Overland to Red Sea / Oman ports", 5, 0.35)],
}


def alternative_suppliers(state, top_n: int = 8, n_sims: int = 4000) -> list[dict]:
    net, sim, mc = state.network, state.simulator, state.baseline_mc
    sup = net.suppliers.set_index("id")
    cr = state.country_risk.set_index("iso3")
    places = geo.load_unlocode_places().drop_duplicates("locode").set_index("locode")
    ranked = sorted(mc["supplier_expected_loss"].items(), key=lambda kv: -kv[1])[:top_n]
    out = []
    for sid, el in ranked:
        s = sup.loc[sid]
        pool = COMPONENTS.get(s.commodity, (RAW.get(s.commodity, []), None))[0] if s.tier == 1 else RAW.get(s.commodity, [])
        consumers = net.edges[net.edges.src_id == sid].dst_id.tolist()
        used = set(sup[sup.commodity == s.commodity].locode)
        alts = []
        for lc in pool:
            if lc == s.locode or lc not in places.index:
                continue
            p = places.loc[lc]
            iso = p.iso3
            ri = float(cr.loc[iso, "index01"]) if iso in cr.index and pd.notna(cr.loc[iso, "index01"]) else np.nan
            dest = net.facilities.set_index("id").reindex(consumers).dropna(subset=["lat"])
            if len(dest):
                d0 = dest.iloc[0]
                km = float(geo.haversine_km(p.lat, p.lon, d0.lat, d0.lon))
                chokes = route_chokepoints(p.lat, p.lon, d0.lat, d0.lon)
            else:
                km, chokes = np.nan, []
            alts.append({"locode": lc, "city": p["name"], "iso3": iso, "country_risk_index": None if np.isnan(ri) else round(100 * ri, 1),
                         "distance_km_to_consumer": None if np.isnan(km) else round(km), "chokepoints": chokes,
                         "already_in_network": lc in used})
        alts.sort(key=lambda a: (a["country_risk_index"] is None, a["country_risk_index"] or 999, len(a["chokepoints"])))
        cmp = compare(sim, None, {"name": f"dual-source {sid}", "dual_source": [sid]}, n=n_sims, seed=7)
        out.append({"supplier_id": sid, "supplier": s["name"], "tier": int(s.tier), "commodity": s.commodity,
                    "location": f"{s.city}, {s.iso3}", "p_disruption_90d": float(state.supplier_risk.set_index("id").loc[sid, "p90"]),
                    "single_source": bool(s.single_source), "expected_loss_usd": float(el),
                    "action": "Qualify a second source (dual-sourcing, ~60% coverage of lost share)",
                    "expected_loss_avoided_usd": float(-cmp["delta"]["expected_loss"]),
                    "avoided_95ci": [float(-cmp["delta"]["expected_loss_95ci"][1]), float(-cmp["delta"]["expected_loss_95ci"][0])],
                    "cvar95_change_usd": float(cmp["delta"]["cvar95"]),
                    "candidate_alternatives": alts[:4]})
    return out


def alternative_routes(state, n_sims: int = 4000) -> list[dict]:
    sim, mc = state.simulator, state.baseline_mc
    lanes = sim.lanes
    out = []
    for choke, el in sorted(mc["chokepoint_expected_loss"].items(), key=lambda kv: -kv[1]):
        exposed = lanes[[choke in (c or []) for c in lanes.chokepoints]]
        if not len(exposed):
            continue
        closure = compare(sim, None, {"name": f"{choke} closed", "chokepoint_prob": {choke: 1.0}}, n=n_sims, seed=11)
        opts = []
        for name, dd, prem in ROUTE_OPTIONS.get(choke, []):
            base_extra = CHOKEPOINTS[choke]["extra_days"]
            new_extra = max(0.0, dd)
            alt = compare(sim, {"chokepoint_prob": {choke: 1.0}},
                          {"chokepoint_prob": {choke: 1.0}, "chokepoint_extra_days": {choke: new_extra}}, n=n_sims, seed=11)
            rev90 = float(exposed.revenue_day.sum() * 90)
            opts.append({"option": name, "transit_days_vs_normal": dd, "extra_days_if_closed_default": base_extra,
                         "freight_premium_pct": prem * 100,
                         "loss_change_if_closed_usd": float(alt["delta"]["expected_loss"]),
                         "est_freight_premium_usd_90d": round(rev90 * 0.06 * prem)})  # freight ~6% of revenue
        out.append({"chokepoint": choke, "p_closure_90d": mc["chokepoint_p_closed"][choke],
                    "baseline_expected_loss_usd": float(el), "lanes_exposed": int(len(exposed)),
                    "revenue_exposed_90d_usd": float(exposed.revenue_day.sum() * 90),
                    "loss_if_closed_delta_usd": float(closure["delta"]["expected_loss"]),
                    "options": opts})
    return out
