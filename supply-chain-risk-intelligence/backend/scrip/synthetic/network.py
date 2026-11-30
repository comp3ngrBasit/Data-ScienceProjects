"""SYNTHETIC enterprise supply network, anchored on REAL geography and REAL demand.

What is real:   city coordinates (UN/LOCODE), country macro/logistics indicators (World Bank),
                downstream revenue mix per market x department (DataCo order history).
What is synthetic (flagged is_synthetic=True everywhere): supplier identities, tiers, bill-of-material
                links, sourcing shares, spend, capacity, lead times, quality and financial-health scores.

The structure follows a Leontief bill of materials: each plant needs every one of its components;
each component can be single- or dual-sourced from tier-1 suppliers; each tier-1 supplier depends on
one raw-material input that can be single- or dual-sourced from tier-2 suppliers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from scrip.ingestion import geo

# --- facilities (real UN/LOCODE anchors) -------------------------------------------------------
PLANTS = [  # id, name, locode, departments
    ("P01", "Pearl River Electronics Assembly", "CNDGG", ["Technology", "Fan Shop", "Discs Shop"]),
    ("P02", "Saigon Footwear Works", "VNSGN", ["Footwear", "Outdoors"]),
    ("P03", "Chattogram Garment Plant", "BDCGP", ["Apparel"]),
    ("P04", "Tiruppur Knit & Care", "INTUP", ["Apparel", "Health and Beauty"]),
    ("P05", "Bajio Fitness Equipment", "MXQRO", ["Fitness", "Outdoors"]),
    ("P06", "Aegean Textile Mills", "TRIZM", ["Apparel", "Fan Shop"]),
    ("P07", "Hsinchu Precision Sports", "TWHSZ", ["Golf", "Fitness"]),
    ("P08", "Penang Media & Devices", "MYPEN", ["Technology", "Discs Shop", "Book Shop"]),
    ("P09", "Gulf Coast Pet & Print", "USHOU", ["Pet Shop", "Book Shop", "Health and Beauty"]),
]
DCS = [  # id, name, locode, DataCo market served
    ("D01", "DC Houston (USCA)", "USHOU", "USCA"),
    ("D02", "DC Venlo (Europe)", "NLVEN", "Europe"),
    ("D03", "DC Colon (LATAM)", "PAONX", "LATAM"),
    ("D04", "DC Singapore (Pacific Asia)", "SGSIN", "Pacific Asia"),
    ("D05", "DC Durban (Africa)", "ZADUR", "Africa"),
]
# component -> candidate tier-1 locations ; raw material per component -> candidate tier-2 locations
COMPONENTS = {
    "PCB assemblies": (["CNSNZ", "TWHSZ", "KRSUO", "MYPEN"], "Semiconductors"),
    "Li-ion cells": (["KRUSN", "CNNBO", "JPOSA"], "Battery materials"),
    "Fabric (knit)": (["INTUP", "TRIST", "CNWXS", "PKSKT"], "Cotton fibre"),
    "Synthetic yarn": (["CNXAM", "KRPUS", "THBKK"], "Petrochemical resin"),
    "Rubber outsoles": (["VNDAD", "THSGK", "IDSUB"], "Natural rubber"),
    "Steel frames": (["CNTNJ", "TRIZM", "MXTIJ"], "Steel coil"),
    "Carbon shafts": (["TWTPE", "JPOSA", "KRSUO"], "Carbon fibre"),
    "Optical media": (["MYTPP", "CNFOS"], "Polycarbonate"),
    "Paper & board": (["BRCWB", "FIKTK", "USLAX"], "Wood pulp"),
    "Packaging": (["CNCQI", "MXTIJ", "PLLOD", "COMDE"], "Wood pulp"),
    "Pet food blends": (["USLAX", "BRSAO"], "Grain & protein"),
    "Cosmetic chemicals": (["DELUH", "INAMD", "ITBIE"], "Petrochemical resin"),
}
RAW = {
    "Semiconductors": ["TWHSZ", "KRSUO", "JPOSA", "CNSNZ"],
    "Battery materials": ["CNCQI", "KRUSN", "JPOSA"],
    "Cotton fibre": ["INAMD", "PKSKT", "USHOU", "EGALY"],
    "Petrochemical resin": ["SAJUB", "KRUSN", "USHOU", "AEAUH"],
    "Natural rubber": ["THSGK", "IDSUB", "MYPKG", "VNSGN"],
    "Steel coil": ["CNTNJ", "KRPUS", "BRSSZ", "DEHAM"],
    "Carbon fibre": ["JPOSA", "TWTPE", "DESTR"],
    "Polycarbonate": ["DELUH", "SAJUB", "CNNBO"],
    "Wood pulp": ["BRTLG", "FIOUL", "BRCWB"],
    "Grain & protein": ["USHOU", "BRSAO", "EGCAI"],
}
DEPT_COMPONENTS = {
    "Technology": ["PCB assemblies", "Li-ion cells", "Packaging"],
    "Fan Shop": ["Fabric (knit)", "Synthetic yarn", "Packaging"],
    "Discs Shop": ["Optical media", "Packaging"],
    "Footwear": ["Rubber outsoles", "Synthetic yarn", "Packaging"],
    "Outdoors": ["Synthetic yarn", "Steel frames", "Packaging"],
    "Apparel": ["Fabric (knit)", "Synthetic yarn", "Packaging"],
    "Health and Beauty": ["Cosmetic chemicals", "Packaging"],
    "Fitness": ["Steel frames", "Rubber outsoles", "Packaging"],
    "Golf": ["Carbon shafts", "Steel frames", "Packaging"],
    "Book Shop": ["Paper & board", "Packaging"],
    "Pet Shop": ["Pet food blends", "Packaging"],
}
NAME_PARTS = (["Apex", "Lotus", "Meridian", "Orion", "Harbor", "Summit", "Delta", "Crescent", "Nova", "Pioneer",
               "Granite", "Sapphire", "Evergreen", "Atlas", "Zenith", "Cobalt", "Silverline", "Keystone"],
              ["Industries", "Manufacturing", "Materials", "Components", "Holdings", "Works", "Group", "Co."])


@dataclass
class Network:
    suppliers: pd.DataFrame
    facilities: pd.DataFrame
    edges: pd.DataFrame            # src_id -> dst_id with share, component, mode, transit_days, ports
    revenue_daily: pd.DataFrame    # plant x dc revenue per day (USD), derived from real DataCo mix
    meta: dict = field(default_factory=dict)


def _place(locode: str, places: pd.DataFrame) -> dict:
    r = places.loc[locode]
    r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
    return {"locode": locode, "city": r["name"], "iso3": r["iso3"], "lat": float(r["lat"]), "lon": float(r["lon"])}


def annual_revenue_by_market_dept(orders: pd.DataFrame) -> pd.DataFrame:
    """Real DataCo revenue per (market, department), annualised over the observed window per market."""
    o = orders[orders["order_date"] < "2017-10-01"]
    g = o.groupby(["market", "department"])["sales"].sum().reset_index()
    years = (o["order_date"].max() - o["order_date"].min()).days / 365.25
    g["annual_sales"] = g["sales"] / years
    return g[["market", "department", "annual_sales"]]


def build_enterprise_network(rev: pd.DataFrame, seed: int = 7, scale: float = 25.0,
                             dual_source_rate: float = 0.35) -> Network:
    """`scale` multiplies real DataCo revenue to a mid-size enterprise (DataCo ~ $12M/yr -> ~$300M/yr)."""
    rng = np.random.default_rng(seed)
    places = geo.load_unlocode_places().drop_duplicates("locode").set_index("locode")
    ports = geo.load_all_ports()
    major = ports[ports["is_major"]].reset_index(drop=True)

    fac = []
    for pid, name, lc, depts in PLANTS:
        fac.append({"id": pid, "name": name, "kind": "plant", **_place(lc, places), "market": None,
                    "departments": depts})
    for did, name, lc, market in DCS:
        fac.append({"id": did, "name": name, "kind": "dc", **_place(lc, places), "market": market, "departments": []})
    fac = pd.DataFrame(fac)

    # plant -> dc revenue split: each dept's revenue in a market is split evenly across plants making it
    dept_plants: dict[str, list[str]] = {}
    for pid, _, _, depts in PLANTS:
        for d in depts:
            dept_plants.setdefault(d, []).append(pid)
    rd = []
    for _, r in rev.iterrows():
        plants = dept_plants.get(r["department"], [])
        dc = next(d[0] for d in DCS if d[3] == r["market"])
        for p in plants:
            rd.append({"plant": p, "dc": dc, "department": r["department"],
                       "revenue_day": r["annual_sales"] * scale / len(plants) / 365.0})
    revenue = pd.DataFrame(rd).groupby(["plant", "dc"], as_index=False)["revenue_day"].sum()

    sup, edges, k = [], [], 0

    def new_supplier(tier, lc, commodity, dept):
        nonlocal k
        k += 1
        p = _place(lc, places)
        return {"id": f"S{tier}{k:03d}", "name": f"{rng.choice(NAME_PARTS[0])} {commodity.split()[0]} "
                f"{rng.choice(NAME_PARTS[1])}", "tier": tier, **p, "commodity": commodity, "department": dept,
                "quality_score": float(rng.beta(8, 2)), "financial_health": float(rng.beta(5, 2)),
                "lead_time_cv": float(rng.uniform(0.08, 0.4)), "is_synthetic": True}

    t2_cache: dict[tuple[str, str], dict] = {}
    for pid, _, plc, depts in PLANTS:
        comps = sorted({c for d in depts for c in DEPT_COMPONENTS[d]})
        plant_rev = revenue.loc[revenue.plant == pid, "revenue_day"].sum() * 365
        for comp in comps:
            cands, raw = COMPONENTS[comp]
            n_src = 2 if rng.random() < dual_source_rate else 1
            chosen = list(rng.choice(cands, size=min(n_src, len(cands)), replace=False))
            shares = [1.0] if len(chosen) == 1 else list(np.round(rng.dirichlet([4, 2]), 3))
            for lc, sh in zip(chosen, shares):
                s1 = new_supplier(1, lc, comp, depts[0])
                s1["annual_spend_usd"] = plant_rev * 0.55 / len(comps) * sh
                sup.append(s1)
                edges.append({"src_id": s1["id"], "dst_id": pid, "component": comp, "share": float(sh)})
                # tier-2 raw material for this tier-1 (shared tier-2 entities across tier-1s = concentration risk)
                n2 = 2 if rng.random() < dual_source_rate else 1
                lcs2 = list(rng.choice(RAW[raw], size=min(n2, len(RAW[raw])), replace=False))
                sh2 = [1.0] if len(lcs2) == 1 else list(np.round(rng.dirichlet([3, 2]), 3))
                for lc2, s2share in zip(lcs2, sh2):
                    key = (lc2, raw)
                    if key not in t2_cache:
                        s2 = new_supplier(2, lc2, raw, depts[0])
                        s2["annual_spend_usd"] = 0.0
                        t2_cache[key] = s2
                        sup.append(s2)
                    s2 = t2_cache[key]
                    s2["annual_spend_usd"] += s1["annual_spend_usd"] * 0.4 * s2share
                    edges.append({"src_id": s2["id"], "dst_id": s1["id"], "component": raw, "share": float(s2share)})
    for pid, _, _, _ in PLANTS:
        for did, _, _, _ in DCS:
            r = revenue[(revenue.plant == pid) & (revenue.dc == did)]
            if len(r):
                edges.append({"src_id": pid, "dst_id": did, "component": "finished goods", "share": 1.0})
    sup = pd.DataFrame(sup)
    edges = pd.DataFrame(edges)

    # logistics attributes per edge from real geography
    loc = pd.concat([sup[["id", "lat", "lon", "iso3"]], fac[["id", "lat", "lon", "iso3"]]]).set_index("id")
    modes, opt, dpt, tdays, chokes = [], [], [], [], []
    for _, e in edges.iterrows():
        a, b = loc.loc[e.src_id], loc.loc[e.dst_id]
        km = float(geo.haversine_km(a.lat, a.lon, b.lat, b.lon))
        if a.iso3 == b.iso3 or km < 1500:
            modes.append("road"); opt.append(None); dpt.append(None)
            tdays.append(round(1 + km / 600, 1)); chokes.append([])
        else:
            po = geo.nearest(major, a.lat, a.lon).iloc[0]
            pd_ = geo.nearest(major, b.lat, b.lon).iloc[0]
            sea = geo.sea_days(float(geo.haversine_km(po.lat, po.lon, pd_.lat, pd_.lon)))
            modes.append("sea"); opt.append(po.locode); dpt.append(pd_.locode)
            tdays.append(round(sea + 6 + po.distance_km / 500 + pd_.distance_km / 500, 1))
            chokes.append(route_chokepoints(a.lat, a.lon, b.lat, b.lon))
    edges["mode"], edges["origin_port"], edges["dest_port"] = modes, opt, dpt
    edges["transit_days"], edges["chokepoints"] = tdays, chokes
    edges["is_synthetic"] = True

    # supplier economics
    sup["lead_time_days"] = sup["id"].map(edges.groupby("src_id")["transit_days"].mean()) + rng.uniform(7, 30, len(sup))
    sup["unit_cost_usd"] = np.round(rng.lognormal(2.5, 0.6, len(sup)), 2)
    sup["capacity_units_wk"] = np.round(sup["annual_spend_usd"] / sup["unit_cost_usd"] / 52 * rng.uniform(1.1, 1.6, len(sup)))
    in_deg = edges.groupby(["dst_id", "component"])["src_id"].count()
    single = set()
    for (dst, comp), n in in_deg.items():
        if n == 1:
            single.update(edges[(edges.dst_id == dst) & (edges.component == comp)].src_id)
    sup["single_source"] = sup["id"].isin(single)
    sup["locode"] = sup["locode"]
    fac["is_synthetic"] = True
    return Network(sup, fac, edges, revenue, {"seed": seed, "scale": scale, "dual_source_rate": dual_source_rate})


# --- maritime chokepoints: coarse geometric routing rules (documented assumptions) ---------------
CHOKEPOINTS = {
    "Strait of Malacca": {"extra_days": 4, "p90_prior": 0.02},
    "Suez Canal / Red Sea": {"extra_days": 12, "p90_prior": 0.20},
    "Panama Canal": {"extra_days": 9, "p90_prior": 0.08},
    "Taiwan Strait": {"extra_days": 3, "p90_prior": 0.02},
    "Strait of Hormuz": {"extra_days": 10, "p90_prior": 0.04},
    "Cape of Good Hope": {"extra_days": 2, "p90_prior": 0.01},
}


def _zone(lat: float, lon: float) -> str:
    if lon > 60 and lat > -15:
        return "asia"
    if 25 <= lon <= 60 and 10 <= lat <= 35:
        return "gulf"
    if -30 < lon < 45 and lat > 30:
        return "europe"
    if lon > -20 and lon < 55 and lat <= 30:
        return "africa"
    if lon < -30 and lat > 15:
        return "n_america"
    if lon < -30:
        return "latam"
    return "oceania"


def _pacific_latam(lat: float, lon: float) -> bool:
    return (lat <= 7 and lon < -76) or lon < -84


def route_chokepoints(lat1, lon1, lat2, lon2) -> list[str]:
    """Which chokepoints a sea lane between two points plausibly transits (coarse, rule-based)."""
    za, zb = _zone(lat1, lon1), _zone(lat2, lon2)
    pts = {za: (lat1, lon1), zb: (lat2, lon2)}
    pair = {za, zb}
    out: list[str] = []
    if "asia" in pair:
        alat, alon = pts["asia"]
    if pair == {"asia", "europe"}:
        out = (["Taiwan Strait"] if alon > 110 and alat > 22 else []) + \
              (["Strait of Malacca"] if alon > 100 else []) + ["Suez Canal / Red Sea"]
    elif pair == {"asia", "africa"}:
        out = ["Strait of Malacca"] if alon > 100 else []
    elif pair == {"asia", "latam"}:
        out = [] if _pacific_latam(*pts["latam"]) else ["Panama Canal"]
    elif pair == {"europe", "latam"}:
        out = ["Panama Canal"] if _pacific_latam(*pts["latam"]) else []
    elif pair == {"europe", "africa"}:
        out = ["Suez Canal / Red Sea"] if pts["africa"][0] < 5 and pts["europe"][1] > 12 else []
    elif pair == {"asia", "n_america"}:
        out = ["Panama Canal"] if pts["n_america"][1] > -100 else []
    elif "gulf" in pair:
        out = ["Strait of Hormuz"] + (["Suez Canal / Red Sea"] if "europe" in pair or "n_america" in pair else []) + \
              (["Strait of Malacca"] if "asia" in pair and alon > 100 else [])
    elif za == zb == "asia" and min(lon1, lon2) < 100 < max(lon1, lon2):
        out = ["Strait of Malacca"]
    return out


def random_network(seed: int) -> Network:
    """Randomised topology/attributes on the same real anchors – used to train the GNN surrogate."""
    rng = np.random.default_rng(seed)
    rev = pd.DataFrame([{"market": m, "department": d, "annual_sales": float(rng.lognormal(12, 1))}
                        for m in ("USCA", "Europe", "LATAM", "Pacific Asia", "Africa")
                        for d in DEPT_COMPONENTS])
    return build_enterprise_network(rev, seed=seed, scale=1.0, dual_source_rate=float(rng.uniform(0.1, 0.7)))
