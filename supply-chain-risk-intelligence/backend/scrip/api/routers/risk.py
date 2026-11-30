from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException

from scrip.api.util import clean
from scrip.db.session import get_engine
from scrip.services.cache import cached
from scrip.services.state import get_state

router = APIRouter(prefix="/api", tags=["risk"])


@router.get("/overview")
def overview():
    st = get_state()
    mc = st.baseline_mc
    sup = st.network.suppliers
    sr = st.supplier_risk
    eng = get_engine()
    try:
        n_sig = int(pd.read_sql("SELECT COUNT(*) n FROM risk_signal", eng).n.iat[0])
        runs = pd.read_sql("SELECT source, status, finished_at FROM ingestion_run ORDER BY id DESC", eng)
        fresh = runs.drop_duplicates("source").to_dict("records")
    except Exception:  # noqa: BLE001
        n_sig, fresh = 0, []
    return clean({
        "expected_loss_90d": mc["expected_loss"], "var95_90d": mc["var95"], "cvar95_90d": mc["cvar95"],
        "expected_fill_rate": mc["expected_fill_rate"], "horizon_revenue_90d": mc["horizon_revenue"],
        "p_any_loss": mc["p_any_loss"],
        "suppliers": int(len(sup)), "single_sourced": int(sup.single_source.sum()),
        "high_risk_suppliers": int((sr.p90 > 0.10).sum()), "mean_supplier_p90": float(sr.p90.mean()),
        "countries_scored": int(st.country_risk.risk_score.notna().sum()), "risk_signals": n_sig,
        "chokepoint_expected_loss": mc["chokepoint_expected_loss"], "dc_expected_loss": mc["dc_expected_loss"],
        "data_freshness": fresh,
        "provenance": {"real": ["World Bank WDI/WGI/LPI", "UN/LOCODE", "DataCo (Kaggle)", "GDELT*", "NOAA*", "UN Comtrade*"],
                       "synthetic": ["supplier identities", "BOM links", "supplier economics"],
                       "note": "* live sources populate after running ingestion on a networked host"},
    })


@router.get("/risk/countries")
def countries():
    st = get_state()
    from scrip.ingestion import geo
    c = st.country_risk.merge(geo.load_country_centroids(), on="iso3", how="left")
    exp = st.baseline_mc["country_expected_loss"]
    c["supplier_expected_loss"] = c.iso3.map(exp).fillna(0)
    c["n_suppliers"] = c.iso3.map(st.network.suppliers.iso3.value_counts()).fillna(0)
    return clean(c)


@router.get("/risk/map")
@cached("riskmap", ttl=300)
def risk_map():
    st = get_state()
    from scrip.ingestion import geo
    net, mc = st.network, st.baseline_mc
    sr = st.supplier_risk.set_index("id")
    sup = net.suppliers.assign(p90=lambda d: d.id.map(sr.p90),
                               expected_loss=lambda d: d.id.map(mc["supplier_expected_loss"]),
                               p_effective_outage=lambda d: d.id.map(mc["supplier_p_effective_outage"]))
    fac = net.facilities.drop(columns=["departments"], errors="ignore").assign(
        p_shortage=lambda d: d.id.map({**mc["plant_p_shortage"], **mc["dc_p_stockout"]}))
    loc = pd.concat([sup[["id", "lat", "lon"]], fac[["id", "lat", "lon"]]]).set_index("id")
    e = net.edges.copy()
    e = e[e.src_id.isin(loc.index) & e.dst_id.isin(loc.index)]
    e["src_lat"], e["src_lon"] = loc.loc[e.src_id, "lat"].values, loc.loc[e.src_id, "lon"].values
    e["dst_lat"], e["dst_lon"] = loc.loc[e.dst_id, "lat"].values, loc.loc[e.dst_id, "lon"].values
    ports = geo.load_all_ports()
    try:
        sig = pd.read_sql("SELECT s.category, s.iso3, s.severity, s.confidence, s.text, s.published_at, s.source_kind "
                          "FROM risk_signal s ORDER BY s.severity DESC LIMIT 500", get_engine())
        wx = pd.read_sql("SELECT id, event, severity, headline, lat, lon FROM weather_alert WHERE lat IS NOT NULL", get_engine())
    except Exception:  # noqa: BLE001
        sig, wx = pd.DataFrame(), pd.DataFrame()
    cent = geo.load_country_centroids().set_index("iso3")
    if len(sig):
        sig = sig[sig.iso3.isin(cent.index)].assign(lat=lambda d: d.iso3.map(cent.lat), lon=lambda d: d.iso3.map(cent.lon))
    return clean({"suppliers": sup, "facilities": fac, "edges": e.drop(columns=["chokepoints"]).assign(
        chokepoints=net.edges.loc[e.index, "chokepoints"].values), "ports": ports[ports.is_major],
        "signals": sig, "weather_alerts": wx})


@router.get("/suppliers")
def suppliers(sort: str = "expected_loss", limit: int = 200):
    st = get_state()
    mc = st.baseline_mc
    sr = st.supplier_risk.set_index("id")
    cr = st.country_risk.set_index("iso3")
    s = st.network.suppliers.copy()
    s["p90"] = s.id.map(sr.p90)
    s["expected_loss"] = s.id.map(mc["supplier_expected_loss"])
    s["p_effective_outage"] = s.id.map(mc["supplier_p_effective_outage"])
    s["country_risk"] = s.iso3.map(cr.risk_score)
    for c in ("country", "financial", "quality", "live_signals"):
        s[f"driver_{c}"] = s.id.map(sr[c])
    s["vulnerability_score"] = (100 * (0.5 * s.p_effective_outage / max(s.p_effective_outage.max(), 1e-9)
                                       + 0.5 * s.expected_loss / max(s.expected_loss.max(), 1e-9))).round(1)
    if sort not in s.columns:
        raise HTTPException(400, f"unknown sort column {sort}")
    s = s.sort_values(sort, ascending=False).head(limit)
    return clean(s)


@router.get("/suppliers/{sid}")
def supplier(sid: str):
    st = get_state()
    s = st.network.suppliers
    if sid not in set(s.id):
        raise HTTPException(404, "supplier not found")
    e = st.network.edges
    return clean({"supplier": s[s.id == sid].iloc[0].to_dict(),
                  "risk": st.supplier_risk[st.supplier_risk.id == sid].iloc[0].to_dict(),
                  "downstream": e[e.src_id == sid].to_dict("records"),
                  "upstream": e[e.dst_id == sid].to_dict("records"),
                  "expected_loss": st.baseline_mc["supplier_expected_loss"].get(sid)})
