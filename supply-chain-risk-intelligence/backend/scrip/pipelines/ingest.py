"""Ingestion jobs. Each job records an `ingestion_run` row (success / partial / failed + error) so the UI can
show data freshness, and never writes placeholder values when a source is down."""
from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import delete

from scrip.db import models as m
from scrip.db.session import get_engine, init_db, session_scope

log = logging.getLogger(__name__)


def _record(source: str, fn: Callable[[], int], params: dict | None = None) -> dict:
    status, rows, err = "success", 0, None
    try:
        rows = fn()
        if rows == 0:
            status = "partial"
    except Exception as e:  # noqa: BLE001
        status, err = "failed", f"{type(e).__name__}: {e}"[:600]
        log.error("ingestion %s failed: %s\n%s", source, e, traceback.format_exc(limit=3))
    with session_scope() as s:
        s.add(m.IngestionRun(source=source, status=status, rows=rows, params=params or {}, error=err,
                             finished_at=datetime.now(timezone.utc)))
    return {"source": source, "status": status, "rows": rows, "error": err}


def _records(df: pd.DataFrame, table) -> list[dict]:
    cols = [c.name for c in table.columns if c.name in df.columns]
    df = df[cols].astype(object).where(pd.notna(df[cols]), None)
    recs = df.to_dict("records")
    for r in recs:
        for k, v in r.items():
            if hasattr(v, "item") and not isinstance(v, (dict, list)):
                r[k] = v.item()
            elif isinstance(v, pd.Timestamp):
                r[k] = v.to_pydatetime()
    return recs


def _replace(table, df: pd.DataFrame, where=None, chunk: int = 5000) -> int:
    """Delete (optionally filtered) then bulk insert via SQLAlchemy Core (JSON-safe on SQLite & PostgreSQL)."""
    eng = get_engine()
    recs = _records(df, table) if len(df) else []
    with eng.begin() as c:
        c.execute(delete(table) if where is None else delete(table).where(where))
        for i in range(0, len(recs), chunk):
            c.execute(table.insert(), recs[i:i + chunk])
    return len(recs)


# ------------------------------------------------------------------------------------------------ jobs
def worldbank(prefer_api: bool = True) -> dict:
    from scrip.ingestion import geo, worldbank as wb

    def job():
        long = wb.load_all(prefer_api=prefer_api)
        meta = wb.load_country_metadata()
        cent = geo.load_country_centroids()
        countries = meta.merge(cent, on="iso3", how="left")
        _replace(m.Country.__table__, countries[["iso3", "name", "region", "income_group", "lat", "lon"]])
        long = long[long.iso3.isin(meta.iso3)].drop_duplicates(["iso3", "indicator", "year"], keep="last")
        long["is_synthetic"] = False
        return _replace(m.CountryIndicator.__table__, long)
    return _record("worldbank", job, {"prefer_api": prefer_api})


def ports() -> dict:
    from scrip.ingestion import geo

    def job():
        p = geo.load_all_ports()
        return _replace(m.Port.__table__, p[["locode", "name", "iso3", "lat", "lon", "source", "is_major"]])
    return _record("unlocode_ports", job)


def osm_ports(bbox: tuple[float, float, float, float]) -> dict:
    """Live OSM port features for a bounding box (stored as ports with source=osm_overpass)."""
    from scrip.ingestion import geo

    def job():
        df = geo.fetch_osm_ports(bbox)
        if not len(df):
            return 0
        df = df.assign(locode=lambda d: "OSM" + d.index.astype(str).str.zfill(5), iso3=None, is_major=False)
        _replace(m.Port.__table__, df[["locode", "name", "iso3", "lat", "lon", "source", "is_major"]],
                 m.Port.source == "osm_overpass")
        return len(df)
    return _record("osm_overpass", job, {"bbox": bbox})


def dataco() -> dict:
    from scrip.features.dataco_features import assign_split
    from scrip.ingestion import dataco as dc

    def job():
        d = dc.load_clean()
        out = pd.DataFrame({
            "order_item_id": d.order_item_id, "order_id": d.order_id, "order_date": d.order_date,
            "shipping_mode": d.shipping_mode, "market": d.market, "order_region": d.order_region,
            "country_iso3": d.country_iso3, "department": d.department, "category": d.category,
            "scheduled_days": d.scheduled_days, "real_days": d.y_real_days.where(d.shipped),
            "late": d.y_late.astype(bool).where(d.shipped), "quantity": d.quantity, "sales": d.sales,
            "split": assign_split(d.order_date), "source": "dataco_kaggle"})
        with get_engine().begin() as c:
            c.execute(delete(m.ShipmentPrediction.__table__))
        return _replace(m.Shipment.__table__, out)
    return _record("dataco", job)


def noaa() -> dict:
    from scrip.ingestion import noaa as nw
    from scrip.models import nlp_risk

    def job():
        a = nw.fetch_active()
        a = a.dropna(subset=["id"]).drop_duplicates("id")
        _replace(m.WeatherAlert.__table__, a)
        sig = nlp_risk.signals_from_weather(a)
        _store_signals(sig, "weather")
        return len(a)
    return _record("noaa_nws", job)


def gdelt(timespan: str = "7d") -> dict:
    from scrip.ingestion import gdelt as gd
    from scrip.models import nlp_risk

    def job():
        arts = gd.fetch_recent(timespan=timespan)
        eng = get_engine()
        existing = set(pd.read_sql("SELECT url FROM news_article", eng)["url"]) if len(arts) else set()
        new = arts[~arts.url.isin(existing)]
        if len(new):
            with eng.begin() as c:
                c.execute(m.NewsArticle.__table__.insert(), _records(new, m.NewsArticle.__table__))
        sig = nlp_risk.signals_from_news(arts)
        _store_signals(sig, "news")
        return len(arts)
    return _record("gdelt_doc", job, {"timespan": timespan})


def comtrade(reporters: list[str] | None = None, year: int = 2023) -> dict:
    from scrip.ingestion import comtrade as ct

    def job():
        frames = []
        for r in reporters or ["USA", "DEU", "NLD", "MEX"]:
            try:
                frames.append(ct.fetch(r, year, "M"))
            except Exception as e:  # noqa: BLE001
                log.warning("comtrade %s failed: %s", r, e)
        if not frames:
            raise RuntimeError("all Comtrade requests failed")
        df = pd.concat(frames).drop_duplicates(["reporter_iso3", "partner_iso3", "year", "flow", "cmd_code"])
        return _replace(m.TradeFlow.__table__, df, m.TradeFlow.year == year)
    return _record("un_comtrade", job, {"reporters": reporters, "year": year})


def _store_signals(sig: pd.DataFrame, kind: str) -> None:
    eng = get_engine()
    with eng.begin() as c:
        c.execute(delete(m.RiskSignal.__table__).where(m.RiskSignal.source_kind == kind))
    if sig is None or not len(sig):
        return
    cols = ["source_kind", "source_ref", "iso3", "port_locode", "category", "severity", "confidence", "extractor",
            "text", "published_at"]
    with eng.begin() as c:
        c.execute(m.RiskSignal.__table__.insert(), _records(sig[cols], m.RiskSignal.__table__))


def all_sources(live: bool = True) -> list[dict]:
    init_db()
    out = [worldbank(prefer_api=live), ports(), dataco()]
    if live:
        out += [noaa(), gdelt(), comtrade()]
    return out
