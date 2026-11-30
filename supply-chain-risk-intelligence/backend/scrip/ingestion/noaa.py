"""NOAA / National Weather Service active alerts (https://api.weather.gov/alerts/active).

GeoJSON FeatureCollection. The API requires a descriptive User-Agent. Coverage is the US and
its territories (incl. Puerto Rico, a major DataCo origin), plus marine zones near US ports.
"""
from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from scrip.config import get_settings
from scrip.ingestion.http import HttpClient

log = logging.getLogger(__name__)
URL = "https://api.weather.gov/alerts/active"
SUPPLY_CHAIN_EVENTS = (
    "Hurricane", "Tropical Storm", "Storm Surge", "Typhoon", "Flood", "Flash Flood", "Blizzard", "Ice Storm",
    "Winter Storm", "High Wind", "Extreme Wind", "Tornado", "Gale", "Storm Warning", "Hurricane Force Wind",
    "Tsunami", "Fire Weather", "Red Flag", "Extreme Cold", "Excessive Heat", "Dense Fog", "Special Marine",
)


def _centroid(geom: dict | None) -> tuple[float | None, float | None]:
    if not geom:
        return None, None
    coords = geom.get("coordinates") or []
    pts: list[list[float]] = []

    def walk(c):
        if isinstance(c, list) and c and isinstance(c[0], (int, float)):
            pts.append(c)
        elif isinstance(c, list):
            for x in c:
                walk(x)
    walk(coords)
    if not pts:
        return None, None
    return sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts)


def _ts(v: str | None):
    return datetime.fromisoformat(v) if v else None


def parse(payload: dict) -> pd.DataFrame:
    rows = []
    for f in payload.get("features", []):
        p = f.get("properties", {})
        lat, lon = _centroid(f.get("geometry"))
        rows.append({"id": p.get("id") or f.get("id"), "event": p.get("event", ""), "severity": p.get("severity"),
                     "certainty": p.get("certainty"), "urgency": p.get("urgency"), "area_desc": p.get("areaDesc"),
                     "headline": p.get("headline"), "onset": _ts(p.get("onset") or p.get("effective")),
                     "expires": _ts(p.get("expires")), "lat": lat, "lon": lon, "source": "noaa_nws"})
    return pd.DataFrame(rows)


def fetch_active(supply_chain_only: bool = True) -> pd.DataFrame:
    client = HttpClient("noaa", headers={"User-Agent": get_settings().noaa_user_agent,
                                          "Accept": "application/geo+json"}, cache_ttl_s=900)
    df = parse(client.get(URL, {"status": "actual"}).json())
    if supply_chain_only and len(df):
        df = df[df["event"].str.contains("|".join(SUPPLY_CHAIN_EVENTS), case=False, na=False)]
    log.info("NOAA: %d active supply-chain-relevant alerts", len(df))
    return df.reset_index(drop=True)
