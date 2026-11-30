"""Logistics geography: UN/LOCODE ports (shipped snapshot), OpenStreetMap ports (Overpass, live),
country centroids, and great-circle utilities."""
from __future__ import annotations

import logging
import math
from functools import lru_cache
import re

import numpy as np
import pandas as pd

from scrip.config import get_settings
from scrip.ingestion.country_codes import ISO2_TO_ISO3
from scrip.ingestion.http import HttpClient

log = logging.getLogger(__name__)
OVERPASS = "https://overpass-api.de/api/interpreter"

# Major container gateways (UN/LOCODE). Flagged `is_major` for routing and the risk map.
MAJOR_PORTS = [
    "CNSHA", "SGSIN", "CNNGB", "CNSZX", "CNTAO", "KRPUS", "CNTSN", "HKHKG", "NLRTM", "AEJEA", "MYPKG", "BEANR",
    "CNXMN", "MYTPP", "USLAX", "USLGB", "DEHAM", "TWKHH", "VNSGN", "THLCH", "INNSA", "LKCMB", "JPTYO", "USNYC",
    "SAJED", "EGPSD", "ESVLC", "ESALG", "MAPTM", "PAONX", "PABLB", "BRSSZ", "GRPIR", "TRMER", "USSAV", "USHOU",
    "USSEA", "CAVAN", "MXZLO", "COCTG", "PECLL", "CLSAI", "ZADUR", "KEMBA", "NGAPP", "DJJIB", "OMSLL", "PKKHI",
    "BDCGP", "IDTPP", "PHMNL", "AUMEL", "AUSYD", "JPYOK", "GBFXT", "FRLEH", "ITGOA", "PLGDN", "USSJU", "INMUN",
]
DMS = re.compile(r"(\d{2})(\d{2})([NS])\s+(\d{3})(\d{2})([EW])")


def parse_locode_coords(s: str) -> tuple[float, float] | None:
    m = DMS.match(str(s).strip())
    if not m:
        return None
    lat = int(m[1]) + int(m[2]) / 60
    lon = int(m[4]) + int(m[5]) / 60
    return (-lat if m[3] == "S" else lat), (-lon if m[6] == "W" else lon)


@lru_cache(maxsize=1)
def load_unlocode_ports() -> pd.DataFrame:
    df = pd.read_csv(get_settings().raw_dir / "geo" / "unlocode_code_list.csv", dtype=str, keep_default_na=False)
    df = df[df["Function"].str.startswith("1") & df["Coordinates"].str.len().gt(0)]  # function[0]=='1' -> port
    coords = df["Coordinates"].map(parse_locode_coords)
    df = df[coords.notna()].copy()
    df["lat"] = [c[0] for c in coords.dropna()]
    df["lon"] = [c[1] for c in coords.dropna()]
    df["locode"] = df["Country"] + df["Location"]
    df["iso3"] = df["Country"].map(ISO2_TO_ISO3)
    df["name"] = df["NameWoDiacritics"]
    df["is_major"] = df["locode"].isin(MAJOR_PORTS)
    df["source"] = "unlocode"
    return df[["locode", "name", "iso3", "lat", "lon", "is_major", "source"]].drop_duplicates("locode")


@lru_cache(maxsize=1)
def load_unlocode_places() -> pd.DataFrame:
    """All UN/LOCODE locations with coordinates (cities/inland terminals) – used to anchor facilities."""
    df = pd.read_csv(get_settings().raw_dir / "geo" / "unlocode_code_list.csv", dtype=str, keep_default_na=False)
    coords = df["Coordinates"].map(parse_locode_coords)
    df = df[coords.notna()].copy()
    df["lat"] = [c[0] for c in coords.dropna()]
    df["lon"] = [c[1] for c in coords.dropna()]
    df["locode"] = df["Country"] + df["Location"]
    df["iso3"] = df["Country"].map(ISO2_TO_ISO3)
    df["is_port"] = df["Function"].str.startswith("1")
    return df[["locode", "NameWoDiacritics", "iso3", "lat", "lon", "is_port"]].rename(
        columns={"NameWoDiacritics": "name"})


@lru_cache(maxsize=1)
def load_country_centroids() -> pd.DataFrame:
    c = pd.read_csv(get_settings().raw_dir / "geo" / "country_centroids.csv")
    c["iso3"] = c["ISO"].map(ISO2_TO_ISO3)
    c = c.dropna(subset=["iso3"]).drop_duplicates("iso3")
    return c.rename(columns={"latitude": "lat", "longitude": "lon"})[["iso3", "lat", "lon"]]


def fetch_osm_ports(bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    """Live OpenStreetMap port/harbour features within (south, west, north, east) via Overpass."""
    s, w, n, e = bbox
    q = f"""[out:json][timeout:60];
    (nwr["industrial"="port"]({s},{w},{n},{e}); nwr["landuse"="port"]({s},{w},{n},{e});
     nwr["harbour"="yes"]["name"]({s},{w},{n},{e}););
    out center tags 500;"""
    client = HttpClient("osm_overpass", cache_ttl_s=30 * 24 * 3600)
    els = client.get(OVERPASS, {"data": q}).json().get("elements", [])
    rows = []
    for el in els:
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None:
            continue
        tags = el.get("tags", {})
        rows.append({"osm_id": f"{el['type']}/{el['id']}", "name": tags.get("name", ""), "lat": lat, "lon": lon,
                     "kind": tags.get("industrial") or tags.get("landuse") or "harbour", "source": "osm_overpass"})
    return pd.DataFrame(rows)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def sea_days(km: float, knots: float = 16.0) -> float:
    """Ocean transit days at slow-steaming speed with a 1.3 detour factor for coastlines/canals."""
    return km * 1.3 / (knots * 1.852 * 24)


def nearest(df: pd.DataFrame, lat: float, lon: float, k: int = 1) -> pd.DataFrame:
    d = haversine_km(lat, lon, df["lat"].values, df["lon"].values)
    idx = np.argsort(d)[:k]
    out = df.iloc[idx].copy()
    out["distance_km"] = d[idx]
    return out


_ = math  # keep import for downstream users


@lru_cache(maxsize=1)
def load_all_ports() -> pd.DataFrame:
    """UN/LOCODE ports + curated reference coordinates for major ports whose UN/LOCODE row has none."""
    p = load_unlocode_ports()
    ref = pd.read_csv(get_settings().data_dir / "reference" / "major_ports_reference.csv")
    ref = ref[~ref["locode"].isin(p["locode"])].assign(is_major=True, source="curated_reference")
    p = pd.concat([p, ref[["locode", "name", "iso3", "lat", "lon", "is_major", "source"]]], ignore_index=True)
    p.loc[p["locode"].isin(MAJOR_PORTS), "is_major"] = True
    return p
