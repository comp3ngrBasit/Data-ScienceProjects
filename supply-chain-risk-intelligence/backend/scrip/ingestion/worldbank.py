"""World Bank Open Data (WDI + WGI + LPI).

Two paths, both producing the same long table (iso3, indicator, year, value):
* `fetch_indicator_api` -> live  https://api.worldbank.org/v2/country/all/indicator/{code}?format=json
* `load_bulk_csv`       -> the official bulk CSV export (shipped snapshot in data/raw/worldbank)
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from scrip.config import get_settings
from scrip.ingestion.http import HttpClient

log = logging.getLogger(__name__)
BASE = "https://api.worldbank.org/v2"

INDICATORS: dict[str, str] = {
    "LP.LPI.OVRL.XQ": "Logistics Performance Index: overall (1-5)",
    "PV.EST": "Political Stability & Absence of Violence (WGI estimate, ~-2.5..2.5)",
    "NE.TRD.GNFS.ZS": "Trade (% of GDP)",
    "FP.CPI.TOTL.ZG": "Inflation, consumer prices (annual %)",
    "NY.GDP.MKTP.KD.ZG": "GDP growth (annual %)",
}
SHORT = {"LP.LPI.OVRL.XQ": "lpi", "PV.EST": "pol_stab", "NE.TRD.GNFS.ZS": "trade_gdp",
         "FP.CPI.TOTL.ZG": "inflation", "NY.GDP.MKTP.KD.ZG": "gdp_growth"}


def fetch_indicator_api(code: str, start: int = 2007, end: int = 2026) -> pd.DataFrame:
    client = HttpClient("worldbank", cache_ttl_s=7 * 24 * 3600)
    rows, page, pages = [], 1, 1
    while page <= pages:
        res = client.get(f"{BASE}/country/all/indicator/{code}",
                         {"format": "json", "per_page": 20000, "date": f"{start}:{end}", "page": page})
        payload = res.json()
        if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
            msg = payload[0].get("message") if isinstance(payload, list) and payload else payload
            raise ValueError(f"World Bank API returned no data for {code}: {msg}")
        pages = int(payload[0].get("pages", 1))
        for r in payload[1]:
            if r.get("value") is None or not r.get("countryiso3code"):
                continue
            rows.append({"iso3": r["countryiso3code"], "indicator": code, "year": int(r["date"]),
                         "value": float(r["value"]), "source": "worldbank_api"})
        page += 1
    log.info("World Bank %s: %d observations", code, len(rows))
    return pd.DataFrame(rows)


def load_bulk_csv(code: str, path: Path | None = None) -> pd.DataFrame:
    path = path or get_settings().raw_dir / "worldbank" / f"{code}.csv"
    df = pd.read_csv(path, skiprows=4)
    years = [c for c in df.columns if str(c).isdigit()]
    long = df.melt(id_vars=["Country Code"], value_vars=years, var_name="year", value_name="value").dropna()
    long = long.rename(columns={"Country Code": "iso3"})
    long["year"] = long["year"].astype(int)
    long["indicator"] = code
    long["source"] = "worldbank_bulk_csv"
    return long[["iso3", "indicator", "year", "value", "source"]]


def load_country_metadata() -> pd.DataFrame:
    p = get_settings().raw_dir / "worldbank" / "country_metadata.csv"
    m = pd.read_csv(p)
    m = m.rename(columns={"Country Code": "iso3", "Region": "region", "IncomeGroup": "income_group",
                          "TableName": "name"})
    # rows without a region are aggregates (World, EU, income groups) -> drop
    return m.loc[m["region"].notna(), ["iso3", "name", "region", "income_group"]]


def load_all(prefer_api: bool = False) -> pd.DataFrame:
    frames = []
    for code in INDICATORS:
        df = None
        if prefer_api:
            try:
                df = fetch_indicator_api(code)
            except Exception as e:  # noqa: BLE001 - record & fall back to official bulk snapshot
                log.warning("API fetch failed for %s (%s); using bulk CSV snapshot", code, e)
        frames.append(df if df is not None and len(df) else load_bulk_csv(code))
    return pd.concat(frames, ignore_index=True)


def wide_country_year(long: pd.DataFrame) -> pd.DataFrame:
    w = long.pivot_table(index=["iso3", "year"], columns="indicator", values="value", aggfunc="last")
    return w.rename(columns=SHORT).reset_index()


def point_in_time(wide: pd.DataFrame, iso3: pd.Series, as_of_year: pd.Series, lag: int = 1) -> pd.DataFrame:
    """Leakage-safe join: for each (iso3, year) use the latest value published for year <= as_of_year-lag.

    Indicators are annual and released with delay, so an order placed in year Y can only use
    values for year Y-1 or earlier. Sparse series (LPI is biennial) are forward-filled.
    """
    cols = [c for c in wide.columns if c not in ("iso3", "year")]
    full = []
    for iso, g in wide.groupby("iso3"):
        g = g.set_index("year").reindex(range(2000, 2027)).sort_index()
        g[cols] = g[cols].ffill()
        g["iso3"] = iso
        full.append(g.reset_index(names="year"))
    full = pd.concat(full, ignore_index=True)
    key = pd.DataFrame({"iso3": iso3.values, "year": (as_of_year - lag).values})
    out = key.merge(full, on=["iso3", "year"], how="left")
    return out[cols]
