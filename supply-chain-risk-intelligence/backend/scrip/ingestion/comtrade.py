"""UN Comtrade (https://comtradeapi.un.org/).

* With SCRIP_COMTRADE_API_KEY: `data/v1/get/C/A/HS` (full API, subscription key header)
* Without a key: `public/v1/preview/C/A/HS` (rate-limited preview, max 500 rows/call)
Returns bilateral annual trade values by HS chapter, used for country-to-country
dependency edges in the network graph and for exposure weighting.
"""
from __future__ import annotations

import logging

import pandas as pd

from scrip.config import get_settings
from scrip.ingestion.http import HttpClient

log = logging.getLogger(__name__)

# UN M49 numeric codes for the reporters we monitor by default
M49 = {"USA": 842, "CHN": 156, "DEU": 276, "JPN": 392, "KOR": 410, "IND": 699, "MEX": 484, "VNM": 704,
       "NLD": 528, "GBR": 826, "FRA": 251, "SGP": 702, "MYS": 458, "THA": 764, "BRA": 76, "TUR": 792}
# HS chapters relevant to the DataCo departments (apparel, footwear, sports goods, electronics, books…)
HS_CHAPTERS = ["61", "62", "64", "95", "85", "84", "49", "33", "42", "TOTAL"]


def fetch(reporter_iso3: str, year: int, flow: str = "M", cmd_codes: list[str] | None = None) -> pd.DataFrame:
    s = get_settings()
    cmd = ",".join(cmd_codes or HS_CHAPTERS)
    params = {"reporterCode": M49[reporter_iso3], "period": year, "flowCode": flow, "cmdCode": cmd,
              "partnerCode": None, "includeDesc": "true"}
    params = {k: v for k, v in params.items() if v is not None}
    if s.comtrade_api_key:
        client = HttpClient("comtrade", headers={"Ocp-Apim-Subscription-Key": s.comtrade_api_key})
        url = "https://comtradeapi.un.org/data/v1/get/C/A/HS"
    else:
        client = HttpClient("comtrade")
        url = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
    payload = client.get(url, params).json()
    data = payload.get("data") or payload.get("elements") or []
    if payload.get("error"):
        raise ValueError(f"Comtrade error: {payload['error']}")
    rows = []
    for r in data:
        partner = r.get("partnerISO") or r.get("partnerCode")
        if partner in (None, "W00", 0, "0") or r.get("primaryValue") is None:
            continue  # W00 = World aggregate
        rows.append({"reporter_iso3": reporter_iso3, "partner_iso3": str(partner), "year": int(r["period"]),
                     "flow": flow, "cmd_code": str(r.get("cmdCode")), "value_usd": float(r["primaryValue"]),
                     "source": "un_comtrade"})
    log.info("Comtrade %s %s %s: %d rows", reporter_iso3, year, flow, len(rows))
    return pd.DataFrame(rows)
