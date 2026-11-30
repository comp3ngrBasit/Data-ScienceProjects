"""GDELT DOC 2.0 API (https://api.gdeltproject.org/api/v2/doc/doc).

Pulls recent worldwide news article metadata (title, url, domain, source country, seen date)
for supply-chain risk queries. Article titles feed the NLP risk extractor.
GDELT asks clients to keep request rates low; queries are spaced and cached.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import pandas as pd

from scrip.ingestion.http import HttpClient, SourceUnavailable

log = logging.getLogger(__name__)
URL = "https://api.gdeltproject.org/api/v2/doc/doc"

RISK_QUERIES = {
    "logistics": '("port congestion" OR "port strike" OR "shipping delays" OR "container shortage" OR "freight rates")',
    "chokepoints": '("Suez Canal" OR "Panama Canal" OR "Red Sea" OR "Strait of Hormuz" OR "Strait of Malacca" OR "Bab el-Mandeb")',
    "geopolitical": '("export controls" OR sanctions OR tariffs OR "trade war" OR embargo) (supply OR shipping OR exports)',
    "labor": '(strike OR walkout OR "labor dispute") (port OR dockworkers OR factory OR rail OR truckers)',
    "weather": '(typhoon OR hurricane OR cyclone OR flooding OR drought) (port OR factory OR shipping OR "supply chain")',
    "industrial": '("factory fire" OR "plant explosion" OR "production halt" OR shutdown OR bankruptcy) (supplier OR manufacturer)',
    "cyber": '(ransomware OR cyberattack) (logistics OR port OR shipping OR manufacturer)',
}


def parse(payload: dict, query_name: str) -> pd.DataFrame:
    rows = []
    for a in payload.get("articles", []) or []:
        seen = a.get("seendate")
        ts = datetime.strptime(seen, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc) if seen else None
        rows.append({"url": a.get("url"), "title": (a.get("title") or "").strip(), "domain": a.get("domain"),
                     "source_country": a.get("sourcecountry"), "language": a.get("language"),
                     "published_at": ts, "query": query_name, "source": "gdelt_doc"})
    return pd.DataFrame(rows)


def fetch_recent(timespan: str = "7d", max_records: int = 250, sleep_s: float = 5.5) -> pd.DataFrame:
    client = HttpClient("gdelt", cache_ttl_s=3600)
    frames = []
    for name, q in RISK_QUERIES.items():
        try:
            res = client.get(URL, {"query": f"{q} sourcelang:english", "mode": "artlist", "format": "json",
                                   "maxrecords": max_records, "timespan": timespan, "sort": "datedesc"})
            if not res.body.strip().startswith(b"{"):
                log.warning("GDELT %s: non-JSON response (%s…)", name, res.body[:80])
                continue
            frames.append(parse(res.json(), name))
            if not res.from_cache:
                time.sleep(sleep_s)  # GDELT rate limit: ~1 request / 5s
        except SourceUnavailable as e:
            log.warning("GDELT query %s failed: %s", name, e)
    if not frames:
        raise SourceUnavailable("GDELT: all queries failed")
    df = pd.concat(frames, ignore_index=True).dropna(subset=["url"]).drop_duplicates("url")
    log.info("GDELT: %d unique articles", len(df))
    return df
