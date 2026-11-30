"""Country risk index (real data) and supplier disruption probability (structural hazard model).

Country index — 0..100, built from the latest REAL World Bank values per country:
  logistics  = 1 - pct_rank(LPI)                       (World Bank LPI)
  political  = 1 - pct_rank(Political Stability)       (WGI PV.EST)
  macro      = mean(pct_rank(|inflation|), 1 - pct_rank(GDP growth))
  openness   = pct_rank(trade % GDP)                   (exposure to external shocks)
  live       = recent NLP risk signals (GDELT) + NOAA alerts, when ingested
Weights are explicit configuration, not learned (there is no ground-truth label for "country risk").

Supplier P(disruption within 90 days) — logistic hazard with documented prior coefficients.
It is NOT trained on observed supplier failures (no such public dataset exists); treat it as a
calibrated prior whose base rate (~6-8%/quarter) is set to match published survey ranges, and
replace it with a fitted model once the organisation has its own incident history.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from scrip.ingestion import worldbank as wb

WEIGHTS = {"logistics": 0.35, "political": 0.35, "macro": 0.20, "openness": 0.10}
LIVE_WEIGHT = 0.30
MIN_COVERAGE = 0.70  # need indicators covering >=70% of the weight to publish a score
HAZARD = {"intercept": -3.6, "country": 1.8, "financial": 1.4, "quality": 0.8, "live": 1.0}


def latest_indicators(long: pd.DataFrame | None = None) -> pd.DataFrame:
    long = long if long is not None else wb.load_all()
    long = long.sort_values("year")
    last = long.groupby(["iso3", "indicator"]).tail(1)
    w = last.pivot(index="iso3", columns="indicator", values="value").rename(columns=wb.SHORT)
    yrs = last.pivot(index="iso3", columns="indicator", values="year").rename(columns=lambda c: wb.SHORT[c] + "_year")
    return w.join(yrs).reset_index()


def country_risk(ind: pd.DataFrame, live: pd.DataFrame | None = None) -> pd.DataFrame:
    """`live`: optional frame with iso3, news_intensity (0..1), weather_alerts (count)."""
    meta = wb.load_country_metadata()
    d = meta.merge(ind, on="iso3", how="left")

    def pr(s):
        return s.rank(pct=True)
    comp = pd.DataFrame({"iso3": d["iso3"]})
    comp["logistics"] = 1 - pr(d["lpi"])
    comp["political"] = 1 - pr(d["pol_stab"])
    comp["macro"] = pd.concat([pr(d["inflation"].abs()), 1 - pr(d["gdp_growth"])], axis=1).mean(axis=1)
    comp["openness"] = pr(d["trade_gdp"])
    w = pd.Series(WEIGHTS)
    vals = comp[list(WEIGHTS)]
    avail = vals.notna().astype(float) * w
    comp["structural"] = (vals.fillna(0) * w).sum(axis=1) / avail.sum(axis=1).replace(0, np.nan)
    comp["coverage"] = avail.sum(axis=1)  # share of weight backed by data
    comp["live"] = 0.0
    if live is not None and len(live):
        lv = live.set_index("iso3")
        news = lv.get("news_intensity", pd.Series(dtype=float)).reindex(comp["iso3"]).fillna(0).values
        wx = np.minimum(lv.get("weather_alerts", pd.Series(dtype=float)).reindex(comp["iso3"]).fillna(0).values / 20, 1)
        comp["live"] = np.clip(0.75 * news + 0.25 * wx, 0, 1)
    has_live = comp["live"] > 0
    comp["index01"] = np.where(has_live, (1 - LIVE_WEIGHT) * comp["structural"] + LIVE_WEIGHT * comp["live"],
                               comp["structural"])
    comp.loc[comp["coverage"] < MIN_COVERAGE, "index01"] = np.nan   # not enough real data to score
    comp["risk_score"] = (100 * comp["index01"]).round(1)
    out = d[["iso3", "name", "region", "income_group", "lpi", "pol_stab", "inflation", "gdp_growth", "trade_gdp",
             "lpi_year", "pol_stab_year"]].merge(comp, on="iso3")
    return out.sort_values("risk_score", ascending=False, na_position="last").reset_index(drop=True)


@dataclass
class SupplierRisk:
    p90: np.ndarray
    components: pd.DataFrame


def supplier_disruption_prob(sup: pd.DataFrame, crisk: pd.DataFrame) -> SupplierRisk:
    c = crisk.set_index("iso3")
    country = sup["iso3"].map(c["index01"]).fillna(c["index01"].median()).values
    live = sup["iso3"].map(c["live"]).fillna(0).values
    fin = 1 - sup["financial_health"].values
    qual = 1 - sup["quality_score"].values
    z = (HAZARD["intercept"] + HAZARD["country"] * country + HAZARD["financial"] * fin
         + HAZARD["quality"] * qual + HAZARD["live"] * live)
    p = 1 / (1 + np.exp(-z))
    comps = pd.DataFrame({"id": sup["id"].values, "country": HAZARD["country"] * country,
                          "financial": HAZARD["financial"] * fin, "quality": HAZARD["quality"] * qual,
                          "live_signals": HAZARD["live"] * live, "p90": p})
    return SupplierRisk(p, comps)
