"""Leakage-safe feature engineering for DataCo order lines.

Rules enforced here (and unit-tested in tests/test_features.py):
1. Only information available at order time is used. Every outcome / post-order column is
   prefixed `y_` by the loader and is excluded from FEATURES.
2. Historical performance features (rolling late rates) use only shipments whose outcome was
   *known* before the order date: an outcome becomes known on its delivery date (`y_ship_date`).
3. Macro-economic features are joined with a one-year publication lag (point-in-time).
4. Splits are strictly chronological; the post-Oct-2017 regime shift is held out separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scrip.ingestion import worldbank as wb

SPLITS = {  # inclusive start, exclusive end
    "train": ("2015-01-01", "2016-10-01"),
    "val": ("2016-10-01", "2017-04-01"),
    "test": ("2017-04-01", "2017-10-01"),
    "shift": ("2017-10-01", "2018-02-01"),  # catalogue/volume regime change -> stress test only
}
CATEGORICAL = ["shipping_mode", "market", "order_region", "country_iso3", "department", "category",
               "customer_segment", "payment_type"]
NUMERIC = ["scheduled_days", "product_price", "quantity", "discount_rate", "sales", "order_n_items",
           "order_total", "dow", "hour", "month", "dom", "is_weekend",
           "lpi", "pol_stab", "trade_gdp", "inflation", "gdp_growth"]
ROLLING_KEYS = {"mode": ["shipping_mode"], "region": ["order_region"], "mode_market": ["shipping_mode", "market"],
                "dept": ["department"]}
ROLL_DAYS = 90


def assign_split(dates: pd.Series) -> pd.Series:
    out = pd.Series("none", index=dates.index, dtype=object)
    for name, (a, b) in SPLITS.items():
        out[(dates >= a) & (dates < b)] = name
    return out


def _rolling_known_rate(df: pd.DataFrame, keys: list[str], name: str) -> pd.DataFrame:
    """Late-rate & mean delay over the trailing ROLL_DAYS of outcomes known strictly before order day."""
    shipped = df[df["shipped"]]
    k = shipped[keys].astype(str).agg("|".join, axis=1)
    known = pd.DataFrame({"key": k.values, "day": shipped["y_ship_date"].dt.floor("D").values,
                          "late": shipped["y_late"].values, "delay": shipped["y_delay_days"].values})
    daily = known.groupby(["key", "day"]).agg(n=("late", "size"), late=("late", "sum"),
                                              delay=("delay", "sum")).reset_index()
    rows = []
    for key, g in daily.groupby("key"):
        g = g.drop(columns="key").set_index("day").asfreq("D", fill_value=0)
        r = g[["n", "late", "delay"]].rolling(f"{ROLL_DAYS}D").sum()
        r["key"] = key
        rows.append(r.reset_index())
    roll = pd.concat(rows).sort_values("day")
    roll[f"{name}_late_rate"] = roll["late"] / roll["n"].replace(0, np.nan)
    roll[f"{name}_mean_delay"] = roll["delay"] / roll["n"].replace(0, np.nan)
    roll[f"{name}_n"] = roll["n"]
    # an order placed on day D may use outcomes known up to end of day D-1
    roll["avail_day"] = roll["day"] + pd.Timedelta(days=1)
    q = pd.DataFrame({"key": df[keys].astype(str).agg("|".join, axis=1).values,
                      "avail_day": df["order_date"].dt.floor("D").values, "_i": np.arange(len(df))})
    q = q.sort_values("avail_day")
    m = pd.merge_asof(q, roll[["avail_day", "key", f"{name}_late_rate", f"{name}_mean_delay", f"{name}_n"]],
                      on="avail_day", by="key", direction="backward", allow_exact_matches=True)
    return m.sort_values("_i")[[f"{name}_late_rate", f"{name}_mean_delay", f"{name}_n"]].reset_index(drop=True)


def build_order_features(df: pd.DataFrame, macro_wide: pd.DataFrame | None = None) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    od = df["order_date"]
    df["dow"], df["hour"], df["month"], df["dom"] = od.dt.dayofweek, od.dt.hour, od.dt.month, od.dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    grp = df.groupby("order_id")
    df["order_n_items"] = grp["order_item_id"].transform("size")   # basket known at checkout
    df["order_total"] = grp["sales"].transform("sum")
    if macro_wide is None:
        macro_wide = wb.wide_country_year(wb.load_all())
    macro = wb.point_in_time(macro_wide, df["country_iso3"], od.dt.year, lag=1)
    for c in ["lpi", "pol_stab", "trade_gdp", "inflation", "gdp_growth"]:
        df[c] = macro[c].values if c in macro else np.nan
    for name, keys in ROLLING_KEYS.items():
        r = _rolling_known_rate(df, keys, name)
        for c in r.columns:
            df[c] = r[c].values
    df["split"] = assign_split(od)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def feature_columns() -> list[str]:
    roll = [f"{n}_{s}" for n in ROLLING_KEYS for s in ("late_rate", "mean_delay", "n")]
    return CATEGORICAL + NUMERIC + roll


def weekly_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Units per department per ISO week (Monday start). Real demand signal for forecasting."""
    w = df.assign(week=df["order_date"].dt.to_period("W-SUN").dt.start_time)
    g = w.groupby(["department", "week"]).agg(units=("quantity", "sum"), sales=("sales", "sum"),
                                              avg_price=("product_price", "mean")).reset_index()
    full = []
    weeks = pd.date_range(g["week"].min(), g["week"].max(), freq="W-MON")
    for dept, gg in g.groupby("department"):
        gg = gg.set_index("week").reindex(weeks)
        gg["department"] = dept
        gg[["units", "sales"]] = gg[["units", "sales"]].fillna(0)
        gg["avg_price"] = gg["avg_price"].ffill()
        full.append(gg.reset_index(names="week"))
    return pd.concat(full, ignore_index=True)
