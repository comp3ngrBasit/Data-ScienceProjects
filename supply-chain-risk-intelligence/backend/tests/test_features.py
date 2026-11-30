import numpy as np
import pandas as pd

from scrip.features import dataco_features as F


def _orders():
    days = pd.date_range("2016-01-01", periods=40, freq="D")
    rows = []
    for i, d in enumerate(days):
        rows.append({"order_item_id": i, "order_id": i, "order_date": d + pd.Timedelta(hours=10),
                     "shipping_mode": "Standard Class", "market": "Europe", "order_region": "Western Europe",
                     "country_iso3": "DEU", "department": "Golf", "category": "x", "customer_segment": "Consumer",
                     "payment_type": "DEBIT", "product_price": 10.0, "quantity": 1, "discount_rate": 0.0, "sales": 10.0,
                     "scheduled_days": 4, "y_real_days": 6 if i < 20 else 2, "y_late": 1 if i < 20 else 0,
                     "y_delay_days": 2 if i < 20 else -2, "shipped": True})
    o = pd.DataFrame(rows)
    o["y_ship_date"] = o["order_date"] + pd.to_timedelta(o["y_real_days"], unit="D")
    return o


def test_feature_columns_exclude_outcomes():
    cols = F.feature_columns()
    assert not [c for c in cols if c.startswith("y_")]
    assert "shipped" not in cols and "split" not in cols


def test_rolling_rate_uses_only_known_outcomes():
    o = _orders()
    r = F._rolling_known_rate(o, ["shipping_mode"], "mode")
    # first outcome becomes known on day 0 + 6 days -> orders on days 0..6 have no history
    assert r["mode_late_rate"].iloc[:7].isna().all()
    # on day 7 exactly one outcome (order 0, late) is known strictly before the order day
    assert r["mode_n"].iloc[7] == 1 and r["mode_late_rate"].iloc[7] == 1.0
    # an order can never see its own outcome: n at row i <= number of orders delivered before its day
    for i in range(len(o)):
        known = (o["y_ship_date"].dt.floor("D") < o["order_date"].iloc[i].floor("D")).sum()
        assert (r["mode_n"].iloc[i] if pd.notna(r["mode_n"].iloc[i]) else 0) <= known


def test_splits_are_chronological_and_disjoint():
    bounds = list(F.SPLITS.values())
    for (a0, a1), (b0, b1) in zip(bounds, bounds[1:]):
        assert a1 == b0 and pd.Timestamp(a0) < pd.Timestamp(a1)
    s = F.assign_split(pd.Series(pd.to_datetime(["2015-06-01", "2016-12-01", "2017-05-01", "2017-11-01"])))
    assert list(s) == ["train", "val", "test", "shift"]


def test_macro_join_is_point_in_time():
    from scrip.ingestion import worldbank as wb
    wide = pd.DataFrame({"iso3": ["DEU"] * 3, "year": [2014, 2016, 2018], "lpi": [4.1, 4.2, 4.3]})
    out = wb.point_in_time(wide, pd.Series(["DEU", "DEU", "DEU"]), pd.Series([2015, 2017, 2019]))
    # order year Y uses latest value published for <= Y-1 (biennial LPI forward-filled)
    assert np.allclose(out["lpi"].values, [4.1, 4.2, 4.3])
    out2 = wb.point_in_time(wide, pd.Series(["DEU"]), pd.Series([2018]))
    assert out2["lpi"].iat[0] == 4.2  # 2018 value not visible during 2018
