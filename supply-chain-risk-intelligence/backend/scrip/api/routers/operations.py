from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from scrip.api.schemas import OrderIn
from scrip.api.util import clean
from scrip.db.session import get_engine
from scrip.services.state import get_state

router = APIRouter(prefix="/api", tags=["shipments & demand"])


@router.get("/shipments/predictions")
def shipment_predictions(split: str = Query("test", pattern="^(test|shift)$"), min_p: float = 0.0,
                         shipping_mode: str | None = None, market: str | None = None, limit: int = Query(500, le=5000)):
    q = ("SELECT s.order_item_id, s.order_date, s.shipping_mode, s.market, s.order_region, s.country_iso3, s.department, "
         "s.category, s.scheduled_days, s.real_days, s.late, s.sales, p.p_late, p.delay_q10, p.delay_q50, p.delay_q90 "
         "FROM shipment s JOIN shipment_prediction p ON p.order_item_id = s.order_item_id WHERE s.split = :split "
         "AND p.p_late >= :min_p")
    params = {"split": split, "min_p": min_p}
    if shipping_mode:
        q += " AND s.shipping_mode = :mode"; params["mode"] = shipping_mode
    if market:
        q += " AND s.market = :market"; params["market"] = market
    q += " ORDER BY p.p_late DESC, s.order_date DESC LIMIT :limit"
    params["limit"] = limit
    from sqlalchemy import text
    with get_engine().connect() as c:
        df = pd.read_sql(text(q), c, params=params)
    return clean(df)


@router.get("/shipments/summary")
def shipment_summary(split: str = "test"):
    from sqlalchemy import text
    with get_engine().connect() as c:
        df = pd.read_sql(text("SELECT s.order_date, s.shipping_mode, s.market, s.late, p.p_late FROM shipment s "
                              "JOIN shipment_prediction p ON p.order_item_id = s.order_item_id WHERE s.split=:s"), c,
                         params={"s": split})
    if not len(df):
        return {"weekly": [], "by_mode": [], "by_market": []}
    df["late"] = df["late"].astype(float)
    df["week"] = pd.to_datetime(df.order_date).dt.to_period("W").dt.start_time
    wk = df.groupby("week").agg(predicted=("p_late", "mean"), actual=("late", "mean"), n=("late", "size")).reset_index()
    bym = df.groupby("shipping_mode").agg(predicted=("p_late", "mean"), actual=("late", "mean"), n=("late", "size")).reset_index()
    bmk = df.groupby("market").agg(predicted=("p_late", "mean"), actual=("late", "mean"), n=("late", "size")).reset_index()
    return clean({"weekly": wk, "by_mode": bym, "by_market": bmk})


@router.get("/shipments/{order_item_id}/explain")
def explain_shipment(order_item_id: int):
    st = get_state()
    if st.delay_predictor is None:
        raise HTTPException(503, "delay model not trained")
    f = _features_cache()
    row = f[f.order_item_id == order_item_id]
    if not len(row):
        raise HTTPException(404, "order item not found")
    pred = st.delay_predictor.predict(row).iloc[0].to_dict()
    return clean({"order_item_id": order_item_id, "prediction": pred, "explanation": st.delay_predictor.explain(row),
                  "actual": {"late": int(row.y_late.iat[0]), "delay_days": int(row.y_delay_days.iat[0])}})


_FEAT = None


def _features_cache():
    global _FEAT
    if _FEAT is None:
        from scrip.config import get_settings
        f = pd.read_parquet(get_settings().processed_dir / "order_features.parquet")
        _FEAT = f[f.split.isin(["test", "shift"])].reset_index(drop=True)
    return _FEAT


@router.post("/shipments/predict")
def predict_order(o: OrderIn):
    """Score a hypothetical order. Rolling lane statistics are taken from the latest known history."""
    st = get_state()
    if st.delay_predictor is None:
        raise HTTPException(503, "delay model not trained")
    f = _features_cache()
    ts = pd.Timestamp(o.order_datetime)
    latest = f.sort_values("order_date")
    row = {**o.model_dump(), "dow": ts.dayofweek, "hour": ts.hour, "month": ts.month, "dom": ts.day,
           "is_weekend": int(ts.dayofweek >= 5), "sales": o.product_price * o.quantity * (1 - o.discount_rate),
           "order_total": o.product_price * o.quantity * (1 - o.discount_rate) * o.order_n_items}
    for name, keys in {"mode": ["shipping_mode"], "region": ["order_region"], "mode_market": ["shipping_mode", "market"],
                       "dept": ["department"]}.items():
        m = latest
        for k in keys:
            m = m[m[k].astype(str) == str(row[k])]
        for sfx in ("late_rate", "mean_delay", "n"):
            row[f"{name}_{sfx}"] = float(m[f"{name}_{sfx}"].iloc[-1]) if len(m) else None
    c = latest[latest.country_iso3.astype(str) == o.country_iso3]
    for k in ("lpi", "pol_stab", "trade_gdp", "inflation", "gdp_growth"):
        row[k] = float(c[k].iloc[-1]) if len(c) and pd.notna(c[k].iloc[-1]) else None
    df = pd.DataFrame([row])
    return clean({"prediction": st.delay_predictor.predict(df).iloc[0].to_dict(),
                  "explanation": st.delay_predictor.explain(df)})


@router.get("/demand/forecast")
def demand_forecast(department: str | None = None):
    with get_engine().connect() as c:
        fc = pd.read_sql("SELECT department, week, actual, q10, q50, q90, split FROM demand_forecast ORDER BY week", c)
    from scrip.config import get_settings
    hist = pd.read_parquet(get_settings().processed_dir / "demand_history.parquet")
    if department:
        fc, hist = fc[fc.department == department], hist[hist.department == department]
    return clean({"departments": sorted(fc.department.unique().tolist()), "forecast": fc,
                  "history": hist.rename(columns={"units": "actual"})})
