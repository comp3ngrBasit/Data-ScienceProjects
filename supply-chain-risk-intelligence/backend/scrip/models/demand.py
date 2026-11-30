"""Probabilistic weekly demand forecasting per department (real DataCo demand).

Direct multi-horizon LightGBM quantile models (h = 1..4 weeks) that learn the log-ratio of demand to
its trailing 4-week moving average (residual learning: the model can only add signal on top of the
strongest baseline): for horizon h only lags >= h are
used, so no feature peeks into the forecast window. Compared against seasonal-naive and
4-week moving-average baselines with empirical-residual intervals. Volatility is reported as the
predicted P90-P10 spread relative to P50.
"""
from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from scrip.config import get_settings
from scrip.features.dataco_features import SPLITS, assign_split, weekly_demand
from scrip.models import metrics as M
from scrip.models import tracking

log = logging.getLogger(__name__)
QS = (0.1, 0.5, 0.9)
HORIZONS = (1, 2, 3, 4)
LAGS = (0, 1, 2, 3, 4, 7, 12, 25, 51)  # offsets relative to the forecast origin (t-h)


def make_supervised(w: pd.DataFrame) -> pd.DataFrame:
    """Rows = (department, target week, horizon). Features computed at origin = target - h."""
    rows = []
    for dept, g in w.groupby("department"):
        g = g.sort_values("week").reset_index(drop=True)
        u = g["units"].astype(float)
        logu = np.log1p(u)
        for h in HORIZONS:
            origin = logu.shift(h)  # value observed at origin week
            f = pd.DataFrame({"department": dept, "week": g["week"], "h": h, "y": u, "y_log": logu})
            for lag in LAGS:
                f[f"lag_{lag}"] = logu.shift(h + lag)
            for win in (4, 13):
                f[f"roll_mean_{win}"] = origin.rolling(win).mean()
                f[f"roll_std_{win}"] = origin.rolling(win).std()
            f["price_origin"] = g["avg_price"].shift(h)
            f["woy"] = g["week"].dt.isocalendar().week.astype(int).values
            f["month"] = g["week"].dt.month
            f["seasonal_naive"] = u.shift(52)
            f["ma4"] = u.shift(h).rolling(4).mean()
            rows.append(f)
    d = pd.concat(rows, ignore_index=True)
    d["department"] = d["department"].astype("category")
    d["split"] = assign_split(d["week"])
    return d.dropna(subset=["lag_0", "roll_mean_4", "ma4"])


FEATS = ["department", "h"] + [f"lag_{x}" for x in LAGS] + ["roll_mean_4", "roll_std_4", "roll_mean_13",
                                                            "roll_std_13", "price_origin", "woy", "month"]


def train(orders: pd.DataFrame, seed: int = 42) -> dict:
    s = get_settings()
    w = weekly_demand(orders)
    sup = make_supervised(w)
    tr, va = sup[sup.split == "train"], sup[sup.split == "val"]
    te, sh = sup[sup.split == "test"], sup[sup.split == "shift"]
    version = tracking.version_tag()
    models = {}
    with tracking.run("demand_model", {"horizons": HORIZONS, "quantiles": QS, "n_train": len(tr)}) as rec:
        for q in QS:
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=800, learning_rate=0.03,
                                  num_leaves=15, min_child_samples=10, subsample=0.9, subsample_freq=1,
                                  colsample_bytree=0.9, verbose=-1, random_state=seed)
            m.fit(tr[FEATS], tr["y_log"] - np.log1p(tr["ma4"]), eval_set=[(va[FEATS], va["y_log"] - np.log1p(va["ma4"]))],
                  callbacks=[lgb.early_stopping(80, verbose=False)])
            models[q] = m

        def predict(d):
            base = np.log1p(d["ma4"].values)  # residual learning on top of the 4-week moving average
            P = {q: np.expm1(base + models[q].predict(d[FEATS])).clip(0) for q in QS}
            lo, mid, hi = np.minimum(P[0.1], P[0.5]), P[0.5], np.maximum(P[0.9], P[0.5])  # fix crossing
            return lo, mid, hi

        # empirical residual intervals for baselines, calibrated on val (log-ratio quantiles)
        def baseline(d, col, ref):
            r = np.log1p(ref["y"]) - np.log1p(ref[col])
            lo_q, hi_q = np.nanquantile(r, 0.1), np.nanquantile(r, 0.9)
            mid = d[col].values
            return np.expm1(np.log1p(mid) + lo_q), mid, np.expm1(np.log1p(mid) + hi_q)

        def score(d, lo, mid, hi):
            y = d["y"].values
            ok = ~np.isnan(mid)
            y, lo, mid, hi = y[ok], lo[ok], mid[ok], hi[ok]
            return {"wape": M.wape(y, mid), "pinball_q10": M.pinball(y, lo, 0.1), "pinball_q50": M.pinball(y, mid, 0.5),
                    "pinball_q90": M.pinball(y, hi, 0.9), **{f"interval80_{k}": v for k, v in M.interval(y, lo, hi).items()},
                    "n": int(ok.sum())}

        res = {}
        for name, d in (("test", te), ("shift", sh)):
            res[name] = {"lightgbm_quantile": score(d, *predict(d)),
                         "seasonal_naive": score(d, *baseline(d, "seasonal_naive", va)),
                         "moving_avg_4w": score(d, *baseline(d, "ma4", va))}
            res[name]["lightgbm_by_horizon_wape"] = {
                int(h): M.wape(g["y"], predict(g)[1]) for h, g in d.groupby("h")}
        rec["metrics"] = {"test_wape": res["test"]["lightgbm_quantile"]["wape"],
                          "test_wape_ma4": res["test"]["moving_avg_4w"]["wape"],
                          "test_cov80": res["test"]["lightgbm_quantile"]["interval80_coverage"]}
        path = s.models_dir / "demand_model.joblib"
        joblib.dump({"models": models, "features": FEATS, "version": version}, path)
        # forecasts for dashboard (h=1 one-step-ahead + actuals)
        out = []
        for name, d in (("val", va), ("test", te), ("shift", sh)):
            d1 = d[d.h == 1]
            lo, mid, hi = predict(d1)
            out.append(pd.DataFrame({"department": d1["department"].astype(str).values, "week": d1["week"].values,
                                     "actual": d1["y"].values, "q10": lo, "q50": mid, "q90": hi, "split": name}))
        fc = pd.concat(out)
        fc["model_version"] = version
        fc.to_parquet(s.processed_dir / "demand_forecasts.parquet")
        hist = w[w.week < SPLITS["val"][0]][["department", "week", "units"]]
        hist.to_parquet(s.processed_dir / "demand_history.parquet")
        vol = fc[fc.split == "test"].assign(rel_spread=lambda x: (x.q90 - x.q10) / x.q50.clip(lower=1))
        report = {"version": version, "metrics": res,
                  "volatility_by_department": vol.groupby("department")["rel_spread"].mean().round(3).to_dict()}
        rp = s.reports_dir / "demand_model.json"
        rp.write_text(json.dumps(report, indent=1, default=float))
        rec["artifacts"].append(str(rp))
    tracking.register("demand_model", version, str(path), res, "real",
                      {"dataset": "DataCo weekly units by department"})
    return report
