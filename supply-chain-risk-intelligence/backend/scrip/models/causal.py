"""Causal drivers of late delivery (real DataCo data) via Double/Debiased Machine Learning.

Partially-linear model  Y = theta*D + g(X) + e,  D = m(X) + v, with LightGBM nuisances and K-fold
cross-fitting (Chernozhukov et al. 2018). For each candidate driver D we report theta (effect on
P(late) in percentage points per unit / vs reference), a 95% CI, the naive unadjusted difference
(to show how much confounding changes the picture) and three refutation tests:
  * placebo treatment  – D randomly permuted: estimate must collapse to ~0
  * random common cause – add a random covariate: estimate must not move
  * subset             – re-estimate on a random 70% subsample: estimate must be stable
Assumption (untestable): no unobserved confounding given X. The DAG below lists X per driver.
"""
from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold

from scrip.config import get_settings
from scrip.models import tracking

log = logging.getLogger(__name__)
BASE_X = ["market", "department", "category", "customer_segment", "payment_type", "quantity", "product_price",
          "discount_rate", "order_n_items", "dow", "hour", "month"]
DRIVERS = {
    # name: (treatment builder, subset filter, confounders, description)
    "first_class_vs_standard": (lambda d: (d.shipping_mode == "First Class").astype(float),
                                lambda d: d.shipping_mode.isin(["First Class", "Standard Class"]),
                                BASE_X + ["order_region", "lpi"], "Ship First Class instead of Standard Class"),
    "second_class_vs_standard": (lambda d: (d.shipping_mode == "Second Class").astype(float),
                                 lambda d: d.shipping_mode.isin(["Second Class", "Standard Class"]),
                                 BASE_X + ["order_region", "lpi"], "Ship Second Class instead of Standard Class"),
    "same_day_vs_standard": (lambda d: (d.shipping_mode == "Same Day").astype(float),
                             lambda d: d.shipping_mode.isin(["Same Day", "Standard Class"]),
                             BASE_X + ["order_region", "lpi"], "Ship Same Day instead of Standard Class"),
    "destination_lpi_per_point": (lambda d: d.lpi, lambda d: d.lpi.notna(),
                                  BASE_X + ["shipping_mode", "pol_stab", "gdp_growth"],
                                  "+1 point World Bank LPI at destination country"),
    "destination_political_stability": (lambda d: d.pol_stab, lambda d: d.pol_stab.notna(),
                                        BASE_X + ["shipping_mode", "lpi", "gdp_growth"],
                                        "+1 unit WGI political stability at destination"),
    "weekend_order": (lambda d: d.is_weekend.astype(float), lambda d: d.index == d.index,
                      [c for c in BASE_X if c != "dow"] + ["shipping_mode", "order_region"], "Order placed on a weekend"),
    "large_basket_3plus": (lambda d: (d.order_n_items >= 3).astype(float), lambda d: d.index == d.index,
                           [c for c in BASE_X if c != "order_n_items"] + ["shipping_mode", "order_region"],
                           "Order with 3+ line items"),
    "discount_rate_per_10pp": (lambda d: d.discount_rate * 10, lambda d: d.index == d.index,
                               [c for c in BASE_X if c != "discount_rate"] + ["shipping_mode", "order_region"],
                               "+10 pp item discount"),
}
NUIS = dict(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def _prep(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) in ("category", "str", "string"):
            X[c] = X[c].astype("category")
    return X


def dml_plr(y: np.ndarray, d: np.ndarray, X: pd.DataFrame, k: int = 3, seed: int = 0) -> dict:
    X = _prep(X)
    binary = set(np.unique(d)) <= {0.0, 1.0}
    yr, dr = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        my = lgb.LGBMRegressor(**NUIS, random_state=seed).fit(X.iloc[tr], y[tr])
        md = (lgb.LGBMClassifier(**NUIS, random_state=seed).fit(X.iloc[tr], d[tr]) if binary
              else lgb.LGBMRegressor(**NUIS, random_state=seed).fit(X.iloc[tr], d[tr]))
        yr[te] = y[te] - my.predict(X.iloc[te])
        dhat = md.predict_proba(X.iloc[te])[:, 1] if binary else md.predict(X.iloc[te])
        if binary:
            dhat = np.clip(dhat, 0.01, 0.99)  # overlap trimming
        dr[te] = d[te] - dhat
    theta = float((dr * yr).sum() / (dr ** 2).sum())
    psi = (yr - theta * dr) * dr
    se = float(np.sqrt(np.mean(psi ** 2) / np.mean(dr ** 2) ** 2 / len(y)))
    return {"theta": theta, "se": se, "ci95": [theta - 1.96 * se, theta + 1.96 * se],
            "p_value": float(2 * (1 - norm.cdf(abs(theta / se)))) if se > 0 else 0.0,
            "residual_treatment_var": float(np.var(dr))}


def analyse(feat: pd.DataFrame, sample: int = 60_000, seed: int = 42) -> dict:
    s = get_settings()
    rng = np.random.default_rng(seed)
    base = feat[feat.shipped & feat.split.isin(["train", "val", "test"])]
    base = base.sample(min(sample, len(base)), random_state=seed).reset_index(drop=True)
    results = {}
    for name, (tfn, filt, conf, desc) in DRIVERS.items():
        d0 = base[filt(base)].reset_index(drop=True)
        D = tfn(d0).astype(float).values
        Y = d0["y_late"].astype(float).values
        X = d0[conf]
        est = dml_plr(Y, D, X, seed=seed)
        if set(np.unique(D)) <= {0.0, 1.0}:
            naive = float(Y[D == 1].mean() - Y[D == 0].mean())
        else:
            naive = float(np.polyfit(D, Y, 1)[0])
        placebo = dml_plr(Y, rng.permutation(D), X, seed=seed + 1)
        Xr = X.assign(_random=rng.standard_normal(len(X)))
        rcc = dml_plr(Y, D, Xr, seed=seed + 2)
        sub = rng.random(len(Y)) < 0.7
        subset = dml_plr(Y[sub], D[sub], X[sub].reset_index(drop=True), seed=seed + 3)
        tol = max(2 * est["se"], 0.1 * abs(est["theta"]))
        refute = {"placebo_theta": placebo["theta"], "placebo_passes": abs(placebo["theta"]) < 2.58 * placebo["se"] + 1e-3,
                  "random_common_cause_theta": rcc["theta"], "rcc_passes": abs(rcc["theta"] - est["theta"]) < tol,
                  "subset_theta": subset["theta"], "subset_passes": abs(subset["theta"] - est["theta"]) < 2.5 * subset["se"] + tol}
        sig = est["p_value"] < 0.01 and all(refute[k] for k in ("placebo_passes", "rcc_passes", "subset_passes"))
        results[name] = {"description": desc, "n": int(len(Y)), "confounders": conf, "estimate": est,
                         "naive_difference": naive, "refutation": refute,
                         "verdict": ("robust causal driver" if sig and abs(est["theta"]) >= 0.01 else
                                     "no material causal effect" if abs(est["theta"]) < 0.01 or est["p_value"] >= 0.01
                                     else "estimate not robust")}
        log.info("%s theta=%.4f (naive %.4f) %s", name, est["theta"], naive, results[name]["verdict"])
    rep = {"method": "DML partially linear model, LightGBM nuisances, 3-fold cross-fitting",
           "outcome": "late delivery (0/1) -> theta in probability units",
           "sample": int(len(base)), "drivers": results}
    (s.reports_dir / "causal_drivers.json").write_text(json.dumps(rep, indent=1, default=float))
    with tracking.run("causal_dml", {"sample": len(base)}) as rec:
        rec["metrics"] = {k: v["estimate"]["theta"] for k, v in results.items()}
    tracking.register("causal_dml", tracking.version_tag(), "reports/causal_drivers.json",
                      {k: v["estimate"] for k, v in results.items()}, "real")
    return rep
