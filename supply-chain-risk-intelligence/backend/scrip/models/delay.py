"""Shipment delay forecasting on real DataCo order lines.

* P(late): LightGBM (primary) vs XGBoost vs a historical-rate baseline, isotonic-calibrated on the
  validation window, evaluated once on the untouched test window and on the regime-shift window.
* Delay distribution: LightGBM quantile regressors (P10/P50/P90) of (real - scheduled) days vs
  per-shipping-mode empirical quantiles.
* Explainability: SHAP TreeExplainer (global importance + per-order contributions).
"""
from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from scrip.config import get_settings
from scrip.features.dataco_features import feature_columns
from scrip.models import metrics as M
from scrip.models import tracking

log = logging.getLogger(__name__)
QUANTILES = (0.1, 0.5, 0.9)
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def _dist_quantiles(P: np.ndarray, support: np.ndarray) -> dict:
    cdf = np.cumsum(P, axis=1)
    return {f"delay_q{int(q*100)}": support[np.argmax(cdf >= q - 1e-9, axis=1)].astype(float) for q in QUANTILES}


def _dist_metrics(y: np.ndarray, P: np.ndarray, support: np.ndarray) -> dict:
    idx = np.searchsorted(support, np.clip(y, support[0], support[-1]))
    onehot_cdf = (np.arange(len(support))[None, :] >= idx[:, None]).astype(float)
    rps = float(np.mean(np.sum((np.cumsum(P, 1) - onehot_cdf) ** 2, axis=1) / (len(support) - 1)))
    q = _dist_quantiles(P, support)
    return {"rps": rps, "log_loss": float(-np.mean(np.log(np.clip(P[np.arange(len(y)), idx], 1e-9, 1)))),
            **{f"pinball_q{int(t*100)}": M.pinball(y, q[f"delay_q{int(t*100)}"], t) for t in QUANTILES},
            "interval_80": M.interval(y, q["delay_q10"], q["delay_q90"]),
            "mae_p50": float(np.mean(np.abs(y - q["delay_q50"]))),
            "p_late_from_dist_auc": float(roc_auc_score((y > 0).astype(int), P[:, support > 0].sum(1)))}


def _xy(df: pd.DataFrame):
    d = df[df["shipped"]]
    return d, d[feature_columns()], d["y_late"].values, d["y_delay_days"].values


def train(feat: pd.DataFrame, seed: int = 42) -> dict:
    s = get_settings()
    cols = feature_columns()
    tr, Xtr, ytr, dtr = _xy(feat[feat.split == "train"])
    va, Xva, yva, dva = _xy(feat[feat.split == "val"])
    te, Xte, yte, dte = _xy(feat[feat.split == "test"])
    sh, Xsh, ysh, dsh = _xy(feat[feat.split == "shift"])
    version = tracking.version_tag()
    params = {**LGB_PARAMS, "seed": seed, "features": len(cols), "n_train": len(tr), "n_val": len(va),
              "n_test": len(te)}
    with tracking.run("delay_model", params) as rec:
        # ---- baseline: trailing 90-day late rate of the shipping mode (already a feature, point-in-time)
        base = {k: M.classification(y, x["mode_late_rate"].fillna(ytr.mean()))
                for k, y, x in (("val", yva, Xva), ("test", yte, Xte), ("shift", ysh, Xsh))}
        # ---- LightGBM (early stopping on val log-loss)
        clf = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed)
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        raw_va = clf.predict_proba(Xva)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw_va, yva)
        cal = lambda X: iso.predict(clf.predict_proba(X)[:, 1])  # noqa: E731
        p_te, p_sh = cal(Xte), cal(Xsh)
        lgbm = {"val_uncalibrated": M.classification(yva, raw_va), "test": M.classification(yte, p_te),
                "shift": M.classification(ysh, p_sh)}
        lgbm["test"]["roc_auc_95ci"] = M.bootstrap_ci(roc_auc_score, yte, p_te, n=200)
        base["test"]["roc_auc_95ci"] = M.bootstrap_ci(
            roc_auc_score, yte, Xte["mode_late_rate"].fillna(ytr.mean()).values, n=200)
        # ---- XGBoost comparison (native categorical support)
        xclf = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=7, subsample=0.8,
                                 colsample_bytree=0.8, enable_categorical=True, tree_method="hist",
                                 early_stopping_rounds=50, eval_metric="logloss", random_state=seed)
        xclf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        xiso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(
            xclf.predict_proba(Xva)[:, 1], yva)
        xgbm = {"test": M.classification(yte, xiso.predict(xclf.predict_proba(Xte)[:, 1])),
                "shift": M.classification(ysh, xiso.predict(xclf.predict_proba(Xsh)[:, 1]))}

        # ---- delay distribution: delays are integer days in a small support -> multiclass model gives a
        #      full predictive distribution (exact discrete quantiles), scored with the ranked probability score
        support = np.sort(np.unique(dtr))
        to_cls = {v: i for i, v in enumerate(support)}
        dclf = lgb.LGBMClassifier(objective="multiclass", **{**LGB_PARAMS, "n_estimators": 400}, random_state=seed)
        dclf.fit(Xtr, np.vectorize(to_cls.get)(dtr), eval_set=[(Xva, np.vectorize(lambda v: to_cls.get(v, 0))(dva))],
                 callbacks=[lgb.early_stopping(50, verbose=False)])
        P_te, P_sh = dclf.predict_proba(Xte), dclf.predict_proba(Xsh)
        emp = (tr.assign(c=np.vectorize(to_cls.get)(dtr)).groupby("shipping_mode", observed=True)["c"]
               .value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(len(support)), fill_value=0))
        P_base = emp.loc[te["shipping_mode"].astype(str)].values
        qres = {"support_days": support.tolist(),
                "test": _dist_metrics(dte, P_te, support), "shift": _dist_metrics(dsh, P_sh, support),
                "baseline_mode_empirical_test": _dist_metrics(dte, P_base, support)}
        qmodels = {"dist": dclf, "support": support}
        # ---- SHAP on a test sample
        sample = Xte.sample(min(3000, len(Xte)), random_state=seed)
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(sample)
        sv = sv[1] if isinstance(sv, list) else sv
        imp = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
        gain = pd.Series(clf.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
        shap_dep = {}
        for f in imp.index[:6]:
            vals = sample[f]
            shap_dep[f] = {"x": [str(v) if not isinstance(v, (int, float, np.number)) else float(v)
                                 for v in vals.iloc[:800]],
                           "shap": [float(v) for v in sv[:800, cols.index(f)]]}

        metrics = {"lightgbm": lgbm, "xgboost": xgbm, "baseline_mode_rate": base, "delay_quantiles": qres,
                   "best_iteration": int(clf.best_iteration_ or LGB_PARAMS["n_estimators"])}
        rec["metrics"] = {"test_auc": lgbm["test"]["roc_auc"], "test_brier": lgbm["test"]["brier"],
                          "test_ece": lgbm["test"]["ece"], "baseline_test_auc": base["test"]["roc_auc"],
                          "xgb_test_auc": xgbm["test"]["roc_auc"],
                          "delay_rps": qres["test"]["rps"], "delay_rps_baseline": qres["baseline_mode_empirical_test"]["rps"]}
        bundle = {"clf": clf, "iso": iso, "qmodels": qmodels, "features": cols, "version": version,
                  "categories": {c: list(Xtr[c].cat.categories) for c in Xtr.select_dtypes("category")}}
        path = s.models_dir / "delay_model.joblib"
        joblib.dump(bundle, path)
        report = {"version": version, "metrics": metrics,
                  "reliability_test": M.reliability(yte, p_te),
                  "shap_importance": imp.round(5).to_dict(), "gain_importance": (gain / gain.sum()).round(5).to_dict(),
                  "shap_dependence": shap_dep, "splits": {k: int(v) for k, v in feat.split.value_counts().items()}}
        rp = s.reports_dir / "delay_model.json"
        rp.write_text(json.dumps(report, default=float, indent=1))
        rec["artifacts"] += [str(rp)]
    tracking.register("delay_model", version, str(path), metrics, "real",
                      {"dataset": "DataCo SMART Supply Chain (Kaggle)", "target": "Late_delivery_risk & delay days"})
    # predictions for dashboard: all shipped test+shift orders
    preds = pd.concat([te, sh])
    Xp = preds[cols]
    out = pd.DataFrame({"order_item_id": preds["order_item_id"].values, "p_late": cal(Xp),
                        **_dist_quantiles(dclf.predict_proba(Xp), support)})
    out["model_version"] = version
    out.to_parquet(s.processed_dir / "shipment_predictions.parquet")
    log.info("delay model %s: test AUC %.3f (baseline %.3f)", version, lgbm["test"]["roc_auc"],
             base["test"]["roc_auc"])
    return report


class DelayPredictor:
    """Inference wrapper used by the API."""

    def __init__(self):
        self.b = joblib.load(get_settings().models_dir / "delay_model.joblib")
        self.explainer = shap.TreeExplainer(self.b["clf"])

    def _frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows.reindex(columns=self.b["features"]).copy()
        for c, cats in self.b["categories"].items():
            X[c] = pd.Categorical(X[c].astype(object), categories=cats)
        for c in X.columns:
            if c not in self.b["categories"]:
                X[c] = pd.to_numeric(X[c], errors="coerce")
        return X

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = self._frame(rows)
        p = self.b["iso"].predict(self.b["clf"].predict_proba(X)[:, 1])
        out = pd.DataFrame({"p_late": p})
        P = self.b["qmodels"]["dist"].predict_proba(X)
        for k, v in _dist_quantiles(P, self.b["qmodels"]["support"]).items():
            out[k] = v
        out["delay_dist"] = [dict(zip(map(int, self.b["qmodels"]["support"]), map(float, r))) for r in P]
        return out

    def explain(self, row: pd.DataFrame, top: int = 10) -> list[dict]:
        X = self._frame(row)
        sv = self.explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        contrib = sorted(zip(self.b["features"], sv[0], X.iloc[0].tolist()), key=lambda t: -abs(t[1]))[:top]
        return [{"feature": f, "shap": float(v), "value": (None if pd.isna(x) else (x if isinstance(x, str) else float(x)))}
                for f, v, x in contrib]
