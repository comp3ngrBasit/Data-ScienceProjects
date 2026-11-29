"""Build the interactive Delivery Performance dashboard (dashboard/index.html).

Reads data/DataCoSupplyChainDataset.csv.gz, aggregates it into a compact cube,
trains the class-weighted Random Forest from the notebook for the model panel,
and embeds everything into a single self-contained HTML file.

Usage:  python dashboard/build_dashboard.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "DataCoSupplyChainDataset.csv.gz"
DIMS = ["Market", "Order Region", "Shipping Mode", "Customer Segment", "Department Name", "ym"]
DELAY_BINS = list(range(-2, 5))  # -2 .. 4 days vs schedule


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, encoding="latin-1")
    df = df[df["Delivery Status"] != "Shipping canceled"].copy()  # same scope as the notebook (172,765 rows)
    od = pd.to_datetime(df["order date (DateOrders)"])
    sd = pd.to_datetime(df["shipping date (DateOrders)"])
    df["delay"] = (sd - od).dt.days - df["Days for shipment (scheduled)"]
    df["late"] = (df["delay"] > 0).astype(int)
    df["ym"] = od.dt.strftime("%Y-%m")
    df["order_month"] = od.dt.month
    df["order_hour"] = od.dt.hour
    return df


def cube(df: pd.DataFrame):
    dims = {d: sorted(df[d].astype(str).unique().tolist()) for d in DIMS}
    idx = {d: {v: i for i, v in enumerate(vals)} for d, vals in dims.items()}
    df = df.copy()
    df["dbin"] = df["delay"].clip(DELAY_BINS[0], DELAY_BINS[-1]) - DELAY_BINS[0]
    g = df.groupby(DIMS)
    agg = g.agg(n=("late", "size"), late=("late", "sum"), dsum=("delay", "sum"),
                profit=("Order Profit Per Order", "sum"), sales=("Sales", "sum"),
                loss=("Order Profit Per Order", lambda s: int((s < 0).sum())))
    hist = df.groupby(DIMS + ["dbin"]).size().unstack(fill_value=0).reindex(columns=range(len(DELAY_BINS)), fill_value=0)
    agg = agg.join(hist)
    rows = []
    for key, r in agg.iterrows():
        rows.append([idx[d][str(k)] for d, k in zip(DIMS, key)] +
                    [int(r.n), int(r.late), int(r.dsum), round(float(r.profit), 1), round(float(r.sales), 1), int(r.loss)] +
                    [int(r[b]) for b in range(len(DELAY_BINS))])
    return dims, rows


def model(df: pd.DataFrame):
    feats = ["Type", "Days for shipment (scheduled)", "Category Name", "Customer Segment",
             "Department Name", "Order Region", "Shipping Mode", "order_month", "order_hour"]
    X, y = df[feats].copy(), df["Late_delivery_risk"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cats = [c for c in Xtr.columns if not pd.api.types.is_numeric_dtype(Xtr[c])]
    for c in cats:  # frequency encoding, as in the notebook
        f = Xtr[c].value_counts(normalize=True)
        Xtr[c] = Xtr[c].map(f)
        Xte[c] = Xte[c].map(f).fillna(0)
    out = {}
    for name, drop in [("All features", []), ("Without shipping mode & schedule", ["Days for shipment (scheduled)", "Shipping Mode"])]:
        rf = RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=42, n_jobs=-1, min_samples_leaf=2)
        a, b = Xtr.drop(columns=drop), Xte.drop(columns=drop)
        rf.fit(a, ytr)
        p = rf.predict(b)
        imp = sorted(zip(a.columns, rf.feature_importances_), key=lambda t: -t[1])
        out[name] = {"accuracy": accuracy_score(yte, p), "precision": precision_score(yte, p),
                     "recall": recall_score(yte, p), "f1": f1_score(yte, p),
                     "importance": [[k, round(float(v), 4)] for k, v in imp]}
    return out


def main():
    df = load()
    dims, rows = cube(df)
    payload = {"dims": dims, "dimNames": DIMS, "delayBins": DELAY_BINS, "rows": rows,
               "models": model(df), "range": [df["ym"].min(), df["ym"].max()], "total": int(len(df))}
    html = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    (ROOT / "dashboard" / "index.html").write_text(html, encoding="utf-8")
    print(f"dashboard/index.html: {len(rows):,} cube rows from {len(df):,} order lines")
    for k, m in payload["models"].items():
        print(f"  {k}: acc={m['accuracy']:.3f} precision={m['precision']:.3f} recall={m['recall']:.3f} f1={m['f1']:.3f}")


if __name__ == "__main__":
    main()
