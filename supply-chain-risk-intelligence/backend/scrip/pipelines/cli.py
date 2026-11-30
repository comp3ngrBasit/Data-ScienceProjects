"""Command-line entry point.

    python -m scrip.pipelines.cli init-db
    python -m scrip.pipelines.cli ingest [--offline] [--source worldbank|ports|dataco|noaa|gdelt|comtrade]
    python -m scrip.pipelines.cli features
    python -m scrip.pipelines.cli train [--only delay,demand,causal,gnn,rl,nlp] [--fast]
    python -m scrip.pipelines.cli seed
    python -m scrip.pipelines.cli all [--offline] [--fast]
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import pandas as pd

from scrip.config import get_settings

log = logging.getLogger("scrip")


def features() -> pd.DataFrame:
    from scrip.features.dataco_features import build_order_features
    from scrip.ingestion import dataco
    t = time.time()
    f = build_order_features(dataco.load_clean())
    f.to_parquet(get_settings().processed_dir / "order_features.parquet")
    log.info("features: %d rows in %.0fs", len(f), time.time() - t)
    return f


def train(only: set[str] | None, fast: bool) -> dict:
    from scrip.ingestion import dataco, worldbank as wb
    s = get_settings()
    want = (lambda k: only is None or k in only)
    fp = s.processed_dir / "order_features.parquet"
    feat = pd.read_parquet(fp) if fp.exists() else features()
    out = {}
    if want("delay"):
        from scrip.models import delay
        out["delay"] = delay.train(feat)["metrics"]["lightgbm"]["test"]
    if want("demand"):
        from scrip.models import demand
        out["demand"] = demand.train(dataco.load_clean())["metrics"]["test"]["lightgbm_quantile"]
    if want("nlp"):
        from scrip.models import nlp_risk
        r = nlp_risk.evaluate()
        (s.reports_dir / "nlp_extractor.json").write_text(json.dumps(r, indent=1))
        out["nlp"] = {k: r[k] for k in ("category_micro_f1", "country_attribution_accuracy")}
    if want("causal"):
        from scrip.models import causal
        out["causal"] = {k: v["verdict"] for k, v in causal.analyse(feat, sample=20_000 if fast else 40_000)["drivers"].items()}
    if want("gnn"):
        from scrip.models import gnn
        from scrip.services import risk
        cr = risk.country_risk(risk.latest_indicators())
        ci = dict(zip(cr.iso3, cr.index01.fillna(cr.index01.median())))
        meta = wb.load_country_metadata()
        kw = dict(n_train=40, n_val=10, n_test=10, epochs=40) if fast else {}
        out["gnn_surrogate"] = gnn.train_surrogate(ci, dict(zip(meta.iso3, meta.region)), **kw)["metrics"]["test"]["all"]
        out["gnn_lane_real"] = gnn.train_lane_gnn(feat)["wmae"]
    if want("rl"):
        from scrip.models import rl
        out["rl"] = rl.train(timesteps=60_000 if fast else 400_000, n_eval=100 if fast else 300)["policies"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scrip")
    ap.add_argument("cmd", choices=["init-db", "ingest", "features", "train", "seed", "all"])
    ap.add_argument("--offline", action="store_true", help="use shipped snapshots only, skip live APIs")
    ap.add_argument("--source", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--fast", action="store_true", help="smaller training budgets (CI / smoke tests)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from scrip.db.session import init_db
    from scrip.pipelines import ingest, seed
    init_db()
    if a.cmd == "init-db":
        return
    if a.cmd in ("ingest", "all"):
        if a.source:
            fn = getattr(ingest, a.source)
            print(json.dumps(fn() if a.source not in ("worldbank",) else fn(prefer_api=not a.offline), default=str))
        else:
            print(json.dumps(ingest.all_sources(live=not a.offline), indent=1, default=str))
    if a.cmd in ("features", "all"):
        features()
    if a.cmd in ("train", "all"):
        print(json.dumps(train(set(a.only.split(",")) if a.only else None, a.fast), indent=1, default=str))
    if a.cmd in ("seed", "all"):
        print(json.dumps({**seed.network_and_risk(), **seed.model_outputs()}, indent=1, default=str))


if __name__ == "__main__":
    main()
