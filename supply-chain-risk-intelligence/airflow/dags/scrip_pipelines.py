"""SCRIP orchestration.

* scrip_live_signals  – every 2h : NOAA alerts + GDELT news -> NLP risk signals -> refresh risk scores
* scrip_reference     – daily    : World Bank indicators, UN Comtrade flows, ports -> refresh risk scores
* scrip_retrain       – weekly   : features -> retrain all models (time-split evaluation) -> publish outputs
Each task shells out to the same CLI used locally, so behaviour is identical in and out of Airflow.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

CLI = "cd /app/backend && python -m scrip.pipelines.cli"
default_args = {"owner": "scrip", "retries": 2, "retry_delay": timedelta(minutes=10), "retry_exponential_backoff": True}

with DAG("scrip_live_signals", start_date=datetime(2026, 1, 1), schedule="0 */2 * * *", catchup=False,
         default_args=default_args, max_active_runs=1, tags=["scrip", "ingestion"]) as live:
    noaa = BashOperator(task_id="noaa_alerts", bash_command=f"{CLI} ingest --source noaa")
    gdelt = BashOperator(task_id="gdelt_news_nlp", bash_command=f"{CLI} ingest --source gdelt")
    rescore = BashOperator(task_id="rescore_network", bash_command=f"{CLI} seed")
    [noaa, gdelt] >> rescore

with DAG("scrip_reference", start_date=datetime(2026, 1, 1), schedule="30 3 * * *", catchup=False,
         default_args=default_args, max_active_runs=1, tags=["scrip", "ingestion"]) as ref:
    wb = BashOperator(task_id="worldbank", bash_command=f"{CLI} ingest --source worldbank")
    ct = BashOperator(task_id="comtrade", bash_command=f"{CLI} ingest --source comtrade")
    ports = BashOperator(task_id="ports", bash_command=f"{CLI} ingest --source ports")
    rescore = BashOperator(task_id="rescore_network", bash_command=f"{CLI} seed")
    [wb, ct, ports] >> rescore

with DAG("scrip_retrain", start_date=datetime(2026, 1, 1), schedule="0 4 * * 0", catchup=False,
         default_args=default_args, max_active_runs=1, tags=["scrip", "ml"]) as retrain:
    data = BashOperator(task_id="dataco", bash_command=f"{CLI} ingest --source dataco")
    feats = BashOperator(task_id="features", bash_command=f"{CLI} features")
    delay = BashOperator(task_id="train_delay", bash_command=f"{CLI} train --only delay")
    demand = BashOperator(task_id="train_demand", bash_command=f"{CLI} train --only demand")
    causal = BashOperator(task_id="causal_analysis", bash_command=f"{CLI} train --only causal")
    gnn = BashOperator(task_id="train_gnn", bash_command=f"{CLI} train --only gnn", execution_timeout=timedelta(hours=2))
    rl = BashOperator(task_id="train_rl", bash_command=f"{CLI} train --only rl", execution_timeout=timedelta(hours=2))
    nlp = BashOperator(task_id="nlp_regression", bash_command=f"{CLI} train --only nlp")
    publish = BashOperator(task_id="publish_outputs", bash_command=f"{CLI} seed")
    data >> feats >> [delay, demand, causal, gnn, nlp]
    demand >> rl
    [delay, demand, causal, gnn, rl, nlp] >> publish
