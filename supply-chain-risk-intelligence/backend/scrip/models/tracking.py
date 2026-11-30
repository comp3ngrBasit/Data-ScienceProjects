"""Experiment tracking: MLflow when available, plus a JSON model registry on disk that the API reads."""
from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scrip.config import get_settings

log = logging.getLogger(__name__)


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).parent).decode().strip()
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def run(name: str, params: dict[str, Any]):
    """Yields a dict; whatever metrics/artifacts are put into it get logged to MLflow."""
    s = get_settings()
    record: dict[str, Any] = {"metrics": {}, "artifacts": []}
    mlf = None
    try:
        import mlflow
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        if mlflow.get_experiment_by_name("scrip") is None:
            mlflow.create_experiment("scrip", artifact_location=s.mlflow_artifact_root)
        mlflow.set_experiment("scrip")
        mlf = mlflow.start_run(run_name=name)
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        mlflow.set_tags({"python": platform.python_version(), "git_sha": _git_sha() or "n/a"})
    except Exception as e:  # noqa: BLE001
        log.info("MLflow unavailable (%s); using local registry only", e)
        mlf = None
    try:
        yield record
    finally:
        if mlf is not None:
            import mlflow
            flat = {k: float(v) for k, v in _flatten(record["metrics"]).items() if isinstance(v, (int, float))}
            if flat:
                mlflow.log_metrics(flat)
            for a in record["artifacts"]:
                if Path(a).exists():
                    mlflow.log_artifact(str(a))
            record["mlflow_run_id"] = mlf.info.run_id
            mlflow.end_run()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key.replace(" ", "_")] = v
    return out


def register(name: str, version: str, path: str, metrics: dict, data_kind: str, extra: dict | None = None) -> dict:
    s = get_settings()
    reg_path = s.models_dir / "registry.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    entry = {"name": name, "version": version, "path": path, "metrics": metrics, "data_kind": data_kind,
             "registered_at": datetime.now(timezone.utc).isoformat(), **(extra or {})}
    reg[name] = entry
    reg_path.write_text(json.dumps(reg, indent=2, default=str))
    return entry


def load_registry() -> dict:
    p = get_settings().models_dir / "registry.json"
    return json.loads(p.read_text()) if p.exists() else {}


def version_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
