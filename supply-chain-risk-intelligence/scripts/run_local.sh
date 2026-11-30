#!/usr/bin/env bash
# SCRIP local runner (macOS/Linux). LIVE=1 to pull live APIs, RETRAIN=1 to retrain all models, PORT=8000.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  $PY -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu || .venv/bin/pip install torch==2.15.0
  .venv/bin/pip install -r backend/requirements.txt
fi
export PYTHONPATH="$ROOT/backend"; cd backend
CLI="../.venv/bin/python -m scrip.pipelines.cli"
if [ ! -f "$ROOT/data/scrip.db" ] || [ "${RETRAIN:-0}" = 1 ]; then
  $CLI ingest --offline
  if [ "${RETRAIN:-0}" = 1 ]; then $CLI features; $CLI train; fi
  $CLI seed
fi
if [ "${LIVE:-0}" = 1 ]; then for s in worldbank noaa gdelt comtrade; do $CLI ingest --source $s || true; done; $CLI seed; fi
echo "SCRIP running at http://localhost:${PORT:-8000}  (API docs: /docs)"
exec ../.venv/bin/python -m uvicorn scrip.api.main:app --host 127.0.0.1 --port "${PORT:-8000}"
