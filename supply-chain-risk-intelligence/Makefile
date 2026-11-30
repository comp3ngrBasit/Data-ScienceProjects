.PHONY: up down local test train train-fast ingest seed web
up:         ; docker compose up -d --build
down:       ; docker compose down
local:      ; ./scripts/run_local.sh
test:       ; cd backend && python -m pytest
ingest:     ; cd backend && python -m scrip.pipelines.cli ingest
train:      ; cd backend && python -m scrip.pipelines.cli features && python -m scrip.pipelines.cli train
train-fast: ; cd backend && python -m scrip.pipelines.cli all --offline --fast
seed:       ; cd backend && python -m scrip.pipelines.cli seed
web:        ; cd frontend && npm install && npm run build
