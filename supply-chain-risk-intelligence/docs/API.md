# API

Interactive OpenAPI documentation is served by the running app at **`/docs`** (Swagger UI) and
**`/redoc`**; the machine-readable spec is at `/openapi.json` (a snapshot is in `docs/openapi.json`).

Examples:
```bash
curl localhost:8000/api/overview
curl -X POST localhost:8000/api/simulate/compare -H 'content-type: application/json' \
  -d '{"scenario":{"name":"Red Sea closure","chokepoint_prob":{"Suez Canal / Red Sea":1}},"n":10000}'
curl -X POST localhost:8000/api/shipments/predict -H 'content-type: application/json' \
  -d '{"shipping_mode":"First Class","market":"Europe","order_region":"Western Europe","country_iso3":"DEU","department":"Golf","category":"Golf Gloves","scheduled_days":1}'
curl -X POST localhost:8000/api/nlp/extract -H 'content-type: application/json' -d '{"texts":["Port strike halts Busan terminals"]}'
curl -X POST localhost:8000/api/reports/executive -H 'content-type: application/json' -d '{"use_llm":true}'
```
Errors: validation → 422 with field details; unknown resources → 404; untrained model → 503;
unexpected errors → 500 with `{"error","detail","path"}`.
