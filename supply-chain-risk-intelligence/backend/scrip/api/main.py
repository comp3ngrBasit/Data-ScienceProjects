"""FastAPI application. OpenAPI docs at /docs (Swagger) and /redoc."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from scrip import __version__
from scrip.api.routers import intel, models, operations, risk, simulation
from scrip.config import ROOT, get_settings
from scrip.db.session import init_db, is_postgis

log = logging.getLogger("scrip.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(lifespan=lifespan, title="SCRIP – Supply Chain Risk Intelligence Platform", version=__version__,
              description="Predicts supply-chain disruptions, quantifies financial exposure and recommends mitigations. "
                          "Every response that involves the enterprise network is based on a SYNTHETIC network anchored "
                          "on real data; see /api/data/provenance.")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().api_cors_origins.split(","), allow_methods=["*"],
                   allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.time()
    resp = await call_next(request)
    resp.headers["X-Response-Time-ms"] = f"{(time.time() - t) * 1000:.1f}"
    return resp


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"error": type(exc).__name__, "detail": str(exc)[:500],
                                                  "path": request.url.path})


@app.get("/api/health", tags=["ops"])
def health():
    from scrip.models import tracking
    s = get_settings()
    return {"status": "ok", "version": __version__, "database": "postgis" if is_postgis() else "sqlite",
            "redis": bool(s.redis_url), "models": sorted(tracking.load_registry()),
            "llm_enabled": bool(s.anthropic_api_key)}


for r in (risk.router, operations.router, simulation.router, intel.router, models.router):
    app.include_router(r)

# Serve the built React dashboard (frontend/dist) from the same origin when present.
DIST = Path(ROOT) / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
