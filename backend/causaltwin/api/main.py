"""CausalTwin API. Run: uvicorn causaltwin.api.main:app --app-dir backend --port 8000  (docs at /docs)."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .routers import causal, evaluation, intervention, scenarios, simulator
from .state import STORE, BadRequest, NotFound

load_dotenv()
logging.basicConfig(level=os.environ.get("CAUSALTWIN_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("causaltwin.api")
STARTED = time.time()

app = FastAPI(
    title="CausalTwin API",
    version="0.1.0",
    description="Causal digital twin: discovers why a (simulated) cooling system fails, simulates interventions, "
                "and recommends the cheapest action that keeps failure risk under a target. All data are SIMULATED.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("CAUSALTWIN_CORS_ORIGINS", "http://localhost:5173").split(",")],
    allow_methods=["*"], allow_headers=["*"],
)


@app.exception_handler(NotFound)
async def _not_found(_: Request, exc: NotFound):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(BadRequest)
async def _bad_request(_: Request, exc: BadRequest):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def _value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/api/health", tags=["health"])
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - STARTED, 1), "datasets": len(STORE.list()),
            "data_origin": "SIMULATED"}


for r in (simulator.router, causal.router, intervention.router, scenarios.router, evaluation.router):
    app.include_router(r)

# Serve the built dashboard from the same origin when it exists (Docker image). Must come after the API routes.
_static = Path(os.environ.get("CAUSALTWIN_STATIC_DIR", Path(__file__).resolve().parents[3] / "frontend" / "dist"))
if (_static / "index.html").exists():
    app.mount("/", StaticFiles(directory=_static, html=True), name="dashboard")
    log.info("Serving dashboard from %s", _static)
