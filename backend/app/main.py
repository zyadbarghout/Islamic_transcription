import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .live_service import live_runtime
from .media_sources import media_sources
from .v2 import router as live_v2_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await live_runtime.reconcile_pipeline_state()
    yield
    await live_runtime.shutdown()
    await media_sources.aclose()


app = FastAPI(
    title="Bayān",
    version="2.0.0",
    description="Live transcription, translation, review and broadcast for Arabic sermons.",
    lifespan=lifespan,
)
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)
app.include_router(live_v2_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "iltp-edge-v2"}


FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend-live" / "dist"


@app.get("/")
@app.get("/overlay")
@app.get("/audience")
def frontend() -> FileResponse:
    index = FRONTEND_ROOT / "index.html"
    if not index.exists():
        raise HTTPException(503, "The studio is not built yet. Run: make build-ui")
    return FileResponse(index)


if FRONTEND_ROOT.exists():
    app.mount("/live-assets", StaticFiles(directory=FRONTEND_ROOT), name="live-assets")
