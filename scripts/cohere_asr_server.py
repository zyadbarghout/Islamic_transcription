#!/usr/bin/env python3
"""Loopback-only server for Cohere Transcribe Arabic (MLX on a Mac, CUDA elsewhere).

The service accepts only in-memory 16 kHz PCM WAV uploads and never writes
audio to disk. It intentionally exposes the small OpenAI-compatible subset
used by the venue-edge API.
"""

from __future__ import annotations

import asyncio
import io
import os
import resource
import sys
import threading
import time
import wave
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from starlette.formparsers import MultiPartParser
from starlette.responses import JSONResponse
from scripts.cohere_verification import transcribe_with_evidence

# MLX on Apple silicon; transformers on CUDA everywhere else (the Windows PC
# runs this under WSL2). Both expose the same model methods to the verifier.
BACKEND = os.getenv("COHERE_ASR_BACKEND") or ("mlx" if sys.platform == "darwin" else "cuda")
if BACKEND == "mlx":
    from mlx_audio.stt import load
else:
    from scripts.cohere_cuda_runtime import load
PROVIDER = "cohere-arabic-mlx" if BACKEND == "mlx" else "cohere-arabic-cuda"


MODEL_ID = os.getenv(
    "COHERE_ASR_MODEL",
    "CohereLabs/cohere-transcribe-arabic-07-2026",
)
# On a Mac the 2B model held 3.9 GB of unified memory in bf16. Quantized to 8
# bits while loading lazily it holds 2.3 GB (peak 2.5 GB, never the bf16 4.2
# GB), at the same speed; on 18 dev clips only punctuation and one vowel mark
# changed. COHERE_ASR_BITS=16 keeps bf16.
MLX_BITS = int(os.getenv("COHERE_ASR_BITS", "8"))
model: Any = None
# The default multipart parser spills files over 1 MiB to disk. A 90-second
# PCM verification interval is larger than that. Bound admission below the
# in-memory spool threshold before FastAPI parses any upload.
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MultiPartParser.spool_max_size = MAX_REQUEST_BYTES + 1024
inference_lock = asyncio.Lock()
last_profile: dict[str, float] | None = None
HARD_TIMEOUT_SECONDS = max(
    8.0,
    float(os.getenv("COHERE_ASR_HARD_TIMEOUT_SECONDS", "15")),
)


def peak_rss_gb() -> float:
    # macOS reports ru_maxrss in bytes, Linux in kilobytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**3 if sys.platform == "darwin" else peak / 1024**2


def gpu_active_gb() -> float | None:
    if BACKEND != "mlx":
        return None
    import mlx.core as mx

    return round(mx.get_active_memory() / 1024**3, 2)


def decode_pcm_wav(payload: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(payload), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getframerate() != 16_000
        ):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, sample_rate


def warm_up(loaded: Any) -> None:
    """Run one decode before the server accepts requests (MLX compile, CUDA kernels).

    The first real decode after a load took ~6 s (RTF 0.46) instead of ~0.5 s.
    In a live session that cold decode missed the comparison window and could
    exceed the hard watchdog, which exits the process and leaves verification
    unavailable while launchd reloads the model.
    """

    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(3 * 16_000) * 0.003).astype(np.float32)
    started = time.perf_counter()
    try:
        transcribe_with_evidence(loaded, audio, language="ar", sample_rate=16_000)
    except Exception as exc:  # warm-up must never prevent the service starting
        print(f"Cohere warm-up decode failed: {exc!r}", flush=True)
        return
    finally:
        audio.fill(0)
    print(f"Cohere warm-up decode took {time.perf_counter() - started:.2f}s", flush=True)


def load_model() -> Any:
    if BACKEND != "mlx" or MLX_BITS >= 16:
        return load(MODEL_ID)
    import mlx.core as mx
    import mlx.nn as nn

    loaded = load(MODEL_ID, lazy=True)
    nn.quantize(loaded, group_size=64, bits=MLX_BITS)
    mx.eval(loaded.parameters())
    mx.clear_cache()
    return loaded


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model
    loaded = load_model()
    warm_up(loaded)
    model = loaded
    yield
    model = None


app = FastAPI(
    title="Bayān local Cohere Arabic sidecar",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.middleware("http")
async def bounded_audio_upload(request: Request, call_next):
    if request.method == "POST":
        try:
            length = int(request.headers.get("content-length", "-1"))
        except ValueError:
            length = -1
        if length < 0 or request.headers.get("transfer-encoding"):
            return JSONResponse({"detail": "A bounded Content-Length is required"}, status_code=411)
        if length > MAX_REQUEST_BYTES:
            return JSONResponse({"detail": "Verification audio exceeds the RAM limit"}, status_code=413)
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ready": model is not None,
        "provider": PROVIDER,
        "model": MODEL_ID,
        "peak_rss_gb": peak_rss_gb(),
        # RSS leaves out the model's GPU memory on a Mac.
        "gpu_active_gb": gpu_active_gb(),
        "last_profile": last_profile,
    }


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model_name: str = Form(alias="model"),
    language: str = Form("ar"),
    response_format: str = Form("json"),
    baseline_text: str = Form(""),
    deadline_seconds: float = Form(15.0),
) -> dict[str, Any]:
    global last_profile
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading")
    if model_name != MODEL_ID:
        raise HTTPException(status_code=404, detail="Unknown local model")
    if response_format != "json":
        raise HTTPException(status_code=400, detail="Only JSON output is supported")
    try:
        audio, sample_rate = decode_pcm_wav(await file.read())
    except (ValueError, wave.Error) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    audio_seconds = len(audio) / sample_rate
    started = time.perf_counter()
    async with inference_lock:
        # Keep model work on this service's event-loop thread. Requests are
        # serialized because concurrent decodes increase latency and memory.
        # Generation is synchronous and cannot be cancelled by a client
        # disconnect. A hard watchdog exits only this sidecar if generation
        # wedges; the supervisor (launchd, or the backend's launcher) starts a clean process, preventing one
        # abandoned request from blocking health checks and all future finals.
        requested_deadline = (
            deadline_seconds
            if np.isfinite(deadline_seconds)
            else HARD_TIMEOUT_SECONDS
        )
        watchdog = threading.Timer(
            min(45.0, max(8.0, requested_deadline)),
            lambda: (print(f"watchdog: decode of {audio_seconds:.1f} s audio exceeded "
                           f"{min(45.0, max(8.0, requested_deadline)):.1f} s; exiting", flush=True),
                     os._exit(70)),
        )
        watchdog.daemon = True
        watchdog.start()
        try:
            output = transcribe_with_evidence(
                model,
                audio,
                language=language.split("-", 1)[0],
                sample_rate=sample_rate,
                baseline_text=baseline_text,
            )
        finally:
            watchdog.cancel()
            audio.fill(0)
    elapsed = time.perf_counter() - started
    last_profile = {
        "audio_seconds": audio_seconds,
        "elapsed_seconds": elapsed,
        "realtime_factor": elapsed / audio_seconds if audio_seconds else 0.0,
        "peak_rss_gb": peak_rss_gb(),
    }
    # Drop the only audio references before returning to the caller.
    audio.fill(0)
    del audio
    return {**output, **last_profile}
