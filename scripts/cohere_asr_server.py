#!/usr/bin/env python3
"""Loopback-only MLX server for Cohere Transcribe Arabic.

The service accepts only in-memory 16 kHz PCM WAV uploads and never writes
audio to disk. It intentionally exposes the small OpenAI-compatible subset
used by the venue-edge API.
"""

from __future__ import annotations

import asyncio
import io
import os
import resource
import threading
import time
import wave
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from mlx_audio.stt import load


MODEL_ID = os.getenv(
    "COHERE_ASR_MODEL",
    "CohereLabs/cohere-transcribe-arabic-07-2026",
)
model: Any = None
inference_lock = asyncio.Lock()
last_profile: dict[str, float] | None = None
HARD_TIMEOUT_SECONDS = max(
    8.0,
    float(os.getenv("COHERE_ASR_HARD_TIMEOUT_SECONDS", "15")),
)


def peak_rss_gb() -> float:
    # macOS reports ru_maxrss in bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3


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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model
    model = load(MODEL_ID)
    yield
    model = None


app = FastAPI(
    title="Bayān local Cohere Arabic sidecar",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ready": model is not None,
        "provider": "cohere-arabic-mlx",
        "model": MODEL_ID,
        "peak_rss_gb": peak_rss_gb(),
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
        # Keep MLX work on this service's event-loop thread. Requests are
        # serialized because concurrent Metal decodes increase latency and RAM.
        # MLX generation is synchronous and cannot be cancelled by a client
        # disconnect. A hard watchdog exits only this sidecar if generation
        # wedges; launchd immediately starts a clean process, preventing one
        # abandoned request from blocking health checks and all future finals.
        watchdog = threading.Timer(
            HARD_TIMEOUT_SECONDS,
            lambda: os._exit(70),
        )
        watchdog.daemon = True
        watchdog.start()
        try:
            output = model.generate(
                audio,
                language=language.split("-", 1)[0],
                sample_rate=sample_rate,
                max_tokens=256,
            )
        finally:
            watchdog.cancel()
    elapsed = time.perf_counter() - started
    text = str(output.text or "").strip()
    last_profile = {
        "audio_seconds": audio_seconds,
        "elapsed_seconds": elapsed,
        "realtime_factor": elapsed / audio_seconds if audio_seconds else 0.0,
        "peak_rss_gb": peak_rss_gb(),
    }
    # Drop the only audio references before returning to the caller.
    audio.fill(0)
    del audio
    return {"text": text, **last_profile}
