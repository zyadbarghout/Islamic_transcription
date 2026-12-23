#!/usr/bin/env python3
"""Loopback TTS sidecar for spoken translation (Qwen3-TTS, MLX or CUDA).

- ``GET /health`` returns readiness, model, sample rate, languages and registered voices.
- ``POST /v1/voices`` takes multipart ``voice_id`` and ``file`` (WAV) and caches that speaker.
- ``DELETE /v1/voices/{voice_id}`` forgets a speaker.
- ``POST /v1/speech`` takes JSON ``{text, language: "en"|"de", voice_id|null, speed}``
  and streams raw PCM16 mono little-endian at ``sample_rate`` as it is generated.
  ``speed`` is accepted for the contract; pacing (time-stretch) is done by the
  backend's scheduler, which knows the backlog.

At start-up every consented profile under ``data/voices/<id>/`` (a
``reference.wav`` next to a ``consent.json``) is registered, so voices
survive restarts. The backend owns the profiles and their consent records.
Synthesis is serialized: one model, one request at a time.

Run with ``scripts/start_tts_server.sh`` (port ``TTS_PORT``, default 50063).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
VOICES = Path(os.getenv("TTS_VOICES_DIR", ROOT / "data" / "voices"))
from scripts.tts_runtime import default_model  # noqa: E402

MODEL_ID = default_model()
VOICE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_TEXT = 1_200
engine: Any = None
last_profile: dict[str, float] | None = None


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    language: str = "en"
    voice_id: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


def peak_rss_gb() -> float:
    if sys.platform == "win32":
        import win32api
        import win32process

        memory = win32process.GetProcessMemoryInfo(win32api.GetCurrentProcess())
        return memory["PeakWorkingSetSize"] / 1024**3

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**3 if sys.platform == "darwin" else peak / 1024**2


def register_stored_voices(loaded: Any) -> None:
    if not VOICES.is_dir():
        return
    for folder in sorted(VOICES.iterdir()):
        if (folder / "reference.wav").is_file() and (folder / "consent.json").is_file():
            try:
                loaded.register_voice(folder.name, folder / "reference.wav")
            except Exception as exc:  # one bad sample must not stop the service
                print(f"voice {folder.name} not registered: {exc!r}", flush=True)


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    from scripts.tts_runtime import load_tts

    loaded = await asyncio.to_thread(load_tts, MODEL_ID)
    await asyncio.to_thread(register_stored_voices, loaded)
    started = time.perf_counter()
    try:  # warm-up: the first decode compiles kernels
        await asyncio.to_thread(lambda: list(loaded.stream("Peace be upon you.", "en", None)))
    except Exception as exc:
        print(f"TTS warm-up failed: {exc!r}", flush=True)
    print(f"TTS warm-up took {time.perf_counter() - started:.2f}s", flush=True)
    engine = loaded
    yield
    engine = None


app = FastAPI(title="Bayān spoken translation TTS", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ready": engine is not None,
        "provider": f"qwen3-tts-{engine.backend}" if engine is not None else "qwen3-tts",
        "model": MODEL_ID,
        "sample_rate": engine.sample_rate if engine is not None else 24_000,
        "languages": engine.languages if engine is not None else [],
        "voices": sorted(v for v in engine.voices if not v.startswith("__")) if engine is not None else [],
        "peak_rss_gb": peak_rss_gb(),
        # RSS leaves out MLX's GPU memory on a Mac.
        "gpu_memory_gb": gpu_memory_gb(),
        "last_profile": last_profile,
    }


def gpu_memory_gb() -> dict[str, float] | None:
    if engine is None or engine.backend != "mlx":
        return None
    mx = engine.mx
    return {
        "active": round(mx.get_active_memory() / 1024**3, 2),
        "cache": round(mx.get_cache_memory() / 1024**3, 2),
        "peak": round(mx.get_peak_memory() / 1024**3, 2),
    }


@app.post("/v1/voices")
async def add_voice(voice_id: str = Form(...), file: UploadFile = File(...)) -> dict[str, str]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is still loading")
    if not VOICE_ID.match(voice_id):
        raise HTTPException(status_code=400, detail="Invalid voice_id")
    payload = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
        handle.write(payload)
        handle.flush()
        try:
            await asyncio.to_thread(engine.register_voice, voice_id, handle.name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read the voice sample: {exc}") from exc
    return {"voice_id": voice_id}


@app.delete("/v1/voices/{voice_id}")
async def delete_voice(voice_id: str) -> dict[str, str]:
    if engine is not None:
        engine.voices.pop(voice_id, None)
    return {"voice_id": voice_id}


@app.post("/v1/speech")
async def speech(request: SpeechRequest) -> StreamingResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is still loading")
    if request.language not in engine.languages:
        raise HTTPException(status_code=400, detail=f"Unsupported language {request.language}")
    if request.voice_id and request.voice_id not in engine.voices:
        raise HTTPException(status_code=404, detail="Unknown voice")

    loop = asyncio.get_running_loop()
    chunks: asyncio.Queue[bytes | None | BaseException] = asyncio.Queue(maxsize=64)
    cancelled = threading.Event()

    def deliver(item: bytes | None | BaseException) -> bool:
        # A listener that went away stops consuming; don't block on it forever.
        try:
            asyncio.run_coroutine_threadsafe(asyncio.wait_for(chunks.put(item), 10), loop).result()
            return True
        except Exception:
            cancelled.set()
            return False

    def produce() -> None:
        global last_profile
        started = time.perf_counter()
        first = None
        samples = 0
        try:
            for audio in engine.stream(request.text, request.language, request.voice_id):
                if cancelled.is_set():
                    break
                if first is None:
                    first = time.perf_counter() - started
                samples += len(audio)
                if not deliver(to_pcm16(audio)):
                    break
            elapsed = time.perf_counter() - started
            seconds = samples / engine.sample_rate
            last_profile = {
                "audio_seconds": seconds,
                "elapsed_seconds": elapsed,
                "first_audio_seconds": first or elapsed,
                "realtime_factor": elapsed / seconds if seconds else 0.0,
            }
        except BaseException as exc:  # surfaced to the client as a cut stream
            deliver(exc)
        finally:
            if not cancelled.is_set():
                deliver(None)

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()

    async def body():
        try:
            while True:
                item = await chunks.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    print(f"synthesis failed: {item!r}", flush=True)
                    return
                yield item
        finally:
            cancelled.set()

    return StreamingResponse(
        body(), media_type="application/octet-stream",
        headers={"X-Sample-Rate": str(engine.sample_rate), "X-Audio-Format": "pcm_s16le_mono"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("TTS_PORT", "50063")), access_log=False)
