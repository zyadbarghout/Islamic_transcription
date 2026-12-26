#!/usr/bin/env python3
"""Profile and gate the optional local Cohere Arabic engine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx


def live_stack_memory_gb() -> float:
    output = subprocess.check_output(
        # -e/-o work with both macOS ps and Linux procps (the PC under WSL2).
        ["ps", "-eo", "rss=,args="],
        text=True,
    )
    rss_kb = 0
    markers = ("argmax-cli", "llama-server", "cohere", "nemotron_cuda_server", "uvicorn app.main")
    for line in output.splitlines():
        if not any(marker in line for marker in markers):
            continue
        try:
            rss_kb += int(line.strip().split(maxsplit=1)[0])
        except (ValueError, IndexError):
            continue
    return rss_kb / 1024 / 1024


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as source:
        return source.getnframes() / source.getframerate()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path, help="A 55–65 second Arabic WAV sample")
    parser.add_argument(
        "--url",
        default=os.getenv("COHERE_ASR_URL", "http://127.0.0.1:50061"),
    )
    parser.add_argument(
        "--model",
        default=os.getenv(
            "COHERE_ASR_MODEL",
            "CohereLabs/cohere-transcribe-arabic-07-2026",
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/device-checks/cohere-asr.json"),
    )
    args = parser.parse_args()

    parsed_url = urlsplit(args.url)
    if parsed_url.hostname not in {"127.0.0.1", "::1", "localhost"}:
        parser.error("--url must point to a loopback-only local sidecar")

    duration = wav_duration(args.sample)
    if not 55 <= duration <= 65:
        parser.error("sample duration must be between 55 and 65 seconds")

    started = time.perf_counter()
    with args.sample.open("rb") as audio:
        response = httpx.post(
            f"{args.url.rstrip('/')}/v1/audio/transcriptions",
            data={"model": args.model, "language": "ar"},
            files={"file": (args.sample.name, audio, "audio/wav")},
            timeout=120,
        )
    response.raise_for_status()
    elapsed = time.perf_counter() - started
    memory = live_stack_memory_gb()
    realtime_factor = elapsed / duration
    passed = realtime_factor <= 0.7 and memory <= 12
    result = {
        "model": args.model,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "sample_seconds": duration,
        "elapsed_seconds": elapsed,
        "realtime_factor": realtime_factor,
        "live_stack_memory_gb": memory,
        "passed": passed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
