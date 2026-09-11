#!/usr/bin/env python3
"""Run a real-time, transient-audio venue soak (two hours by default)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import subprocess
import time
import wave
from pathlib import Path
from urllib.parse import urlparse

import httpx
import websockets


def live_stack_memory_gb() -> float:
    output = subprocess.check_output(["ps", "-axo", "rss=,command="], text=True)
    markers = ("argmax-cli", "llama-server", "cohere", "uvicorn app.main")
    total_kb = 0
    for line in output.splitlines():
        if not any(marker in line for marker in markers):
            continue
        try:
            total_kb += int(line.strip().split(maxsplit=1)[0])
        except (ValueError, IndexError):
            continue
    return total_kb / 1024 / 1024


def sample_packets(path: Path | None) -> list[bytes]:
    if path is None:
        return [b"\0" * 3_200]
    with wave.open(str(path), "rb") as source:
        if (
            source.getframerate() != 16_000
            or source.getnchannels() != 1
            or source.getsampwidth() != 2
        ):
            raise ValueError("sample must be 16 kHz mono PCM16 WAV")
        audio = source.readframes(source.getnframes())
    packets = [
        audio[offset : offset + 3_200]
        for offset in range(0, len(audio) - 3_199, 3_200)
    ]
    if not packets:
        raise ValueError("sample contains less than 100 ms of audio")
    return packets


async def run(args) -> None:
    client = httpx.Client(base_url=args.url, timeout=10)
    status = client.get("/api/v2/auth/status").json()
    if status["authentication_enabled"]:
        if not args.password:
            raise RuntimeError("Pass --password for an authenticated venue")
        client.post("/api/v2/auth/login", json={"password": args.password}).raise_for_status()
        client.headers["X-CSRF-Token"] = client.cookies["iltp_csrf"]

    session_response = client.post(
        "/api/v2/sessions",
        json={
            "title": "Two-hour venue soak",
            "speaker": "Transient test source",
            "mode": args.mode,
            "source_locale": "ar-SA",
            "target_locale": "en",
            "input_profile": "line",
            "review_policy": "fast_safe_auto",
            "phrase_hints": [],
        },
    )
    session_response.raise_for_status()
    session = session_response.json()
    if "unavailable" in {
        session["selected_asr"],
        session["selected_translation"],
    }:
        raise RuntimeError("Selected live engines are not ready")

    parsed = urlparse(args.url)
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    ws_url = f"{ws_scheme}://{parsed.netloc}/api/v2/sessions/{session['id']}/audio"
    cookie_header = "; ".join(f"{key}={value}" for key, value in client.cookies.items())
    packets = sample_packets(args.sample)
    started = time.monotonic()
    next_metrics = started
    seq = 0
    max_memory = 0.0
    recent_queue_depths: list[int] = []

    try:
        async with websockets.connect(
            ws_url,
            additional_headers={"Cookie": cookie_header} if cookie_header else None,
            max_size=1_000_000,
        ) as socket:
            stopped = asyncio.Event()

            async def consume() -> None:
                async for message in socket:
                    if isinstance(message, str):
                        try:
                            if json.loads(message).get("type") == "audio.stopped":
                                stopped.set()
                        except json.JSONDecodeError:
                            pass

            consumer = asyncio.create_task(consume())
            while time.monotonic() - started < args.duration:
                pcm = packets[seq % len(packets)]
                envelope = struct.pack("<IdB", seq, time.monotonic() * 1_000, 0) + pcm
                await socket.send(envelope)
                seq += 1
                now = time.monotonic()
                if now >= next_metrics:
                    metrics = client.get(
                        f"/api/v2/sessions/{session['id']}/metrics"
                    ).json()
                    memory = live_stack_memory_gb()
                    max_memory = max(max_memory, memory)
                    recent_queue_depths.append(int(metrics["queued_events"]))
                    recent_queue_depths = recent_queue_depths[-6:]
                    if memory > 12:
                        raise RuntimeError(f"Live stack exceeded 12 GB: {memory:.2f} GB")
                    if (
                        len(recent_queue_depths) == 6
                        and recent_queue_depths == sorted(recent_queue_depths)
                        and recent_queue_depths[-1] - recent_queue_depths[0] > 50
                    ):
                        raise RuntimeError("Event queue is continuously growing")
                    print(
                        f"{(now - started) / 60:6.1f} min | "
                        f"{memory:4.2f} GB | queue {metrics['queued_events']} | "
                        f"gaps {metrics['audio_gap_count']}",
                        flush=True,
                    )
                    next_metrics = now + 10
                await asyncio.sleep(0.1)
            await socket.send("stop")
            await asyncio.wait_for(stopped.wait(), timeout=25)
            consumer.cancel()
    finally:
        try:
            client.post(f"/api/v2/sessions/{session['id']}/end")
        finally:
            client.close()

    print(
        f"Soak passed: {args.duration / 3600:.2f} hours, "
        f"peak live-stack memory {max_memory:.2f} GB"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", type=int, default=7_200)
    parser.set_defaults(mode="local_only")
    parser.add_argument("--sample", type=Path, help="Optional 16 kHz mono PCM16 WAV to loop")
    parser.add_argument("--password", default=os.getenv("SOAK_ADMIN_PASSWORD"))
    args = parser.parse_args()
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
