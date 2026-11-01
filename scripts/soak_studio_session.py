#!/usr/bin/env python3
"""Real-time soak of one live session, speaking the studio's audio protocol.

Streams a 16 kHz mono WAV in real time over /sessions/{id}/audio exactly as
the studio does (100 ms packets, absolute session clock, acknowledgements),
optionally with spoken translation on and a phone-style listener reading the
MP3 stream. Every 5 s it prints:

- audio sent vs acknowledged, and the longest wait for an acknowledgement
  (the studio drops and reconnects the socket after 8 s without one),
- the server's unprocessed audio backlog (``buffered_seconds``),
- recognition progress (last ``asr.progress``), published captions and gaps,
- speech backlog, spoken cues, cues cut for running long, listener bytes.

It exits non-zero on a stall: acknowledgements missing for 8 s, recognition
silent for 20 s while audio flows, or speech more than 30 s behind.

    .venv/bin/python scripts/soak_studio_session.py --url http://127.0.0.1:8790 \\
        --sample khutbah.wav --minutes 10 --speak de
"""

from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
import time
import uuid
import wave
from pathlib import Path

import httpx
import websockets

PACKET_SAMPLES = 1_600  # 100 ms


def load_packets(path: Path) -> list[bytes]:
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16_000, 1, 2):
            raise SystemExit("--sample must be 16 kHz mono PCM16 WAV")
        audio = source.readframes(source.getnframes())
    size = PACKET_SAMPLES * 2
    return [audio[i: i + size] for i in range(0, len(audio) - size + 1, size)]


async def run(args) -> int:
    http = httpx.AsyncClient(base_url=args.url, timeout=15)
    body = {
        "title": "Studio soak", "speaker": "Soak", "source_locale": "ar-SA",
        "target_locales": ["en", "de"], "input_profile": "line", "review_policy": "fast_safe_auto",
        "spoken_locales": [args.speak] if args.speak else [],
        "speech_voice": "speaker", "voice_consent": bool(args.speak and args.learn_voice),
    }
    created = await http.post("/api/v2/sessions", json=body)
    created.raise_for_status()
    session = created.json()
    sid = session["id"]
    token = session.get("audience_token")
    print(f"session {sid} asr={session['selected_asr']} speak={args.speak or 'off'}", flush=True)
    base = args.url.replace("http", "ws", 1)
    packets = load_packets(args.sample)
    state = {
        "sent": 0, "acked": -1, "last_ack_at": time.monotonic(), "max_ack_wait": 0.0,
        "buffered": 0.0, "asr_progress_at": None, "captions": 0, "gaps": [], "listener_bytes": 0,
        "errors": [],
    }
    failures: list[str] = []

    async def events() -> None:
        async with websockets.connect(f"{base}/api/v2/sessions/{sid}/events?role=moderator&after_seq=0") as ws:
            async for raw in ws:
                event = json.loads(raw)
                kind = event.get("type")
                if kind == "asr.progress":
                    state["asr_progress_at"] = time.monotonic()
                elif kind == "caption.published":
                    state["captions"] += 1
                elif kind == "audio.gap":
                    payload = event.get("payload") or {}
                    state["gaps"].append((payload.get("reason"), payload.get("start_seconds"), payload.get("end_seconds")))

    async def listener() -> None:
        if not args.speak:
            return
        await asyncio.sleep(3)
        async with http.stream("GET", f"/api/v2/sessions/{sid}/audio/{args.speak}.mp3",
                               params={"token": token}, timeout=None) as response:
            async for chunk in response.aiter_bytes():
                state["listener_bytes"] += len(chunk)

    async def audio() -> None:
        query = f"capture_id={uuid.uuid4()}&owner=Soak"
        async with websockets.connect(f"{base}/api/v2/sessions/{sid}/audio?{query}", max_size=1_000_000) as ws:

            async def acks() -> None:
                async for raw in ws:
                    if isinstance(raw, str):
                        message = json.loads(raw)
                        if message.get("type") == "audio.ack":
                            state["acked"] = message["payload"]["audio_seq"]
                            state["buffered"] = float(message["payload"].get("buffered_seconds") or 0)
                            state["last_ack_at"] = time.monotonic()
                        elif message.get("type") == "error":
                            state["errors"].append(message.get("detail"))

            reader = asyncio.create_task(acks())
            started = time.monotonic()
            total = int(args.minutes * 600)
            for seq in range(total):
                pcm = packets[seq % len(packets)]
                start_sample = seq * PACKET_SAMPLES
                await ws.send(struct.pack("<IdB", seq, start_sample / 16, 4) + pcm)
                state["sent"] = seq
                state["max_ack_wait"] = max(state["max_ack_wait"], time.monotonic() - state["last_ack_at"])
                delay = started + (seq + 1) * 0.1 - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            await ws.send("stop")
            await asyncio.sleep(2)
            reader.cancel()

    async def report() -> None:
        started = time.monotonic()
        while True:
            await asyncio.sleep(5)
            now = time.monotonic()
            speech = {}
            try:
                status = (await http.get(f"/api/v2/sessions/{sid}/speech")).json()
                speech = (status.get("locales") or {}).get(args.speak or "", {})
                capture = status.get("capture") or {}
            except Exception:
                capture = {}
            asr_age = now - state["asr_progress_at"] if state["asr_progress_at"] else None
            ack_wait = now - state["last_ack_at"]
            print(
                f"{(now - started) / 60:5.1f} min | sent {state['sent'] / 10:6.1f}s acked {max(0, state['acked']) / 10:6.1f}s"
                f" | ack wait {ack_wait:4.1f}s (max {state['max_ack_wait']:4.1f}) | unprocessed {state['buffered']:5.1f}s"
                f" | asr age {asr_age if asr_age is None else round(asr_age, 1)} | captions {state['captions']}"
                f" | gaps {len(state['gaps'])}"
                + (f" | speech backlog {speech.get('backlog_seconds', 0):5.1f}s cues {speech.get('spoken_cues', 0)}"
                   f" overlong {speech.get('overlong_cues', 0)} listener {state['listener_bytes'] // 1024} KB"
                   f" voice {capture.get('state')}" if args.speak else ""),
                flush=True,
            )
            if ack_wait > 8:
                failures.append(f"no acknowledgement for {ack_wait:.1f} s at {(now - started) / 60:.1f} min")
            if asr_age is not None and asr_age > 20:
                failures.append(f"recognition silent for {asr_age:.0f} s at {(now - started) / 60:.1f} min")
            if args.speak and speech.get("backlog_seconds", 0) > 30:
                failures.append(f"speech {speech['backlog_seconds']:.0f} s behind at {(now - started) / 60:.1f} min")

    tasks = [asyncio.create_task(task()) for task in (events, listener, report)]
    try:
        await audio()
        await asyncio.sleep(5)
    finally:
        for task in tasks:
            task.cancel()
        await http.post(f"/api/v2/sessions/{sid}/end")
        await http.aclose()
    print(f"gaps: {state['gaps']}" if state["gaps"] else "gaps: none")
    if state["errors"]:
        print(f"socket errors: {state['errors'][:5]}")
    if failures:
        print("FAILED:\n  " + "\n  ".join(dict.fromkeys(failures)))
        return 1
    print("Soak passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--speak", choices=("en", "de"), help="Turn on spoken translation in this language")
    parser.add_argument("--no-learn-voice", dest="learn_voice", action="store_false",
                        help="Keep the neutral voice instead of learning the speaker's")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
