"""Learn the voice of whoever is speaking, live, from the session's audio.

With spoken translation on, the speaker's voice chosen and consent confirmed
in session setup, the incoming audio (video or microphone) is screened for
clear speech: energy above the room's noise floor, capped at half the
typical level so continuous speech is not rejected. A rolling window of the
most recent ``WINDOW_SECONDS`` of clear speech is kept:

- after ``FIRST_SECONDS`` of it, speech switches from the neutral voice to
  the learned voice;
- every ``REFRESH_SECONDS`` of further speech the voice is updated from the
  latest window, so a new speaker at the microphone is picked up.

Nothing is written to disk. The window lives in memory for the session and
is erased when speech for the session stops or the session ends.
"""

from __future__ import annotations

import asyncio
import io
import wave
from dataclasses import dataclass, field
from typing import Awaitable, Callable
from uuid import UUID

import numpy as np

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 480  # 30 ms
FIRST_SECONDS = 12.0
WINDOW_SECONDS = 30.0
REFRESH_SECONDS = 90.0
NOISE_MARGIN = 3.0
MIN_SPEECH_RMS = 300.0
HANGOVER_FRAMES = 5

Learner = Callable[[UUID, bytes], Awaitable[None]]


@dataclass
class _Capture:
    window: bytearray = field(default_factory=bytearray)
    remainder: bytearray = field(default_factory=bytearray)
    recent_rms: list[float] = field(default_factory=list)
    hangover: int = 0
    speech_seconds: float = 0.0  # all clear speech heard so far
    learned_at: float | None = None  # speech_seconds at the last update
    updates: int = 0
    state: str = "learning"  # learning | ready
    message: str | None = None
    task: asyncio.Task | None = None


def _erase(buffer: bytearray) -> None:
    buffer[:] = bytes(len(buffer))
    buffer.clear()


def pcm_to_wav(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(pcm)
    return output.getvalue()


class VoiceCapture:
    def __init__(self, learn: Learner | None = None) -> None:
        self.learn = learn
        self._captures: dict[UUID, _Capture] = {}

    def start(self, session_id: UUID) -> None:
        self._captures.setdefault(session_id, _Capture())

    def active(self, session_id: UUID) -> bool:
        return session_id in self._captures

    def forget(self, session_id: UUID) -> None:
        capture = self._captures.pop(session_id, None)
        if capture is not None:
            if capture.task is not None and not capture.task.done():
                capture.task.cancel()
            _erase(capture.window)
            _erase(capture.remainder)
            capture.recent_rms.clear()

    def status(self, session_id: UUID) -> dict:
        capture = self._captures.get(session_id)
        if capture is None:
            return {"state": "off", "collected_seconds": 0.0, "target_seconds": FIRST_SECONDS}
        return {
            "state": capture.state,
            # Progress toward the first voice; "30 of 12 s" read as broken
            # while the voice engine was not yet there to learn it.
            "collected_seconds": round(
                min(capture.speech_seconds, FIRST_SECONDS if capture.state == "learning" else WINDOW_SECONDS), 1
            ),
            "target_seconds": FIRST_SECONDS,
            "updates": capture.updates,
            "message": capture.message,
        }

    def feed(self, session_id: UUID, pcm: bytes) -> None:
        """Screen one chunk of live 16 kHz PCM16 audio. Cheap when off."""
        capture = self._captures.get(session_id)
        if capture is None:
            return
        capture.remainder.extend(pcm)
        usable = len(capture.remainder) - len(capture.remainder) % (FRAME_SAMPLES * 2)
        if usable <= 0:
            return
        frames = np.frombuffer(bytes(capture.remainder[:usable]), dtype="<i2").reshape(-1, FRAME_SAMPLES)
        del capture.remainder[:usable]
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
        limit = int(WINDOW_SECONDS * SAMPLE_RATE) * 2
        for frame, level in zip(frames, rms):
            capture.recent_rms.append(float(level))
            if len(capture.recent_rms) > 400:  # ~12 s of history
                del capture.recent_rms[:100]
            if len(capture.recent_rms) >= 20:
                floor, median = np.percentile(capture.recent_rms, [10, 50])
                # Without pauses the "floor" is speech itself; never demand
                # more than half the typical level.
                gate = max(MIN_SPEECH_RMS, min(float(floor) * NOISE_MARGIN, float(median) * 0.5))
            else:
                gate = MIN_SPEECH_RMS
            if level >= gate:
                capture.hangover = HANGOVER_FRAMES
            elif capture.hangover > 0:
                capture.hangover -= 1
            else:
                continue
            capture.window.extend(frame.tobytes())
            capture.speech_seconds += FRAME_SAMPLES / SAMPLE_RATE
        if len(capture.window) > limit:
            excess = len(capture.window) - limit
            capture.window[:excess] = bytes(excess)
            del capture.window[:excess]
        due = (
            capture.speech_seconds >= FIRST_SECONDS
            if capture.learned_at is None
            else capture.speech_seconds - capture.learned_at >= REFRESH_SECONDS
        )
        if due and (capture.task is None or capture.task.done()):
            capture.learned_at = capture.speech_seconds
            wav = pcm_to_wav(bytes(capture.window))
            try:
                capture.task = asyncio.get_running_loop().create_task(self._learn(session_id, capture, wav))
            except RuntimeError:  # no event loop (direct use in tests)
                capture.message = "No event loop to learn the voice"

    async def _learn(self, session_id: UUID, capture: _Capture, wav: bytes) -> None:
        try:
            if self.learn is None:
                raise RuntimeError("Voice learning is not connected to speech output")
            await self.learn(session_id, wav)
            capture.state = "ready"
            capture.updates += 1
            capture.message = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Keep the current voice; the next refresh tries again.
            capture.message = f"The voice could not be updated: {exc}"
        finally:
            wav = b""
