"""Clone the speaker's voice from the live session, with his consent.

The moderator confirms the speaker's consent in the studio. From then on the
session's incoming audio is screened for clear speech (energy above the
room's noise floor) until ``TARGET_SECONDS`` of it are collected. That sample
becomes an ordinary consented voice profile (voice_profiles.py) and spoken
translation switches to it mid-session.

Nothing is kept before consent. The sample buffer is erased once the profile
is written, when the moderator cancels, or after ``MAX_WAIT_SECONDS`` without
enough speech.
"""

from __future__ import annotations

import asyncio
import io
import time
import wave
from dataclasses import dataclass, field
from typing import Awaitable, Callable
from uuid import UUID

import numpy as np

from .voice_profiles import VoiceConsent

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 480  # 30 ms
TARGET_SECONDS = 25.0
MAX_WAIT_SECONDS = 240.0
# Keep frames this much louder than the quietest tenth of recent audio, and a
# little after each loud frame so word endings aren't chopped.
NOISE_MARGIN = 3.0
MIN_SPEECH_RMS = 300.0
HANGOVER_FRAMES = 5

Finisher = Callable[[UUID, VoiceConsent, bytes], Awaitable[str]]


@dataclass
class _Capture:
    consent: VoiceConsent
    started: float = field(default_factory=time.monotonic)
    sample: bytearray = field(default_factory=bytearray)
    remainder: bytearray = field(default_factory=bytearray)
    recent_rms: list[float] = field(default_factory=list)
    hangover: int = 0
    state: str = "collecting"  # collecting | saving | ready | failed | cancelled
    voice_id: str | None = None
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
    def __init__(self, finish: Finisher | None = None) -> None:
        self.finish = finish
        self._captures: dict[UUID, _Capture] = {}

    def start(self, session_id: UUID, consent: VoiceConsent) -> dict:
        previous = self._captures.pop(session_id, None)
        if previous is not None:
            self._discard(previous)
        self._captures[session_id] = _Capture(consent)
        return self.status(session_id)

    def cancel(self, session_id: UUID) -> dict:
        capture = self._captures.get(session_id)
        if capture is not None and capture.state in {"collecting", "saving"}:
            self._discard(capture)
            capture.state = "cancelled"
        return self.status(session_id)

    def forget(self, session_id: UUID) -> None:
        capture = self._captures.pop(session_id, None)
        if capture is not None:
            self._discard(capture)

    def status(self, session_id: UUID) -> dict:
        capture = self._captures.get(session_id)
        if capture is None:
            return {"state": "idle", "collected_seconds": 0.0, "target_seconds": TARGET_SECONDS}
        return {
            "state": capture.state,
            "collected_seconds": round(len(capture.sample) / 2 / SAMPLE_RATE, 1),
            "target_seconds": TARGET_SECONDS,
            "voice_id": capture.voice_id,
            "speaker_name": capture.consent.speaker_name,
            "message": capture.message,
        }

    def feed(self, session_id: UUID, pcm: bytes) -> None:
        """Screen one chunk of live 16 kHz PCM16 audio. Cheap when idle."""
        capture = self._captures.get(session_id)
        if capture is None or capture.state != "collecting":
            return
        if time.monotonic() - capture.started > MAX_WAIT_SECONDS:
            self._discard(capture)
            capture.state = "failed"
            capture.message = "Not enough clear speech within four minutes; try again while he speaks"
            return
        capture.remainder.extend(pcm)
        usable = len(capture.remainder) - len(capture.remainder) % (FRAME_SAMPLES * 2)
        if usable <= 0:
            return
        frames = np.frombuffer(bytes(capture.remainder[:usable]), dtype="<i2").reshape(-1, FRAME_SAMPLES)
        del capture.remainder[:usable]
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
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
            capture.sample.extend(frame.tobytes())
        if len(capture.sample) / 2 / SAMPLE_RATE >= TARGET_SECONDS:
            capture.state = "saving"
            try:
                capture.task = asyncio.get_running_loop().create_task(self._save(session_id, capture))
            except RuntimeError:  # no event loop (direct use in tests)
                capture.state = "failed"
                capture.message = "No event loop to save the sample"

    async def _save(self, session_id: UUID, capture: _Capture) -> None:
        wav = pcm_to_wav(bytes(capture.sample))
        _erase(capture.sample)
        try:
            if self.finish is None:
                raise RuntimeError("Voice capture is not connected to the voice store")
            capture.voice_id = await self.finish(session_id, capture.consent, wav)
            capture.state = "ready"
            capture.message = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            capture.state = "failed"
            capture.message = f"The voice could not be saved: {exc}"
        finally:
            wav = b""

    def _discard(self, capture: _Capture) -> None:
        if capture.task is not None and not capture.task.done():
            capture.task.cancel()
        _erase(capture.sample)
        _erase(capture.remainder)
        capture.recent_rms.clear()
