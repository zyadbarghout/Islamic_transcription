"""Learning the speaker's voice live from the session audio."""

import asyncio
import io
import wave
from uuid import uuid4

import numpy as np

from app.live_providers import LocalTtsClient
from app.voice_capture import FIRST_SECONDS, REFRESH_SECONDS, WINDOW_SECONDS, VoiceCapture


def chunk(seconds: float, level: float, rng: np.random.Generator) -> bytes:
    samples = rng.standard_normal(int(16_000 * seconds)) * level
    return np.clip(samples, -32767, 32767).astype("<i2").tobytes()


def wav_seconds(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav), "rb") as sample:
        return sample.getnframes() / sample.getframerate()


def test_the_voice_is_learned_after_a_few_seconds_of_speech_then_refreshed():
    learned = []

    async def learn(session_id, wav):
        learned.append(wav_seconds(wav))

    async def scenario():
        rng = np.random.default_rng(0)
        capture = VoiceCapture(learn)
        session_id = uuid4()
        capture.feed(session_id, chunk(1.0, 3000, rng))  # not started: ignored
        assert capture.status(session_id)["state"] == "off"
        capture.start(session_id)
        for _ in range(int(FIRST_SECONDS) + 1):
            capture.feed(session_id, chunk(1.0, 40, rng))  # room noise between sentences
            capture.feed(session_id, chunk(1.0, 3000, rng))  # speech
            await asyncio.sleep(0)
        first = capture.status(session_id)
        for _ in range(int(REFRESH_SECONDS) + 1):
            capture.feed(session_id, chunk(1.0, 3000, rng))
            await asyncio.sleep(0)
        return first, capture.status(session_id)

    first, later = asyncio.run(scenario())
    assert first["state"] == "ready" and first["updates"] == 1
    assert later["updates"] == 2
    # The first voice came from ~12 s of speech (noise left out); the refresh
    # from the latest 30 s window.
    assert FIRST_SECONDS <= learned[0] < FIRST_SECONDS + 2
    assert abs(learned[1] - WINDOW_SECONDS) < 0.1


def test_forgetting_erases_the_window():
    capture = VoiceCapture()
    session_id = uuid4()
    capture.start(session_id)
    capture.feed(session_id, chunk(3.0, 3000, np.random.default_rng(1)))
    assert capture.status(session_id)["collected_seconds"] > 2
    capture.feed(session_id, chunk(20.0, 3000, np.random.default_rng(3)))  # nothing to learn with
    assert capture.status(session_id)["collected_seconds"] == FIRST_SECONDS  # never "20 of 12 s"
    capture.forget(session_id)
    assert capture.status(session_id)["state"] == "off"
    capture.feed(session_id, chunk(3.0, 3000, np.random.default_rng(2)))
    assert capture.status(session_id)["collected_seconds"] == 0.0


def test_a_mac_speaks_one_language_at_a_time(monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.delenv("TTS_MAX_LANGUAGES", raising=False)
    assert LocalTtsClient.max_languages() == 1
    monkeypatch.setattr("sys.platform", "linux")
    assert LocalTtsClient.max_languages() == 2
    monkeypatch.setenv("TTS_MAX_LANGUAGES", "1")
    assert LocalTtsClient.max_languages() == 1
