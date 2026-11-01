"""Cloning the speaker's voice from live session audio, with consent."""

import asyncio
import io
import wave
from datetime import date
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.live_providers import LocalTtsClient
from app.main import app
from app.voice_capture import TARGET_SECONDS, VoiceCapture
from app.voice_profiles import VoiceConsent

CONSENT = VoiceConsent(
    speaker_name="Imam Ahmad",
    recorded_by="Youssef",
    recorded_on=date.today(),
    consent_text="I agree that my voice is used to speak the translation of my khutbahs.",
    consent_accepted=True,
    intended_use="Spoken translation of Friday khutbahs",
)


def chunk(seconds: float, level: float, rng: np.random.Generator) -> bytes:
    samples = rng.standard_normal(int(16_000 * seconds)) * level
    return np.clip(samples, -32767, 32767).astype("<i2").tobytes()


def test_only_speech_is_collected_and_becomes_a_profile():
    saved = {}

    async def finish(session_id, consent, wav):
        saved["wav"], saved["consent"] = wav, consent
        return "a" * 32

    async def scenario():
        rng = np.random.default_rng(0)
        capture = VoiceCapture(finish)
        session_id = uuid4()
        capture.feed(session_id, chunk(1.0, 3000, rng))  # before consent: ignored
        assert capture.status(session_id)["state"] == "idle"
        capture.start(session_id, CONSENT)
        for _ in range(int(TARGET_SECONDS)):
            capture.feed(session_id, chunk(1.0, 40, rng))  # room noise between sentences
            capture.feed(session_id, chunk(1.0, 3000, rng))  # speech
        assert capture.status(session_id)["state"] in {"saving", "ready"}
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return capture.status(session_id)

    status = asyncio.run(scenario())
    assert status["state"] == "ready" and status["voice_id"] == "a" * 32
    with wave.open(io.BytesIO(saved["wav"]), "rb") as sample:
        seconds = sample.getnframes() / sample.getframerate()
    # About TARGET_SECONDS of speech; the quiet seconds were left out.
    assert TARGET_SECONDS <= seconds < TARGET_SECONDS + 2
    assert saved["consent"].speaker_name == "Imam Ahmad"


def test_cancel_erases_the_collected_audio():
    capture = VoiceCapture()
    session_id = uuid4()
    capture.start(session_id, CONSENT)
    capture.feed(session_id, chunk(3.0, 3000, np.random.default_rng(1)))
    assert capture.status(session_id)["collected_seconds"] > 2
    assert capture.cancel(session_id)["state"] == "cancelled"
    assert capture.status(session_id)["collected_seconds"] == 0.0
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


def test_live_capture_requires_the_speakers_consent():
    client = TestClient(app)
    response = client.post(f"/api/v2/sessions/{uuid4()}/voice-capture", json={"consent_accepted": True})
    assert response.status_code in {401, 403, 404, 422}


def test_consent_must_be_accepted():
    with pytest.raises(ValueError):
        VoiceConsent(**{**CONSENT.model_dump(), "consent_accepted": False})
