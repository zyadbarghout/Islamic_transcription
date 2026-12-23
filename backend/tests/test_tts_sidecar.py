"""GPU-free parts of the spoken-translation TTS sidecar."""

import asyncio
import io
import sys
from pathlib import Path

import numpy as np
from fastapi import UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import tts_server  # noqa: E402
from scripts.tts_runtime import NEUTRAL_REFERENCE, sentences  # noqa: E402


def test_captions_split_into_sentences_for_clip_based_engines():
    assert sentences("Praise be to Allah. O servants of Allah, fear Allah!  Amen") == [
        "Praise be to Allah.", "O servants of Allah, fear Allah!", "Amen"]
    assert sentences("  ") == []
    assert sentences("Er kam am 3. Januar. Dann ging er.") == ["Er kam am 3. Januar.", "Dann ging er."]


def test_pcm_is_clipped_little_endian_int16():
    pcm = tts_server.to_pcm16(np.array([0.0, 1.5, -2.0, 0.5], dtype=np.float32))
    assert np.frombuffer(pcm, dtype="<i2").tolist() == [0, 32767, -32767, 16383]


def test_only_consented_profiles_are_registered(tmp_path, monkeypatch):
    consented = tmp_path / "imam"
    consented.mkdir()
    (consented / "reference.wav").write_bytes(b"wav")
    (consented / "consent.json").write_text("{}")
    unconsented = tmp_path / "other"
    unconsented.mkdir()
    (unconsented / "reference.wav").write_bytes(b"wav")
    monkeypatch.setattr(tts_server, "VOICES", tmp_path)

    class Engine:
        def __init__(self):
            self.registered = []

        def register_voice(self, voice_id, path):
            self.registered.append(voice_id)

    engine = Engine()
    tts_server.register_stored_voices(engine)
    assert engine.registered == ["imam"]


def test_the_neutral_voice_reference_ships_with_the_repository():
    assert NEUTRAL_REFERENCE.is_file()


def test_an_uploaded_voice_sample_stays_in_memory(monkeypatch):
    received = []

    class Engine:
        def register_voice(self, voice_id, wav):
            received.append((voice_id, wav.read()))

    monkeypatch.setattr(tts_server, "engine", Engine())
    asyncio.run(tts_server.add_voice("imam", UploadFile(io.BytesIO(b"RIFF voice"))))
    assert received == [("imam", b"RIFF voice")]
