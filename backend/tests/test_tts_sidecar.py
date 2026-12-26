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


def test_the_faster_cuda_package_streams_each_sentence_with_the_registered_voice(monkeypatch):
    import types
    from scripts import tts_runtime

    calls = []

    class Faster:
        model = types.SimpleNamespace(create_voice_clone_prompt=lambda **_: [types.SimpleNamespace(ref_spk_embedding="imam")])

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def generate_voice_clone_streaming(self, **kwargs):
            calls.append(kwargs)
            yield np.zeros(10), 24_000, {}
            yield np.ones(5), 24_000, {}

    torch = types.SimpleNamespace(bfloat16="bf16", cuda=types.SimpleNamespace(empty_cache=lambda: None))
    package = types.ModuleType("faster_qwen3_tts")
    package.FasterQwen3TTS = Faster
    package.__spec__ = types.SimpleNamespace(name="faster_qwen3_tts")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "faster_qwen3_tts", package)
    monkeypatch.setattr(tts_runtime, "load_reference", lambda _source: np.zeros(4))
    engine = tts_runtime.load_tts("model", "cuda")
    chunks = list(engine.stream("Friede sei mit euch. Heute ist Freitag.", "de", None))
    assert [len(chunk) for chunk in chunks] == [10, 5, 10, 5] and chunks[0].dtype == np.float32
    assert [call["text"] for call in calls] == ["Friede sei mit euch.", "Heute ist Freitag."]
    assert calls[0]["voice_clone_prompt"] == {"ref_spk_embedding": ["imam"]} and calls[0]["language"] == "German"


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
