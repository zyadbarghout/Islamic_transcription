from pathlib import Path
from types import SimpleNamespace

import pytest

from app.asr import HuggingFaceWhisperService


def test_huggingface_whisper_returns_timestamped_segments(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    captured = {}

    class Client:
        def automatic_speech_recognition(self, audio, *, model, extra_body):
            captured.update(audio=audio, model=model, extra_body=extra_body)
            return SimpleNamespace(
                text="السلام عليكم ورحمة الله",
                chunks=[
                    SimpleNamespace(text=" السلام عليكم", timestamp=[0.0, 1.2]),
                    SimpleNamespace(text=" ورحمة الله", timestamp=[1.2, 2.4]),
                ],
            )

    service = HuggingFaceWhisperService()
    service._client_factory = lambda **kwargs: Client()
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"audio")

    result = service.transcribe(audio, "ar", "large-v3", "prior context")

    assert captured == {
        "audio": audio,
        "model": "openai/whisper-large-v3",
        "extra_body": {"return_timestamps": True},
    }
    assert result["language"] == "ar"
    assert [segment["text"] for segment in result["segments"]] == [
        "السلام عليكم",
        "ورحمة الله",
    ]
    assert result["segments"][1]["end"] == 2.4
    assert result["segments"][0]["asr_model"] == "huggingface:openai/whisper-large-v3"


def test_huggingface_whisper_requires_a_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(HuggingFaceWhisperService, "_token", staticmethod(lambda: None))

    with pytest.raises(RuntimeError, match="Inference Providers permission"):
        HuggingFaceWhisperService().transcribe(Path("missing.wav"), "ar")


def test_huggingface_whisper_explains_permission_errors(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")

    class ForbiddenError(Exception):
        response = SimpleNamespace(status_code=403)

    class Client:
        def automatic_speech_recognition(self, *args, **kwargs):
            raise ForbiddenError("forbidden")

    service = HuggingFaceWhisperService()
    service._client_factory = lambda **kwargs: Client()

    with pytest.raises(RuntimeError, match="Inference Providers permission"):
        service.transcribe(Path("sample.wav"), "ar")
