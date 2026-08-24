import json
import wave
from contextlib import nullcontext
from pathlib import Path

from app.asr import COHERE_ARABIC_MODEL, CohereArabicService, SpeechmaticsService


def write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 160)


class FakeInputs(dict):
    def to(self, device, dtype=None):
        self["moved_to"] = (device, dtype)
        return self


def test_cohere_arabic_loads_once_and_preserves_fragment_duration(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    loads = {"processor": 0, "model": 0}
    conversion_commands = []

    class Torch:
        float16 = "float16"
        bfloat16 = "bfloat16"
        float32 = "float32"
        cuda = type("Cuda", (), {"is_available": staticmethod(lambda: False)})
        backends = type(
            "Backends",
            (),
            {"mps": type("Mps", (), {"is_available": staticmethod(lambda: False)})},
        )
        inference_mode = staticmethod(nullcontext)

    class Processor:
        @classmethod
        def from_pretrained(cls, model, **options):
            loads["processor"] += 1
            assert model == COHERE_ARABIC_MODEL
            assert options["token"] == "test-token"
            return cls()

        def __call__(self, audio, **options):
            assert len(audio) == 32000
            assert options["language"] == "ar"
            return FakeInputs(input_features="features")

        def decode(self, outputs, **options):
            assert options["language"] == "ar"
            return "قال الله تعالى إن مع العسر يسرا"

    class Model:
        @classmethod
        def from_pretrained(cls, model, **options):
            loads["model"] += 1
            assert options["dtype"] == "float32"
            return cls()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def generate(self, **inputs):
            assert inputs["moved_to"] == ("cpu", "float32")
            return ["tokens"]

    service = CohereArabicService()

    def load_audio(path, sampling_rate):
        assert Path(path).suffix == ".wav"
        assert Path(path).read_bytes()[:4] == b"RIFF"
        return [0.0] * (sampling_rate * 2)

    service._dependency_loader = lambda: (
        Torch,
        Processor,
        Model,
        load_audio,
    )
    audio = tmp_path / "fragment.webm"
    audio.write_bytes(b"audio")

    def convert(command, **options):
        conversion_commands.append(command)
        write_wav(Path(command[-1]))
        return type("Completed", (), {"returncode": 0, "stderr": ""})()

    service._command_runner = convert

    first = service.transcribe(audio, "ar")
    second = service.transcribe(audio, "ar")

    assert loads == {"processor": 1, "model": 1}
    assert len(conversion_commands) == 2
    assert conversion_commands[0][conversion_commands[0].index("-ac") + 1] == "1"
    assert conversion_commands[0][conversion_commands[0].index("-ar") + 1] == "16000"
    assert first == second
    assert first["segments"][0]["end"] == 2.0
    assert first["segments"][0]["asr_model"] == f"cohere:{COHERE_ARABIC_MODEL}"
    assert service.status()["loaded"] is True


def test_cohere_arabic_explains_gated_access_uses_shared_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "shared-whisper-token")

    class Processor:
        @classmethod
        def from_pretrained(cls, model, **options):
            assert options["token"] == "shared-whisper-token"
            raise RuntimeError("403: gated repo; user is not in the authorized list")

    class Torch:
        float16 = "float16"
        bfloat16 = "bfloat16"
        float32 = "float32"
        cuda = type("Cuda", (), {"is_available": staticmethod(lambda: False)})
        backends = type(
            "Backends",
            (),
            {"mps": type("Mps", (), {"is_available": staticmethod(lambda: False)})},
        )

    service = CohereArabicService()
    service._dependency_loader = lambda: (Torch, Processor, object, object)

    try:
        service.load_model()
    except RuntimeError as exc:
        message = str(exc)
        assert "shared HF_TOKEN is being used" in message
        assert "accept the access terms" in message
    else:
        raise AssertionError("gated model access must return an actionable error")


def test_speechmatics_reuses_client_and_returns_word_timings(monkeypatch, tmp_path):
    monkeypatch.setenv("SPEECHMATICS_API_KEY", "speech-key")
    factories = []
    captured_config = {}
    conversion_commands = []

    class Response:
        status_code = 201
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "id": "job-1",
                "status": "done",
                "json-v2": {
                    "results": [
                        {
                            "type": "word",
                            "start_time": 0.2,
                            "end_time": 0.7,
                            "alternatives": [
                                {"content": "السلام", "confidence": 0.9, "language": "ar"}
                            ],
                        },
                        {
                            "type": "word",
                            "start_time": 0.8,
                            "end_time": 1.3,
                            "alternatives": [
                                {"content": "عليكم", "confidence": 0.8, "language": "ar"}
                            ],
                        },
                        {
                            "type": "punctuation",
                            "alternatives": [{"content": "."}],
                        },
                    ]
                },
            }

    class Client:
        def post(self, url, files):
            captured_config.update(json.loads(files["config"][1]))
            return Response()

        def get(self, url):
            raise AssertionError("completed synchronous jobs do not need polling")

    def client_factory(**options):
        factories.append(options)
        assert options["headers"]["Authorization"] == "Bearer speech-key"
        return Client()

    service = SpeechmaticsService()
    service._client_factory = client_factory
    audio = tmp_path / "fragment.webm"
    audio.write_bytes(b"audio")

    def convert(command, **options):
        conversion_commands.append(command)
        write_wav(Path(command[-1]))
        return type("Completed", (), {"returncode": 0, "stderr": ""})()

    service._command_runner = convert

    first = service.transcribe(audio, "ar")
    second = service.transcribe(audio, "ar")

    assert len(factories) == 1
    assert len(conversion_commands) == 2
    assert conversion_commands[0][conversion_commands[0].index("-ac") + 1] == "1"
    assert conversion_commands[0][conversion_commands[0].index("-ar") + 1] == "16000"
    assert captured_config["transcription_config"]["model"] == "enhanced"
    assert captured_config["transcription_config"]["language"] == "ar"
    assert {"content": "القرآن"} in captured_config["transcription_config"]["additional_vocab"]
    assert first == second
    assert first["text"] == "السلام عليكم."
    assert first["confidence"] == 0.85
    assert first["segments"][0]["start"] == 0.2
    assert first["segments"][0]["end"] == 1.3
    assert first["segments"][0]["asr_model"] == "speechmatics:enhanced"


def test_speechmatics_requires_server_side_api_key(monkeypatch):
    monkeypatch.delenv("SPEECHMATICS_API_KEY", raising=False)
    service = SpeechmaticsService()

    assert service.status()["available"] is False
    try:
        service.transcribe(Path("missing.webm"), "ar")
    except RuntimeError as exc:
        assert "SPEECHMATICS_API_KEY" in str(exc)
    else:
        raise AssertionError("missing Speechmatics key must fail before reading audio")


def test_speechmatics_fetches_transcript_when_done_response_has_no_embedded_result(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("SPEECHMATICS_API_KEY", "speech-key")

    class Response:
        status_code = 200
        text = ""

        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    class Client:
        def post(self, url, files):
            return Response({"id": "job-2", "status": "done"})

        def get(self, url):
            assert "/jobs/job-2/transcript" in url
            return Response({
                "results": [
                    {
                        "type": "word",
                        "start_time": 0.0,
                        "end_time": 0.5,
                        "alternatives": [
                            {"content": "مرحبا", "confidence": 0.9, "language": "ar"}
                        ],
                    }
                ]
            })

    service = SpeechmaticsService()
    service._client_factory = lambda **options: Client()
    audio = tmp_path / "fragment.wav"
    write_wav(audio)

    result = service.transcribe(audio, "ar")

    assert result["text"] == "مرحبا"


def test_speechmatics_rejects_undecodable_browser_audio_before_api_call(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("SPEECHMATICS_API_KEY", "speech-key")
    service = SpeechmaticsService()
    service._client_factory = lambda **options: (_ for _ in ()).throw(
        AssertionError("invalid audio must not reach Speechmatics")
    )
    service._command_runner = lambda command, **options: type(
        "Completed",
        (),
        {"returncode": 1, "stderr": "invalid data found"},
    )()
    audio = tmp_path / "fragment.webm"
    audio.write_bytes(b"not-media")

    try:
        service.transcribe(audio, "ar")
    except RuntimeError as exc:
        assert "could not be decoded" in str(exc)
    else:
        raise AssertionError("invalid browser audio must fail before the API request")
