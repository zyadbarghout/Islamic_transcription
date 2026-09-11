import os
import subprocess
import tempfile
from contextlib import contextmanager
from importlib import metadata, util
from pathlib import Path
from threading import Lock
from typing import Any, Callable


WHISPER_MODEL_ALIASES = {
    "large-v3": "openai/whisper-large-v3",
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
}
COHERE_ARABIC_MODEL = "CohereLabs/cohere-transcribe-arabic-07-2026"


def _is_wave(path: Path) -> bool:
    try:
        header = path.read_bytes()[:12]
    except OSError:
        return False
    return len(header) == 12 and header[:4] == b"RIFF" and header[8:] == b"WAVE"


@contextmanager
def _prepared_pcm_wav(
    audio_path: Path,
    provider_name: str,
    temp_prefix: str,
    command_runner: Callable[..., Any] | None = None,
):
    """Convert browser containers to a decoder-safe mono 16 kHz PCM WAV."""
    if _is_wave(audio_path):
        yield audio_path
        return
    with tempfile.TemporaryDirectory(prefix=temp_prefix) as directory:
        converted = Path(directory) / "fragment.wav"
        command = [
            os.getenv("FFMPEG_BINARY", "ffmpeg"),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(converted),
        ]
        runner = command_runner or subprocess.run
        try:
            completed = runner(
                command,
                capture_output=True,
                text=True,
                timeout=float(os.getenv("AUDIO_CONVERSION_TIMEOUT_SECONDS", "30")),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Browser audio conversion failed: {exc}") from exc
        if completed.returncode != 0 or not _is_wave(converted):
            detail = str(getattr(completed, "stderr", "") or "invalid or unsupported audio")
            raise RuntimeError(
                f"Browser audio could not be decoded before {provider_name}: {detail.strip()}"
            )
        yield converted


class HuggingFaceWhisperService:
    def __init__(self) -> None:
        self._client_factory: Callable[..., Any] | None = None
        self._cached_client: Any | None = None
        self._client_lock = Lock()

    @staticmethod
    def _token() -> str | None:
        token = os.getenv("HF_TOKEN", "").strip()
        if token:
            return token
        try:
            from huggingface_hub import get_token

            return get_token()
        except ImportError:
            return None

    @staticmethod
    def resolve_model(requested_model: str | None = None) -> str:
        configured = os.getenv("HF_WHISPER_MODEL", "").strip()
        if configured:
            return configured
        if requested_model and "/" in requested_model:
            return requested_model
        return WHISPER_MODEL_ALIASES.get(requested_model or "large-v3", "openai/whisper-large-v3")

    @staticmethod
    def supports_model(requested_model: str | None) -> bool:
        if not requested_model:
            return True
        return requested_model in WHISPER_MODEL_ALIASES or "/" in requested_model

    def status(self) -> dict:
        try:
            import huggingface_hub  # noqa: F401
        except ImportError:
            return {
                "available": False,
                "configured": False,
                "model": self.resolve_model(),
                "provider": os.getenv("HF_ASR_PROVIDER", "hf-inference"),
                "reason": "huggingface-hub is not installed",
            }
        configured = bool(self._token())
        return {
            "available": configured,
            "configured": configured,
            "model": self.resolve_model(),
            "provider": os.getenv("HF_ASR_PROVIDER", "hf-inference"),
            "reason": None if configured else "HF_TOKEN is not configured",
        }

    def _client(self):
        token = self._token()
        if not token:
            raise RuntimeError(
                "Hugging Face Whisper requires HF_TOKEN with Inference Providers permission"
            )
        with self._client_lock:
            if self._cached_client is None:
                factory = self._client_factory
                if factory is None:
                    try:
                        from huggingface_hub import InferenceClient
                    except ImportError as exc:
                        raise RuntimeError("huggingface-hub is not installed") from exc
                    factory = InferenceClient
                self._cached_client = factory(
                    provider=os.getenv("HF_ASR_PROVIDER", "hf-inference"),
                    token=token,
                    timeout=float(os.getenv("HF_ASR_TIMEOUT_SECONDS", "120")),
                )
            return self._cached_client

    def warmup(self, model_name: str | None = None) -> dict:
        self._client()
        return {"provider": "huggingface", "model": self.resolve_model(model_name), "loaded": True}

    @staticmethod
    def _error_message(exc: Exception) -> str:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code in {401, 403}:
            return (
                "Hugging Face rejected the token. Create a token with Inference Providers "
                "permission and update HF_TOKEN"
            )
        if status_code == 402:
            return "Hugging Face inference credits are exhausted or billing is required"
        if status_code == 413:
            return "The audio fragment is too large for Hugging Face inference; use shorter fragments"
        if status_code == 429:
            return "Hugging Face is rate-limiting transcription; wait briefly and retry"
        if status_code == 503 or "timeout" in type(exc).__name__.lower():
            return "Hugging Face Whisper is temporarily unavailable or timed out"
        return f"Hugging Face Whisper failed: {exc}"

    @staticmethod
    def _field(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        model_name: str | None = None,
        initial_prompt: str | None = None,
    ) -> dict:
        del initial_prompt  # The hosted ASR contract does not currently accept prompts.
        model = self.resolve_model(model_name)
        try:
            result = self._client().automatic_speech_recognition(
                audio_path,
                model=model,
                extra_body={"return_timestamps": True},
            )
        except Exception as exc:
            raise RuntimeError(self._error_message(exc)) from exc

        text = str(self._field(result, "text", "") or "").strip()
        default_confidence = max(
            0.0, min(1.0, float(os.getenv("HF_ASR_DEFAULT_CONFIDENCE", "0.85")))
        )
        segments = []
        for chunk in self._field(result, "chunks", []) or []:
            chunk_text = str(self._field(chunk, "text", "") or "").strip()
            if not chunk_text:
                continue
            timestamp = self._field(chunk, "timestamp", None) or (0.0, 0.0)
            start = float(timestamp[0] or 0.0)
            end = float(timestamp[1] if len(timestamp) > 1 and timestamp[1] is not None else start)
            segments.append(
                {
                    "text": chunk_text,
                    "start": start,
                    "end": end,
                    "confidence": default_confidence,
                    "asr_model": f"huggingface:{model}",
                }
            )
        if not segments and text:
            segments.append(
                {
                    "text": text,
                    "start": 0.0,
                    "end": 0.0,
                    "confidence": default_confidence,
                    "asr_model": f"huggingface:{model}",
                }
            )
        return {
            "text": text or " ".join(item["text"] for item in segments),
            "language": None if language in (None, "", "auto") else language,
            "confidence": default_confidence,
            "segments": segments,
        }

class CohereArabicService:
    """Local Cohere Arabic ASR with one model instance reused across fragments."""

    def __init__(self) -> None:
        self.model: Any | None = None
        self.processor: Any | None = None
        self.model_name = os.getenv("COHERE_ASR_MODEL", COHERE_ARABIC_MODEL)
        self.device: str | None = None
        self.dtype: Any | None = None
        self.lock = Lock()
        self.loading = False
        self.last_error: str | None = None
        self._dependency_loader: Callable[[], tuple[Any, Any, Any, Any]] | None = None
        self._command_runner: Callable[..., Any] | None = None

    @staticmethod
    def _token() -> str | None:
        return HuggingFaceWhisperService._token()

    def _dependencies(self) -> tuple[Any, Any, Any, Any]:
        if self._dependency_loader:
            return self._dependency_loader()
        try:
            import torch
            from transformers import AutoProcessor, CohereAsrForConditionalGeneration
            from transformers.audio_utils import load_audio
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "Cohere Arabic ASR requires torch and transformers>=5.4.0"
            ) from exc
        return torch, AutoProcessor, CohereAsrForConditionalGeneration, load_audio

    def status(self) -> dict:
        if self._dependency_loader:
            dependencies_available = True
        else:
            try:
                transformers_version = tuple(
                    int(part)
                    for part in metadata.version("transformers").split(".")[:2]
                )
            except (metadata.PackageNotFoundError, ValueError):
                transformers_version = (0, 0)
            dependencies_available = (
                util.find_spec("torch") is not None
                and transformers_version >= (5, 4)
            )
        return {
            "available": dependencies_available,
            "configured": dependencies_available and bool(self._token() or self.model is not None),
            "model": self.model_name,
            "loaded": self.model is not None,
            "loading": self.loading,
            "device": self.device,
            "reason": (
                self.last_error
                or (None if dependencies_available else "torch or transformers>=5.4.0 is not installed")
                or (None if self._token() else "HF_TOKEN may be required to download the gated model")
            ),
        }

    @staticmethod
    def _resolve_device(torch: Any) -> str:
        configured = os.getenv("COHERE_ASR_DEVICE", "auto").strip().lower()
        if configured != "auto":
            return configured
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _resolve_dtype(torch: Any, device: str) -> Any:
        configured = os.getenv("COHERE_ASR_DTYPE", "auto").strip().lower()
        if configured == "float16":
            return torch.float16
        if configured == "bfloat16":
            return torch.bfloat16
        if configured == "float32":
            return torch.float32
        return torch.float16 if device in {"cuda", "mps"} else torch.float32

    @staticmethod
    def _load_error_message(exc: Exception) -> str:
        detail = str(exc)
        lowered = detail.lower()
        if "gatedrepoerror" in type(exc).__name__.lower() or any(
            marker in lowered
            for marker in (
                "gated repo",
                "not in the authorized list",
                "enable access to public gated repositories",
            )
        ):
            return (
                "The shared HF_TOKEN is being used, but its Hugging Face account has not "
                "accepted access to CohereLabs/cohere-transcribe-arabic-07-2026. Visit "
                "https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026 while "
                "signed in as that account, accept the access terms, then retry"
            )
        if "401" in detail or "unauthorized" in lowered:
            return "Hugging Face rejected HF_TOKEN while downloading the Cohere Arabic model"
        return f"Cohere Arabic ASR model loading failed: {detail}"

    def load_model(self, model_name: str | None = None) -> None:
        requested_model = model_name if model_name and "/" in model_name else self.model_name
        with self.lock:
            if self.model is not None and requested_model == self.model_name:
                return
            self.loading = True
            self.last_error = None
            try:
                torch, processor_class, model_class, _ = self._dependencies()
                device = self._resolve_device(torch)
                dtype = self._resolve_dtype(torch, device)
                token = self._token()
                download_options = {"token": token} if token else {}
                processor = processor_class.from_pretrained(requested_model, **download_options)
                model = model_class.from_pretrained(
                    requested_model,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                    **download_options,
                ).to(device)
                model.eval()
                self.processor = processor
                self.model = model
                self.model_name = requested_model
                self.device = device
                self.dtype = dtype
            except Exception as exc:
                self.last_error = self._load_error_message(exc)
                raise RuntimeError(self.last_error) from exc
            finally:
                self.loading = False

    def warmup(self, model_name: str | None = None) -> dict:
        self.load_model(model_name)
        return {
            "provider": "cohere",
            "model": self.model_name,
            "loaded": self.model is not None,
            "device": self.device,
        }

    @contextmanager
    def _prepared_audio(self, audio_path: Path):
        with _prepared_pcm_wav(
            audio_path,
            "Cohere Arabic ASR",
            "iltp-cohere-",
            self._command_runner,
        ) as prepared:
            yield prepared

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        model_name: str | None = None,
        initial_prompt: str | None = None,
    ) -> dict:
        del initial_prompt
        self.load_model(model_name)
        torch, _, _, load_audio = self._dependencies()
        with self._prepared_audio(audio_path) as prepared_audio:
            audio = load_audio(str(prepared_audio), sampling_rate=16000)
        duration = len(audio) / 16000
        requested_language = "ar" if language in (None, "", "auto") else language
        with self.lock:
            inputs = self.processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt",
                language=requested_language,
            )
            chunk_index = inputs.get("audio_chunk_index")
            inputs.to(self.device, dtype=self.dtype)
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=int(os.getenv("COHERE_ASR_MAX_NEW_TOKENS", "512")),
                )
            decode_options = {
                "skip_special_tokens": True,
                "language": requested_language,
            }
            if chunk_index is not None:
                decode_options["audio_chunk_index"] = chunk_index
            decoded = self.processor.decode(outputs, **decode_options)
        if isinstance(decoded, list):
            text = " ".join(str(item).strip() for item in decoded if str(item).strip())
        else:
            text = str(decoded or "").strip()
        confidence = max(
            0.0, min(1.0, float(os.getenv("COHERE_ASR_DEFAULT_CONFIDENCE", "0.88")))
        )
        segments = []
        if text:
            segments.append(
                {
                    "text": text,
                    "start": 0.0,
                    "end": duration,
                    "confidence": confidence,
                    "asr_model": f"cohere:{self.model_name}",
                }
            )
        return {
            "text": text,
            "language": requested_language,
            "confidence": confidence,
            "segments": segments,
        }


class SpeechmaticsService:
    """Speechmatics synchronous cloud transcription for captured fragments."""

    def __init__(self) -> None:
        self._client_factory: Callable[..., Any] | None = None
        self._cached_client: Any | None = None
        self._client_lock = Lock()
        self._command_runner: Callable[..., Any] | None = None

    @staticmethod
    def _api_key() -> str | None:
        return os.getenv("SPEECHMATICS_API_KEY", "").strip() or None

    @staticmethod
    def _base_url() -> str:
        return os.getenv(
            "SPEECHMATICS_BATCH_URL",
            "https://eu1.asr.api.speechmatics.com",
        ).rstrip("/")

    def status(self) -> dict:
        try:
            import httpx  # noqa: F401
            dependencies_available = True
        except ImportError:
            dependencies_available = False
        configured = bool(self._api_key())
        return {
            "available": dependencies_available and configured,
            "configured": configured,
            "model": os.getenv("SPEECHMATICS_MODEL", "enhanced"),
            "language": os.getenv("SPEECHMATICS_LANGUAGE", "ar"),
            "region_url": self._base_url(),
            "connection_ready": self._cached_client is not None,
            "reason": (
                None
                if dependencies_available and configured
                else "SPEECHMATICS_API_KEY is not configured"
                if dependencies_available
                else "httpx is not installed"
            ),
        }

    def _client(self):
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError("Speechmatics requires SPEECHMATICS_API_KEY")
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("Speechmatics requires httpx") from exc
        with self._client_lock:
            if self._cached_client is None:
                factory = self._client_factory or httpx.Client
                self._cached_client = factory(
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=float(os.getenv("SPEECHMATICS_TIMEOUT_SECONDS", "90")),
                )
            return self._cached_client

    def warmup(self, model_name: str | None = None) -> dict:
        del model_name
        self._client()
        return {
            "provider": "speechmatics",
            "model": os.getenv("SPEECHMATICS_MODEL", "enhanced"),
            "loaded": True,
        }

    @staticmethod
    def _is_wave(path: Path) -> bool:
        return _is_wave(path)

    @contextmanager
    def _prepared_audio(self, audio_path: Path):
        with _prepared_pcm_wav(
            audio_path,
            "Speechmatics",
            "iltp-speechmatics-",
            self._command_runner,
        ) as prepared:
            yield prepared

    @staticmethod
    def _raise_for_response(response: Any) -> None:
        try:
            response.raise_for_status()
        except Exception as exc:
            status = getattr(response, "status_code", None)
            if status in {401, 403}:
                message = "Speechmatics rejected the API key"
            elif status == 429:
                message = "Speechmatics is rate-limiting transcription"
            else:
                detail = getattr(response, "text", "") or str(exc)
                message = f"Speechmatics transcription failed: {detail}"
            raise RuntimeError(message) from exc

    @staticmethod
    def _transcript_payload(payload: dict) -> dict:
        if isinstance(payload.get("json-v2"), dict):
            return payload["json-v2"]
        return payload

    @staticmethod
    def _parse_transcript(payload: dict, configured_language: str) -> dict:
        words = []
        rendered = ""
        for result in payload.get("results", []):
            alternatives = result.get("alternatives") or []
            if not alternatives:
                continue
            alternative = alternatives[0]
            content = str(alternative.get("content", ""))
            if not content:
                continue
            if result.get("type") == "punctuation":
                rendered = rendered.rstrip() + content + " "
            else:
                rendered += content + " "
                words.append(
                    {
                        "start": float(result.get("start_time", 0) or 0),
                        "end": float(result.get("end_time", 0) or 0),
                        "confidence": float(alternative.get("confidence", 0.85) or 0.85),
                        "language": alternative.get("language"),
                    }
                )
        text = rendered.strip()
        confidence = (
            sum(item["confidence"] for item in words) / len(words)
            if words
            else float(os.getenv("SPEECHMATICS_DEFAULT_CONFIDENCE", "0.85"))
        )
        confidence = round(confidence, 6)
        language = next(
            (item["language"] for item in words if item.get("language")),
            configured_language,
        )
        segments = []
        if text:
            segments.append(
                {
                    "text": text,
                    "start": min((item["start"] for item in words), default=0.0),
                    "end": max((item["end"] for item in words), default=0.0),
                    "confidence": max(0.0, min(1.0, confidence)),
                    "asr_model": f"speechmatics:{os.getenv('SPEECHMATICS_MODEL', 'enhanced')}",
                }
            )
        return {
            "text": text,
            "language": language,
            "confidence": max(0.0, min(1.0, confidence)),
            "segments": segments,
        }

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        model_name: str | None = None,
        initial_prompt: str | None = None,
    ) -> dict:
        del model_name, initial_prompt
        if not self._api_key():
            raise RuntimeError("Speechmatics requires SPEECHMATICS_API_KEY")
        configured_language = os.getenv(
            "SPEECHMATICS_LANGUAGE",
            "ar" if language in (None, "", "auto") else str(language),
        )
        vocab = [
            value.strip()
            for value in os.getenv(
                "SPEECHMATICS_ADDITIONAL_VOCAB",
                "الله,القرآن,الحديث,الرسول,النبي,صلى الله عليه وسلم",
            ).split(",")
            if value.strip()
        ]
        config = {
            "type": "transcription",
            "transcription_config": {
                "model": os.getenv("SPEECHMATICS_MODEL", "enhanced"),
                "language": configured_language,
                "additional_vocab": [{"content": value} for value in vocab],
            },
        }
        wait_seconds = int(os.getenv("SPEECHMATICS_WAIT_SECONDS", "60"))
        with self._prepared_audio(audio_path) as prepared_audio:
            client = self._client()
            with prepared_audio.open("rb") as audio:
                response = client.post(
                    f"{self._base_url()}/v2/jobs/?wait={wait_seconds}&format=json-v2",
                    files={
                        "data_file": (prepared_audio.name, audio, "audio/wav"),
                        "config": (None, __import__("json").dumps(config), "application/json"),
                    },
                )
        self._raise_for_response(response)
        payload = response.json()
        status = payload.get("status")
        embedded_transcript = isinstance(payload.get("json-v2"), dict)
        if status in {"created", "done"} and not embedded_transcript and payload.get("id"):
            response = client.get(
                f"{self._base_url()}/v2/jobs/{payload['id']}/transcript"
                f"?wait={wait_seconds}&format=json-v2"
            )
            self._raise_for_response(response)
            payload = response.json()
        elif status in {"rejected", "deleted"}:
            raise RuntimeError(f"Speechmatics job ended with status '{status}'")
        transcript = self._transcript_payload(payload)
        return self._parse_transcript(transcript, configured_language)


huggingface_whisper = HuggingFaceWhisperService()
cohere_arabic = CohereArabicService()
speechmatics = SpeechmaticsService()
