import os
from pathlib import Path
from typing import Any, Callable


WHISPER_MODEL_ALIASES = {
    "large-v3": "openai/whisper-large-v3",
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
}


class HuggingFaceWhisperService:
    def __init__(self) -> None:
        self._client_factory: Callable[..., Any] | None = None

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
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise RuntimeError("huggingface-hub is not installed") from exc

        token = self._token()
        if not token:
            raise RuntimeError(
                "Hugging Face Whisper requires HF_TOKEN with Inference Providers permission"
            )
        factory = self._client_factory or InferenceClient
        return factory(
            provider=os.getenv("HF_ASR_PROVIDER", "hf-inference"),
            token=token,
            timeout=float(os.getenv("HF_ASR_TIMEOUT_SECONDS", "120")),
        )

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


huggingface_whisper = HuggingFaceWhisperService()
