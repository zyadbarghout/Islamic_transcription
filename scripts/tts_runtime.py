"""Qwen3-TTS engines for spoken translation: MLX on a Mac, CUDA on a PC.

Both expose the same small surface to scripts/tts_server.py:

- ``register_voice(voice_id, wav)`` caches a speaker from a reference
  recording (a path or an open file). Cloning uses the speaker-embedding
  ("x-vector") mode, which needs no transcript. That suits an Arabic reference
  with English/German output.
- ``stream(text, language, voice_id)`` yields float32 mono chunks at
  ``sample_rate`` (24 kHz). MLX streams within a sentence, and so does CUDA
  with the optional faster-qwen3-tts package. Qwen's own CUDA package returns
  whole clips, so it is fed one sentence at a time.

``voice_id=None`` is the neutral voice. The Base model has no built-in
speaker: unconditioned, it picks a new timbre per caption (median pitch
90-209 Hz across six captions). So the neutral voice is cloned from
``assets/tts/neutral-voice.flac``, a synthetic voice the model itself made
(no real person), which held 96-117 Hz across twelve captions.
``TTS_NEUTRAL_REFERENCE`` overrides it.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 24_000
NEUTRAL_REFERENCE = ROOT / "assets" / "tts" / "neutral-voice.flac"
# Phase 0 on the M1 Pro (docs/evaluation.md): the 0.6B Base model quantized to
# 6 bits locally by install_tts.sh keeps up with English and German together
# (0.60 s per audio second with cloning, 1.3 GB). bf16 needs 0.76.
MAC_MODEL_DIR = ROOT / "models" / "qwen3-tts-0.6b-base-6bit"


def default_model() -> str:
    import sys

    if os.getenv("TTS_MODEL"):
        return os.environ["TTS_MODEL"]
    if sys.platform == "darwin":
        return str(MAC_MODEL_DIR) if MAC_MODEL_DIR.is_dir() else "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
    return "Qwen/Qwen3-TTS-12Hz-0.6B-Base"


def neutral_reference() -> Path | None:
    configured = os.getenv("TTS_NEUTRAL_REFERENCE")
    path = Path(configured) if configured else NEUTRAL_REFERENCE
    return path if path.is_file() else None
LANGUAGES = {"en": "english", "de": "german"}
# Not after a number: "am 3. Januar" is one sentence in German.
SENTENCE_END = re.compile(r"(?<=[.!?;:])(?<!\d\.)\s+")


# The voice's measured speaking rate (words per second, phase 0) and the codec
# frame rate. Qwen3-TTS sometimes fails to stop after a sentence, most often
# with a voice cloned from live audio: in the first live test one German
# caption kept generating for minutes and speech fell 100 s behind.
WORDS_PER_SECOND = {"en": 2.97, "de": 2.55}
CODEC_FRAMES_PER_SECOND = 12.5


def max_speech_seconds(text: str, language: str) -> float:
    """Generous upper bound for how long speaking ``text`` can take."""
    expected = len(text.split()) / WORDS_PER_SECOND.get(language, 2.5)
    return expected * 1.8 + 1.5


def sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_END.split(text.strip()) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def load_reference(source: str | Path | BinaryIO) -> np.ndarray:
    import soundfile

    audio, rate = soundfile.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        # Linear resampling is enough for a speaker embedding.
        positions = np.linspace(0, len(audio) - 1, int(len(audio) * SAMPLE_RATE / rate))
        audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
    return audio


class MlxEngine:
    backend = "mlx"

    def __init__(self, model_id: str) -> None:
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        self.mx = mx
        self.model_id = model_id
        self.model = load_model(model_id)
        self._slim(self.model)
        self.sample_rate = int(getattr(self.model, "sample_rate", SAMPLE_RATE))
        self.languages = [code for code, name in LANGUAGES.items()
                          if name in getattr(self.model, "supported_languages", [name])]
        self.voices: dict[str, object] = {}
        self.lock = threading.Lock()
        speakers = getattr(self.model.config, "spk_id", None) or {}
        wanted = os.getenv("TTS_NEUTRAL_SPEAKER", "").lower()
        self.neutral_speaker = wanted if wanted and wanted in speakers else None
        reference = neutral_reference()
        if self.neutral_speaker is None and reference is not None:
            self.register_voice("__neutral__", reference)

    def _slim(self, model) -> None:
        """Hold 0.96 GB instead of 1.83 GB (peak 1.73 instead of 2.31), same speed.

        - The 152k-word text embedding stayed 16-bit (594 MB) when the rest
          was quantized: 6 bits like the rest. Only spoken words are looked up.
        - The audio decoder ran in 32-bit (436 MB); 16-bit matches it to
          57 dB SNR on real speech codes, inaudible.
        - The audio encoder (215 MB) only serves cloning with a transcript of
          the reference; voices here are cloned from the speaker embedding.
        Listening test 2026-11-03: indistinguishable.
        """
        import mlx.nn as nn
        from mlx.utils import tree_map

        mx = self.mx
        talker = getattr(getattr(model, "talker", None), "model", None)
        if talker is not None and isinstance(getattr(talker, "text_embedding", None), nn.Embedding):
            nn.quantize(
                talker, group_size=64, bits=6,
                class_predicate=lambda path, module: path == "text_embedding" and isinstance(module, nn.Embedding),
            )
        tokenizer = getattr(model, "speech_tokenizer", None)
        decoder = getattr(tokenizer, "decoder", None)
        if decoder is not None:
            decoder.update(tree_map(
                lambda value: value.astype(mx.float16) if value.dtype == mx.float32 else value,
                decoder.parameters(),
            ))
        if tokenizer is not None and getattr(tokenizer, "encoder_model", None) is not None:
            tokenizer.encoder_model = None
        mx.eval(model.parameters())
        mx.clear_cache()
        # Streaming decode frees differently sized buffers every step; MLX
        # kept ~1 GB of them while speaking. 512 MB keeps the same speed
        # (0.524 vs 0.522 s per second of speech).
        mx.set_cache_limit(512 * 1024**2)

    def register_voice(self, voice_id: str, wav: str | Path | BinaryIO) -> None:
        reference = self.mx.array(load_reference(wav))
        with self.lock:
            embedding = self.model.extract_speaker_embedding(reference)
            self.mx.eval(embedding)
        self.voices[voice_id] = (reference, embedding)

    def stream(self, text: str, language: str, voice_id: str | None) -> Iterator[np.ndarray]:
        kwargs: dict = {
            "lang_code": LANGUAGES.get(language, "auto"),
            "stream": True,
            "max_tokens": max(25, int(max_speech_seconds(text, language) * CODEC_FRAMES_PER_SECOND)),
            # Seconds of audio per streamed chunk: shorter starts sooner, longer
            # costs less decoder overlap (see docs/spoken-translation.md).
            "streaming_interval": float(os.getenv("TTS_STREAM_INTERVAL", "0.32")),
        }
        voice = self.voices.get(voice_id or "") or (None if self.neutral_speaker else self.voices.get("__neutral__"))
        if voice is not None:
            reference, embedding = voice
            kwargs["ref_audio"] = reference
        elif self.neutral_speaker:
            kwargs["voice"] = self.neutral_speaker
        with self.lock:
            original = self.model.extract_speaker_embedding
            if voice is not None:
                # The embedding was computed at registration; reuse it.
                self.model.extract_speaker_embedding = lambda *_args, **_kwargs: embedding
            try:
                for result in self.model.generate(text=text, **kwargs):
                    yield np.asarray(result.audio, dtype=np.float32)
            finally:
                self.model.extract_speaker_embedding = original


class CudaEngine:
    backend = "cuda"

    def __init__(self, model_id: str) -> None:
        import torch

        self.torch = torch
        self.model_id = model_id
        dtype = getattr(torch, os.getenv("TTS_DTYPE", "bfloat16"))
        self.model = self._load(dtype)
        if not self._embedding_in_ram():
            self.model = self._load(dtype)
        self.sample_rate = SAMPLE_RATE
        supported = [name.lower() for name in getattr(self.model, "get_supported_languages", lambda: [])()]
        self.languages = [code for code, name in LANGUAGES.items() if not supported or name in supported]
        self.voices: dict[str, object] = {}
        self.lock = threading.Lock()
        reference = neutral_reference()
        if reference is not None:
            self.register_voice("__neutral__", reference)

    def _load(self, dtype):
        from qwen_tts import Qwen3TTSModel

        return Qwen3TTSModel.from_pretrained(self.model_id, device_map="cuda:0", dtype=dtype)

    def _embedding_in_ram(self) -> bool:
        """Keep the 152k-word text embedding (594 MB in bf16) in system RAM.

        The Mac stores it in 6 bits; on the PC the 8 GB card is the limit and
        the 16 GB of RAM is not, and it is only a row lookup per word. The
        decoder already loads in bf16 here, and the audio encoder must stay:
        qwen-tts runs it whenever a voice is registered. Checked with one
        short sentence; False puts the model back as loaded.
        """

        torch = self.torch
        talker = getattr(getattr(self.model, "model", None), "talker", None)
        inner = getattr(talker, "model", None)
        embedding = getattr(inner, "text_embedding", None)
        if not isinstance(embedding, torch.nn.Embedding):
            return True
        device = embedding.weight.device

        class RamEmbedding(torch.nn.Module):
            def __init__(self, table: torch.nn.Embedding) -> None:
                super().__init__()
                self.table = table.to("cpu")

            @property
            def weight(self):
                return self.table.weight

            def forward(self, ids):
                return self.table(ids.to("cpu")).to(device)

        try:
            inner.text_embedding = RamEmbedding(embedding)
            torch.cuda.empty_cache()
            reference = neutral_reference()
            if reference is not None:
                prompt = self.model.create_voice_clone_prompt(
                    ref_audio=(load_reference(reference), SAMPLE_RATE), ref_text=None, x_vector_only_mode=True,
                )
                self.model.generate_voice_clone(
                    text="Test.", language="English", voice_clone_prompt=prompt, max_new_tokens=25,
                )
            print("TTS text embedding kept in RAM (about 0.6 GB less GPU memory)", flush=True)
            return True
        except Exception as exc:
            print(f"TTS text embedding in RAM failed ({exc!r}); reloading with it on the GPU", flush=True)
            self.model = None
            torch.cuda.empty_cache()
            return False

    def _release_gpu_cache(self) -> None:
        # PyTorch keeps freed blocks for reuse; Cohere and Nemotron run in
        # other processes on the same 8 GB card. (The Mac caps MLX's cache.)
        self.torch.cuda.empty_cache()

    def register_voice(self, voice_id: str, wav: str | Path | BinaryIO) -> None:
        reference = load_reference(wav)
        with self.lock:
            prompt = self.model.create_voice_clone_prompt(
                ref_audio=(reference, SAMPLE_RATE), ref_text=None, x_vector_only_mode=True,
            )
            self._release_gpu_cache()
        self.voices[voice_id] = prompt

    def stream(self, text: str, language: str, voice_id: str | None) -> Iterator[np.ndarray]:
        prompt = self.voices.get(voice_id or "") or self.voices.get("__neutral__")
        if prompt is None:
            raise RuntimeError("No voice: assets/tts/neutral-voice.flac is missing and no voice is registered")
        for sentence in sentences(text):
            limit = max(25, int(max_speech_seconds(sentence, language) * CODEC_FRAMES_PER_SECOND))
            with self.lock:
                try:
                    wavs, rate = self.model.generate_voice_clone(
                        text=sentence, language=LANGUAGES.get(language, "auto").title(),
                        voice_clone_prompt=prompt, max_new_tokens=limit,
                    )
                except TypeError:  # a qwen-tts without max_new_tokens
                    wavs, rate = self.model.generate_voice_clone(
                        text=sentence, language=LANGUAGES.get(language, "auto").title(),
                        voice_clone_prompt=prompt,
                    )
            self._release_gpu_cache()
            audio = np.asarray(wavs[0], dtype=np.float32)
            if rate != SAMPLE_RATE:
                positions = np.linspace(0, len(audio) - 1, int(len(audio) * SAMPLE_RATE / rate))
                audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
            yield audio


class StreamingCudaEngine(CudaEngine):
    """faster-qwen3-tts: the first sound comes while the sentence is still being
    made. Its authors measured 0.4 s instead of 2.7 s on an RTX 4060."""

    def _load(self, dtype):
        from faster_qwen3_tts import FasterQwen3TTS

        self.faster = FasterQwen3TTS.from_pretrained(self.model_id, device="cuda", dtype=dtype)
        return self.faster.model  # the plain model: registers voices

    def _embedding_in_ram(self) -> bool:
        # shortcut: the text embedding stays on the GPU (0.6 GB more), move it
        # once its compiled graphs are known to work with it in RAM.
        return True

    def stream(self, text: str, language: str, voice_id: str | None) -> Iterator[np.ndarray]:
        prompt = self.voices.get(voice_id or "") or self.voices.get("__neutral__")
        if prompt is None:
            raise RuntimeError("No voice: assets/tts/neutral-voice.flac is missing and no voice is registered")
        for sentence in sentences(text):
            limit = max(25, int(max_speech_seconds(sentence, language) * CODEC_FRAMES_PER_SECOND))
            with self.lock:
                for audio, _rate, _timing in self.faster.generate_voice_clone_streaming(
                    text=sentence, language=LANGUAGES.get(language, "auto").title(),
                    voice_clone_prompt={"ref_spk_embedding": [prompt[0].ref_spk_embedding]},
                    max_new_tokens=limit, chunk_size=4,  # 0.32 s of sound at a time
                ):
                    yield np.asarray(audio, dtype=np.float32)
        self._release_gpu_cache()


def load_tts(model_id: str | None = None, backend: str | None = None):
    import sys
    from importlib.util import find_spec

    model_id = model_id or default_model()
    backend = backend or os.getenv("TTS_BACKEND") or ("mlx" if sys.platform == "darwin" else "cuda")
    if backend == "mlx":
        return MlxEngine(model_id)
    return StreamingCudaEngine(model_id) if find_spec("faster_qwen3_tts") else CudaEngine(model_id)
