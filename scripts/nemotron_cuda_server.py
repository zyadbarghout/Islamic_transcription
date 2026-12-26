#!/usr/bin/env python3
"""Nemotron streaming ASR sidecar for NVIDIA GPUs (NeMo + CUDA).

The CUDA counterpart of native/nemotron-edge (Swift, FluidAudio, Core ML on the
Apple Neural Engine). It speaks the same protocol, so the backend's
LocalNemotronClient works unchanged:

- ``GET /health``
- ``WS /v1/audio/stream``: JSON commands ``start`` / ``audio`` (base64 PCM16,
  16 kHz mono) / ``commit`` / ``discard`` per ``utterance_id``; events
  ``ready``, ``stream.started``, ``chunk.progress``, ``partial``, ``final``,
  ``stream.discarded`` and ``error``.

The model is NVIDIA's prompt-conditioned cache-aware FastConformer RNN-T
(``EncDecRNNTBPEModelWithPrompt``). Audio is processed in ``NEMOTRON_CHUNK_MS``
frames (560 ms) through NeMo's ``cache_aware_stream_step``, the Arabic language
prompt is applied exactly as NeMo's ``PromptStreamingMixin`` does, and a greedy
RNN-T loop (at most 10 symbols per frame, like FluidAudio) records each token's
encoder frame and probability. Those give the word timings and posteriors the
backend's caption boundaries and Cohere risk score use.

Run: ``uvicorn scripts.nemotron_cuda_server:app --host 127.0.0.1 --port 50062``
(``scripts/windows/start_nemotron.sh`` does this with the right environment).
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import logging
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

LOG = logging.getLogger("nemotron-cuda")
SAMPLE_RATE = 16_000
HOP_SAMPLES = 160  # 10 ms mel hop
ENCODER_FRAME_SECONDS = 0.08  # 8x subsampling of 10 ms frames
MAX_SYMBOLS_PER_FRAME = 10
# Mel frames at the live edge change once more audio arrives (STFT centring);
# leave them for the next chunk unless the utterance is being finished.
MEL_EDGE_MARGIN = 2
LANGUAGE_TAG = re.compile(r"^<[a-z]{2,3}(-[A-Za-z0-9]{2,4})?>$")


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("NEMOTRON_HOST", "127.0.0.1")
    port: int = int(os.getenv("NEMOTRON_PORT", "50062"))
    language: str = os.getenv("NEMOTRON_LANGUAGE", "ar-AR")
    chunk_ms: int = int(os.getenv("NEMOTRON_CHUNK_MS", "560"))
    pool_size: int = min(2, max(1, int(os.getenv("NEMOTRON_MANAGER_POOL_SIZE", "2"))))
    # A Hugging Face model id or a local .nemo checkpoint (fine-tuned models).
    model: str = os.getenv("NEMOTRON_NEMO_MODEL", "nvidia/nemotron-3.5-asr-streaming-0.6b")
    # The shipped 560 ms Core ML build used att_context_size [42, 13].
    att_context: str = os.getenv("NEMOTRON_ATT_CONTEXT", "42,13")
    dtype: str = os.getenv("NEMOTRON_DTYPE", "bfloat16")
    device: str = os.getenv("NEMOTRON_DEVICE", "cuda")


SETTINGS = Settings()


class StableTranscriptFrontier:
    """Port of native/nemotron-edge's StableTranscriptFrontier.

    A token advances only after it appears at the same frontier position in
    two consecutive snapshots, so a correction at the frontier costs one
    snapshot of latency but never suppresses later words.
    """

    def __init__(self) -> None:
        self.previous: list[str] = []
        self.committed: list[str] = []

    def observe(self, text: str) -> str | None:
        current = text.split()
        if not current:
            return None
        before = len(self.committed)
        if self.previous:
            frontier = len(self.committed)
            limit = min(len(self.previous), len(current))
            while frontier < limit and self.previous[frontier] == current[frontier]:
                self.committed.append(current[frontier])
                frontier += 1
        self.previous = current
        if len(self.committed) <= before:
            return None
        return " ".join(self.committed)


def posterior_summary(probabilities: list[float]) -> tuple[float | None, float | None, float | None]:
    values = sorted(p for p in probabilities if math.isfinite(p) and 0.0 <= p <= 1.0)
    if not values:
        return None, None, None
    p20 = values[min(len(values) - 1, int((len(values) - 1) * 0.20))]
    return sum(values) / len(values), p20, values[0]


def compact(event: dict[str, Any]) -> dict[str, Any]:
    # Swift's JSONEncoder omits nil optionals; keep the payloads identical.
    return {key: value for key, value in event.items() if value is not None}


class NemotronEngine:
    """One resident model shared by every utterance; GPU calls are serialized."""

    def __init__(self, settings: Settings) -> None:
        import torch
        from nemo.collections.asr.models import ASRModel

        self.torch = torch
        self.settings = settings
        self.lock = threading.Lock()
        device = torch.device(settings.device if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            LOG.warning("CUDA is not available; Nemotron runs on the CPU and will not keep up live")
        self.device = device
        if settings.model.endswith(".nemo") and os.path.exists(settings.model):
            model = ASRModel.restore_from(settings.model, map_location=device)
        else:
            model = ASRModel.from_pretrained(settings.model, map_location=device)
        model.eval()
        featurizer = getattr(model.preprocessor, "featurizer", None)
        if featurizer is not None:
            featurizer.dither = 0.0
            featurizer.pad_to = 0
        self.model = model
        self.compute_dtype = getattr(torch, settings.dtype) if device.type == "cuda" else torch.float32
        # The encoder (and the prompt kernel after it) runs in bfloat16 to
        # leave VRAM for Cohere on an 8 GB card. The mel front end, the LSTM
        # prediction network and the joint are small and stay in float32.
        for name in ("encoder", "prompt_kernel"):
            module = getattr(model, name, None)
            if module is not None:
                module.to(dtype=self.compute_dtype)
        # The checkpoint loads in float32; PyTorch keeps the freed half of it
        # reserved unless it is handed back, which is VRAM Cohere needs.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        normalize = str(model.cfg.preprocessor.get("normalize", "NA"))
        if normalize not in ("NA", "None", ""):
            LOG.warning("Preprocessor normalizes features (%s); streaming mel slices assume it does not", normalize)

        self._configure_streaming()
        self.blank = int(getattr(model.decoder, "blank_idx", model.joint.num_classes_with_blank - 1))
        self.language_tags = self._language_tag_ids()
        self.prompt_dictionary = dict(model.cfg.get("model_defaults", {}).get("prompt_dictionary") or {})
        LOG.info(
            "Nemotron ready on %s: chunk %d mel frames, pre-encode cache %s, %d language tags",
            device, self.chunk_frames, self.pre_encode_cache, len(self.language_tags),
        )

    def _configure_streaming(self) -> None:
        encoder = self.model.encoder
        context = [int(value) for value in self.settings.att_context.split(",")]
        try:
            encoder.set_default_att_context_size(context)
        except Exception as exc:  # the checkpoint may not list this context
            LOG.warning("att_context_size %s rejected (%s); using the model default", context, exc)
        chunk_encoder_frames = max(1, round(self.settings.chunk_ms / (ENCODER_FRAME_SECONDS * 1000)))
        try:
            encoder.setup_streaming_params(chunk_size=chunk_encoder_frames, shift_size=chunk_encoder_frames)
        except Exception as exc:
            LOG.warning("Chunk of %d encoder frames rejected (%s); using the model default", chunk_encoder_frames, exc)
            encoder.setup_streaming_params()
        cfg = encoder.streaming_cfg

        def pair(value: Any) -> tuple[int, int]:
            if isinstance(value, (list, tuple)):
                return int(value[0]), int(value[-1])
            return int(value), int(value)

        self.first_chunk_frames, self.chunk_frames = pair(cfg.chunk_size)
        self.first_shift_frames, self.shift_frames = pair(cfg.shift_size)
        self.first_pre_encode, self.pre_encode_cache = pair(cfg.pre_encode_cache_size)
        self.drop_extra = int(cfg.drop_extra_pre_encoded)
        # Fewer mel frames than one subsampling step yield no encoder output.
        sampling = getattr(getattr(encoder, "pre_encode", None), "get_sampling_frames", None)
        frames = sampling() if callable(sampling) else 8
        self.min_chunk_frames = int(frames[-1] if isinstance(frames, (list, tuple)) else frames)
        self.mel_features = int(self.model.cfg.preprocessor.get("features", 128))

    def _language_tag_ids(self) -> set[int]:
        tokenizer = self.model.tokenizer
        vocabulary = int(getattr(tokenizer, "vocab_size", 0) or 0)
        self.pieces: list[str] = []
        for token_id in range(vocabulary):
            try:
                self.pieces.append(tokenizer.ids_to_tokens([token_id])[0])
            except Exception:
                self.pieces.append("")
        return {token_id for token_id, piece in enumerate(self.pieces) if LANGUAGE_TAG.match(piece.lstrip("▁"))}

    def piece(self, token_id: int) -> str:
        return self.pieces[token_id] if 0 <= token_id < len(self.pieces) else ""

    def prompt_index(self, language: str) -> int:
        resolve = getattr(self.model, "resolve_prompt_language", None)
        if callable(resolve):
            return int(resolve(language))
        for key in (language, language.split("-")[0]):
            if key in self.prompt_dictionary:
                return int(self.prompt_dictionary[key])
        return int(self.prompt_dictionary.get("auto", 0))

    def initial_cache(self) -> tuple[Any, Any, Any]:
        channel, time_cache, length = self.model.encoder.get_initial_cache_state(batch_size=1)
        return (
            channel.to(self.device, self.compute_dtype),
            time_cache.to(self.device, self.compute_dtype),
            length.to(self.device),
        )

    def mel(self, samples: np.ndarray) -> Any:
        torch = self.torch
        audio = torch.from_numpy(samples).to(self.device, torch.float32).unsqueeze(0)
        length = torch.tensor([samples.shape[0]], device=self.device)
        features, _ = self.model.preprocessor(input_signal=audio, length=length)
        return features  # [1, mel, frames]

    def apply_prompt(self, encoded: Any, prompt_index: int) -> Any:
        """Condition encoder output on the language, as NeMo's PromptStreamingMixin does."""
        model = self.model
        if hasattr(model, "_apply_prompt_to_encoded") and hasattr(model, "set_inference_prompt"):
            model._inference_prompt_index = prompt_index
            return model._apply_prompt_to_encoded(encoded)
        if not getattr(model, "concat", False) or not hasattr(model, "prompt_kernel"):
            return encoded
        torch = self.torch
        states = encoded.transpose(1, 2)
        prompt = torch.zeros(states.shape[0], states.shape[1], int(model.num_prompts),
                             dtype=states.dtype, device=states.device)
        prompt[:, :, prompt_index] = 1.0
        return model.prompt_kernel(torch.cat([states, prompt], dim=-1)).to(states.dtype).transpose(1, 2)


@dataclass
class Utterance:
    id: str
    language: str
    prompt: int
    cache: tuple[Any, Any, Any]
    chunk_bytes: int
    started: float = field(default_factory=time.monotonic)
    samples: list[np.ndarray] = field(default_factory=list)
    sample_count: int = 0
    processed_samples: int = 0
    pending: bytearray = field(default_factory=bytearray)
    mel_index: int = 0  # mel frames consumed (NeMo's buffer_idx)
    step: int = 0
    frame_base: int = 0  # encoder frames emitted so far
    last_label: int | None = None
    hidden: Any = None
    tokens: list[tuple[int, int, float]] = field(default_factory=list)  # (id, encoder frame, probability)
    frontier: StableTranscriptFrontier = field(default_factory=StableTranscriptFrontier)
    revision: int = 0
    last_stable: str = ""
    last_raw: str = ""
    first_token_ms: int | None = None
    first_stable_token_ms: int | None = None
    closed: bool = False


class Streamer:
    """Turns PCM into partial/final events for one utterance at a time."""

    def __init__(self, engine: NemotronEngine) -> None:
        self.engine = engine

    def _elapsed_ms(self, utterance: Utterance) -> int:
        return int((time.monotonic() - utterance.started) * 1000)

    def audio(self, utterance: Utterance, pcm: bytes) -> list[dict]:
        if utterance.closed or len(pcm) < 2:
            return []
        utterance.pending.extend(pcm)
        events: list[dict] = []
        while len(utterance.pending) >= utterance.chunk_bytes:
            frame = bytes(utterance.pending[: utterance.chunk_bytes])
            del utterance.pending[: utterance.chunk_bytes]
            events += self._process(utterance, frame, final=False)
        return events

    def finish(self, utterance: Utterance) -> list[dict]:
        if utterance.closed:
            return []
        endpoint = time.monotonic()
        remainder = bytes(utterance.pending)
        utterance.pending.clear()
        # Trailing silence lets the last words clear the encoder's lookahead
        # and fill the final chunk; it is not counted as utterance audio.
        events = self._process(utterance, remainder, final=True, padding=SAMPLE_RATE * SETTINGS.chunk_ms // 1000)
        utterance.closed = True
        text = self._text(utterance)
        probabilities = [probability for _, _, probability in utterance.tokens]
        mean, p20, minimum = posterior_summary(probabilities)
        audio_seconds = utterance.sample_count / SAMPLE_RATE
        frames = [frame for token_id, frame, _ in utterance.tokens if token_id not in self.engine.language_tags]
        covered = ((max(frames) - min(frames) + 1) * ENCODER_FRAME_SECONDS) if frames else 0.0
        endpoint_ms = int((time.monotonic() - endpoint) * 1000)
        utterance.revision += 1
        events.append(compact({
            "type": "final",
            "utterance_id": utterance.id,
            "text": text,
            "stable_text": text,
            "revision": utterance.revision,
            "decode_ms": endpoint_ms,
            "audio_ms": utterance.sample_count * 1000 // SAMPLE_RATE,
            "processed_sample_offset": utterance.sample_count,
            "first_token_ms": utterance.first_token_ms,
            "first_stable_token_ms": utterance.first_stable_token_ms,
            "endpoint_to_final_ms": endpoint_ms,
            "token_posterior_mean": mean,
            "token_posterior_p20": p20,
            "token_posterior_min": minimum,
            "audio_coverage_ratio": min(1.0, covered / audio_seconds) if audio_seconds > 0 else None,
            "transcript_revision_rate": utterance.revision / audio_seconds if audio_seconds > 0 else None,
            "stable_tokens": self._stable_tokens(utterance, text),
        }))
        return events

    # -- decoding -------------------------------------------------------------

    def _process(self, utterance: Utterance, pcm: bytes, *, final: bool, padding: int = 0) -> list[dict]:
        if pcm:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            utterance.samples.append(samples)
            utterance.sample_count += samples.shape[0]
        if padding:
            utterance.samples.append(np.zeros(padding, dtype=np.float32))
        started = time.monotonic()
        with self.engine.lock:
            self._run_encoder(utterance, final=final)
        utterance.processed_samples = utterance.sample_count
        if final:
            return []
        chunk_ms = int((time.monotonic() - started) * 1000)
        events = [compact({
            "type": "chunk.progress",
            "utterance_id": utterance.id,
            "decode_ms": chunk_ms,
            "audio_ms": utterance.processed_samples * 1000 // SAMPLE_RATE,
            "processed_sample_offset": utterance.processed_samples,
            "chunk_inference_ms": chunk_ms,
        })]
        if utterance.tokens:
            partial = self._partial(utterance, chunk_ms)
            if partial is not None:
                events.append(partial)
        return events

    def _run_encoder(self, utterance: Utterance, *, final: bool) -> None:
        engine = self.engine
        torch = engine.torch
        if not utterance.samples:
            return
        audio = np.concatenate(utterance.samples) if len(utterance.samples) > 1 else utterance.samples[0]
        utterance.samples = [audio]
        # Recompute mel only from shortly before the pre-encode cache: a mel
        # frame depends on +-200 samples, so frames away from the slice's left
        # edge equal the full-signal frames.
        guard = 4
        first_needed = max(0, utterance.mel_index - engine.pre_encode_cache - guard)
        offset_frames = first_needed
        mel = engine.mel(audio[offset_frames * HOP_SAMPLES:])
        total_frames = offset_frames + int(mel.shape[-1])
        available = total_frames if final else total_frames - MEL_EDGE_MARGIN

        with torch.inference_mode():
            while utterance.mel_index < available:
                first = utterance.step == 0
                chunk = engine.first_chunk_frames if first else engine.chunk_frames
                shift = engine.first_shift_frames if first else engine.shift_frames
                end = utterance.mel_index + chunk
                if end > available and not final:
                    break
                end = min(end, available)
                # On the final pass a remainder too short for the encoder is
                # dropped (it is padding silence), so the chunk before it is last.
                is_last = final and (end >= available or available - end < engine.min_chunk_frames)
                if final and not first and end - utterance.mel_index < engine.min_chunk_frames:
                    break
                local_start = utterance.mel_index - offset_frames
                audio_chunk = mel[:, :, local_start: end - offset_frames]
                if first:
                    cache_frames = engine.first_pre_encode
                    pre = torch.zeros((1, engine.mel_features, cache_frames), device=mel.device, dtype=mel.dtype)
                else:
                    cache_frames = engine.pre_encode_cache
                    cache_start = max(0, utterance.mel_index - cache_frames)
                    pre = mel[:, :, cache_start - offset_frames: local_start]
                    if pre.shape[-1] < cache_frames:
                        zeros = torch.zeros((1, engine.mel_features, cache_frames - pre.shape[-1]),
                                            device=mel.device, dtype=mel.dtype)
                        pre = torch.cat([zeros, pre], dim=-1)
                signal = torch.cat([pre, audio_chunk], dim=-1).to(engine.compute_dtype)
                length = torch.tensor([signal.shape[-1]], device=signal.device)
                channel, time_cache, cache_length = utterance.cache
                encoded, encoded_length, channel, time_cache, cache_length = (
                    engine.model.encoder.cache_aware_stream_step(
                        processed_signal=signal,
                        processed_signal_length=length,
                        cache_last_channel=channel,
                        cache_last_time=time_cache,
                        cache_last_channel_len=cache_length,
                        keep_all_outputs=is_last,
                        drop_extra_pre_encoded=0 if first else engine.drop_extra,
                    )
                )
                utterance.cache = (channel, time_cache, cache_length)
                encoded = engine.apply_prompt(encoded, utterance.prompt).float()
                frames = int(encoded_length[0])
                self._greedy(utterance, encoded[:, :, :frames].transpose(1, 2))
                utterance.frame_base += frames
                utterance.mel_index += shift
                utterance.step += 1
                if is_last:
                    break

    def _greedy(self, utterance: Utterance, encoded: Any) -> None:
        """Greedy RNN-T decode recording each token's frame and probability."""
        engine = self.engine
        torch = engine.torch
        model = engine.model
        for t in range(encoded.shape[1]):
            frame = encoded[:, t: t + 1, :]
            for _ in range(MAX_SYMBOLS_PER_FRAME):
                if utterance.last_label is None:
                    prediction, hidden = model.decoder.predict(None, utterance.hidden, add_sos=False, batch_size=1)
                else:
                    label = torch.full((1, 1), utterance.last_label, dtype=torch.long, device=encoded.device)
                    prediction, hidden = model.decoder.predict(label, utterance.hidden, add_sos=False, batch_size=1)
                logits = model.joint.joint(frame, prediction)[0, 0, 0, :].float()
                probabilities = torch.softmax(logits, dim=-1)
                token = int(torch.argmax(probabilities))
                if token == engine.blank:
                    break
                utterance.tokens.append((token, utterance.frame_base + t, float(probabilities[token])))
                utterance.last_label = token
                utterance.hidden = hidden

    # -- text and events ------------------------------------------------------

    def _text(self, utterance: Utterance) -> str:
        ids = [token_id for token_id, _, _ in utterance.tokens if token_id not in self.engine.language_tags]
        if not ids:
            return ""
        return self.engine.model.tokenizer.ids_to_text(ids).strip()

    def _partial(self, utterance: Utterance, chunk_ms: int) -> dict | None:
        text = self._text(utterance)
        if not text:
            return None
        if utterance.first_token_ms is None:
            utterance.first_token_ms = self._elapsed_ms(utterance)
        observed = utterance.frontier.observe(text)
        stable = observed if observed is not None else utterance.last_stable
        if stable == utterance.last_stable and text == utterance.last_raw:
            return None
        if observed is not None and utterance.first_stable_token_ms is None:
            utterance.first_stable_token_ms = self._elapsed_ms(utterance)
        utterance.last_raw = text
        utterance.last_stable = stable
        utterance.revision += 1
        return compact({
            "type": "partial",
            "utterance_id": utterance.id,
            "text": text,
            "stable_text": stable,
            "revision": utterance.revision,
            "decode_ms": chunk_ms,
            "audio_ms": utterance.processed_samples * 1000 // SAMPLE_RATE,
            "processed_sample_offset": utterance.processed_samples,
            "first_token_ms": utterance.first_token_ms,
            "first_stable_token_ms": utterance.first_stable_token_ms,
            "chunk_inference_ms": chunk_ms,
            "stable_tokens": self._stable_tokens(utterance, stable),
        })

    def _stable_tokens(self, utterance: Utterance, text: str) -> list[dict]:
        words = text.split()
        if not words or not utterance.tokens:
            return []
        groups: list[list[float]] = []  # [start, end, probabilities...]
        probabilities: list[list[float]] = []
        for token_id, frame, probability in utterance.tokens:
            if token_id in self.engine.language_tags:
                continue
            piece = self.engine.piece(token_id)
            if not piece or piece in ("<blank>", "<pad>"):
                continue
            start = frame * ENCODER_FRAME_SECONDS
            end = start + ENCODER_FRAME_SECONDS
            if piece.startswith("▁") or piece.startswith(" ") or not groups:
                groups.append([start, end])
                probabilities.append([probability])
            else:
                groups[-1][1] = end
                probabilities[-1].append(probability)
        result = []
        for index in range(min(len(words), len(groups))):
            values = [p for p in probabilities[index] if math.isfinite(p)]
            result.append({
                "text": words[index],
                "start_seconds": groups[index][0],
                "end_seconds": groups[index][1],
                "stable": True,
                "posterior": sum(values) / len(values) if values else None,
            })
        return result


ENGINE: NemotronEngine | None = None
SLOTS: asyncio.Semaphore | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global ENGINE, SLOTS
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ENGINE = await asyncio.to_thread(NemotronEngine, SETTINGS)
    SLOTS = asyncio.Semaphore(SETTINGS.pool_size)
    # One warm-up utterance so the first live chunk does not pay for CUDA
    # kernel selection.
    warm = Streamer(ENGINE)
    utterance = _new_utterance(ENGINE, "warm-up", SETTINGS.language)
    noise = (np.random.default_rng(0).standard_normal(SAMPLE_RATE * 2) * 300).astype("<i2").tobytes()
    await asyncio.to_thread(warm.audio, utterance, noise)
    await asyncio.to_thread(warm.finish, utterance)
    if ENGINE.device.type == "cuda":
        # Drop what the warm-up and kernel selection reserved but no longer use.
        gc.collect()
        ENGINE.torch.cuda.empty_cache()
    yield
    ENGINE = None


def _new_utterance(engine: NemotronEngine, utterance_id: str, language: str | None) -> Utterance:
    selected = "ar-AR" if (language or "").startswith("ar") else SETTINGS.language
    with engine.lock:
        cache = engine.initial_cache()
    return Utterance(
        id=utterance_id,
        language=selected,
        prompt=engine.prompt_index(selected),
        cache=cache,
        chunk_bytes=SAMPLE_RATE * 2 * SETTINGS.chunk_ms // 1000,
    )


app = FastAPI(title="Bayān Nemotron CUDA sidecar", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok" if ENGINE is not None else "loading",
        "streaming_pcm": "true",
        "model_resident": "true" if ENGINE is not None else "false",
        "chunk_ms": str(SETTINGS.chunk_ms),
        "language": SETTINGS.language,
        "manager_pool_size": str(SETTINGS.pool_size),
        "provider": "nemotron-cuda",
    }


@app.websocket("/v1/audio/stream")
async def stream(socket: WebSocket) -> None:
    await socket.accept()
    if ENGINE is None or SLOTS is None:
        await socket.send_text(json.dumps({"type": "error", "detail": "model is still loading"}))
        await socket.close()
        return
    engine, slots = ENGINE, SLOTS
    streamer = Streamer(engine)
    send_lock = asyncio.Lock()
    utterances: dict[str, Utterance] = {}
    holders: dict[str, bool] = {}  # utterance id -> holds a slot
    finishing: set[asyncio.Task] = set()

    async def send(events: list[dict]) -> None:
        async with send_lock:
            for event in events:
                await socket.send_text(json.dumps(event, ensure_ascii=False))

    async def release(utterance_id: str) -> None:
        if holders.pop(utterance_id, False):
            slots.release()

    async def finish(utterance: Utterance) -> None:
        try:
            await send(await asyncio.to_thread(streamer.finish, utterance))
        except Exception as exc:
            LOG.exception("final decode failed")
            await send([{"type": "error", "utterance_id": utterance.id, "detail": str(exc)}])
        finally:
            await release(utterance.id)

    await send([{"type": "ready"}])
    try:
        while True:
            try:
                command = json.loads(await socket.receive_text())
            except json.JSONDecodeError as exc:
                await send([{"type": "error", "detail": f"invalid command: {exc}"}])
                continue
            kind = command.get("type")
            utterance_id = command.get("utterance_id")
            if not utterance_id:
                await send([{"type": "error", "detail": "utterance_id is required"}])
                continue
            if kind == "start":
                previous = utterances.pop(utterance_id, None)
                if previous is not None:
                    previous.closed = True
                    await release(utterance_id)
                # Two utterances at most: a committed one may still be
                # finishing while the next one already streams.
                await slots.acquire()
                holders[utterance_id] = True
                try:
                    utterances[utterance_id] = await asyncio.to_thread(
                        _new_utterance, engine, utterance_id, command.get("language"))
                except Exception as exc:
                    await release(utterance_id)
                    await send([{"type": "error", "utterance_id": utterance_id, "detail": str(exc)}])
                    continue
                await send([{"type": "stream.started", "utterance_id": utterance_id,
                             "audio_ms": 0, "processed_sample_offset": 0}])
            elif kind == "audio":
                utterance = utterances.get(utterance_id)
                try:
                    pcm = base64.b64decode(command.get("pcm") or "", validate=True)
                except ValueError:
                    pcm = b""
                if utterance is None or not pcm:
                    await send([{"type": "error", "utterance_id": utterance_id,
                                 "detail": "audio arrived before start or had invalid PCM"}])
                    continue
                try:
                    await send(await asyncio.to_thread(streamer.audio, utterance, pcm))
                except Exception as exc:
                    LOG.exception("chunk decode failed")
                    await send([{"type": "error", "utterance_id": utterance_id, "detail": str(exc)}])
            elif kind == "commit":
                utterance = utterances.pop(utterance_id, None)
                if utterance is None:
                    await send([{"type": "error", "utterance_id": utterance_id, "detail": "unknown utterance"}])
                    continue
                task = asyncio.create_task(finish(utterance))
                finishing.add(task)
                task.add_done_callback(finishing.discard)
            elif kind == "discard":
                utterance = utterances.pop(utterance_id, None)
                if utterance is not None:
                    utterance.closed = True
                    await release(utterance_id)
                await send([{"type": "stream.discarded", "utterance_id": utterance_id}])
            else:
                await send([{"type": "error", "utterance_id": utterance_id,
                             "detail": f"unsupported command: {kind}"}])
    except WebSocketDisconnect:
        pass
    finally:
        for utterance_id, utterance in list(utterances.items()):
            utterance.closed = True
            await release(utterance_id)
        for task in list(finishing):
            await asyncio.gather(task, return_exceptions=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=SETTINGS.host, port=SETTINGS.port, log_level="info", access_log=False)
