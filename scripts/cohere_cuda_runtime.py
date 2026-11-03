"""Cohere Transcribe Arabic on CUDA (transformers), shaped like the MLX model.

``scripts/cohere_verification.py`` drives the model through four methods of
mlx_audio's Cohere model: ``_validate_language``, ``_to_mono``,
``_prepare_segments`` and ``_transcribe_waveforms_batched``. This class offers
the same four on PyTorch, so the verification logic (overlapping windows,
retries, completeness evidence) is shared by the Mac and the CUDA PC.

Windowing matches mlx_audio: clips up to 35 s are decoded whole; longer audio
is cut at the quietest 0.1 s inside the last 5 s of each 35 s clip.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000
MAX_AUDIO_CLIP_S = 35.0
OVERLAP_CHUNK_SECOND = 5.0
MIN_ENERGY_WINDOW_SAMPLES = 1_600


def _quietest_split(waveform: np.ndarray, start: int, end: int) -> int:
    segment = waveform[start:end]
    usable = (segment.shape[0] // MIN_ENERGY_WINDOW_SAMPLES) * MIN_ENERGY_WINDOW_SAMPLES
    if segment.shape[0] <= MIN_ENERGY_WINDOW_SAMPLES or usable <= 0:
        return (start + end) // 2
    windows = segment[:usable].reshape(-1, MIN_ENERGY_WINDOW_SAMPLES)
    energies = np.mean(windows * windows, axis=1)
    return start + int(np.argmin(energies)) * MIN_ENERGY_WINDOW_SAMPLES


def split_audio_chunks_energy(waveform: np.ndarray) -> list[tuple[int, int]]:
    chunk = int(round(MAX_AUDIO_CLIP_S * SAMPLE_RATE))
    context = int(round(OVERLAP_CHUNK_SECOND * SAMPLE_RATE))
    total = waveform.shape[0]
    if total <= chunk:
        return [(0, total)]
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < total:
        if start + chunk >= total:
            chunks.append((start, total))
            break
        split = _quietest_split(waveform, max(start, start + chunk - context), min(start + chunk, total))
        split = max(start + 1, min(split, total))
        chunks.append((start, split))
        start = split
    return chunks


class CohereCudaModel:
    def __init__(self, model_id: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import CohereAsrForConditionalGeneration as ModelClass
            remote = False
        except ImportError:  # older transformers: use the repository's own code
            from transformers import AutoModelForSpeechSeq2Seq as ModelClass
            remote = True

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype_name = os.getenv("COHERE_ASR_DTYPE", "bfloat16" if self.device == "cuda" else "float32")
        self.dtype = getattr(torch, dtype_name)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=remote)
        self.model = self._load(ModelClass, model_id, remote)
        self.sample_rate = SAMPLE_RATE
        config = getattr(self.model, "config", None)
        self.supported_languages = set(getattr(config, "supported_languages", None) or [])

    def _load(self, model_class: Any, model_id: str, remote: bool) -> Any:
        """8-bit weights on the GPU, as on the Mac (COHERE_ASR_BITS=16 keeps bf16).

        On the Mac 8 bits held 2.3 GB instead of 3.9 GB at the same speed, with
        the same words on 18 dev clips. Here bitsandbytes does the same and
        leaves room on an 8 GB card for spoken translation. If it is missing
        or fails, Cohere loads in bf16 and says so.
        """

        bits = int(os.getenv("COHERE_ASR_BITS", "8"))
        if self.device == "cuda" and bits < 16:
            try:
                from transformers import BitsAndBytesConfig

                model = model_class.from_pretrained(
                    model_id, torch_dtype=self.dtype, trust_remote_code=remote,
                    quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                    device_map={"": self.device},
                ).eval()
                print("Cohere loaded with 8-bit weights (bitsandbytes)", flush=True)
                return model
            except Exception as exc:  # bitsandbytes missing or unsupported here
                print(f"Cohere 8-bit load failed ({exc!r}); loading bf16 instead, "
                      "about 2 GB more GPU memory", flush=True)
                self.torch.cuda.empty_cache()
        return model_class.from_pretrained(
            model_id, torch_dtype=self.dtype, trust_remote_code=remote,
        ).to(self.device).eval()

    # The four methods below mirror mlx_audio's Cohere model.
    def _validate_language(self, language: str) -> None:
        if self.supported_languages and language not in self.supported_languages:
            raise ValueError(f"Unsupported language '{language}'")

    def _to_mono(self, audio: Any, sample_rate: int | None = None) -> np.ndarray:
        array = np.asarray(audio, dtype=np.float32)
        if array.ndim == 2:
            array = array.mean(axis=0) if array.shape[0] <= 8 and array.shape[1] > array.shape[0] else array.mean(axis=1)
        if sample_rate is not None and sample_rate != SAMPLE_RATE:
            raise ValueError("The live edge sends 16 kHz audio; resampling is not supported here")
        if array.ndim != 1:
            raise ValueError(f"Expected mono waveform, got shape {array.shape}")
        return array

    def _prepare_segments(self, waveforms: list) -> tuple[list[np.ndarray], list[dict]]:
        segments: list[np.ndarray] = []
        metadata: list[dict] = []
        fast_path = max(0.0, MAX_AUDIO_CLIP_S - OVERLAP_CHUNK_SECOND)
        for sample_idx, waveform in enumerate(waveforms):
            waveform = np.asarray(waveform, dtype=np.float32)
            duration = waveform.shape[0] / SAMPLE_RATE
            if duration <= fast_path:
                segments.append(waveform)
                metadata.append({"sample_idx": sample_idx, "chunk_idx": None, "start": 0.0, "end": duration})
                continue
            for chunk_idx, (start, end) in enumerate(split_audio_chunks_energy(waveform)):
                segments.append(waveform[start:end])
                metadata.append({
                    "sample_idx": sample_idx, "chunk_idx": chunk_idx,
                    "start": start / SAMPLE_RATE, "end": end / SAMPLE_RATE,
                })
        return segments, metadata

    def _transcribe_waveforms_batched(
        self,
        waveforms: list,
        language: str,
        punctuation: bool,
        batch_size: int,
        max_tokens: int,
    ) -> tuple[list[str], list[int], int]:
        torch = self.torch
        texts = [""] * len(waveforms)
        counts = [0] * len(waveforms)
        prompt_length = 0
        eos = getattr(self.processor.tokenizer, "eos_token_id", None)
        # One window at a time: verification sends a few short windows, and
        # batching would only raise peak VRAM next to Nemotron and Hy-MT.
        for index, waveform in enumerate(waveforms):
            inputs = self.processor(
                np.asarray(waveform, dtype=np.float32), sampling_rate=SAMPLE_RATE,
                return_tensors="pt", language=language, punctuation=punctuation,
            )
            inputs = inputs.to(self.device)
            if "input_features" in inputs:
                inputs["input_features"] = inputs["input_features"].to(self.dtype)
            with torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=max(1, int(max_tokens)), do_sample=False)
            sequence = output[0] if not hasattr(output, "sequences") else output.sequences[0]
            prompt = inputs.get("decoder_input_ids")
            prompt_length = int(prompt.shape[-1]) if prompt is not None else prompt_length
            generated = sequence[prompt_length:].tolist() if prompt is not None else sequence.tolist()
            if eos is not None and eos in generated:
                generated = generated[: generated.index(eos)]
            counts[index] = len(generated)
            text = self.processor.decode(sequence, skip_special_tokens=True)
            if isinstance(text, (list, tuple)):
                text = " ".join(str(part) for part in text)
            texts[index] = str(text).strip()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return texts, counts, prompt_length


def load(model_id: str) -> CohereCudaModel:
    return CohereCudaModel(model_id)
