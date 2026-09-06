"""Adapter for the pinned MLX Cohere backend, with per-window completion evidence.

The public STTOutput only exposes a summed generation count, not ``tokens``.
That cannot identify one truncated window inside a longer verification request.
Use the same backend preparation and decoding methods, retaining their counts.
No media is read or written here, and no new acoustic split policy is introduced.
"""
from __future__ import annotations


def transcribe_with_evidence(model, audio, *, language: str, sample_rate: int) -> dict:
    required = ("_validate_language", "_to_mono", "_prepare_segments", "_transcribe_waveforms_batched")
    if not all(callable(getattr(model, name, None)) for name in required):
        raise RuntimeError("The Cohere runtime cannot report verification completion; reinstall the pinned runtime")
    model._validate_language(language)
    waveform = model._to_mono(audio, sample_rate=sample_rate)
    windows, metadata = model._prepare_segments([waveform])
    if not windows or len(windows) != len(metadata):
        raise RuntimeError("Cohere did not prepare the full verification interval")
    longest = max(float(item["end"]) - float(item["start"]) for item in metadata)
    allowance = max(256, min(2048, round(longest * 18 + 96)))
    texts, counts, _prompt_length = model._transcribe_waveforms_batched(
        windows, language=language, punctuation=True, batch_size=1, max_tokens=allowance,
    )
    if len(texts) != len(windows) or len(counts) != len(windows):
        raise RuntimeError("Cohere returned an incomplete verification batch")
    through = 0.0
    intervals_complete = True
    for item in metadata:
        start, end = float(item["start"]), float(item["end"])
        if start > through + 1 / sample_rate or end < start:
            intervals_complete = False
        through = max(through, end)
    intervals_complete &= through >= len(audio) / sample_rate - 1 / sample_rate
    return {
        "text": " ".join(text.strip() for text in texts if text.strip()),
        "truncated": any(int(count) >= allowance for count in counts),
        "audio_complete": intervals_complete,
        "decoded_windows": len(windows),
        "generated_tokens": sum(int(count) for count in counts),
        "window_token_limit": allowance,
    }
