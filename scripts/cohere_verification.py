"""Adapter for the pinned MLX Cohere backend, with per-window completion evidence.

The public STTOutput only exposes a summed generation count, not ``tokens``.
That cannot identify one truncated window inside a longer verification request.
Use the same backend preparation and decoding methods, retaining their counts.
No media is read or written here, and no new acoustic split policy is introduced.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np


_NEGATIONS = {"لا", "ليس", "لن", "لم", "ما", "غير", "دون"}
_SACRED_PHRASES = (
    "الحمد لله",
    "سبحانه وتعالى",
    "صلى الله عليه وسلم",
    "قال الله",
    "قال رسول الله",
)


def _has_signal(window, threshold: float = 0.002) -> bool:
    try:
        samples = np.asarray(window, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    if samples.size == 0:
        return False
    return float(np.sqrt(np.mean(samples * samples))) >= threshold


def _quiet_midpoint(window, sample_rate: int) -> int:
    """Choose a low-energy split near the middle of a failed long window."""

    samples = np.asarray(window, dtype=np.float32)
    midpoint = samples.size // 2
    radius = min(midpoint - 1, int(2.0 * sample_rate))
    if radius <= 0:
        return midpoint
    start = midpoint - radius
    stop = midpoint + radius
    frame = max(1, int(0.02 * sample_rate))
    best = midpoint
    best_energy = float("inf")
    for offset in range(start, max(start + 1, stop - frame), frame):
        part = samples[offset : offset + frame]
        energy = float(np.mean(part * part)) if part.size else float("inf")
        if energy < best_energy:
            best = offset + frame // 2
            best_energy = energy
    return max(1, min(samples.size - 1, best))


def _normalized_words(text: str) -> list[str]:
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    return re.findall(r"[\w\u0600-\u06ff]+", text.casefold())


def _critical_content_loss(baseline_text: str, candidate_text: str) -> bool:
    baseline_words = _normalized_words(baseline_text)
    candidate_words = _normalized_words(candidate_text)
    baseline_set, candidate_set = set(baseline_words), set(candidate_words)
    if (baseline_set & _NEGATIONS) - candidate_set:
        return True
    baseline_numbers = set(re.findall(r"[0-9٠-٩]+", baseline_text))
    candidate_numbers = set(re.findall(r"[0-9٠-٩]+", candidate_text))
    if not baseline_numbers.issubset(candidate_numbers):
        return True
    baseline_joined = " ".join(baseline_words)
    candidate_joined = " ".join(candidate_words)
    return any(
        " ".join(_normalized_words(phrase)) in baseline_joined
        and " ".join(_normalized_words(phrase)) not in candidate_joined
        for phrase in _SACRED_PHRASES
    )


def _merge_overlap(left: str, right: str) -> str:
    left_words, right_words = left.split(), right.split()
    left_norm, right_norm = _normalized_words(left), _normalized_words(right)
    maximum = min(12, len(left_norm), len(right_norm))
    for size in range(maximum, 1, -1):
        if left_norm[-size:] == right_norm[:size]:
            return " ".join([*left_words, *right_words[size:]]).strip()
    return " ".join(part for part in (left.strip(), right.strip()) if part)


def _voiced_seconds(window, sample_rate: int, threshold: float = 0.002) -> float:
    try:
        samples = np.asarray(window, dtype=np.float32)
    except (TypeError, ValueError):
        return 0.0
    frame = max(1, int(0.1 * sample_rate))
    voiced = 0
    for start in range(0, samples.size, frame):
        part = samples[start : start + frame]
        if part.size and float(np.sqrt(np.mean(part * part))) >= threshold:
            voiced += part.size
    return voiced / sample_rate


def _overlapping_windows(waveform, sample_rate: int) -> tuple[list, list[dict]]:
    """Create short, overlap-owned windows so a split cannot consume a word."""

    maximum = int(24.0 * sample_rate)
    overlap = int(1.2 * sample_rate)
    total = int(waveform.shape[0])
    if total <= maximum:
        return [waveform], [{"start": 0.0, "end": total / sample_rate}]
    windows, metadata = [], []
    owned_start = 0
    while owned_start < total:
        target = min(total, owned_start + maximum)
        if target < total:
            search_start = max(owned_start + 1, target - int(2.0 * sample_rate))
            split = search_start + _quiet_midpoint(
                waveform[search_start:target], sample_rate
            )
        else:
            split = total
        actual_start = max(0, owned_start - (overlap if windows else 0))
        windows.append(waveform[actual_start:split])
        metadata.append(
            {"start": actual_start / sample_rate, "end": split / sample_rate}
        )
        if split <= owned_start:
            split = min(total, owned_start + maximum)
        owned_start = split
    return windows, metadata


def transcribe_with_evidence(
    model,
    audio,
    *,
    language: str,
    sample_rate: int,
    baseline_text: str = "",
) -> dict:
    required = ("_validate_language", "_to_mono", "_prepare_segments", "_transcribe_waveforms_batched")
    if not all(callable(getattr(model, name, None)) for name in required):
        raise RuntimeError("The Cohere runtime cannot report verification completion; reinstall the pinned runtime")
    model._validate_language(language)
    waveform = np.asarray(
        model._to_mono(audio, sample_rate=sample_rate),
        dtype=np.float32,
    )
    # The pinned MLX backend accepts a batch of waveforms. Passing the
    # one-dimensional waveform directly makes it iterate over scalar samples
    # and then fail while reading ``shape[0]``.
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
    baseline_words = _normalized_words(baseline_text)
    joined_first_pass = ""
    for text in texts:
        joined_first_pass = _merge_overlap(joined_first_pass, text)
    decoded_words = _normalized_words(joined_first_pass)
    baseline_coverage = (
        sum(
            block.size
            for block in SequenceMatcher(
                None, baseline_words, decoded_words, autojunk=False
            ).get_matching_blocks()
        )
        / max(1, len(baseline_words))
        if baseline_words
        else 1.0
    )
    baseline_omission = bool(
        baseline_words
        and len(decoded_words) < len(baseline_words) * 0.80
        and baseline_coverage < 0.65
    )
    baseline_critical_loss = _critical_content_loss(
        baseline_text,
        joined_first_pass,
    )
    # Retry a window when the first pass is empty, saturated, implausibly
    # sparse for its voiced duration, or the live time-aligned transcript says
    # a substantial span is absent. A successful result is never decoded twice.
    retry_count = 0
    empty_retry_windows: set[int] = set()
    sparse_retry_windows: set[int] = set()
    window_evidence: list[dict] = []
    for index, (window, text, count, item) in enumerate(
        zip(windows, texts, counts, metadata)
    ):
        voiced_seconds = _voiced_seconds(window, sample_rate)
        word_rate = len(_normalized_words(text)) / max(0.1, voiced_seconds)
        suspicious = bool(
            _has_signal(window)
            and len(window) >= sample_rate * 8
            and (
                not text.strip()
                or int(count) >= allowance
                or (voiced_seconds >= 2.0 and word_rate < 0.45)
                or baseline_omission
                or baseline_critical_loss
            )
        )
        retried_this_window = False
        if not suspicious:
            window_evidence.append({
                **item,
                "voiced_seconds": round(voiced_seconds, 3),
                "generated_tokens": int(count),
                "truncated": int(count) >= allowance,
                "retried": False,
                "complete": bool(text.strip() or not _has_signal(window)),
            })
            continue
        split = _quiet_midpoint(window, sample_rate)
        overlap = int(1.2 * sample_rate)
        halves = [
            window[: min(len(window), split + overlap)],
            window[max(0, split - overlap) :],
        ]
        retried, retry_counts, _ = model._transcribe_waveforms_batched(
            halves,
            language=language,
            punctuation=True,
            batch_size=1,
            max_tokens=allowance,
        )
        retry_count += 1
        retried_this_window = True
        for half, piece in zip(halves, retried):
            if not _has_signal(half):
                continue
            half_voiced = _voiced_seconds(half, sample_rate)
            if not piece.strip():
                empty_retry_windows.add(index)
            elif (
                half_voiced >= 2.0
                and len(_normalized_words(piece)) / max(0.1, half_voiced)
                < 0.45
            ):
                sparse_retry_windows.add(index)
        merged_retry = ""
        for piece in retried:
            merged_retry = _merge_overlap(merged_retry, piece)
        texts[index] = merged_retry
        counts[index] = max(retry_counts, default=0)
        window_evidence.append({
            **item,
            "voiced_seconds": round(voiced_seconds, 3),
            "generated_tokens": sum(int(value) for value in retry_counts),
            "truncated": any(int(value) >= allowance for value in retry_counts),
            "retried": retried_this_window,
            "complete": index not in empty_retry_windows,
        })

    through = 0.0
    intervals_complete = True
    for item in metadata:
        start, end = float(item["start"]), float(item["end"])
        if start > through + 1 / sample_rate or end < start:
            intervals_complete = False
        through = max(through, end)
    intervals_complete &= through >= len(audio) / sample_rate - 1 / sample_rate
    final_text = ""
    for piece in texts:
        final_text = _merge_overlap(final_text, piece)
    final_words = _normalized_words(final_text)
    final_baseline_coverage = (
        sum(
            block.size
            for block in SequenceMatcher(
                None, baseline_words, final_words, autojunk=False
            ).get_matching_blocks()
        )
        / max(1, len(baseline_words))
        if baseline_words
        else 1.0
    )
    final_omission = bool(
        baseline_words
        and len(final_words) < len(baseline_words) * 0.80
        and final_baseline_coverage < 0.65
    )
    final_critical_loss = _critical_content_loss(baseline_text, final_text)
    unresolved_retry_windows = set(empty_retry_windows)
    if not baseline_words or final_baseline_coverage < 0.90:
        unresolved_retry_windows.update(sparse_retry_windows)
    empty_signal_windows = sum(
        1
        for window, text in zip(windows, texts)
        if not text.strip() and _has_signal(window)
    ) + len(unresolved_retry_windows)
    for item_index, item in enumerate(window_evidence):
        if item.get("retried"):
            item["complete"] = item_index not in unresolved_retry_windows
    intervals_complete &= empty_signal_windows == 0
    # Missing or "critical" words relative to the live baseline are a content
    # question, not an audio-coverage one: the baseline itself stutters and
    # splits words ("زاحم" -> "زاح ما"). Report the doubt and let the selector,
    # which guards negations and numbers, decide. Treating it as incomplete
    # held captions where Cohere was right.
    return {
        "content_doubt": bool(final_omission or final_critical_loss),
        "text": final_text,
        "truncated": any(int(count) >= allowance for count in counts),
        "audio_complete": intervals_complete,
        "decoded_windows": len(windows),
        "retried_windows": retry_count,
        "empty_signal_windows": empty_signal_windows,
        "generated_tokens": sum(int(count) for count in counts),
        "window_token_limit": allowance,
        "baseline_coverage": final_baseline_coverage,
        "baseline_omission": final_omission,
        "critical_content_loss": final_critical_loss,
        "windows": window_evidence,
    }
