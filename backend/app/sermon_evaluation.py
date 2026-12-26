from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from jiwer import process_characters, process_words

from .services import normalize_arabic


_ARABIC_OR_SPACE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\s]")
_VOCATIVE = re.compile(r"(?<!\S)يا (?=\S)")


def normalize_evaluation_text(text: str) -> str:
    """Normalize orthography while retaining Arabic word identity for scoring."""
    # Several SAT sermons use Arabic Presentation Forms (for example ﻛ instead
    # of ك). NFKC converts those glyph code points to ordinary Arabic letters;
    # without it, a correct transcript is incorrectly counted as a deletion.
    normalized = normalize_arabic(unicodedata.normalize("NFKC", text))
    normalized = " ".join(_ARABIC_OR_SPACE.sub(" ", normalized).split())
    # SAT transcripts glue the vocative particle to its noun ("ياذا",
    # "ياقيوم"); standard spelling, and both ASR engines, keep "يا" separate.
    # Join it on both sides so spelling convention is not scored as an error.
    return _VOCATIVE.sub("يا", normalized)


@dataclass(frozen=True)
class TranscriptScore:
    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    hypothesis_words: int


def score_transcript(reference: str, hypothesis: str) -> TranscriptScore:
    reference_normalized = normalize_evaluation_text(reference)
    hypothesis_normalized = normalize_evaluation_text(hypothesis)
    words = process_words(reference_normalized, hypothesis_normalized)
    chars = process_characters(reference_normalized, hypothesis_normalized)
    return TranscriptScore(
        wer=words.wer,
        cer=chars.cer,
        substitutions=words.substitutions,
        deletions=words.deletions,
        insertions=words.insertions,
        reference_words=len(reference_normalized.split()),
        hypothesis_words=len(hypothesis_normalized.split()),
    )


def load_boundary_annotations(path: Path) -> dict[str, list[int]]:
    import json

    annotations: dict[str, list[int]] = {}
    if not path.exists():
        return annotations
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        if row.get("status") == "instructions":
            continue
        window_id = row.get("window_id")
        boundaries = row.get("boundaries")
        if window_id and isinstance(boundaries, list):
            annotations[str(window_id)] = [int(value) for value in boundaries]
    return annotations


def boundary_metrics(
    expected: Iterable[int] | None,
    predicted: Iterable[int],
    *,
    tolerance_words: int = 3,
) -> dict[str, float | int] | None:
    if expected is None:
        return None
    gold = list(expected)
    guesses = list(predicted)
    unmatched = set(range(len(guesses)))
    matched = 0
    for boundary in gold:
        choices = [
            index
            for index in unmatched
            if abs(guesses[index] - boundary) <= tolerance_words
        ]
        if choices:
            best = min(choices, key=lambda index: abs(guesses[index] - boundary))
            unmatched.remove(best)
            matched += 1
    precision = matched / len(guesses) if guesses else float(not gold)
    recall = matched / len(gold) if gold else float(not guesses)
    return {
        "matched": matched,
        "expected": len(gold),
        "predicted": len(guesses),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall))
        if precision + recall
        else 0.0,
    }
