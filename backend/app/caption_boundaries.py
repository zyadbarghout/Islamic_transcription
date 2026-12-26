"""One semantic commit policy for new live drafts; acoustic finals are checkpoints."""
from __future__ import annotations

import json
import math
import os
import time

from .phrase_ends import phrase_end_score
from .semantic_boundaries import TokenBoundaryReconciliation, score_boundary, starts_new_discourse


# Evidence (log-odds) that a phrase ends here is the learned score plus the
# speaker's pause, measured in this speaker's typical pauses (at most two).
# Speakers breathe at most phrase ends, so no pause at all counts against one.
PAUSE_WEIGHT = 2.5
NO_PAUSE_PENALTY = 1.0
# "O servants of Allah", "as for what follows": sermon openings that the
# learned score, trained on hadith and Quran, has hardly seen.
OPENING_WEIGHT = 4.0
# A short draft waits for strong evidence, a long one for some. Readable
# captions are ~10 words (7 s of khutbah speech at ~1.4 words/s).
SHORT_DRAFT_EVIDENCE = 2.4
LONG_DRAFT_EVIDENCE = 0.0
SHORT_CAPTION_WORDS = 6
SHORT_CAPTION_SECONDS = 3.5
LONG_CAPTION_WORDS = 28
TARGET_CAPTION_SECONDS = 7.0
TARGET_CAPTION_WORDS = 10
# Without a pause the voice detector really heard, short captions give Cohere
# windows too short to check well (dev on-air WER 4.9% -> 5.5%).
NO_PAUSE_CAPTION_WORDS = 12
# A draft this large missed its breaks: drain it caption by caption near the
# target length, and without a clear break cut at the best one there is.
BACKLOG_DRAFT_WORDS = 50


def choose_caption_boundaries(
    text: str, pauses: dict[int, float], times: dict[int, float], *,
    typical_pause: float, quran_prefix_count: int | None = None,
    start_seconds: float | None = None,
    weak_pauses: set[int] | frozenset[int] = frozenset(),
) -> list[TokenBoundaryReconciliation]:
    """Rank commit-ready caption boundaries, best first.

    A break needs one stable word after it: with it the learned score is as
    good as with several, and each extra word costs ~0.6 s of speech.
    ``weak_pauses`` are pauses known only from gaps between word timestamps.
    """
    words = text.split()
    total = len(words)
    if total < 4:
        return []
    length = (total - SHORT_CAPTION_WORDS) / (LONG_CAPTION_WORDS - SHORT_CAPTION_WORDS)
    needed = SHORT_DRAFT_EVIDENCE + (LONG_DRAFT_EVIDENCE - SHORT_DRAFT_EVIDENCE) * min(1.0, max(0.0, length))
    eligible: list[TokenBoundaryReconciliation] = []
    doubtful: list[TokenBoundaryReconciliation] = []
    rejected: list[tuple[int, str]] = []
    for left in sorted(index for index in times if 2 <= index < total):
        left_text, right_text = " ".join(words[:left]), " ".join(words[left:])
        ayah = left == quran_prefix_count
        decision = score_boundary(left_text)
        if decision.incomplete or decision.continuation_likely:
            rejected.append((left, "left_incomplete"))
            continue
        measured_pause = left in pauses and left not in weak_pauses
        short = left < (SHORT_CAPTION_WORDS if measured_pause else NO_PAUSE_CAPTION_WORDS) or (
            start_seconds is not None and times[left] - start_seconds < SHORT_CAPTION_SECONDS
        )
        explicit = ayah or "terminal_punctuation" in decision.reason
        if short and not explicit:
            rejected.append((left, "left_short"))
            continue
        evidence = (
            phrase_end_score(words, left)
            + (PAUSE_WEIGHT * min(2.0, pauses[left] / max(0.3, typical_pause))
               if left in pauses else -NO_PAUSE_PENALTY)
            + OPENING_WEIGHT * starts_new_discourse(right_text)
        )
        enough = explicit or evidence >= needed
        if not enough:
            rejected.append((left, f"evidence:{evidence:.2f}<{needed:.2f}"))
        (eligible if enough else doubtful).append(TokenBoundaryReconciliation(
            split_index=left, left_text=left_text, right_text=right_text,
            score=1.0 if ayah else 1 / (1 + math.exp(-evidence)), margin=0.0, confirmed=True,
            reason="caption_commit:" + ("completed_quran" if ayah else decision.reason),
        ))
    if not eligible and doubtful and total >= BACKLOG_DRAFT_WORDS:
        # No clear break in ~35 s of speech: the best one there is beats waiting.
        eligible = [max(doubtful, key=lambda c: c.score)]
    if debug_path := os.getenv("CAPTION_BOUNDARY_DEBUG"):
        with open(debug_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "at": time.time(), "total": total, "pauses": {str(k): round(v, 2) for k, v in pauses.items()},
                "times": sorted(times), "rejected": rejected, "eligible": [c.split_index for c in eligible],
            }) + "\n")

    def off_target(c: TokenBoundaryReconciliation) -> float:
        if start_seconds is not None:
            return abs(times[c.split_index] - start_seconds - TARGET_CAPTION_SECONDS)
        return abs(c.split_index - TARGET_CAPTION_WORDS)

    eligible.sort(key=off_target if total >= BACKLOG_DRAFT_WORDS else lambda c: -c.score)
    return eligible
