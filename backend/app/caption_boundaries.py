"""One semantic commit policy for new live drafts; acoustic finals are checkpoints."""
from __future__ import annotations

import json
import os
import time

from .semantic_boundaries import (
    TokenBoundaryReconciliation, rank_token_boundary_candidates, right_context_continues,
    score_boundary, starts_new_discourse,
)


def choose_caption_boundaries(
    text: str, pauses: dict[int, float], times: dict[int, float], *,
    typical_pause: float, quran_prefix_count: int | None = None,
    acoustic_seam: int | None = None,
) -> list[TokenBoundaryReconciliation]:
    words = text.split()
    total = len(words)
    if total < 4:
        return []
    seams = {max(2, total - 4), *[index for index in pauses if index >= max(2, total - 28)]}
    if quran_prefix_count is not None:
        seams.add(quran_prefix_count)
    candidates: dict[int, TokenBoundaryReconciliation] = {}
    for seam in sorted(seams):
        for candidate in rank_token_boundary_candidates(
            text, acoustic_seam=seam, pause_candidates=pauses,
            window_tokens=24, min_right_tokens=1, typical_pause=typical_pause,
        ):
            previous = candidates.get(candidate.split_index)
            if previous is None or candidate.score > previous.score:
                candidates[candidate.split_index] = candidate
    eligible = []
    debug_path = os.getenv("CAPTION_BOUNDARY_DEBUG")
    rejected: list[tuple[int, str]] = []

    def reject(index: int, why: str) -> None:
        if debug_path:
            rejected.append((index, why))

    for candidate in candidates.values():
        left, right = candidate.split_index, total - candidate.split_index
        if left not in times or right < 1:
            reject(left, "no_pause_time" if left not in times else "no_right")
            continue
        ayah = left == quran_prefix_count
        explicit = ayah or "terminal_punctuation" in candidate.reason
        decision = score_boundary(candidate.left_text)
        if decision.incomplete or decision.continuation_likely:
            reject(left, "left_incomplete")
            continue
        meaningful = explicit or left in pauses or starts_new_discourse(candidate.right_text)
        if not meaningful:
            reject(left, "not_meaningful")
            continue
        short_complete = explicit or (left >= 5 and decision.score >= 0.90 and starts_new_discourse(candidate.right_text))
        if left < 12 and not short_complete:
            reject(left, "left_short")
            continue
        # A longer draft must retain a useful body, not rediscover an old tiny
        # prefix. Late checkpoints may expose several right-context words at once.
        if (right > (12 if total > 28 else 6) and not ayah
                and not (left == acoustic_seam and left in pauses)):
            reject(left, f"right_too_long:{right}")
            continue
        # Right-hand words confirm that speech resumed with a new thought,
        # but each one costs ~0.5 s of speech plus ~1 s until Nemotron marks
        # it stable. A clearly longer-than-usual pause after a strongly
        # complete clause is itself that evidence, so it needs only the first
        # stable word; ordinary breaths keep the stricter 3-4 word check.
        # (On a real sermon a 1.8 s pause still waited for 4 right words.)
        pause = pauses.get(left, 0.0)
        long_pause = pause >= max(0.9, typical_pause * 1.6)
        if explicit:
            required_right = 1 if long_pause else 2
        elif long_pause and candidate.score >= 0.85:
            required_right = 1
        else:
            required_right = 3 if candidate.margin >= 0.12 else 4
        if required_right < 3 and right_context_continues(candidate.right_text):
            # One or two words that grammatically continue the left side
            # ("عنه", "وهي") are not confirmation; keep the strict check.
            required_right = 3 if candidate.margin >= 0.12 else 4
        threshold = 0.68 if total > 36 else 0.78
        score = 0.99 if ayah else candidate.score
        if right < required_right or score < threshold:
            reject(left, f"need_right:{right}/{required_right}" if right < required_right else f"score:{score:.2f}<{threshold}")
            continue
        eligible.append(TokenBoundaryReconciliation(
            split_index=left, left_text=candidate.left_text, right_text=candidate.right_text,
            score=score, margin=candidate.margin, confirmed=True,
            reason="caption_commit:" + candidate.reason,
        ))
    if debug_path:
        with open(debug_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "at": time.time(), "total": total, "pauses": {str(k): round(v, 2) for k, v in pauses.items()},
                "times": sorted(times), "candidates": sorted(candidates), "rejected": rejected,
                "eligible": [c.split_index for c in eligible],
            }) + "\n")
    eligible.sort(key=lambda c: (
        round(c.score / 0.06), c.split_index if total > 28 else -abs(c.split_index - 20)
    ), reverse=True)
    return eligible
