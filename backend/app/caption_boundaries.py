"""One semantic commit policy for new live drafts; acoustic finals are checkpoints."""
from __future__ import annotations

from .semantic_boundaries import (
    TokenBoundaryReconciliation, rank_token_boundary_candidates, score_boundary,
    starts_new_discourse,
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
            window_tokens=24, min_right_tokens=2, typical_pause=typical_pause,
        ):
            previous = candidates.get(candidate.split_index)
            if previous is None or candidate.score > previous.score:
                candidates[candidate.split_index] = candidate
    eligible = []
    for candidate in candidates.values():
        left, right = candidate.split_index, total - candidate.split_index
        if left not in times or right < 2:
            continue
        ayah = left == quran_prefix_count
        explicit = ayah or "terminal_punctuation" in candidate.reason
        decision = score_boundary(candidate.left_text)
        if decision.incomplete or decision.continuation_likely:
            continue
        meaningful = explicit or left in pauses or starts_new_discourse(candidate.right_text)
        if not meaningful:
            continue
        short_complete = explicit or (left >= 5 and decision.score >= 0.90 and starts_new_discourse(candidate.right_text))
        if left < 12 and not short_complete:
            continue
        # A longer draft must retain a useful body, not rediscover an old tiny
        # prefix. Late checkpoints may expose several right-context words at once.
        if (right > (12 if total > 28 else 6) and not ayah
                and not (left == acoustic_seam and left in pauses)):
            continue
        required_right = 2 if explicit else 3 if candidate.margin >= 0.12 else 4
        threshold = 0.68 if total > 36 else 0.78
        score = 0.99 if ayah else candidate.score
        if right < required_right or score < threshold:
            continue
        eligible.append(TokenBoundaryReconciliation(
            split_index=left, left_text=candidate.left_text, right_text=candidate.right_text,
            score=score, margin=candidate.margin, confirmed=True,
            reason="caption_commit:" + candidate.reason,
        ))
    eligible.sort(key=lambda c: (
        round(c.score / 0.06), c.split_index if total > 28 else -abs(c.split_index - 20)
    ), reverse=True)
    return eligible
