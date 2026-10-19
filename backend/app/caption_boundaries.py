"""One semantic commit policy for new live drafts; acoustic finals are checkpoints."""
from __future__ import annotations

import json
import os
import time

from .semantic_boundaries import (
    TokenBoundaryReconciliation, boundary_tokens, rank_token_boundary_candidates,
    right_context_continues, score_boundary, starts_new_discourse,
)


# Readable subtitle length. Khutbah speech runs ~1.4 words/s, so 7 s is ~10
# words; the old 20-word preference produced 12 s paragraphs.
TARGET_CAPTION_SECONDS = 7.0
TARGET_CAPTION_WORDS = 10
SHORT_CAPTION_MIN_WORDS = 6
SHORT_CAPTION_MIN_SECONDS = 3.5
# Flowing speech often has no measurable pause between clauses, so a caption
# kept growing to 20-30 s. Once a draft is this long, a complete left clause
# followed by one of these clause openers may close it without a pause.
LONG_CAPTION_SECONDS = 10.0
LONG_CAPTION_WORDS = 18
OVERLONG_CAPTION_SECONDS = 20.0
OVERLONG_CAPTION_WORDS = 40
# A draft this large missed its breaks (natural audio): older breaks become
# eligible again so the backlog drains caption by caption near the target
# length instead of growing to 2 minutes.
BACKLOG_DRAFT_WORDS = 50
BACKLOG_DRAFT_SECONDS = 30.0
# Deliberately excluded: الا/إلا ("لا إله | إلا الله" would show "there is no
# god" alone), ولا/فلا, كما, وهو/وهي and bare اذا, which usually continue the
# sentence.
CLAUSE_OPENERS = frozenset({
    "فان", "وان", "لكن", "ولكن", "بل", "اما", "واما", "وقد", "فقد", "لقد",
    "فكم", "وكم", "فهما", "فهو", "فهي", "فهم", "قال", "وقال", "فقال",
    "فيا", "ويا", "ومما", "فاذا", "واذا", "وانما", "انما", "فاتقوا", "واعلموا", "فاعلموا",
})


def choose_caption_boundaries(
    text: str, pauses: dict[int, float], times: dict[int, float], *,
    typical_pause: float, quran_prefix_count: int | None = None,
    acoustic_seam: int | None = None, start_seconds: float | None = None,
    weak_pauses: set[int] | frozenset[int] = frozenset(),
) -> list[TokenBoundaryReconciliation]:
    """Rank commit-ready caption boundaries.

    ``weak_pauses`` are pauses known only from gaps between word timestamps.
    They may cut a long draft (rooms where the VAD never hears silence) but
    never create a short caption: short Cohere windows on fast du'a were
    measurably less accurate (dev on-air WER 4.9% -> 5.5%).
    """
    words = text.split()
    total = len(words)
    if total < 4:
        return []
    seams = {max(2, total - 4), *[index for index in pauses if index >= max(2, total - 28)]}
    draft_seconds = (max(times.values()) - start_seconds) if start_seconds is not None and times else 0.0
    backlog = total >= BACKLOG_DRAFT_WORDS or draft_seconds >= BACKLOG_DRAFT_SECONDS
    if backlog:
        seams.add(min(total - 2, 16))  # scan the oldest words too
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
        left_seconds = times[left] - start_seconds if start_seconds is not None else None
        long_draft = left >= LONG_CAPTION_WORDS or (
            left_seconds is not None and left_seconds >= LONG_CAPTION_SECONDS
        )
        right_tokens = boundary_tokens(candidate.right_text)
        clause_opener = bool(
            long_draft and left >= 10 and right_tokens and right_tokens[0] in CLAUSE_OPENERS
            and len(right_tokens) >= 2
        )
        # Last resort for a draft that found no pause at all (reverberant
        # room): past this length a complete clause may close it anyway.
        overlong = left >= OVERLONG_CAPTION_WORDS or (
            left_seconds is not None and left_seconds >= OVERLONG_CAPTION_SECONDS
        )
        measured_pause = left in pauses and left not in weak_pauses
        meaningful = (explicit or measured_pause or (left in pauses and long_draft)
                      or starts_new_discourse(candidate.right_text)
                      or clause_opener or overlong)
        if not meaningful:
            reject(left, "not_meaningful")
            continue
        short_complete = explicit or (left >= 5 and decision.score >= 0.90 and starts_new_discourse(candidate.right_text))
        # Captions should read like subtitles (about 5-8 s of speech), not
        # paragraphs. A complete clause followed by a real breath may close a
        # caption from six words on; without such a pause the 12-word floor
        # still keeps fragments off screen.
        pause = pauses.get(left, 0.0) if measured_pause or long_draft else 0.0
        clause_with_breath = measured_pause and (
            left >= SHORT_CAPTION_MIN_WORDS
            and (left_seconds is None or left_seconds >= SHORT_CAPTION_MIN_SECONDS)
            and pause >= max(0.35, typical_pause)
            and candidate.score >= 0.85
            and not right_context_continues(candidate.right_text)
        )
        if left < 12 and not short_complete and not clause_with_breath:
            reject(left, "left_short")
            continue
        # A longer draft must retain a useful body, not rediscover an old tiny
        # prefix. Late checkpoints may expose several right-context words at once.
        if (right > (12 if total > 28 else 6) and not ayah
                and not (left == acoustic_seam and left in pauses)
                and not (backlog and left >= 10)):
            reject(left, f"right_too_long:{right}")
            continue
        # Right-hand words confirm that speech resumed with a new thought,
        # but each one costs ~0.5 s of speech plus ~1 s until Nemotron marks
        # it stable. A clearly longer-than-usual pause after a strongly
        # complete clause is itself that evidence, so it needs only the first
        # stable word; ordinary breaths keep the stricter 3-4 word check.
        # (On a real sermon a 1.8 s pause still waited for 4 right words.)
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
        if clause_opener and not ayah:
            # The opener list is an explicit judgement that a new clause
            # starts here; it outweighs the generic "attaches left" penalty.
            score = max(score, 0.80)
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
    def closeness(c: TokenBoundaryReconciliation) -> float:
        if start_seconds is not None and c.split_index in times:
            return -abs(times[c.split_index] - start_seconds - TARGET_CAPTION_SECONDS)
        return -abs(c.split_index - TARGET_CAPTION_WORDS)

    eligible.sort(key=lambda c: (
        round(c.score / 0.06), closeness(c) if backlog or total <= 28 else c.split_index
    ), reverse=True)
    return eligible
