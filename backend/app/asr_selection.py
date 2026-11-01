from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path

from .live_models import LiveSegment
from .services import normalize_arabic


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = ROOT / "datasets" / "terminology" / "asr-selector-v1.json"
_NEGATIONS = {"لا", "ليس", "لن", "لم", "ما", "غير", "دون"}
_DIGITS = re.compile(r"[0-9٠-٩]+")
_LATIN = re.compile(r"[A-Za-z]")
MAX_UNOWNED_EDGE_WORDS = 3


def _without_prefixes(token: str) -> set[str]:
    forms = {token}
    if len(token) > 3 and token[0] in "وف":
        forms.add(token[1:])
    for form in list(forms):
        if len(form) > 4 and form.startswith("ال"):
            forms.add(form[2:])
        elif len(form) > 3 and form[0] in "بلك":
            forms.add(form[1:])
    return forms


def _echoes_previous_end(run: list[str], previous_text: str) -> bool:
    """True when a leading verifier-only run repeats the previous caption's end."""

    tail = [normalize_arabic(word) for word in previous_text.split()[-3:]]
    for token in run:
        for word in tail:
            # A clipped echo keeps only the word's end: "حين" of "الصالحين".
            if len(token) >= 3 and len(word) > len(token) and word.endswith(token):
                return True
            if any(
                SequenceMatcher(None, mine, theirs, autojunk=False).ratio() >= 0.8
                for mine in _without_prefixes(token)
                for theirs in _without_prefixes(word)
            ):
                return True
    return False


def trim_unowned_edges(
    live_text: str,
    verifier_text: str,
    *,
    previous_text: str = "",
    max_run: int = MAX_UNOWNED_EDGE_WORDS,
) -> str:
    """Drop verifier words that lie outside the live caption's own edges.

    Cohere hears the caption's audio plus a little overlap on both sides, so
    it often returns the neighbouring caption's last or first words too
    ("فقالوا ..." / "... حظ كبير"). Those words are then shown twice. The
    streaming timeline decides which caption owns a word: when the live text
    starts (or ends) exactly on a word the verifier also has, up to
    ``max_run`` verifier-only words beyond that anchor are overlap. On the SAT
    dev split this removed ~45% of insertions (WER 8.9% -> 7.4%).

    Leading words are dropped only when they echo the previous caption's
    last words. Otherwise they are real words Nemotron missed at the cut:
    dropping them lost "عباد" from "عباد الله إن" and "وارض" from "وارض
    اللهم" on the held-out and dev splits. The echo is often clipped or
    misheard ("فتن" for "الفتنة", "وقال" for "فقال", "حين" for "الصالحين"), so
    the run's words are compared, prefixes aside, with the previous caption's
    last three words. Requiring an exact repeat instead let those echoes
    through and raised held-out on-air WER from 6.0% to 6.6%.
    """

    live_tokens = normalize_arabic(live_text).split()
    words = verifier_text.split()
    tokens = [normalize_arabic(word) for word in words]
    if not live_tokens or len(tokens) != len(words):
        return verifier_text.strip()
    blocks = [
        block
        for block in SequenceMatcher(None, tokens, live_tokens, autojunk=False).get_matching_blocks()
        if block.size
    ]
    if not blocks:
        return verifier_text.strip()
    first, last = blocks[0], blocks[-1]
    start, end = 0, len(words)
    if first.b == 0 and 0 < first.a <= max_run and _echoes_previous_end(tokens[: first.a], previous_text):
        start = first.a
    trailing = len(tokens) - (last.a + last.size)
    if last.b + last.size == len(live_tokens) and 0 < trailing <= max_run:
        end = last.a + last.size
    if end - start < 3:
        return verifier_text.strip()
    return " ".join(words[start:end])


def trim_previous_verification_overlap(
    previous_text: str,
    candidate_text: str,
    current_text: str = "",
    *,
    max_tokens: int = 12,
) -> str:
    """Remove verifier pre-roll that belongs to the preceding caption.

    Cohere receives a short non-destructive audio overlap. It can decode that
    overlap more clearly than Nemotron and return one or two words from the
    preceding unit before the current sentence. Compare normalized suffixes
    and prefixes, but retain a prefix that also agrees with the current live
    transcript because that can be a genuine spoken repetition.
    """

    previous_words = previous_text.split()
    candidate_words = candidate_text.split()
    current_tokens = normalize_arabic(current_text).split()
    candidate_tokens = [normalize_arabic(word) for word in candidate_words]
    previous_tokens = [normalize_arabic(word) for word in previous_words]
    if not previous_tokens or len(candidate_tokens) < 3:
        return candidate_text.strip()
    if current_tokens and candidate_tokens[:2] == current_tokens[:2]:
        return candidate_text.strip()

    best = 0
    for size in range(min(max_tokens, len(previous_tokens), len(candidate_tokens) - 2), 0, -1):
        left = " ".join(previous_tokens[-size:])
        right = " ".join(candidate_tokens[:size])
        exact = left == right
        similarity = SequenceMatcher(
            None,
            left,
            right,
            autojunk=False,
        ).ratio()
        # The overlap itself may be decoded imperfectly (``وبادروا الأعمال``
        # became ``وأعلم العالى`` in the observed khutbah), while its final
        # noun remains a strong anchor. Accept that three-token pre-roll when
        # the aligned ending is exact and the whole phrase is still similar.
        fuzzy = size >= 2 and (
            similarity >= 0.84
            or (
                size >= 3
                and previous_tokens[-1] == candidate_tokens[size - 1]
                and similarity >= 0.70
            )
        )
        if exact or fuzzy:
            best = size
            break
    if not best:
        return candidate_text.strip()
    trimmed = " ".join(candidate_words[best:]).strip()
    return trimmed or candidate_text.strip()


MAX_OBVIOUS_EDITS = 4


def _same_word(a: str, b: str) -> bool:
    """Equal, near-identical spelling, or a clipped restart of the same word."""
    if a == b:
        return True
    if min(len(a), len(b)) >= 2 and (a.startswith(b) or b.startswith(a)):
        return True
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.8


def _repeats_neighbour(run: list[str], live: list[str], start: int, end: int) -> bool:
    """A dropped run repeats the words around where it was cut out.

    Stutters restart anywhere: "اما بعد ما بعد" (repeat with a clipped first
    word), "عليه في البل عليه في البلاء" (the aligner cuts "البل عليه في", a
    rotation of the repeated "عليه في البل"), or "وأن يظل … وأن يضل" (one
    letter misheard). The run, rotated, must match the same number of words
    of the remaining text spanning the cut.
    """
    size = len(run)
    remaining = live[:start] + live[end:]
    for shift in range(size + 1):
        window = remaining[start - shift: start - shift + size] if start - shift >= 0 else []
        if len(window) != size:
            continue
        turn = (size - shift) % size
        rotated = run[turn:] + run[:turn]
        if not all(_same_word(x, y) for x, y in zip(rotated, window)):
            continue
        # Exact repeats of three or more words are usually deliberate: du'a
        # lines are said two or three times ("اللهم أعز الإسلام والمسلمين" x3
        # in sermon 33), and dropping one loses real words. Stutters are
        # short or restart clipped/misheard.
        if size <= 2 or rotated != window:
            return True
    return False


def obvious_correction(live_text: str, verifier_text: str) -> tuple[bool, str]:
    """Is the verifier's wording an obvious correction of the live text?

    Reviewers kept clicking the same fixes on held captions: dropping
    Nemotron's repeated words ("أما بعد ما بعد"), and spelling-level changes
    to one word. Those are safe to apply without a human, so the caption is
    published instead of blocking the queue. Every edit must be one of:

    - dropping a stutter: a run that repeats the words around it, either at
      most two words long or restarting clipped/misheard (exact repeats of
      three or more words are often deliberate du'a lines and stay held);
    - replacing words with near-identical spellings (ratio >= 0.8 each);
    - joining or splitting words without changing their letters.

    Anything else (removing or adding other words, a changed negation or
    number outside a dropped stutter, Latin script, more than
    MAX_OBVIOUS_EDITS edits) is not obvious and stays for review.
    Returns (obvious, short reason).
    """

    if _LATIN.search(verifier_text):
        return False, "latin script"
    if set(_DIGITS.findall(live_text)) != set(_DIGITS.findall(verifier_text)):
        return False, "number differs"
    live = normalize_arabic(live_text).split()
    verifier = normalize_arabic(verifier_text).split()
    if not live or not verifier:
        return False, "empty"
    edits = 0
    stutter = [False] * len(live)
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, live, verifier, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        edits += 1
        if edits > MAX_OBVIOUS_EDITS:
            return False, "too many edits"
        if tag == "delete":
            run = live[i1:i2]
            if len(run) <= 6 and _repeats_neighbour(run, live, i1, i2):
                stutter[i1:i2] = [True] * len(run)
                continue
            return False, f"drops {' '.join(run)}"
        if tag == "replace":
            before, after = live[i1:i2], verifier[j1:j2]
            if "".join(before) == "".join(after):
                continue
            if len(before) == len(after) and all(
                SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.8 for a, b in zip(before, after)
            ):
                continue
            return False, f"changes {' '.join(before)} to {' '.join(after)}"
        return False, f"adds {' '.join(verifier[j1:j2])}"
    kept = {token for token, dropped in zip(live, stutter) if not dropped}
    if (kept & _NEGATIONS) != (set(verifier) & _NEGATIONS):
        return False, "negation differs"
    return edits > 0, "obvious" if edits else "identical"


def comparable_live_text(live_text: str, verifier_text: str) -> str:
    """The live text as the speaker said it, for comparison only.

    Nemotron repeats phrases at stream seams ("أما بعد ما بعد") and splits
    words so that a spurious "ما" appears ("زاحم" -> "زاح ما", "أيما" ->
    "أي ما"). Judged against that, a correct Cohere result looked like it
    dropped words and a negation, and the caption was held (on real khutbahs
    these were about half of all "verification incomplete" holds). This drops
    immediately repeated 1-6 word runs and a "ما" whose join with a neighbour
    is a word the verifier has. The displayed text is never changed here.
    """

    words = live_text.split()
    keys = [normalize_arabic(word) for word in words]
    kept: list[int] = []
    index = 0
    while index < len(words):
        for size in range(6, 0, -1):
            previous = [keys[i] for i in kept[-size:]] if len(kept) >= size else None
            current = keys[index:index + size]
            # A seam repeat may restart mid-word: "أما بعد ما بعد".
            if previous and len(current) == size and (
                previous == current
                or (size >= 2 and previous[1:] == current[1:] and len(current[0]) >= 2
                    and previous[0] != current[0] and previous[0].endswith(current[0]))
            ):
                index += size
                break
        else:
            kept.append(index)
            index += 1
    verifier_keys = normalize_arabic(verifier_text).split()
    result = []
    for position, index in enumerate(kept):
        if keys[index] == "ما":
            joins = []
            if position > 0:
                joins.append(keys[kept[position - 1]] + "ما")
            if position + 1 < len(kept):
                joins.append("ما" + keys[kept[position + 1]])
            if any(
                SequenceMatcher(None, joined, key, autojunk=False).ratio() >= 0.8
                for joined in joins
                for key in verifier_keys
            ):
                continue
        result.append(words[index])
    return " ".join(result)


@dataclass(frozen=True)
class VerificationDecision:
    invoke: bool
    risk_score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CandidateDecision:
    use_cohere: bool
    advantage: float
    similarity: float
    hold: bool
    reason: str


class AsrSelectionPolicy:
    """Versioned, deterministic ASR risk gate and two-candidate selector.

    Coefficients are intentionally data, not hidden conditionals, so the SAT
    calibration tool can replace them without rewriting the live pipeline.
    Scores are internal routing signals and are never presented as calibrated
    provider confidence.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path(
            os.getenv("ASR_SELECTOR_PATH", str(DEFAULT_POLICY_PATH))
        )
        self.payload = self._load()
        self.version = str(self.payload.get("version", "asr-selector-v1"))

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return {
                "version": "asr-selector-v1-fallback",
                "risk_threshold": 0.45,
                "cohere_advantage_threshold": 0.0,
                "material_disagreement_similarity": 0.65,
            }

    @staticmethod
    def _signal(segment: LiveSegment, key: str) -> float | None:
        value = segment.stage_timings_ms.get(key)
        return value / 1000 if value is not None else None

    def verification_decision(
        self,
        segment: LiveSegment,
        *,
        sacred_near_match: bool,
        force: bool = False,
    ) -> VerificationDecision:
        mean = self._signal(segment, "asr_token_posterior_mean_milli")
        p20 = self._signal(segment, "asr_token_posterior_p20_milli")
        minimum = self._signal(segment, "asr_token_posterior_min_milli")
        coverage = self._signal(segment, "asr_audio_coverage_milli")
        revision_rate = self._signal(segment, "asr_revision_rate_milli")
        duration = max(0.1, segment.end_seconds - segment.start_seconds)
        word_rate = len(normalize_arabic(segment.arabic_text).split()) / duration

        score = 0.04
        reasons: list[str] = []

        # A sidecar or model variant that cannot expose decoder posteriors must
        # not be assumed healthy. Route these units to the specialist until we
        # have enough evidence to make a selective decision. This also makes a
        # model-conversion regression fail safe instead of silently reducing
        # verification coverage.
        if mean is None or p20 is None:
            score += 0.45
            reasons.append("missing_token_posteriors")

        def deficit(value: float | None, target: float, weight: float, reason: str):
            nonlocal score
            if value is not None and value < target:
                score += min(0.45, (target - value) * weight)
                reasons.append(reason)

        deficit(mean, 0.72, 1.8, "low_mean_posterior")
        deficit(p20, 0.48, 2.3, "low_tail_posterior")
        deficit(minimum, 0.18, 1.5, "low_min_posterior")
        if coverage is None and duration >= 3:
            score += 0.12
            reasons.append("missing_audio_coverage")
        elif coverage is not None and duration >= 3 and coverage < 0.55:
            score += min(0.35, (0.55 - coverage) * 1.4)
            reasons.append("low_audio_coverage")
        if revision_rate is not None and revision_rate > 1.2:
            score += min(0.18, (revision_rate - 1.2) * 0.10)
            reasons.append("unstable_stream")
        if word_rate < 0.55 and duration >= 3:
            score += 0.32
            reasons.append("implausibly_sparse_transcript")
        elif word_rate > 5.8:
            score += 0.18
            reasons.append("implausibly_dense_transcript")
        for reason in segment.asr_uncertainty_reasons:
            if reason in {
                "asr_audio_gap",
                "asr_sanitizer_removed_content",
                "asr_implausible_word_rate",
                "asr_forced_boundary",
                "asr_low_token_posterior",
                "asr_low_tail_posterior",
            }:
                score += 0.45
                reasons.append(reason)
            elif reason.startswith("asr_"):
                score += 0.12
                reasons.append(reason)
        if sacred_near_match:
            score += 0.28
            reasons.append("sacred_text_near_match")

        score = min(1.0, score)
        threshold = float(self.payload.get("risk_threshold", 0.45))
        if force:
            reasons.append("evaluation_force_all")
        return VerificationDecision(
            force or score >= threshold,
            score,
            tuple(dict.fromkeys(reasons)),
        )

    @staticmethod
    def _critical_tokens(text: str) -> tuple[set[str], set[str]]:
        normalized = set(normalize_arabic(text).split())
        return normalized & _NEGATIONS, set(_DIGITS.findall(text))

    @staticmethod
    def _opening_anchor_compatible(
        nemo_tokens: list[str],
        cohere_tokens: list[str],
    ) -> bool:
        """Keep verification overlap from stealing the next unit's opening.

        The verifier receives a small audio overlap, so it may start with a
        word from the previous caption, or merge words across the cut
        (``حتى أتاه`` -> ``وأداه``), or open on an unrelated word. Those stay a
        conflict. Live-only leading words are different: Nemotron repeating
        the previous caption's tail, which Cohere correctly leaves out. On
        natural Mecca audio, rejecting those kept Nemotron's text with 155
        errors where Cohere's had 51 (dev split: 27 vs 7).
        """

        if not nemo_tokens or not cohere_tokens:
            return False
        if nemo_tokens[0] == cohere_tokens[0]:
            return True
        if (
            SequenceMatcher(
                None,
                nemo_tokens[0],
                cohere_tokens[0],
                autojunk=False,
            ).ratio()
            >= 0.82
        ):
            return True
        tag, i1, i2, j1, j2 = SequenceMatcher(None, nemo_tokens, cohere_tokens, autojunk=False).get_opcodes()[0]
        if tag == "delete":
            # Unless Cohere moved those words rather than leaving them out:
            # "أن ترفع درجاتهم فيها ويشفع ..." came back as "ويشفع ... أن
            # ترفع درجاتهم فيها" on the held-out split.
            leading = " ".join(nemo_tokens[i1:i2])
            return i2 - i1 < 2 or f" {leading} " not in f" {' '.join(cohere_tokens)} "
        # A specialist can recover one short word immediately before the
        # streaming hypothesis (``قبل أن تُشغلوا`` versus ``أن تُشغلوا``),
        # provided Nemotron's anchor appears within the first two words.
        return nemo_tokens[0] in cohere_tokens[1:3]

    def choose_candidate(
        self,
        segment: LiveSegment,
        cohere_text: str,
        *,
        risk_score: float,
        nemo_sacred_score: float = 0.0,
        cohere_sacred_score: float = 0.0,
    ) -> CandidateDecision:
        """Pick the verified text; hold material disagreement for review.

        Comparing against the live text with its stutters and split-word
        "ما" removed lets a correct Cohere result win. That cleaned view may
        only ever help Cohere: when Cohere still loses, the decision is taken
        on the raw live text, which is what would be shown. (Deciding on the
        cleaned view let stuttered live captions pass the disagreement check
        and reach the audience: dev on-air WER 4.6% -> 5.6%.)
        """

        scores = dict(
            risk_score=risk_score,
            nemo_sacred_score=nemo_sacred_score,
            cohere_sacred_score=cohere_sacred_score,
        )
        cleaned = comparable_live_text(segment.arabic_text, cohere_text)
        if cleaned != segment.arabic_text:
            decision = self._choose(cleaned, cohere_text, **scores)
            if decision.use_cohere:
                return self._resolve_obvious(segment.arabic_text, cohere_text, decision, **scores)
        decision = self._choose(segment.arabic_text, cohere_text, **scores)
        return self._resolve_obvious(segment.arabic_text, cohere_text, decision, **scores)

    @staticmethod
    def _resolve_obvious(
        live_text: str,
        cohere_text: str,
        decision: CandidateDecision,
        *,
        risk_score: float,
        nemo_sacred_score: float,
        cohere_sacred_score: float,
    ) -> CandidateDecision:
        """Apply a correction a reviewer would click without thinking.

        Every path that holds a caption asks this selector, so the rule lives
        here: a held caption whose only differences are obvious edits (see
        obvious_correction) takes Cohere's wording, unless that weakens a
        sacred-text match.
        """
        if not decision.hold:
            return decision
        if cohere_sacred_score < nemo_sacred_score:
            return decision
        obvious, why = obvious_correction(live_text, cohere_text)
        if not obvious:
            return decision
        return replace(decision, use_cohere=True, hold=False, reason=f"{decision.reason}+obvious_correction")

    def _choose(
        self,
        live_text: str,
        cohere_text: str,
        *,
        risk_score: float,
        nemo_sacred_score: float,
        cohere_sacred_score: float,
    ) -> CandidateDecision:
        nemo_tokens = normalize_arabic(live_text).split()
        cohere_tokens = normalize_arabic(cohere_text).split()
        if not nemo_tokens or not cohere_tokens:
            return CandidateDecision(False, -10.0, 0.0, False, "empty_candidate")

        similarity = SequenceMatcher(
            None, nemo_tokens, cohere_tokens, autojunk=False
        ).ratio()
        length_ratio = len(cohere_tokens) / max(1, len(nemo_tokens))
        # Verified mode deliberately runs the Arabic specialist on the full
        # semantic unit. A valid complete specialist result is therefore the
        # default final, while Nemotron remains the low-latency live view and
        # the safety fallback. The previous risk-weighted baseline could keep
        # Nemotron even when Cohere recovered plainly dropped speech.
        advantage = 0.55 + risk_score * 0.25
        reasons: list[str] = []
        matched_words = sum(block.size for block in SequenceMatcher(None, nemo_tokens, cohere_tokens, autojunk=False).get_matching_blocks())
        substantial_omission = length_ratio < 0.80 and matched_words / max(1, len(nemo_tokens)) < 0.65
        excessive_expansion = length_ratio > 2.20

        if 1.03 <= length_ratio <= 1.85:
            advantage += 0.35
            reasons.append("cohere_recovers_coverage")
        elif substantial_omission:
            advantage -= 3.0
            reasons.append("cohere_omits_content")
        elif excessive_expansion:
            reasons.append("cohere_excessive_expansion")

        sacred_delta = cohere_sacred_score - nemo_sacred_score
        # These scores represent aggregate non-overlapping sacred coverage,
        # not the confidence of one arbitrarily strongest citation. A moderate
        # coefficient lets an entire recovered ayah matter without allowing a
        # tiny confidence difference on one shared verse to dominate ASR.
        advantage += max(-2.5, min(2.5, sacred_delta * 6.0))
        sacred_override = bool(cohere_sacred_score >= 0.90 and sacred_delta >= 0.08)
        if sacred_delta > 0.01:
            reasons.append("cohere_matches_sacred_source")
        elif sacred_delta < -0.01:
            reasons.append("nemotron_matches_sacred_source")
        sacred_regression = bool(
            nemo_sacred_score >= 0.90 and sacred_delta <= -0.08
        )
        if sacred_regression:
            reasons.append("cohere_weakens_verified_sacred_text")

        # Cohere occasionally answers in Latin transliteration ("Al Marfori
        # Dikruhu ...") for a whole caption. That is never a usable Arabic
        # final, however similar it sounds; keep the live text.
        wrong_script = bool(_LATIN.search(cohere_text) and not _LATIN.search(live_text))
        if wrong_script:
            reasons.append("cohere_wrong_script")

        nemo_negations, nemo_digits = self._critical_tokens(live_text)
        cohere_negations, cohere_digits = self._critical_tokens(cohere_text)
        critical_loss = False
        if not nemo_negations.issubset(cohere_negations):
            if sacred_override:
                # A strong unique Quran/Hadith alignment is better evidence
                # than a critical token present only in the noisier streaming
                # hypothesis. In the venue trace Nemotron turned ``رُسُلًا``
                # into ``لَنْ``; treating that hallucination as inviolable
                # rejected Cohere's corpus-supported correction.
                reasons.append("sacred_source_disproves_nemotron_negation")
            else:
                advantage -= 0.65
                reasons.append("cohere_drops_negation")
                critical_loss = True
        if not nemo_digits.issubset(cohere_digits):
            advantage -= 0.65
            reasons.append("cohere_drops_number")
            critical_loss = True

        opening_anchor_conflict = not self._opening_anchor_compatible(
            nemo_tokens,
            cohere_tokens,
        )
        if opening_anchor_conflict:
            # Acoustic-token ownership is authoritative at a semantic unit's
            # leading edge.  A Cohere hypothesis that starts with an unrelated
            # word is normally hearing the verification overlap, not correcting
            # the unit. Keep Nemotron without manufacturing a review blocker;
            # interior disagreement can still be exposed by the normal diff.
            advantage -= 0.15
            reasons.append("cohere_conflicts_with_owned_opening")

        # Large disagreements are exposed to the reviewer even when one
        # candidate wins. Small differences require a clear predicted gain.
        material = float(self.payload.get("material_disagreement_similarity", 0.65))
        hold = bool(
            similarity < material
            or critical_loss
            or excessive_expansion
            or sacred_regression
        )
        threshold = float(self.payload.get("cohere_advantage_threshold", 0.0))
        use_cohere = (
            not wrong_script
            and not critical_loss
            and not sacred_regression
            and not excessive_expansion
            and not opening_anchor_conflict
            and (not substantial_omission or sacred_override)
            and advantage >= threshold
        )
        reason = ",".join(reasons) or (
            "cohere_preferred_for_verified_final"
            if use_cohere
            else "nemotron_remains_authoritative"
        )
        return CandidateDecision(
            use_cohere,
            round(advantage, 4),
            similarity,
            hold,
            reason,
        )
