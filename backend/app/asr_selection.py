from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .live_models import LiveSegment
from .services import normalize_arabic


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = ROOT / "datasets" / "terminology" / "asr-selector-v1.json"
_NEGATIONS = {"لا", "ليس", "لن", "لم", "ما", "غير", "دون"}
_DIGITS = re.compile(r"[0-9٠-٩]+")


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

        The verifier deliberately receives a small audio overlap.  It may
        therefore decode a neighboring syllable as a new opening word.  Minor
        morphological corrections such as ``احمدهم`` -> ``احمده`` remain
        valid, while unrelated openings such as ``حتى`` -> ``واداه`` do not.
        """

        if not nemo_tokens or not cohere_tokens:
            return False
        if nemo_tokens[0] == cohere_tokens[0]:
            return True
        return (
            SequenceMatcher(
                None,
                nemo_tokens[0],
                cohere_tokens[0],
                autojunk=False,
            ).ratio()
            >= 0.82
        )

    def choose_candidate(
        self,
        segment: LiveSegment,
        cohere_text: str,
        *,
        risk_score: float,
        nemo_sacred_score: float = 0.0,
        cohere_sacred_score: float = 0.0,
    ) -> CandidateDecision:
        nemo_tokens = normalize_arabic(segment.arabic_text).split()
        cohere_tokens = normalize_arabic(cohere_text).split()
        if not nemo_tokens or not cohere_tokens:
            return CandidateDecision(False, -10.0, 0.0, False, "empty_candidate")

        similarity = SequenceMatcher(
            None, nemo_tokens, cohere_tokens, autojunk=False
        ).ratio()
        length_ratio = len(cohere_tokens) / max(1, len(nemo_tokens))
        advantage = risk_score * 3.0 - 1.25
        reasons: list[str] = []

        if 1.03 <= length_ratio <= 1.28:
            advantage += 0.35
            reasons.append("cohere_recovers_coverage")
        elif length_ratio < 0.80:
            advantage -= 3.0
            reasons.append("cohere_omits_content")
        elif length_ratio > 1.45:
            advantage -= 1.0
            reasons.append("cohere_expands_content")

        sacred_delta = cohere_sacred_score - nemo_sacred_score
        advantage += max(-2.5, min(2.5, sacred_delta * 12.0))
        sacred_override = bool(
            cohere_sacred_score >= 0.90
            and sacred_delta >= 0.08
        )
        if sacred_delta > 0.01:
            reasons.append("cohere_matches_sacred_source")
        elif sacred_delta < -0.01:
            reasons.append("nemotron_matches_sacred_source")

        nemo_negations, nemo_digits = self._critical_tokens(segment.arabic_text)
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
            advantage -= 10.0
            reasons.append("cohere_conflicts_with_owned_opening")

        # Large disagreements are exposed to the reviewer even when one
        # candidate wins. Small differences require a clear predicted gain.
        material = float(
            self.payload.get("material_disagreement_similarity", 0.65)
        )
        hold = similarity < material or critical_loss
        threshold = float(
            self.payload.get("cohere_advantage_threshold", 0.0)
        )
        use_cohere = (
            not critical_loss
            and not opening_anchor_conflict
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
