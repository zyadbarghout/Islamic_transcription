from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from rapidfuzz import fuzz, process

from .live_models import (
    LiveSegment,
    LiveSession,
    SegmentSuggestionResponse,
    SuggestionField,
    TargetLocale,
    TextSuggestion,
)
from .live_providers import TranslationProviderSet
from .review_corrections import alternative_phrase


ARABIC_MARKS_RE = re.compile(
    r"[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed]"
)
WORD_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)
TRANSLATION_WORD_RE = re.compile(r"[^\W\d_]+(?:[’'\-][^\W\d_]+)*", re.UNICODE)


@dataclass(frozen=True)
class _ArabicCandidate:
    display: str
    normalized: str
    source: str
    reason: str
    priority: float = 0


class ReviewSuggestionService:
    """Fast, text-only correction candidates for the moderator workflow."""

    def __init__(
        self,
        translations: TranslationProviderSet,
        normalize_arabic: Callable[[str], str],
        quran_rows: Callable[
            [],
            Iterable[
                tuple[str, str, dict[str, str], dict[str, str]]
                | tuple[str, str, str | None]
            ],
        ],
    ) -> None:
        self.translations = translations
        self.normalize_arabic = normalize_arabic
        self.quran_rows = quran_rows
        root = Path(__file__).resolve().parents[2]
        alternatives_path = Path(
            root
            / "datasets"
            / "terminology"
            / "reviewer-alternatives.v1.json"
        )
        terminology_path = Path(
            root / "datasets" / "terminology" / "islamic-en.v1.json"
        )
        self.alternatives = self._read_entries(alternatives_path)
        self.terminology = self._read_entries(terminology_path, key="terms")
        self._candidate_by_normalized: dict[str, list[_ArabicCandidate]] | None = None
        self._frequencies: Counter[str] = Counter()
        self._bigrams: Counter[tuple[str, str]] = Counter()

    async def suggest(
        self,
        segment: LiveSegment,
        session: LiveSession,
        field: SuggestionField,
        start_char: int,
        end_char: int,
        previous_context: str | None = None,
        include_model: bool = False,
    ) -> SegmentSuggestionResponse:
        target_locale = self._target_locale(field)
        source_text = segment.arabic_text
        if target_locale:
            source_text = segment.translations.get(target_locale, "")
        if end_char > len(source_text):
            raise ValueError("The selected phrase is outside the current segment")
        selected = source_text[start_char:end_char]
        if not selected.strip():
            raise ValueError("Select words rather than whitespace")

        if field == "arabic":
            # Actual alternative decoder wording outranks dictionary guesses.
            immediate = []
            for candidate in segment.asr_candidates:
                if candidate.selected:
                    continue
                replacement = alternative_phrase(source_text, candidate.text, start_char, end_char)
                if replacement and self.normalize_arabic(replacement) != self.normalize_arabic(selected):
                    immediate.append(TextSuggestion(
                        replacement=replacement, source="asr_candidate",
                        reason="Existing alternative transcription for this phrase.",
                    ))
            suggestions = self._merge_suggestions(immediate, self._arabic_suggestions(
                segment,
                session,
                source_text,
                selected,
                start_char,
                end_char,
            ))
        else:
            assert target_locale is not None
            suggestions = self._translation_dictionary_suggestions(
                segment.arabic_text,
                selected,
                target_locale,
            )
            model_suggestions = await self.translations.suggest_translation_replacements(
                arabic_text=segment.arabic_text,
                translation=source_text,
                selected_text=selected,
                selected_start=start_char,
                selected_end=end_char,
                previous_context=previous_context,
                target_locale=target_locale,
            ) if include_model else []
            suggestions = self._merge_suggestions(
                suggestions,
                [
                    TextSuggestion(
                        replacement=replacement,
                        source="local_context",
                        reason="Generated locally for this Arabic sentence and translation.",
                    )
                    for replacement in model_suggestions
                ],
            )

        return SegmentSuggestionResponse(
            segment_id=segment.id,
            revision=segment.revision,
            field=field,
            selected_text=selected,
            start_char=start_char,
            end_char=end_char,
            suggestions=suggestions[:6],
        )

    def _arabic_suggestions(
        self,
        segment: LiveSegment,
        session: LiveSession,
        source_text: str,
        selected: str,
        start_char: int,
        end_char: int,
    ) -> list[TextSuggestion]:
        self._ensure_quran_index()
        selected_normalized = self.normalize_arabic(selected)
        if not selected_normalized:
            return []
        previous_word, next_word = self._neighbors(
            source_text, start_char, end_char
        )
        candidates: list[_ArabicCandidate] = []
        selected_matches = list(WORD_RE.finditer(selected))

        for hint in session.phrase_hints:
            if len(selected_matches) > 1:
                candidates.extend(
                    self._phrase_candidates(
                        hint,
                        len(selected_matches),
                        "venue_hint",
                        "Configured by the venue as a recurring phrase.",
                        0.2,
                    )
                )
            for token in WORD_RE.findall(hint):
                candidates.append(
                    self._candidate(
                        token,
                        "venue_hint",
                        "Configured by the venue as a recurring name or term.",
                        0.18,
                    )
                )

        normalized_source = self.normalize_arabic(source_text)
        for entry in self.alternatives:
            contexts = entry.get("context_arabic", [])
            if contexts and not any(
                self.normalize_arabic(context) in normalized_source
                for context in contexts
            ):
                continue
            for phrase in entry.get("arabic", []):
                if len(selected_matches) > 1:
                    candidates.extend(
                        self._phrase_candidates(
                            str(phrase),
                            len(selected_matches),
                            "terminology",
                            "Versioned Islamic terminology for this context.",
                            0.17,
                        )
                    )
                for token in WORD_RE.findall(str(phrase)):
                    candidates.append(
                        self._candidate(
                            token,
                            "terminology",
                            "Versioned Islamic terminology or a known contextual variant.",
                            0.15,
                        )
                    )

        for item in self.terminology:
            terminology_phrase = str(item.get("arabic", ""))
            if len(selected_matches) > 1:
                candidates.extend(
                    self._phrase_candidates(
                        terminology_phrase,
                        len(selected_matches),
                        "terminology",
                        "Preferred phrase from the versioned Islamic terminology list.",
                        0.18,
                    )
                )
            for token in WORD_RE.findall(terminology_phrase):
                candidates.append(
                    self._candidate(
                        token,
                        "terminology",
                        "Preferred spelling from the versioned Islamic terminology list.",
                        0.16,
                    )
                )

        for reference in segment.references:
            if not reference.canonical_arabic_text:
                continue
            canonical_text = self._strip_arabic_marks(
                reference.canonical_arabic_text
            )
            canonical_tokens = WORD_RE.findall(canonical_text)
            if len(selected_matches) > 1:
                selected_length = len(selected_matches)
                for length in {
                    max(2, selected_length - 1),
                    selected_length,
                    min(8, selected_length + 1),
                }:
                    for index in range(
                        max(0, len(canonical_tokens) - length + 1)
                    ):
                        candidates.append(
                            self._candidate(
                                " ".join(
                                    canonical_tokens[index : index + length]
                                ),
                                "reference_candidate",
                                "A contextual phrase from the attached reference candidate.",
                                0.22,
                            )
                        )
            for token in canonical_tokens:
                candidates.append(
                    self._candidate(
                        token,
                        "reference_candidate",
                        "Appears in a reference candidate already attached to this segment.",
                        0.2,
                    )
                )

        assert self._candidate_by_normalized is not None
        if len(selected_matches) > 1:
            for selected_match in selected_matches:
                selected_word = self.normalize_arabic(selected_match.group())
                word_matches = process.extract(
                    selected_word,
                    list(self._candidate_by_normalized),
                    scorer=fuzz.ratio,
                    limit=8,
                    score_cutoff=58,
                )
                for normalized, _score, _index in word_matches:
                    for word_candidate in self._candidate_by_normalized[normalized]:
                        phrase = (
                            selected[: selected_match.start()]
                            + word_candidate.display
                            + selected[selected_match.end() :]
                        )
                        candidates.append(
                            self._candidate(
                                phrase,
                                word_candidate.source,
                                (
                                    "Corrects one likely word while preserving "
                                    "the selected phrase and its context."
                                ),
                                max(0.08, word_candidate.priority),
                            )
                        )
        closest = process.extract(
            selected_normalized,
            list(self._candidate_by_normalized),
            scorer=fuzz.ratio,
            limit=36,
            score_cutoff=52,
        )
        for normalized, _score, _index in closest:
            candidates.extend(self._candidate_by_normalized[normalized])

        ranked: list[tuple[float, _ArabicCandidate]] = []
        seen: set[str] = set()
        max_frequency = max(self._frequencies.values(), default=1)
        max_bigram = max(self._bigrams.values(), default=1)
        for candidate in candidates:
            display = candidate.display.strip()
            if not display or display == selected or display in seen:
                continue
            seen.add(display)
            lexical = fuzz.ratio(selected_normalized, candidate.normalized) / 100
            if lexical < 0.52 and candidate.source not in {
                "venue_hint",
                "reference_candidate",
            }:
                continue
            context_count = 0
            if previous_word:
                context_count += self._bigrams[(previous_word, candidate.normalized)]
            if next_word:
                context_count += self._bigrams[(candidate.normalized, next_word)]
            context_score = math.log1p(context_count) / math.log1p(max_bigram)
            frequency_score = math.log1p(
                self._frequencies[candidate.normalized]
            ) / math.log1p(max_frequency)
            score = (
                0.72 * lexical
                + 0.18 * context_score
                + 0.05 * frequency_score
                + candidate.priority
            )
            if score < 0.72:
                continue
            ranked.append((score, candidate))

        ranked.sort(key=lambda item: (-item[0], len(item[1].display)))
        return [
            TextSuggestion(
                replacement=candidate.display,
                source=candidate.source,
                reason=(
                    "Fits neighboring vocabulary in the pinned Quran corpus. "
                    "This is a spelling candidate, not a Quran citation."
                    if (
                        candidate.source == "quran_vocabulary"
                        and (
                            (previous_word and self._bigrams[(previous_word, candidate.normalized)])
                            or (next_word and self._bigrams[(candidate.normalized, next_word)])
                        )
                    )
                    else candidate.reason
                ),
            )
            for _, candidate in ranked[:6]
        ]

    def _translation_dictionary_suggestions(
        self,
        arabic_text: str,
        selected: str,
        target_locale: TargetLocale,
    ) -> list[TextSuggestion]:
        selected_key = selected.casefold().strip()
        normalized_arabic = self.normalize_arabic(arabic_text)
        suggestions: list[TextSuggestion] = []
        for entry in self.alternatives:
            arabic_variants = [
                self.normalize_arabic(str(value))
                for value in entry.get("arabic", [])
            ]
            contexts = [
                self.normalize_arabic(str(value))
                for value in entry.get("context_arabic", [])
            ]
            if not any(value and value in normalized_arabic for value in arabic_variants):
                continue
            if contexts and not any(value in normalized_arabic for value in contexts):
                continue
            language_key = "english" if target_locale == "en" else "german"
            renderings = [
                str(value).strip()
                for value in entry.get(language_key, [])
            ]
            related_words = {
                word.casefold()
                for phrase in renderings
                for word in TRANSLATION_WORD_RE.findall(phrase)
            }
            if selected_key not in related_words and selected_key not in {
                phrase.casefold() for phrase in renderings
            }:
                continue
            for replacement in renderings:
                if replacement.casefold() == selected_key:
                    continue
                suggestions.append(
                    TextSuggestion(
                        replacement=replacement,
                        source="terminology",
                        reason=(
                            "A versioned rendering for the Arabic term in this segment."
                        ),
                    )
                )
        return self._merge_suggestions(suggestions, [])

    @staticmethod
    def _target_locale(field: SuggestionField) -> TargetLocale | None:
        if field == "arabic":
            return None
        if field in {"translation", "translation_en"}:
            return "en"
        return "de"

    def _ensure_quran_index(self) -> None:
        if self._candidate_by_normalized is not None:
            return
        by_normalized: dict[str, list[_ArabicCandidate]] = defaultdict(list)
        for row in self.quran_rows():
            normalized_text, canonical_text = row[:2]
            normalized_tokens = normalized_text.split()
            display_tokens = self._strip_arabic_marks(canonical_text).split()
            self._frequencies.update(normalized_tokens)
            self._bigrams.update(zip(normalized_tokens, normalized_tokens[1:]))
            for index, normalized in enumerate(normalized_tokens):
                display = (
                    display_tokens[index]
                    if index < len(display_tokens)
                    and self.normalize_arabic(display_tokens[index]) == normalized
                    else normalized
                )
                candidate = _ArabicCandidate(
                    display=display,
                    normalized=normalized,
                    source="quran_vocabulary",
                    reason=(
                        "Similar vocabulary from the pinned Quran corpus. "
                        "This does not establish a Quran citation."
                    ),
                )
                if candidate not in by_normalized[normalized]:
                    by_normalized[normalized].append(candidate)
        self._candidate_by_normalized = dict(by_normalized)

    def _neighbors(
        self, text: str, start_char: int, end_char: int
    ) -> tuple[str | None, str | None]:
        spans = list(WORD_RE.finditer(text))
        selected_indices = [
            index
            for index, match in enumerate(spans)
            if match.end() > start_char and match.start() < end_char
        ]
        if not selected_indices:
            return None, None
        selected_start = selected_indices[0]
        selected_end = selected_indices[-1]
        previous = (
            self.normalize_arabic(spans[selected_start - 1].group())
            if selected_start > 0
            else None
        )
        following = (
            self.normalize_arabic(spans[selected_end + 1].group())
            if selected_end + 1 < len(spans)
            else None
        )
        return previous, following

    def _candidate(
        self,
        display: str,
        source: str,
        reason: str,
        priority: float,
    ) -> _ArabicCandidate:
        return _ArabicCandidate(
            display=self._strip_arabic_marks(display),
            normalized=self.normalize_arabic(display),
            source=source,
            reason=reason,
            priority=priority,
        )

    def _phrase_candidates(
        self,
        phrase: str,
        selected_word_count: int,
        source: str,
        reason: str,
        priority: float,
    ) -> list[_ArabicCandidate]:
        """Return replaceable chunks rather than only a possibly much longer phrase."""
        words = WORD_RE.findall(self._strip_arabic_marks(phrase))
        if selected_word_count < 2 or not words:
            return []
        lengths = {min(selected_word_count, len(words))}
        if len(words) <= 8 and abs(len(words) - selected_word_count) <= 1:
            lengths.add(len(words))
        return [
            self._candidate(
                " ".join(words[index : index + length]),
                source,
                reason,
                priority,
            )
            for length in sorted(lengths)
            for index in range(len(words) - length + 1)
        ]

    @staticmethod
    def _strip_arabic_marks(text: str) -> str:
        return " ".join(ARABIC_MARKS_RE.sub("", text).split())

    @staticmethod
    def _read_entries(path: Path, key: str = "entries") -> list[dict]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return [
                item for item in payload.get(key, []) if isinstance(item, dict)
            ]
        except (OSError, json.JSONDecodeError, TypeError):
            return []

    @staticmethod
    def _merge_suggestions(
        preferred: list[TextSuggestion],
        additional: list[TextSuggestion],
    ) -> list[TextSuggestion]:
        merged: list[TextSuggestion] = []
        seen: set[str] = set()
        for suggestion in [*preferred, *additional]:
            key = suggestion.replacement.casefold().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(suggestion)
        return merged
