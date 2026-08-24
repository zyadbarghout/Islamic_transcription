from collections import defaultdict
import html
import json
import os
from pathlib import Path
import re
from difflib import SequenceMatcher
from threading import Lock
from time import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import UUID

from fastapi import WebSocket
from dotenv import load_dotenv
from rapidfuzz import fuzz, process

from .references import LocalReferenceStore
from .references.store import best_window_similarity
from .schemas import Lecture, ReferenceMatch, Segment, Translation
from .translation.base import TranslationRequest
from .translation.glossary import apply_glossary
from .translation.masking import mask_religious_references, replace_placeholders
from .translation.router import TranslationRouter

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
os.environ.setdefault("ARGOS_CHUNK_TYPE", "MINISBD")

ARABIC_MARKS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
NON_WORD = re.compile(r"[^\w\s\u0600-\u06ff]")
REFERENCE_TOKEN = re.compile(r"[\w\u0600-\u06ff]+")
TRANSLATION_TOKEN = re.compile(r"[^\W_]+(?:[’'\-][^\W_]+)*", re.UNICODE)
REFERENCE_FOOTNOTE = re.compile(r"\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]")
HONORIFICS = (
    "قال الله تعالى",
    "قال رسول الله صلى الله عليه وسلم",
    "وقال رسول الله صلى الله عليه وسلم",
    "قال النبي صلى الله عليه وسلم",
)
QURAN_TRIGGERS = (
    "قال الله تعالى",
    "يقول الله تعالى",
    "في كتاب الله",
    "في القرآن",
    "قال تعالى",
    "الآية",
    "بسم الله الرحمن الرحيم",
    "أعوذ بالله من الشيطان الرجيم",
    "صدق الله العظيم",
)
HADITH_TRIGGERS = (
    "قال رسول الله",
    "قال النبي",
    "قول رسول الله",
    "قول النبي",
    "عن أبي هريرة",
    "عن عائشة",
    "عن ابن عمر",
    "رواه البخاري",
    "رواه مسلم",
    "متفق عليه",
    "في الصحيحين",
    "حديث",
    "صلى الله عليه وسلم",
    "عليه الصلاة والسلام",
)


def normalize_arabic(text: str) -> str:
    text = ARABIC_MARKS.sub("", text.replace("\u0670", "ا")).replace("ـ", "")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه"}))
    text = text.replace("ء", "")
    text = NON_WORD.sub(" ", text)
    uthmani_forms = {
        "هاذا": "هذا",
        "كذالك": "كذلك",
        "اليا": "الي",
        "الاه": "اله",
        "ابراهم": "ابراهيم",
        "الرحمان": "الرحمن",
        "العلماوا": "العلما",
        "ياايها": "يا ايها",
    }
    return " ".join(uthmani_forms.get(token, token) for token in text.split()).strip()


def segment_best_text(segment: Segment) -> str:
    return segment.admin_corrected_text or segment.arabic_text or segment.raw_text or ""


class ASRModelRouter:
    def select(self, language: str | None, dialect: str | None = None, requested_model: str | None = None) -> str:
        language = (language or "auto").lower()
        if language == "ar":
            if dialect:
                dialect_model = os.getenv(f"ARABIC_WHISPER_MODEL_{dialect.upper().replace('-', '_')}")
                if dialect_model:
                    return dialect_model
            return os.getenv("ARABIC_WHISPER_MODEL", requested_model or "large-v3")
        if language in {"en", "de"}:
            return requested_model or os.getenv("WHISPER_MODEL", "large-v3")
        return requested_model or os.getenv("WHISPER_MODEL", "large-v3")


REFERENCE_CORPUS = [
    {
        "kind": "quran",
        "title": "Ash-Sharh",
        "reference": "94:6",
        "arabic": "إِنَّ مَعَ الْعُسْرِ يُسْرًا",
        "translations": {
            "en": "Indeed, with hardship comes ease.",
            "de": "Gewiss, mit der Erschwernis ist Erleichterung.",
            "fr": "À côté de la difficulté est, certes, une facilité.",
            "tr": "Şüphesiz güçlükle beraber bir kolaylık vardır.",
        },
    },
    {
        "kind": "quran",
        "title": "Al-Fatihah",
        "reference": "1:1",
        "arabic": "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ",
        "translations": {"en": "In the name of Allah, the Most Compassionate, the Most Merciful."},
    },
    {
        "kind": "quran",
        "title": "Al-Baqarah",
        "reference": "2:255",
        "arabic": "اللَّهُ لَا إِلَهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ",
        "translations": {"en": "Allah, there is no deity except Him, the Ever-Living, the Sustainer of all existence."},
    },
    {
        "kind": "hadith",
        "title": "Sahih al-Bukhari",
        "reference": "Hadith 1",
        "arabic": "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ",
        "translations": {
            "en": "Actions are judged by intentions.",
            "de": "Taten werden nach den Absichten beurteilt.",
            "fr": "Les actes ne valent que par les intentions.",
            "tr": "Ameller niyetlere göredir.",
        },
    },
    {
        "kind": "hadith",
        "title": "Sahih Muslim",
        "reference": "Hadith 55",
        "arabic": "الدِّينُ النَّصِيحَةُ",
        "translations": {"en": "Religion is sincere counsel."},
    },
    {
        "kind": "phrase",
        "title": "Islamic greeting",
        "reference": "Greeting",
        "arabic": "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ وَبَرَكَاتُهُ",
        "translations": {
            "en": "Peace, mercy, and blessings of Allah be upon you.",
            "de": "Friede, Barmherzigkeit und Segen Allahs seien mit euch.",
            "fr": "Que la paix, la miséricorde et les bénédictions d'Allah soient sur vous.",
            "tr": "Allah'ın selamı, rahmeti ve bereketi üzerinize olsun.",
        },
    },
]


class Store:
    def __init__(self) -> None:
        self.lectures: dict[UUID, Lecture] = {}
        self.segments: dict[UUID, list[Segment]] = defaultdict(list)
        self.audio_files: dict[UUID, list[dict]] = defaultdict(list)

    def lecture(self, lecture_id: UUID) -> Lecture:
        return self.lectures[lecture_id]

    def segment(self, lecture_id: UUID, segment_id: UUID) -> Segment:
        return next(s for s in self.segments[lecture_id] if s.id == segment_id)


class EventHub:
    def __init__(self) -> None:
        self.clients: dict[UUID, set[WebSocket]] = defaultdict(set)

    async def connect(self, lecture_id: UUID, websocket: WebSocket) -> None:
        await websocket.accept()
        self.clients[lecture_id].add(websocket)

    def disconnect(self, lecture_id: UUID, websocket: WebSocket) -> None:
        self.clients[lecture_id].discard(websocket)

    async def publish(self, lecture_id: UUID, event: dict) -> None:
        stale: list[WebSocket] = []
        for client in self.clients[lecture_id]:
            try:
                await client.send_json(event)
            except Exception:
                stale.append(client)
        for client in stale:
            self.disconnect(lecture_id, client)


class TranslationService:
    NLLB_LANGUAGES = {
        "ar": "arb_Arab", "en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn",
        "tr": "tur_Latn", "ur": "urd_Arab", "id": "ind_Latn", "ms": "zsm_Latn",
    }

    def __init__(self) -> None:
        self.nllb_model = None
        self.nllb_tokenizer = None
        self.nllb_lock = Lock()
        self.router = TranslationRouter()
        self.reference_excerpt_cache: dict[tuple[str, ...], str | None] = {}
        self.reference_excerpt_lock = Lock()

    def status(self) -> dict:
        argos_pairs = self._argos_pairs()
        gemma_model = self._local_gemma_model()
        provider_status = self.router.status()
        return {
            "local": True,
            "auto": True,
            "argos": argos_pairs,
            "microsoft": provider_status["microsoft"],
            "deepl": provider_status["deepl"],
            "libretranslate": provider_status["libretranslate"],
            "smartcat": provider_status["smartcat"],
            "nllb": self._module_available("transformers"),
            "hunyuan": self._hunyuan_available(),
            "gemma": bool(gemma_model),
            "gemma_model": gemma_model,
            "google": provider_status["google"],
        }

    def translate(
        self,
        text: str,
        languages: list[str],
        source_language: str = "ar",
        provider: str = "local",
        privacy_mode: bool = False,
    ) -> list[Translation]:
        matches = references.translation_matches(text, include_phrases=True)
        return self._translate_from_matches(
            text, languages, source_language, provider, privacy_mode, matches
        )

    def translate_with_reference(
        self,
        text: str,
        languages: list[str],
        reference: ReferenceMatch,
        source_language: str = "ar",
        provider: str = "local",
        privacy_mode: bool = False,
    ) -> list[Translation]:
        return self.translate_with_references(
            text, languages, [reference], source_language, provider, privacy_mode
        )

    def translate_with_references(
        self,
        text: str,
        languages: list[str],
        selected_references: list[ReferenceMatch],
        source_language: str = "ar",
        provider: str = "local",
        privacy_mode: bool = False,
    ) -> list[Translation]:
        matches = [
            {
                "kind": reference.kind,
                "title": reference.title,
                "reference": reference.reference,
                "arabic": reference.detected_text or reference.excerpt,
                "translations": reference.translations,
                "canonical_arabic_text": reference.canonical_arabic_text or reference.excerpt,
                "translation_sources": reference.translation_sources,
                "confidence": reference.confidence,
                "status": "admin_approved",
                "reference_match": reference,
            }
            for reference in selected_references
        ]
        return self._translate_from_matches(
            text, languages, source_language, provider, privacy_mode, matches
        )

    def translate_with_detected_references(
        self,
        text: str,
        languages: list[str],
        detected_references: list[ReferenceMatch],
        source_language: str = "ar",
        provider: str = "local",
        privacy_mode: bool = False,
    ) -> list[Translation]:
        """Translate using the citation pass already performed for this segment."""
        matches = []
        for reference in detected_references:
            detected_text = reference.detected_text
            canonical = reference.canonical_arabic_text or reference.excerpt
            if not detected_text or not reference.translations:
                continue
            is_curated_short_reference = (
                reference.source_name == "local_reference_corpus"
                and reference.status == "probable"
            )
            if (
                reference.status not in {"verified", "admin_approved", "auto_applied"}
                and not is_curated_short_reference
            ):
                continue
            if reference.kind == "hadith" and not is_curated_short_reference:
                quoted = self._remove_reference_intro(detected_text)
                canonical_quote = self._remove_reference_intro(canonical)
                quoted_tokens = set(normalize_arabic(quoted).split())
                canonical_tokens = set(normalize_arabic(canonical_quote).split())
                quoted_coverage = len(quoted_tokens & canonical_tokens) / max(
                    1, len(quoted_tokens)
                )
                if len(quoted_tokens) < 4 or quoted_coverage < 0.65:
                    continue
            matches.append(
                {
                    "kind": reference.kind,
                    "title": reference.title,
                    "reference": reference.reference,
                    "arabic": detected_text,
                    "translations": reference.translations,
                    "canonical_arabic_text": canonical,
                    "confidence": reference.confidence,
                    "status": reference.status,
                    "source_name": reference.source_name,
                    "translation_sources": reference.translation_sources,
                    "reference_match": reference,
                }
            )
        matches.extend(
            item
            for item in references.find_matches(
                text, include_phrases=True, asr_confidence=0.94
            )
            if item["kind"] == "phrase"
        )
        return self._translate_from_matches(
            text, languages, source_language, provider, privacy_mode, matches
        )

    def _translate_from_matches(
        self,
        text: str,
        languages: list[str],
        source_language: str,
        provider: str,
        privacy_mode: bool,
        matches: list[dict],
    ) -> list[Translation]:
        known = self._whole_utterance_translation(text, matches)
        translations = []
        for language in languages:
            if known.get(language):
                translations.append(Translation(language=language, text=known[language], provider="canonical_local"))
                continue
            translated_text, selected_provider, used_placeholders = self._translate_reference_aware(
                text, matches, source_language, language, provider, privacy_mode
            )
            translations.append(
                Translation(
                    language=language,
                    text=apply_glossary(translated_text, source_language, language),
                    provider=selected_provider,
                    used_placeholders=used_placeholders,
                )
            )
        return translations

    @staticmethod
    def _remove_reference_intro(text: str) -> str:
        normalized = normalize_arabic(text)
        for phrase in (*HONORIFICS, *HADITH_TRIGGERS):
            normalized = normalized.replace(normalize_arabic(phrase), " ")
        return " ".join(normalized.split())

    @staticmethod
    def _aligned_arabic_span(spoken: str, canonical: str) -> tuple[int, int, float] | None:
        spoken_tokens = normalize_arabic(spoken).split()
        canonical_tokens = normalize_arabic(canonical).split()
        basmala_tokens = normalize_arabic("بسم الله الرحمن الرحيم").split()
        if (
            canonical_tokens[:len(basmala_tokens)] == basmala_tokens
            and spoken_tokens[:len(basmala_tokens)] != basmala_tokens
        ):
            canonical_tokens = canonical_tokens[len(basmala_tokens):]
        if not spoken_tokens or not canonical_tokens:
            return None
        best: tuple[float, int, int] | None = None
        minimum = max(1, len(spoken_tokens) - 3)
        maximum = min(len(canonical_tokens), len(spoken_tokens) + 3)
        spoken_text = " ".join(spoken_tokens)
        spoken_set = set(spoken_tokens)
        for size in range(minimum, maximum + 1):
            for start in range(0, len(canonical_tokens) - size + 1):
                candidate_tokens = canonical_tokens[start:start + size]
                candidate_text = " ".join(candidate_tokens)
                sequence = fuzz.ratio(spoken_text, candidate_text) / 100
                overlap = len(spoken_set & set(candidate_tokens)) / max(
                    1, min(len(spoken_set), len(set(candidate_tokens)))
                )
                score = 0.75 * sequence + 0.25 * overlap
                if best is None or score > best[0]:
                    best = (score, start, start + size)
        if best is None or best[0] < 0.55:
            return None
        return best[1], best[2], best[0]

    @staticmethod
    def _clean_verified_excerpt(text: str) -> str:
        text = REFERENCE_FOOTNOTE.sub("", text)
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        return " ".join(text.split()).strip(" ,;:-")

    @staticmethod
    def _translation_words(text: str) -> list[tuple[str, int, int]]:
        return [
            (match.group().casefold(), match.start(), match.end())
            for match in TRANSLATION_TOKEN.finditer(text)
            if not match.group().isdigit()
        ]

    def _extract_verified_translation_span(
        self,
        draft: str,
        verified: str,
        source_start: int,
        source_end: int,
        source_length: int,
    ) -> tuple[str, float] | None:
        draft_words = self._translation_words(draft)
        verified_words = self._translation_words(verified)
        if not draft_words or not verified_words:
            return None
        draft_text = " ".join(word for word, _, _ in draft_words)
        draft_set = {word for word, _, _ in draft_words}
        minimum = max(1, int(len(draft_words) * 0.60))
        maximum = min(len(verified_words), int(len(draft_words) * 2.2) + 4)
        source_midpoint = ((source_start + source_end) / 2) / max(1, source_length)
        best: tuple[float, float, int, int] | None = None
        for size in range(minimum, maximum + 1):
            for start in range(0, len(verified_words) - size + 1):
                end = start + size
                candidate_text = " ".join(word for word, _, _ in verified_words[start:end])
                candidate_set = {word for word, _, _ in verified_words[start:end]}
                ratio = fuzz.ratio(draft_text, candidate_text) / 100
                token_set = fuzz.token_set_ratio(draft_text, candidate_text) / 100
                draft_recall = len(draft_set & candidate_set) / max(1, len(draft_set))
                length_similarity = min(len(draft_words), size) / max(len(draft_words), size)
                target_midpoint = ((start + end) / 2) / len(verified_words)
                position = max(0.0, 1.0 - abs(source_midpoint - target_midpoint))
                start_char = verified_words[start][1]
                end_char = verified_words[end - 1][2]
                left_boundary = start == 0 or verified[start_char - 1] in ".!?;:,—–"
                right_boundary = end == len(verified_words) or verified[end_char:end_char + 1] in ".!?;:,—–"
                boundary = (int(left_boundary) + int(right_boundary)) / 2
                internal_breaks = len(re.findall(r"[.!?;]", verified[start_char:end_char]))
                text_score = (
                    0.35 * token_set
                    + 0.30 * ratio
                    + 0.20 * draft_recall
                    + 0.15 * length_similarity
                )
                score = (
                    0.80 * text_score
                    + 0.08 * position
                    + 0.12 * boundary
                    - min(0.16, 0.08 * internal_breaks)
                )
                if best is None or score > best[0]:
                    best = (score, text_score, start, end)
        if best is None or best[1] < 0.48 or best[0] < 0.53:
            return None
        _, score, start, end = best
        start_char = verified_words[start][1]
        end_char = verified_words[end - 1][2]
        next_start = verified_words[end][1] if end < len(verified_words) else len(verified)
        trailing = verified[end_char:next_start]
        punctuation = re.match(r"(?:\s*\[\s*\d+\s*\])?\s*[.!?;]", trailing)
        if punctuation:
            end_char += punctuation.end()
        excerpt = verified[start_char:end_char]
        excerpt = self._clean_verified_excerpt(excerpt)
        return (excerpt, score) if excerpt else None

    def _verified_reference_excerpt(
        self,
        item: dict,
        target_language: str,
        source_language: str,
        provider: str,
        privacy_mode: bool,
    ) -> str | None:
        verified = item.get("translations", {}).get(target_language)
        spoken = item.get("arabic", "")
        canonical = item.get("canonical_arabic_text") or spoken
        if not verified or not spoken or not canonical:
            return None
        alignment = self._aligned_arabic_span(spoken, canonical)
        if not alignment:
            return None
        source_start, source_end, source_score = alignment
        spoken_tokens = normalize_arabic(spoken).split()
        canonical_tokens = normalize_arabic(canonical).split()
        basmala_tokens = normalize_arabic("بسم الله الرحمن الرحيم").split()
        if (
            canonical_tokens[:len(basmala_tokens)] == basmala_tokens
            and spoken_tokens[:len(basmala_tokens)] != basmala_tokens
        ):
            canonical_tokens = canonical_tokens[len(basmala_tokens):]
        source_length = len(canonical_tokens)
        source_coverage = (source_end - source_start) / max(1, source_length)
        if source_coverage >= 0.82 and source_score >= 0.78:
            excerpt = self._clean_verified_excerpt(verified)
        else:
            cache_key = (
                item.get("kind", ""),
                item.get("reference", ""),
                target_language,
                normalize_arabic(spoken),
                verified,
                provider,
                str(privacy_mode),
            )
            with self.reference_excerpt_lock:
                cache_hit = cache_key in self.reference_excerpt_cache
                excerpt = self.reference_excerpt_cache.get(cache_key)
            if not cache_hit:
                try:
                    draft, _ = self._translate_general(
                        spoken,
                        source_language,
                        target_language,
                        provider,
                        privacy_mode,
                    )
                    extracted = self._extract_verified_translation_span(
                        draft,
                        verified,
                        source_start,
                        source_end,
                        source_length,
                    )
                    excerpt = extracted[0] if extracted else None
                except RuntimeError:
                    excerpt = None
                with self.reference_excerpt_lock:
                    self.reference_excerpt_cache[cache_key] = excerpt
        reference_match = item.get("reference_match")
        if excerpt and reference_match is not None:
            reference_match.translation_excerpts[target_language] = excerpt
            source = reference_match.translation_sources.get(target_language, "verified corpus")
            reference_match.translation_excerpt_sources[target_language] = f"{source} · aligned excerpt"
        return excerpt

    def _translate_reference_aware(
        self,
        text: str,
        matches: list[dict],
        source_language: str,
        target_language: str,
        provider: str,
        privacy_mode: bool = False,
    ) -> tuple[str, str, bool]:
        if not matches or not any(target_language in item.get("translations", {}) for item in matches):
            translated, selected = self._translate_general(text, source_language, target_language, provider, privacy_mode)
            return translated, selected, False

        ref_payloads = []
        for item in matches:
            if item["kind"] not in {"quran", "hadith"}:
                continue
            excerpt = self._verified_reference_excerpt(
                item,
                target_language,
                source_language,
                provider,
                privacy_mode,
            )
            if not excerpt:
                continue
            ref_payloads.append(
                {
                    "kind": item["kind"],
                    "reference": item["reference"],
                    "excerpt": item["arabic"],
                    "canonical_arabic_text": item.get("canonical_arabic_text") or item["arabic"],
                    "status": item.get("status", "verified"),
                    "translations": {target_language: excerpt},
                }
            )
        masked_text, placeholder_map = mask_religious_references(text, ref_payloads)
        if placeholder_map:
            if masked_text.strip() in placeholder_map:
                replacement = placeholder_map[masked_text.strip()]["translations"][target_language]
                return replacement, "canonical_local", True
            translated, selected = self._translate_general(
                masked_text, source_language, target_language, provider, privacy_mode
            )
            replaced = replace_placeholders(translated, placeholder_map, target_language)
            expected = [item["translations"][target_language] for item in ref_payloads]
            if all(translation in replaced for translation in expected):
                return replaced, selected, True
            return self._translate_reference_chunks(
                text,
                ref_payloads,
                source_language,
                target_language,
                provider,
                privacy_mode,
            )

        translated, selected = self._translate_general(
            text, source_language, target_language, provider, privacy_mode
        )
        return translated, selected, False

    def _translate_reference_chunks(
        self,
        text: str,
        references_to_preserve: list[dict],
        source_language: str,
        target_language: str,
        provider: str,
        privacy_mode: bool,
    ) -> tuple[str, str, bool]:
        located = []
        occupied: list[tuple[int, int]] = []
        for reference in references_to_preserve:
            excerpt = reference["excerpt"]
            starts = [match.start() for match in re.finditer(re.escape(excerpt), text)]
            start = next(
                (
                    candidate
                    for candidate in starts
                    if not any(
                        candidate < used_end and candidate + len(excerpt) > used_start
                        for used_start, used_end in occupied
                    )
                ),
                -1,
            )
            if start < 0:
                continue
            end = start + len(excerpt)
            occupied.append((start, end))
            located.append((start, end, reference))
        located.sort(key=lambda item: item[0])

        parts = []
        selected_provider = "canonical_local"
        cursor = 0
        for start, end, reference in located:
            if start < cursor:
                continue
            commentary = text[cursor:start].strip()
            if commentary:
                translated, selected_provider = self._translate_general(
                    commentary,
                    source_language,
                    target_language,
                    provider,
                    privacy_mode,
                )
                parts.append(translated.strip())
            parts.append(reference["translations"][target_language].strip())
            cursor = end
        commentary = text[cursor:].strip()
        if commentary:
            translated, selected_provider = self._translate_general(
                commentary,
                source_language,
                target_language,
                provider,
                privacy_mode,
            )
            parts.append(translated.strip())
        return " ".join(part for part in parts if part), selected_provider, True

    def _translate_general(
        self,
        text: str,
        source_language: str,
        target_language: str,
        provider: str,
        privacy_mode: bool = False,
    ) -> tuple[str, str]:
        request = TranslationRequest(
            text=text,
            source_lang=source_language,
            target_lang=target_language,
            privacy_mode=privacy_mode,
        )
        selected = self.router.select_provider(request, provider)
        if provider != "auto" and selected in self.router.providers and not self.router.providers[selected].available():
            raise RuntimeError(f"Translation provider '{selected}' is not configured or unavailable")
        providers_to_try = [selected]
        if provider == "auto":
            cloud_candidates = [
                name
                for name in self.router.CLOUD_ORDER
                if name != "local"
                if name in self.router.providers and self.router.providers[name].available()
            ]
            if privacy_mode:
                cloud_candidates = [name for name in cloud_candidates if name == "libretranslate"]
            local_candidates = ["hunyuan", "nllb", "gemma", "local"]
            providers_to_try = local_candidates if privacy_mode else [*cloud_candidates, *local_candidates]
        last_error: Exception | None = None
        for candidate in dict.fromkeys(providers_to_try):
            try:
                if candidate in self.router.providers:
                    if not self.router.providers[candidate].available():
                        continue
                    return self.router.providers[candidate].translate(request), candidate
                if candidate == "nllb":
                    return self._translate_nllb(text, source_language, target_language), "nllb"
                if candidate == "hunyuan":
                    if not self._hunyuan_available():
                        continue
                    return self._translate_hunyuan(text, source_language, target_language), "hunyuan"
                if candidate == "gemma":
                    return self._translate_gemma(text, source_language, target_language), "gemma"
                return self._translate_argos(text, source_language, target_language), "local"
            except Exception as exc:
                last_error = exc
                if provider != "auto":
                    raise
        if last_error and provider != "auto":
            raise RuntimeError(str(last_error)) from last_error
        return self._translate_argos(text, source_language, target_language), "local"

    def _hunyuan_base_url(self) -> str:
        return os.getenv("HUNYUAN_TRANSLATION_URL", "http://127.0.0.1:8081").rstrip("/")

    def _hunyuan_available(self) -> bool:
        try:
            with urlopen(f"{self._hunyuan_base_url()}/v1/models", timeout=0.5) as response:
                return response.status < 500
        except Exception:
            return False

    def _translate_hunyuan(self, text: str, source_language: str, target_language: str) -> str:
        language_names = {
            "ar": "Arabic", "en": "English", "de": "German", "fr": "French",
            "tr": "Turkish", "ur": "Urdu", "id": "Indonesian", "ms": "Malay",
        }
        target = language_names.get(target_language, target_language)
        source = language_names.get(source_language, source_language)
        prompt = (
            f"Translate this {source} Islamic lecture subtitle into {target}. Return only the translation. "
            "Translate every sentence in order and preserve names and Quran or Hadith wording. "
            "Do not infer missing words, add prayers, explanations, parentheticals, commentary, or a conclusion. "
            "When wording is ambiguous, translate it literally instead of guessing.\n\n"
            f"{text}"
        )
        model_name = os.getenv("HUNYUAN_TRANSLATION_MODEL") or str(
            Path(__file__).resolve().parents[2] / "models" / "hunyuan-mt-7b-4bit"
        )
        body = json.dumps({
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": min(384, max(96, len(text.split()) * 4)),
        }).encode()
        request = Request(
            f"{self._hunyuan_base_url()}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                payload = json.load(response)
        except Exception as exc:
            raise RuntimeError(f"Hunyuan translation request failed: {exc}") from exc
        output = payload["choices"][0]["message"]["content"].strip()
        output = re.sub(r"^\*\*Source Subtitle:\*\*\s*", "", output, flags=re.I)
        output = re.sub(r"^The source subtitle reads:\s*", "", output, flags=re.I)
        return output.strip()

    def _module_available(self, name: str) -> bool:
        try:
            __import__(name)
            return True
        except ImportError:
            return False

    def _translate_nllb(self, text: str, source_language: str, target_language: str) -> str:
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("NLLB requires the transformers package") from exc
        source = self.NLLB_LANGUAGES.get(source_language)
        target = self.NLLB_LANGUAGES.get(target_language)
        if not source or not target:
            raise RuntimeError(f"NLLB language mapping unavailable for {source_language} → {target_language}")
        with self.nllb_lock:
            if self.nllb_model is None:
                model_name = os.getenv("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
                self.nllb_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.nllb_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.nllb_tokenizer.src_lang = source
            inputs = self.nllb_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            generated = self.nllb_model.generate(
                **inputs,
                forced_bos_token_id=self.nllb_tokenizer.convert_tokens_to_ids(target),
                max_new_tokens=512,
            )
            return self.nllb_tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    def _translate_gemma(self, text: str, source_language: str, target_language: str) -> str:
        prompt = (
            f"Translate the following {source_language} text into {target_language}. "
            "Preserve the complete meaning, including Quran or Hadith quotations and surrounding commentary. "
            f"Return only the translation.\n\n{text}"
        )
        return self._generate_gemma(prompt, max_new_tokens=512)

    def refine_transcript(self, text: str, language: str | None, context: str | None = None) -> str:
        prompt = (
            f"This is an Islamic lecture, khutbah, mosque talk, or live lesson transcript. "
            f"Correct this {language or 'spoken'} transcript segment. Fix recognition errors only. "
            "Preserve every statement, do not summarize, and return only the corrected transcript. "
            "Pay special attention to Quran, Hadith, Islamic Arabic wording, names of narrators, "
            "and common phrases such as صلى الله عليه وسلم. "
            "Do not invent or complete Quran or Hadith text; only correct what is plausibly present in the transcript. "
            "Do not add or remove honorifics. Previous segments are context only: never copy their words into the "
            "current segment. If a correction is uncertain, leave the current wording unchanged."
        )
        if context:
            prompt += f"\nLecture context and previous segments:\n{context}"
        return self._generate_gemma(
            f"{prompt}\n\nTranscript:\n{text}",
            max_new_tokens=min(384, max(96, len(text.split()) * 8)),
        )

    def _ollama_base_url(self) -> str:
        return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

    def _local_gemma_model(self) -> str | None:
        requested = os.getenv("GEMMA_MODEL", "gemma3:4b")
        try:
            with urlopen(f"{self._ollama_base_url()}/api/tags", timeout=2) as response:
                models = json.load(response).get("models", [])
            names = {item.get("name") or item.get("model") for item in models}
            return requested if requested in names else next(
                (name for name in names if name and name.startswith("gemma")), None
            )
        except Exception:
            return None

    def _generate_gemma(self, prompt: str, max_new_tokens: int = 512) -> str:
        model = self._local_gemma_model()
        if not model:
            raise RuntimeError("No local Gemma model is installed or Ollama is not running")
        body = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": max_new_tokens,
            },
        }).encode()
        request = Request(
            f"{self._ollama_base_url()}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=180) as response:
                payload = json.load(response)
        except Exception as exc:
            raise RuntimeError(f"Local Gemma generation failed: {exc}") from exc
        return payload.get("response") or payload.get("text") or payload.get("output") or ""

    def _whole_utterance_translation(self, text: str, matches: list[dict]) -> dict[str, str]:
        if len(matches) != 1:
            return {}
        normalized_text = normalize_arabic(text)
        for phrase in HONORIFICS:
            normalized_text = normalized_text.replace(normalize_arabic(phrase), " ")
        text_tokens = normalized_text.split()
        candidate_tokens = normalize_arabic(matches[0]["arabic"]).split()
        canonical_tokens = normalize_arabic(
            matches[0].get("canonical_arabic_text") or matches[0]["arabic"]
        ).split()
        # A verified corpus translation may replace the utterance only when the
        # reference is the utterance, not when it is embedded in commentary.
        if (
            len(text_tokens) <= len(candidate_tokens) + 2
            and len(candidate_tokens) / max(1, len(canonical_tokens)) >= 0.82
        ):
            cleaned = {
                language: self._clean_verified_excerpt(translation)
                for language, translation in matches[0]["translations"].items()
            }
            reference_match = matches[0].get("reference_match")
            if reference_match is not None:
                reference_match.translation_excerpts.update(cleaned)
                for language in cleaned:
                    source = reference_match.translation_sources.get(language, "verified corpus")
                    reference_match.translation_excerpt_sources[language] = (
                        f"{source} · full verified translation"
                    )
            return cleaned
        return {}

    def _argos_pairs(self) -> list[str]:
        try:
            from argostranslate import translate as argos_translate
        except ImportError:
            return []
        return [
            f"{source.code}-{target.to_lang.code}"
            for source in argos_translate.get_installed_languages()
            for target in source.translations_from
            if source.code != target.to_lang.code
        ]

    def _translate_argos(self, text: str, source_language: str, target_language: str) -> str:
        try:
            from argostranslate import translate as argos_translate

            return argos_translate.translate(text, source_language, target_language)
        except Exception:
            return f"Local translator unavailable for {source_language.upper()} → {target_language.upper()}."

    def _translate_google(self, text: str, languages: list[str], source_language: str) -> list[Translation]:
        api_key = os.getenv("GOOGLE_TRANSLATE_API_KEY")
        if not api_key:
            raise RuntimeError("Google Translate is selected but GOOGLE_TRANSLATE_API_KEY is not configured")
        results = []
        for language in languages:
            body = urlencode(
                {"q": text, "source": source_language, "target": language, "format": "text"}
            ).encode()
            request = Request(
                f"https://translation.googleapis.com/language/translate/v2?key={api_key}",
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=20) as response:
                    payload = json.load(response)
            except HTTPError as exc:
                detail = exc.read().decode(errors="replace")
                raise RuntimeError(f"Google Translate request failed: {detail}") from exc
            translated = payload["data"]["translations"][0]["translatedText"]
            results.append(Translation(language=language, text=html.unescape(translated)))
        return results


class ReferenceService:
    def __init__(self) -> None:
        self.quran_token: str | None = None
        self.quran_token_expires_at = 0.0
        self.local_store = LocalReferenceStore(
            Path(os.getenv("REFERENCE_DB_PATH", Path(__file__).resolve().parents[2] / "data" / "references.sqlite")),
            normalize_arabic,
        )

    def status(self) -> dict:
        local_status = self.local_store.status()
        return {
            "local_corpus": True,
            "local_database": local_status,
            "quran_foundation": bool(os.getenv("QF_CLIENT_ID") and os.getenv("QF_CLIENT_SECRET")),
            "hadith_external": bool(os.getenv("HADITH_SEARCH_API_URL")),
        }

    def import_local_sources(self) -> dict:
        before = self.local_store.status()
        self.local_store.ensure_imports()
        after = self.local_store.status()
        return {"before": before, "after": after}

    def _remove_triggers(self, text: str, kind: str | None = None) -> str:
        phrases = HONORIFICS
        if kind == "quran":
            phrases = QURAN_TRIGGERS
        elif kind == "hadith":
            phrases = HADITH_TRIGGERS
        for phrase in phrases:
            normalized_phrase = normalize_arabic(phrase)
            if text != normalized_phrase:
                text = text.replace(normalized_phrase, " ")
        return " ".join(token for token in text.split() if token != "و")

    def _reference_query(self, text: str, kind: str) -> str:
        normalized = normalize_arabic(text)
        if kind == "quran":
            triggers = QURAN_TRIGGERS
        else:
            quote_triggers = HADITH_TRIGGERS[:7]
            triggers = quote_triggers
        trigger_ends = []
        for trigger in triggers:
            normalized_trigger = normalize_arabic(trigger)
            position = normalized.rfind(normalized_trigger)
            if position >= 0:
                trigger_ends.append(position + len(normalized_trigger))
        if trigger_ends:
            tail = self._remove_triggers(normalized[max(trigger_ends):], kind)
            if kind == "hadith" and " قال " in f" {tail} ":
                quoted = tail.rsplit(" قال ", 1)[-1].strip()
                if 2 <= len(quoted.split()) <= 6 and len(tail.split()) <= 20:
                    return quoted
            if len(tail.split()) >= 2:
                return tail
        query = self._remove_triggers(normalized, kind) or normalized
        if kind == "hadith" and query.startswith("قال "):
            query = query.removeprefix("قال ").strip()
        return query

    def _word_order_score(self, query_tokens: list[str], candidate_tokens: list[str]) -> float:
        if not query_tokens or not candidate_tokens:
            return 0.0
        positions = [query_tokens.index(token) for token in candidate_tokens if token in query_tokens]
        if len(positions) < 2:
            return 0.0
        ordered = sum(1 for left, right in zip(positions, positions[1:]) if right >= left)
        return ordered / max(1, len(positions) - 1)

    def _confidence_status(self, kind: str, score: float, margin: float = 1.0) -> str:
        if kind == "hadith":
            if score >= 0.93 and margin >= 0.05:
                return "verified"
            if score >= 0.82:
                return "probable"
            return "rejected"
        if kind == "quran":
            if score >= 0.90:
                return "verified"
            if score >= 0.75:
                return "probable"
            return "rejected"
        return "verified" if score >= 0.75 else "rejected"

    def score(self, text: str, candidate: str, kind: str | None = None, asr_confidence: float = 0.94) -> float:
        normalized_text = normalize_arabic(text)
        source_trigger_score = 0.0
        if kind == "hadith":
            source_trigger_score = 1.0 if any(normalize_arabic(trigger) in normalized_text for trigger in HADITH_TRIGGERS) else 0.0
        normalized_text = self._remove_triggers(normalized_text, kind)
        normalized_candidate = normalize_arabic(candidate)
        if normalized_candidate in normalized_text:
            return 1.0
        if kind == "hadith" and len(normalized_text.split()) >= 2 and normalized_text in normalized_candidate:
            return min(0.96, 0.86 + 0.02 * min(5, len(normalized_text.split())))
        window_similarity, window_overlap = (
            best_window_similarity(normalized_text, normalized_candidate)
            if kind in {"quran", "hadith"}
            else (0.0, 0.0)
        )
        partial_similarity = (
            fuzz.partial_ratio(normalized_text, normalized_candidate) / 100
            if kind in {"quran", "hadith"}
            else 0.0
        )
        if kind in {"quran", "hadith"} and max(window_similarity, partial_similarity) >= 0.65:
            alignment = fuzz.partial_ratio_alignment(normalized_text, normalized_candidate)
            if alignment and alignment.dest_end > alignment.dest_start:
                start = normalized_candidate.rfind(" ", 0, alignment.dest_start) + 1
                end = normalized_candidate.find(" ", alignment.dest_end)
                if end < 0:
                    end = len(normalized_candidate)
                normalized_candidate = normalized_candidate[start:end].strip()
        query_tokens = normalized_text.split()
        candidate_tokens = normalized_candidate.split()
        text_token_set = set(query_tokens)
        candidate_token_set = set(candidate_tokens)
        denominator = min(len(text_token_set), len(candidate_token_set)) if kind == "quran" else len(candidate_token_set)
        token_score = len(text_token_set & candidate_token_set) / max(1, denominator)
        sequence_score = max(
            window_similarity,
            partial_similarity,
            SequenceMatcher(None, normalized_text, normalized_candidate).ratio(),
        )
        word_order = self._word_order_score(query_tokens, candidate_tokens)
        phrase_length = min(1.0, max(len(text_token_set & candidate_token_set), window_overlap * 3) / 3)
        if kind == "hadith":
            asr_variant_boost = 0.02 if source_trigger_score and sequence_score >= 0.90 and token_score >= 0.60 else 0.0
            score = min(
                1.0,
                0.35 * token_score
                + 0.25 * sequence_score
                + 0.15 * word_order
                + 0.10 * source_trigger_score
                + 0.10 * phrase_length
                + 0.05 * asr_confidence
                + asr_variant_boost,
            )
            if len(query_tokens) >= 5 and sequence_score >= 0.92:
                score = max(score, 0.83)
            if len(query_tokens) >= 8 and partial_similarity >= 0.78:
                score = max(score, min(0.90, 0.70 + 0.20 * partial_similarity))
            return score
        score = min(
            1.0,
            0.40 * token_score
            + 0.25 * sequence_score
            + 0.20 * word_order
            + 0.10 * phrase_length
            + 0.05 * asr_confidence,
        )
        if kind == "quran" and len(query_tokens) >= 3 and sequence_score >= 0.84:
            score = max(score, 0.76)
        return score

    def find_matches(self, text: str, include_phrases: bool = False, asr_confidence: float = 0.94) -> list[dict]:
        matches = []
        for item in REFERENCE_CORPUS:
            if item["kind"] == "phrase" and not include_phrases:
                continue
            score = self.score(text, item["arabic"], item["kind"], asr_confidence)
            threshold = 0.90 if item["kind"] == "quran" else 0.82 if item["kind"] == "hadith" else 0.75
            if score >= threshold:
                matches.append({**item, "confidence": score})
        sorted_matches = sorted(matches, key=lambda item: item["confidence"], reverse=True)
        for index, item in enumerate(sorted_matches):
            second = next((other for other in sorted_matches if other["kind"] == item["kind"] and other is not item), None)
            margin = item["confidence"] - second["confidence"] if second else 1.0
            item["status"] = self._confidence_status(item["kind"], item["confidence"], margin)
        return sorted_matches

    def translation_matches(
        self,
        text: str,
        include_phrases: bool = False,
        asr_confidence: float = 0.94,
    ) -> list[dict]:
        matches = self.find_matches(text, include_phrases, asr_confidence)
        for item in matches:
            if item["kind"] not in {"quran", "hadith"}:
                continue
            located = self._locate_reference_span(text, item["arabic"])
            if located:
                item["arabic"] = located[2]
        database_matches = self._annotate_reference_spans(
            text,
            self._detect_local_database(text, asr_confidence),
        )
        for item in database_matches:
            if item.status != "verified" or not item.translations:
                continue
            if not item.detected_text:
                continue
            normalized_query = normalize_arabic(item.detected_text)
            normalized_candidate = normalize_arabic(item.canonical_arabic_text or item.excerpt)
            normalized_candidate = normalized_candidate.removeprefix(
                normalize_arabic("بسم الله الرحمن الرحيم") + " "
            )
            query_tokens = set(normalized_query.split())
            candidate_tokens = set(normalized_candidate.split())
            candidate_coverage = len(query_tokens & candidate_tokens) / max(1, len(candidate_tokens))
            if candidate_coverage < 0.65:
                continue
            matches.append(
                {
                    "kind": item.kind,
                    "title": item.title,
                    "reference": item.reference,
                    "arabic": item.detected_text,
                    "translations": item.translations,
                    "confidence": item.confidence,
                    "status": item.status,
                    "source_name": item.source_name,
                    "translation_sources": item.translation_sources,
                }
            )
        ranked = sorted(
            matches,
            key=lambda item: (
                item.get("source_name") == "Tanzil"
                and any(
                    source.startswith("QuranEnc.com")
                    for source in item.get("translation_sources", {}).values()
                ),
                item.get("source_name") == "LK Hadith Corpus (Bukhari gold)",
                item["confidence"],
            ),
            reverse=True,
        )
        unique = []
        seen = set()
        for item in ranked:
            key = (item["kind"], item["reference"])
            if key not in seen:
                unique.append(item)
                seen.add(key)
        return unique

    def _detect_local_database(
        self,
        text: str,
        asr_confidence: float = 0.94,
        explicit_kind: str | None = None,
    ) -> list[ReferenceMatch]:
        matches = []
        quran_query = self._reference_query(text, "quran")
        hadith_query = self._reference_query(text, "hadith")
        normalized_text = normalize_arabic(text)
        has_explicit_quran_trigger = any(
            normalize_arabic(trigger) in normalized_text
            for trigger in QURAN_TRIGGERS
        )
        has_explicit_hadith_trigger = any(
            normalize_arabic(trigger) in normalized_text
            for trigger in HADITH_TRIGGERS[:7]
        )
        standalone_greeting = normalized_text in {
            normalize_arabic("السلام عليكم"),
            normalize_arabic("السلام عليكم ورحمة الله"),
            normalize_arabic("السلام عليكم ورحمة الله وبركاته"),
        }
        search_quran = explicit_kind != "hadith" and not (
            (has_explicit_hadith_trigger and not has_explicit_quran_trigger)
            or (standalone_greeting and explicit_kind != "quran")
        )
        search_hadith = explicit_kind != "quran" and not (
            standalone_greeting and explicit_kind != "hadith"
        )
        quran_tokens = quran_query.split()
        quran_windows = []
        for size in (12, 9, 6, 4, 3, 2):
            if len(quran_tokens) <= size:
                continue
            stride = 1 if size <= 4 else max(1, size // 2)
            starts = list(range(0, len(quran_tokens) - size + 1, stride))
            final_start = len(quran_tokens) - size
            if final_start not in starts:
                starts.append(final_start)
            quran_windows.extend(
                " ".join(quran_tokens[start:start + size])
                for start in starts
            )
        quran_scores = {}
        quran_candidates = {}
        retrieval_windows = [
            window
            for window in quran_windows
            if len(window.split()) >= 6
        ]
        candidate_pool = (
            self.local_store.search_quran_windows(
                [quran_query, *retrieval_windows],
                limit_per_window=12,
                total_limit=192,
            )
            if search_quran
            else []
        )
        normalized_basmala = normalize_arabic("بسم الله الرحمن الرحيم") + " "
        candidate_features = {
            candidate.ayah_key: (
                normalize_arabic(candidate.text_uthmani).removeprefix(normalized_basmala)
            )
            for candidate in candidate_pool
        }

        def candidates_for_window(window: str, limit: int = 6):
            normalized_window = normalize_arabic(window)
            window_tokens = set(normalized_window.split())
            ranked = []
            for candidate in candidate_pool:
                comparison_candidate = candidate_features[candidate.ayah_key]
                candidate_tokens = set(comparison_candidate.split())
                overlap = len(window_tokens & candidate_tokens) / max(
                    1, min(len(window_tokens), len(candidate_tokens))
                )
                exact = normalized_window in comparison_candidate
                fuzzy = fuzz.partial_ratio(normalized_window, comparison_candidate) / 100
                if exact or overlap >= 0.30 or fuzzy >= 0.72:
                    ranked.append(((exact, max(overlap, fuzzy)), candidate))
            ranked.sort(key=lambda item: item[0], reverse=True)
            return [candidate for _, candidate in ranked[:limit]]

        candidate_windows = [
            (quran_query, candidates_for_window(quran_query, limit=16))
        ]
        candidate_windows.extend(
            (window, candidates_for_window(window))
            for window in dict.fromkeys(quran_windows)
        )
        for window, candidates in candidate_windows:
            normalized_window_for_count = normalize_arabic(window)
            candidate_count = sum(
                normalized_window_for_count in normalize_arabic(candidate.text_uthmani)
                for candidate in candidates
            )
            for ayah in candidates:
                normalized_window = normalize_arabic(window)
                normalized_ayah = normalize_arabic(ayah.text_uthmani)
                comparison_ayah = normalized_ayah.removeprefix(
                    normalize_arabic("بسم الله الرحمن الرحيم") + " "
                )
                score = self.score(window, comparison_ayah, "quran", asr_confidence)
                window_tokens = set(normalized_window.split())
                ayah_tokens = set(comparison_ayah.split())
                overlap = len(window_tokens & ayah_tokens)
                coverage = overlap / max(1, min(len(window_tokens), len(ayah_tokens)))
                ayah_coverage = overlap / max(1, len(ayah_tokens))
                window_length = len(normalized_window.split())
                exact_phrase = (
                    (
                        window_length >= 6
                        or (window_length >= 3 and ayah_coverage >= 0.70)
                        or (window_length >= 4 and candidate_count == 1)
                        or (
                            window_length == 2
                            and normalized_window == comparison_ayah
                            and candidate_count == 1
                        )
                    )
                    and normalized_window in comparison_ayah
                )
                short_fuzzy = (
                    len(quran_tokens) <= 5
                    and overlap >= 2
                    and coverage >= 0.50
                    and score >= 0.75
                )
                recall_candidate = (
                    window_length >= 5
                    and coverage >= 0.55
                    and score >= 0.76
                )
                reliable = exact_phrase or short_fuzzy or recall_candidate or (
                    overlap >= 5
                    and coverage >= 0.70
                    and score >= 0.82
                )
                if reliable and score > quran_scores.get(ayah.ayah_key, 0):
                    quran_scores[ayah.ayah_key] = score
                    quran_candidates[ayah.ayah_key] = ayah
        for ayah_key, score in sorted(
            quran_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            if score >= 0.75:
                ayah = quran_candidates[ayah_key]
                matches.append(ReferenceMatch(
                    kind="quran",
                    title="Qur'an",
                    reference=ayah.ayah_key,
                    confidence=score,
                    excerpt=ayah.text_uthmani,
                    status=self._confidence_status("quran", score),
                    source_name=ayah.source_name,
                    source_url=ayah.source_url,
                    canonical_arabic_text=ayah.text_uthmani,
                    normalized_query=normalize_arabic(text),
                    translations=self.local_store.quran_translations(ayah.ayah_key),
                    translation_sources=self.local_store.quran_translation_sources(ayah.ayah_key),
                ))
        quran_matches = [item for item in matches if item.kind == "quran"]
        if not has_explicit_quran_trigger:
            matches = [
                item
                for item in matches
                if item.kind != "quran"
                or len(
                    set(quran_query.split())
                    & set(normalize_arabic(item.canonical_arabic_text or item.excerpt).split())
                )
                / max(
                    1,
                    min(
                        len(set(quran_query.split())),
                        len(set(normalize_arabic(item.canonical_arabic_text or item.excerpt).split())),
                    ),
                )
                >= 0.35
            ]
            quran_matches = [item for item in matches if item.kind == "quran"]
            repeated_phrases: dict[str, list[ReferenceMatch]] = defaultdict(list)
            for item in quran_matches:
                canonical = normalize_arabic(item.canonical_arabic_text or item.excerpt)
                canonical = canonical.removeprefix(normalized_basmala)
                repeated_phrases[canonical].append(item)
            ambiguous_keys = {
                (item.kind, item.reference)
                for group in repeated_phrases.values()
                if len(group) >= 3
                and max(item.confidence for item in group) < 0.85
                and max(item.confidence for item in group)
                - min(item.confidence for item in group) < 0.01
                for item in group
            }
            if ambiguous_keys:
                matches = [
                    item
                    for item in matches
                    if (item.kind, item.reference) not in ambiguous_keys
                ]
                quran_matches = [item for item in matches if item.kind == "quran"]
        if quran_matches:
            top_quran_confidence = max(item.confidence for item in quran_matches)
            if top_quran_confidence >= 0.999 and len(quran_tokens) <= 7:
                matches = [
                    item
                    for item in matches
                    if item.kind != "quran" or item.confidence >= 0.999
                ]
            elif has_explicit_hadith_trigger and not has_explicit_quran_trigger:
                matches = [item for item in matches if item.kind != "quran"]
            elif len(quran_tokens) <= 5:
                best_quran = max(quran_matches, key=lambda item: item.confidence)
                matches = [
                    item
                    for item in matches
                    if item.kind != "quran" or item.reference == best_quran.reference
                ]
        strong_quran_match = any(
            item.kind == "quran" and item.confidence >= 0.99
            for item in matches
        )
        if not has_explicit_hadith_trigger and (
            strong_quran_match or (has_explicit_quran_trigger and matches)
        ):
            return sorted(matches, key=lambda item: item.confidence, reverse=True)[:24]
        if not search_hadith:
            return sorted(matches, key=lambda item: item.confidence, reverse=True)[:24]
        hadith_candidates = self.local_store.search_hadith(hadith_query, limit=24)
        hadith_scores = [
            (hadith, self.score(hadith_query, hadith.arabic_text, "hadith", asr_confidence))
            for hadith in hadith_candidates
        ]
        for index, (hadith, score) in enumerate(hadith_scores):
            if score >= 0.82:
                next_score = hadith_scores[index + 1][1] if index + 1 < len(hadith_scores) else 0.0
                exact = self._remove_triggers(normalize_arabic(text), "hadith") == normalize_arabic(hadith.arabic_text)
                normalized_hadith = normalize_arabic(hadith.arabic_text)
                query_is_canonical_excerpt = (
                    len(hadith_query.split()) >= 2
                    and hadith_query in normalized_hadith
                )
                query_tokens = set(hadith_query.split())
                candidate_tokens = set(normalized_hadith.split())
                candidate_coverage = len(query_tokens & candidate_tokens) / max(1, len(candidate_tokens))
                partial_similarity = fuzz.partial_ratio(hadith_query, normalized_hadith) / 100
                direct_quotation = (
                    query_is_canonical_excerpt
                    and len(hadith_query.split()) >= 6
                    and (candidate_coverage >= 0.65 or score - next_score >= 0.03)
                )
                fuzzy_quotation = (
                    len(hadith_query.split()) >= 5
                    and partial_similarity >= 0.78
                    and score >= 0.78
                )
                hinted_quotation = (
                    explicit_kind == "hadith"
                    and query_is_canonical_excerpt
                    and len(hadith_query.split()) >= 4
                    and score - next_score >= 0.05
                )
                if not has_explicit_hadith_trigger and not (
                    exact or direct_quotation or fuzzy_quotation or hinted_quotation
                ):
                    continue
                if hadith.source_name == "LK Hadith Corpus (Bukhari gold)" and (exact or query_is_canonical_excerpt):
                    status = "verified"
                elif hadith.source_name.startswith("LK Hadith Corpus"):
                    status = self._confidence_status("hadith", score, score - next_score)
                else:
                    status = "probable"
                matches.append(ReferenceMatch(
                    kind="hadith",
                    title=hadith.collection,
                    reference=f"{hadith.collection} {hadith.hadith_number}",
                    confidence=score,
                    excerpt=hadith.arabic_text,
                    status=status,
                    source_name=hadith.source_name,
                    source_url=hadith.source_url,
                    canonical_arabic_text=hadith.arabic_text,
                    normalized_query=normalize_arabic(text),
                    translations={"en": hadith.english_text} if hadith.english_text else {},
                    translation_sources={"en": hadith.source_name} if hadith.english_text else {},
                ))
        return sorted(matches, key=lambda item: item.confidence, reverse=True)[:24]

    def _locate_reference_span(self, text: str, canonical: str) -> tuple[int, int, str] | None:
        source_tokens = []
        for token in REFERENCE_TOKEN.finditer(text):
            normalized = normalize_arabic(token.group())
            if normalized:
                source_tokens.append((normalized, token.start(), token.end()))
        candidate_tokens = normalize_arabic(canonical).split()
        if not source_tokens or not candidate_tokens:
            return None

        source_words = [item[0] for item in source_tokens]
        candidate_set = set(candidate_tokens)
        candidate_by_initial: dict[str, list[str]] = {}
        candidate_positions: dict[str, list[int]] = defaultdict(list)
        for index, candidate_word in enumerate(candidate_tokens):
            candidate_positions[candidate_word].append(index)
        for candidate_word in candidate_set:
            candidate_by_initial.setdefault(candidate_word[:1], []).append(candidate_word)

        token_quality = []
        matched_candidate_words: list[str | None] = []
        for source_word in source_words:
            if source_word in candidate_set:
                token_quality.append(1.0)
                matched_candidate_words.append(source_word)
                continue
            candidates = candidate_by_initial.get(source_word[:1], [])
            match = process.extractOne(source_word, candidates, scorer=fuzz.ratio, score_cutoff=72)
            token_quality.append(match[1] / 100 if match else 0.0)
            matched_candidate_words.append(match[0] if match else None)

        matched_positions = [index for index, quality in enumerate(token_quality) if quality >= 0.72]
        if not matched_positions:
            return None
        clusters: list[list[int]] = []
        for position in matched_positions:
            if not clusters or position - clusters[-1][-1] > 2:
                clusters.append([position])
            else:
                clusters[-1].append(position)

        best: tuple[float, int, int, float] | None = None
        for cluster in clusters:
            cluster_start = cluster[0]
            cluster_end = cluster[-1] + 1
            cluster_size = cluster_end - cluster_start
            window_sizes = {cluster_size}
            window_sizes.update(range(3, min(12, cluster_size) + 1))
            window_sizes.update(
                size
                for size in (18, 24, 36, len(candidate_tokens) - 2, len(candidate_tokens), len(candidate_tokens) + 2)
                if 2 <= size <= min(36, cluster_size)
            )
            ranges = []
            for size in sorted(window_sizes):
                for start in range(cluster_start, cluster_end - size + 1):
                    positions = [position for position in cluster if start <= position < start + size]
                    if len(positions) >= 2:
                        ranges.append((start, start + size, positions))

            for start, end, positions in ranges:
                size = end - start
                if size > 36 or (len(source_words) > 1 and len(positions) < 2):
                    continue
                source_window = source_words[start:end]
                candidate_sizes = range(
                    max(1, size - 2),
                    min(len(candidate_tokens), size + 2) + 1,
                )
                anchor = min(
                    positions,
                    key=lambda position: len(candidate_positions[matched_candidate_words[position]]),
                )
                anchor_word = matched_candidate_words[anchor]
                candidate_starts = {
                    candidate_start
                    for anchor_position in candidate_positions[anchor_word]
                    for offset in range(-2, 3)
                    for candidate_start in [anchor_position - (anchor - start) + offset]
                    if 0 <= candidate_start < len(candidate_tokens)
                }
                source_phrase = " ".join(source_window)
                similarity = max(
                    (
                        fuzz.ratio(
                            source_phrase,
                            " ".join(candidate_tokens[candidate_start:candidate_start + candidate_size]),
                        ) / 100
                        for candidate_size in candidate_sizes
                        for candidate_start in candidate_starts
                        if candidate_start + candidate_size <= len(candidate_tokens)
                    ),
                    default=0.0,
                )
                fuzzy_overlap = sum(token_quality[start:end]) / max(1, min(size, len(candidate_tokens)))
                candidate_coverage = min(size, len(candidate_tokens)) / max(size, len(candidate_tokens))
                cluster_coverage = len(positions) / max(1, len(cluster))
                score = (
                    0.55 * similarity
                    + 0.10 * fuzzy_overlap
                    + 0.10 * candidate_coverage
                    + 0.25 * cluster_coverage
                )
                if best is None or score > best[0]:
                    best = (score, start, end, similarity)
        if best is None or best[3] < 0.45:
            return None
        _, start, end, _ = best
        start_char = source_tokens[start][1]
        end_char = source_tokens[end - 1][2]
        return start_char, end_char, text[start_char:end_char]

    def _annotate_reference_spans(self, text: str, matches: list[ReferenceMatch]) -> list[ReferenceMatch]:
        for match in matches:
            canonical = match.canonical_arabic_text or match.excerpt
            located = self._locate_reference_span(text, canonical)
            if located:
                match.start_char, match.end_char, match.detected_text = located
        return matches

    def accept_reference_suggestions(
        self,
        matches: list[ReferenceMatch],
        confidence_threshold: float = 0.75,
        approval_status: str = "auto_applied",
    ) -> list[ReferenceMatch]:
        eligible = [
            match
            for match in matches
            if match.confidence >= confidence_threshold
            and match.start_char is not None
            and match.end_char is not None
            and bool(match.canonical_arabic_text)
        ]
        eligible.sort(
            key=lambda match: (
                match.confidence,
                match.status == "verified",
                match.source_name == "LK Hadith Corpus (Bukhari gold)",
            ),
            reverse=True,
        )
        selected = []
        for match in eligible:
            overlaps = any(
                match.start_char < chosen.end_char and match.end_char > chosen.start_char
                for chosen in selected
            )
            if not overlaps:
                selected.append(match)

        for match in selected:
            match.suggestion_accepted = True
            match.status = approval_status
        return sorted(selected, key=lambda item: item.start_char)

    def detect(
        self,
        text: str,
        asr_confidence: float = 0.94,
        explicit_kind: str | None = None,
    ) -> list[ReferenceMatch]:
        local = [
            ReferenceMatch(
                kind=item["kind"],
                title=item["title"],
                reference=item["reference"],
                confidence=item["confidence"],
                excerpt=item["arabic"],
                status=item.get("status", "verified"),
                source_name="local_reference_corpus",
                canonical_arabic_text=item["arabic"],
                normalized_query=normalize_arabic(text),
                translations=item.get("translations", {}),
            )
            for item in self.find_matches(text, asr_confidence=asr_confidence)
            if explicit_kind is None or item["kind"] == explicit_kind
        ]
        database = self._detect_local_database(text, asr_confidence, explicit_kind)
        external = []
        if explicit_kind != "hadith":
            external.extend(self._search_quran_foundation(text, asr_confidence))
        if explicit_kind != "quran":
            external.extend(self._search_hadith_external(text))
        seen = set()
        combined = []
        for item in database + external + local:
            key = (item.kind, item.reference)
            if key not in seen:
                combined.append(item)
                seen.add(key)
        combined.sort(
            key=lambda item: (
                item.status == "verified" and bool(item.translations),
                item.source_name == "LK Hadith Corpus (Bukhari gold)",
                item.status == "verified",
                item.confidence,
            ),
            reverse=True,
        )
        return self._annotate_reference_spans(text, combined)

    def _quran_access_token(self) -> str:
        if self.quran_token and time() < self.quran_token_expires_at:
            return self.quran_token
        client_id = os.getenv("QF_CLIENT_ID")
        client_secret = os.getenv("QF_CLIENT_SECRET")
        if not client_id or not client_secret:
            raise RuntimeError("Quran Foundation credentials are not configured")
        import base64
        auth = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
        request = Request(
            f"{self._quran_auth_url()}/oauth2/token",
            data=urlencode({"grant_type": "client_credentials", "scope": "content"}).encode(),
            headers={"Authorization": f"Basic {auth}", "Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            payload = json.load(response)
        self.quran_token = payload["access_token"]
        self.quran_token_expires_at = time() + int(payload.get("expires_in", 3600)) - 60
        return self.quran_token

    def _quran_auth_url(self) -> str:
        configured = os.getenv("QF_AUTH_URL")
        if configured:
            return configured.rstrip("/")
        return {
            "prelive": "https://prelive-oauth2.quran.foundation",
            "production": "https://oauth2.quran.foundation",
        }.get(os.getenv("QF_ENV", "production"), "https://oauth2.quran.foundation")

    def _quran_api_url(self) -> str:
        configured = os.getenv("QF_API_URL")
        if configured:
            return configured.rstrip("/")
        return {
            "prelive": "https://apis-prelive.quran.foundation",
            "production": "https://apis.quran.foundation",
        }.get(os.getenv("QF_ENV", "production"), "https://apis.quran.foundation")

    def _search_quran_foundation(self, text: str, asr_confidence: float = 0.94) -> list[ReferenceMatch]:
        client_id = os.getenv("QF_CLIENT_ID")
        if not client_id or not os.getenv("QF_CLIENT_SECRET"):
            return []
        query = " ".join(normalize_arabic(text).split()[:14])
        if len(query.split()) < 3:
            return []
        try:
            url = f"{self._quran_api_url()}/content/api/v4/search?{urlencode({'q': query, 'size': 3, 'page': 1, 'language': 'ar'})}"
            request = Request(url, headers={"x-auth-token": self._quran_access_token(), "x-client-id": client_id})
            with urlopen(request, timeout=10) as response:
                results = json.load(response).get("search", {}).get("results", [])
            matches = []
            for result in results:
                score = self.score(text, result["text"], "quran", asr_confidence)
                if score >= 0.75:
                    matches.append(ReferenceMatch(
                        kind="quran", title="Quran Foundation", reference=result["verse_key"],
                        confidence=score, excerpt=result["text"],
                        status=self._confidence_status("quran", score),
                        source_name="Quran Foundation",
                        canonical_arabic_text=result["text"],
                        normalized_query=normalize_arabic(text),
                    ))
            return matches
        except Exception:
            return []

    def _search_hadith_external(self, text: str) -> list[ReferenceMatch]:
        api_url = os.getenv("HADITH_SEARCH_API_URL")
        if not api_url:
            return []
        try:
            request = Request(f"{api_url}?{urlencode({'q': text})}")
            with urlopen(request, timeout=10) as response:
                results = json.load(response).get("results", [])
            return [
                ReferenceMatch(
                    kind="hadith", title=item.get("collection", "External Hadith search"),
                    reference=str(item.get("reference", "Search match")),
                    confidence=float(item.get("confidence", 0.8)), excerpt=item.get("arabic", text),
                    status=self._confidence_status("hadith", float(item.get("confidence", 0.8))),
                    source_name=item.get("source_name", "External Hadith search"),
                    source_url=item.get("source_url"),
                    canonical_arabic_text=item.get("arabic", text),
                    normalized_query=normalize_arabic(text),
                )
                for item in results[:3]
            ]
        except Exception:
            return []


store = Store()
hub = EventHub()
translator = TranslationService()
references = ReferenceService()
asr_router = ASRModelRouter()


class GemmaAudioService:
    def status(self) -> dict:
        gemma_model = translator.status()["gemma_model"]
        return {
            "available": bool(gemma_model),
            "mode": "whisper_gemma_refinement",
            "gemma_model": gemma_model,
        }

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        initial_prompt: str | None = None,
        correction_context: str | None = None,
    ) -> dict:
        if not self.status()["available"]:
            raise RuntimeError("No local Gemma model is installed or Ollama is not running")
        model_name = asr_router.select(language, requested_model=None)
        result = whisper.transcribe(audio_path, language, model_name, initial_prompt)
        for segment in result["segments"]:
            raw_text = segment["text"]
            corrected = translator.refine_transcript(
                raw_text,
                language,
                correction_context or initial_prompt,
            ).strip()
            segment["raw_text"] = raw_text
            if corrected:
                segment["corrected_text"] = corrected
                segment["correction_model"] = translator.status().get("gemma_model")
            segment["asr_model"] = model_name
        result["text"] = " ".join(item["text"] for item in result["segments"]).strip()
        return result


class WhisperService:
    def __init__(self) -> None:
        self.model = None
        self.lock = Lock()
        self.model_name = os.getenv("WHISPER_MODEL", "large-v3")

    def status(self) -> dict:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return {"available": False, "model": self.model_name, "loaded": False}
        return {"available": True, "model": self.model_name, "loaded": self.model is not None}

    def load_model(self, model_name: str | None = None) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("faster-whisper is not installed") from exc

        requested_model = model_name or self.model_name
        with self.lock:
            if self.model is None or requested_model != self.model_name:
                self.model_name = requested_model
                self.model = WhisperModel(
                    self.model_name,
                    device=os.getenv("WHISPER_DEVICE", "cpu"),
                    compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
                )

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        model_name: str | None = None,
        initial_prompt: str | None = None,
    ) -> dict:
        self.load_model(model_name)
        with self.lock:
            segments, info = self.model.transcribe(
                str(audio_path),
                language=None if language in (None, "", "auto") else language,
                vad_filter=True,
                vad_parameters={
                    "threshold": float(os.getenv("WHISPER_VAD_THRESHOLD", "0.5")),
                    "min_silence_duration_ms": 350,
                    "speech_pad_ms": 400,
                },
                beam_size=5,
                best_of=5,
                temperature=0,
                condition_on_previous_text=False,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                initial_prompt=initial_prompt,
                hotwords=os.getenv(
                    "WHISPER_HOTWORDS",
                    "الله القرآن الحديث الرسول النبي صلى الله عليه وسلم إنما الأعمال بالنيات",
                ) if language == "ar" else None,
                word_timestamps=True,
                hallucination_silence_threshold=1.0,
            )
            items = list(segments)
        text = " ".join(item.text.strip() for item in items if item.text.strip()).strip()
        confidence = 0.0
        if items:
            confidence = sum(max(0.0, min(1.0, 1.0 + item.avg_logprob)) for item in items) / len(items)
        timed_segments = []
        for item in items:
            timed_segments.append(
                {
                    "text": item.text.strip(),
                    "start": item.start,
                    "end": item.end,
                    "confidence": max(0.0, min(1.0, 1.0 + item.avg_logprob)),
                }
            )
        return {
            "text": text,
            "language": info.language,
            "confidence": confidence or 0.85,
            "segments": timed_segments,
        }


whisper = WhisperService()
gemma_audio = GemmaAudioService()
