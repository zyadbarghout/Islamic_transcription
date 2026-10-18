from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
import html
import json
import os
from pathlib import Path
import re
from difflib import SequenceMatcher
from threading import Lock, local
from time import monotonic, time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import UUID

from fastapi import WebSocket
from dotenv import load_dotenv
from rapidfuzz import fuzz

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
# The Arabic block also holds punctuation (، ؛ ؟ ٪ ٫ ٬ ۔). Cohere punctuates,
# Nemotron does not, so keeping those made identical captions compare as
# different words ("شاكرين،" vs "شاكرين") and held them for review.
NON_WORD = re.compile(r"[^\w\s\u0600-\u06ff]|[\u060c\u061b\u061f\u066a-\u066d\u06d4]")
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
    "القرآن",
    "قال تعالى",
    "الآية",
    "الآيات",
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
GENERIC_HADITH_PHRASES = (
    "لا إله إلا الله وحده لا شريك له",
    "سبحان الله والحمد لله",
    "الله أكبر",
    "السلام عليكم ورحمة الله وبركاته",
)


def is_reviewed_hadith_source(source_name: str) -> bool:
    return source_name.startswith(("HadeethEnc reviewed", "Reviewed corpus · "))


def hadith_display_citation(hadith) -> tuple[str, str]:
    """Return a bibliographic citation without exposing corpus identifiers."""
    references = tuple(hadith.bibliographic_references)
    if references:
        primary = references[0]
        title, _, possible_number = primary.rpartition(" ")
        if not possible_number or not any(
            character.isdigit() for character in possible_number
        ):
            title = "Hadith"
        return title or "Hadith", " · ".join(references)

    if not is_reviewed_hadith_source(hadith.source_name):
        return (
            hadith.collection,
            f"{hadith.collection} {hadith.hadith_number}",
        )

    attribution = hadith.source_attribution or ""
    collection_names = []
    if "متفق عليه" in attribution:
        collection_names.extend(("Sahih al-Bukhari", "Sahih Muslim"))
    name_patterns = (
        ("البخاري", "Sahih al-Bukhari"),
        ("مسلم", "Sahih Muslim"),
        ("أبو داود", "Sunan Abi Dawud"),
        ("أبي داود", "Sunan Abi Dawud"),
        ("الترمذي", "Jami' al-Tirmidhi"),
        ("النسائي", "Sunan an-Nasa'i"),
        ("ابن ماجه", "Sunan Ibn Majah"),
        ("مالك", "Muwatta Malik"),
        ("الدارمي", "Sunan al-Darimi"),
        ("أحمد", "Musnad Ahmad"),
    )
    for pattern, collection in name_patterns:
        if pattern in attribution and collection not in collection_names:
            collection_names.append(collection)
    if collection_names:
        return (
            collection_names[0],
            " / ".join(collection_names) + " — number not resolved",
        )
    return "Hadith", "Original collection number not resolved"


def normalize_arabic(text: str) -> str:
    text = ARABIC_MARKS.sub("", text.replace("\u0670", "ا")).replace("ـ", "")
    text = text.translate(
        str.maketrans(
            {
                "أ": "ا",
                "إ": "ا",
                "آ": "ا",
                "ٱ": "ا",
                "ى": "ي",
                "ؤ": "و",
                "ئ": "ي",
                "ة": "ه",
            }
        )
    )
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
    def select(
        self,
        language: str | None,
        dialect: str | None = None,
        requested_model: str | None = None,
    ) -> str:
        language = (language or "auto").lower()
        if language == "ar":
            if dialect:
                dialect_model = os.getenv(
                    f"ARABIC_WHISPER_MODEL_{dialect.upper().replace('-', '_')}"
                )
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
        "translations": {
            "en": "In the name of Allah, the Most Compassionate, the Most Merciful."
        },
    },
    {
        "kind": "quran",
        "title": "Al-Baqarah",
        "reference": "2:255",
        "arabic": "اللَّهُ لَا إِلَهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ",
        "translations": {
            "en": "Allah, there is no deity except Him, the Ever-Living, the Sustainer of all existence."
        },
    },
    {
        "kind": "hadith",
        "title": "Sahih al-Bukhari",
        "reference": "Bukhari 1",
        "arabic": "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ",
        "source_name": "bundled_experimental_hadith_v1",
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
        "source_name": "bundled_experimental_hadith_v1",
        "translations": {"en": "Religion is sincere counsel."},
    },
    {
        "kind": "hadith",
        "title": "Sahih al-Bukhari",
        "reference": "Bukhari 13",
        "arabic": "لَا يُؤْمِنُ أَحَدُكُمْ حَتَّى يُحِبَّ لِأَخِيهِ مَا يُحِبُّ لِنَفْسِهِ",
        "source_name": "bundled_experimental_hadith_v1",
        "translations": {
            "en": "None of you truly believes until he loves for his brother what he loves for himself."
        },
    },
    {
        "kind": "hadith",
        "title": "Sahih al-Bukhari",
        "reference": "Bukhari 6018",
        "arabic": "مَنْ كَانَ يُؤْمِنُ بِاللَّهِ وَالْيَوْمِ الْآخِرِ فَلْيَقُلْ خَيْرًا أَوْ لِيَصْمُتْ",
        "source_name": "bundled_experimental_hadith_v1",
        "translations": {
            "en": "Whoever believes in Allah and the Last Day should speak good or remain silent."
        },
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
        "ar": "arb_Arab",
        "en": "eng_Latn",
        "de": "deu_Latn",
        "fr": "fra_Latn",
        "tr": "tur_Latn",
        "ur": "urd_Arab",
        "id": "ind_Latn",
        "ms": "zsm_Latn",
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
                reference.source_name
                in {
                    "local_reference_corpus",
                    "bundled_experimental_hadith_v1",
                }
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
                translations.append(
                    Translation(
                        language=language,
                        text=known[language],
                        provider="canonical_local",
                    )
                )
                continue
            (
                translated_text,
                selected_provider,
                used_placeholders,
            ) = self._translate_reference_aware(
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
        if not matches or not any(
            target_language in item.get("translations", {}) for item in matches
        ):
            translated, selected = self._translate_general(
                text, source_language, target_language, provider, privacy_mode
            )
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
                    "canonical_arabic_text": item.get("canonical_arabic_text")
                    or item["arabic"],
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
            replaced = replace_placeholders(
                translated, placeholder_map, target_language
            )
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
        if (
            provider != "auto"
            and selected in self.router.providers
            and not self.router.providers[selected].available()
        ):
            raise RuntimeError(
                f"Translation provider '{selected}' is not configured or unavailable"
            )
        providers_to_try = [selected]
        if provider == "auto":
            cloud_candidates = [
                name
                for name in self.router.CLOUD_ORDER
                if name != "local"
                if name in self.router.providers
                and self.router.providers[name].available()
            ]
            if privacy_mode:
                cloud_candidates = [
                    name for name in cloud_candidates if name == "libretranslate"
                ]
            local_candidates = ["hunyuan", "nllb", "gemma", "local"]
            providers_to_try = (
                local_candidates
                if privacy_mode
                else [*cloud_candidates, *local_candidates]
            )
        last_error: Exception | None = None
        for candidate in dict.fromkeys(providers_to_try):
            try:
                if candidate in self.router.providers:
                    if not self.router.providers[candidate].available():
                        continue
                    return self.router.providers[candidate].translate(
                        request
                    ), candidate
                if candidate == "nllb":
                    return self._translate_nllb(
                        text, source_language, target_language
                    ), "nllb"
                if candidate == "hunyuan":
                    if not self._hunyuan_available():
                        continue
                    return self._translate_hunyuan(
                        text, source_language, target_language
                    ), "hunyuan"
                if candidate == "gemma":
                    return self._translate_gemma(
                        text, source_language, target_language
                    ), "gemma"
                return self._translate_argos(
                    text, source_language, target_language
                ), "local"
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
            with urlopen(
                f"{self._hunyuan_base_url()}/v1/models", timeout=0.5
            ) as response:
                return response.status < 500
        except Exception:
            return False

    def _translate_hunyuan(
        self, text: str, source_language: str, target_language: str
    ) -> str:
        language_names = {
            "ar": "Arabic",
            "en": "English",
            "de": "German",
            "fr": "French",
            "tr": "Turkish",
            "ur": "Urdu",
            "id": "Indonesian",
            "ms": "Malay",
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
        body = json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": min(384, max(96, len(text.split()) * 4)),
            }
        ).encode()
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

    def _translate_nllb(
        self, text: str, source_language: str, target_language: str
    ) -> str:
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("NLLB requires the transformers package") from exc
        source = self.NLLB_LANGUAGES.get(source_language)
        target = self.NLLB_LANGUAGES.get(target_language)
        if not source or not target:
            raise RuntimeError(
                f"NLLB language mapping unavailable for {source_language} → {target_language}"
            )
        with self.nllb_lock:
            if self.nllb_model is None:
                model_name = os.getenv("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
                self.nllb_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.nllb_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.nllb_tokenizer.src_lang = source
            inputs = self.nllb_tokenizer(
                text, return_tensors="pt", truncation=True, max_length=512
            )
            generated = self.nllb_model.generate(
                **inputs,
                forced_bos_token_id=self.nllb_tokenizer.convert_tokens_to_ids(target),
                max_new_tokens=512,
            )
            return self.nllb_tokenizer.batch_decode(
                generated, skip_special_tokens=True
            )[0]

    def _translate_gemma(
        self, text: str, source_language: str, target_language: str
    ) -> str:
        prompt = (
            f"Translate the following {source_language} text into {target_language}. "
            "Preserve the complete meaning, including Quran or Hadith quotations and surrounding commentary. "
            f"Return only the translation.\n\n{text}"
        )
        return self._generate_gemma(prompt, max_new_tokens=512)

    def refine_transcript(
        self, text: str, language: str | None, context: str | None = None
    ) -> str:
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
            return (
                requested
                if requested in names
                else next(
                    (name for name in names if name and name.startswith("gemma")), None
                )
            )
        except Exception:
            return None

    def _generate_gemma(self, prompt: str, max_new_tokens: int = 512) -> str:
        model = self._local_gemma_model()
        if not model:
            raise RuntimeError(
                "No local Gemma model is installed or Ollama is not running"
            )
        body = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": max_new_tokens,
                },
            }
        ).encode()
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
        return (
            payload.get("response")
            or payload.get("text")
            or payload.get("output")
            or ""
        )

    def _whole_utterance_translation(
        self, text: str, matches: list[dict]
    ) -> dict[str, str]:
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

    def _translate_argos(
        self, text: str, source_language: str, target_language: str
    ) -> str:
        try:
            from argostranslate import translate as argos_translate

            return argos_translate.translate(text, source_language, target_language)
        except Exception:
            if (
                source_language == "ar"
                and target_language == "en"
                and normalize_arabic(text) == normalize_arabic("السلام عليكم")
            ):
                return "Peace be upon you."
            return f"Local translator unavailable for {source_language.upper()} → {target_language.upper()}."

    def _translate_google(
        self, text: str, languages: list[str], source_language: str
    ) -> list[Translation]:
        api_key = os.getenv("GOOGLE_TRANSLATE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Google Translate is selected but GOOGLE_TRANSLATE_API_KEY is not configured"
            )
        results = []
        for language in languages:
            body = urlencode(
                {
                    "q": text,
                    "source": source_language,
                    "target": language,
                    "format": "text",
                }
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
                raise RuntimeError(
                    f"Google Translate request failed: {detail}"
                ) from exc
            translated = payload["data"]["translations"][0]["translatedText"]
            results.append(
                Translation(language=language, text=html.unescape(translated))
            )
        return results


class ReferenceService:
    def __init__(self) -> None:
        self.quran_token: str | None = None
        self.quran_token_expires_at = 0.0
        self.local_store = LocalReferenceStore(
            Path(
                os.getenv(
                    "REFERENCE_DB_PATH",
                    Path(__file__).resolve().parents[2] / "data" / "references.sqlite",
                )
            ),
            normalize_arabic,
        )
        # The bundled Quran corpus is part of the application, not a separately
        # provisioned runtime dependency. Import it eagerly so a fresh venue
        # install never starts with an empty reference index.
        self.local_store.ensure_imports()
        self.local_store.ensure_hadith_fast_index()
        self._reload_quran_indexes()
        self._status_lock = Lock()
        self._deadline_state = local()
        # A SQL query already executing in SQLite cannot be interrupted safely.
        # Keep one reusable worker and never enqueue behind it, so a slow
        # Hadith lookup cannot consume the Quran result or grow a task queue.
        self._hadith_fast_lock = Lock()
        self._hadith_fast_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="hadith-fast",
        )
        self._hadith_fast_future: Future | None = None
        self._local_status_cache: dict | None = None

    def _deadline_exceeded(self) -> bool:
        deadline = getattr(self._deadline_state, "value", None)
        return deadline is not None and monotonic() >= deadline

    def _reload_quran_indexes(self) -> None:
        self._quran_memory_index = self.local_store.quran_memory_index()
        self._quran_ayah_index = self.local_store.quran_ayah_index()
        self._quran_by_location = {
            (ayah.surah_number, ayah.ayah_number): ayah
            for ayah in self._quran_ayah_index
        }
        self._quran_by_key = {ayah.ayah_key: ayah for ayah in self._quran_ayah_index}
        self._quran_text_frequency = Counter(
            ayah.text_normalized.removeprefix(
                normalize_arabic("بسم الله الرحمن الرحيم") + " "
            )
            for ayah in self._quran_ayah_index
        )
        self._quran_mask_postings: dict[str, list[int]] = defaultdict(list)
        for index, (normalized, *_rest) in enumerate(self._quran_memory_index):
            for token in set(normalized.split()):
                self._quran_mask_postings[token].append(index)
        self._quran_token_postings: dict[str, list[str]] = defaultdict(list)
        self._quran_shingle_postings: dict[tuple[str, ...], list[str]] = defaultdict(
            list
        )
        for ayah in self._quran_ayah_index:
            ayah_tokens = ayah.text_normalized.split()
            for token in set(ayah_tokens):
                self._quran_token_postings[token].append(ayah.ayah_key)
            # Four-token shingles remain the strongest lookup signal. Three
            # token shingles let a verse survive one dropped/substituted ASR
            # word without weakening the strict alignment and acceptance
            # checks which decide whether a citation becomes public.
            for size in (4, 3):
                for index in range(max(0, len(ayah_tokens) - size + 1)):
                    self._quran_shingle_postings[
                        tuple(ayah_tokens[index : index + size])
                    ].append(ayah.ayah_key)

    def status(self) -> dict:
        # Corpus counts are immutable during a live process. Several clients
        # can request readiness while large models are warming; repeatedly
        # grouping a 1 GB reference database made those harmless probes queue
        # up for seconds. Compute the snapshot once and share it.
        if self._local_status_cache is None:
            with self._status_lock:
                if self._local_status_cache is None:
                    self._local_status_cache = self.local_store.status()
        local_status = self._local_status_cache
        return {
            "local_corpus": True,
            "local_database": local_status,
            "quran_foundation": bool(
                os.getenv("QF_CLIENT_ID") and os.getenv("QF_CLIENT_SECRET")
            ),
            "hadith_external": bool(os.getenv("HADITH_SEARCH_API_URL")),
        }

    def import_local_sources(self) -> dict:
        before = self.local_store.status()
        self.local_store.ensure_imports()
        self.local_store.ensure_hadith_fast_index()
        after = self.local_store.status()
        self._reload_quran_indexes()
        with self._status_lock:
            self._local_status_cache = after
        return {"before": before, "after": after}

    def quran_vocabulary_rows(
        self,
    ) -> tuple[tuple[str, str, dict[str, str], dict[str, str]], ...]:
        """Expose the pinned in-memory corpus for text-only review suggestions."""
        return tuple(self._quran_memory_index)

    def mask_exact_quran_spans(
        self, text: str
    ) -> tuple[str, dict[str, dict[str, str]]]:
        """Protect only complete, pinned Quran ayat before machine translation."""
        normalized = normalize_arabic(text)
        masked = normalized
        replacements: dict[str, dict[str, str]] = {}
        candidate_indexes: set[int] = set()
        for token in set(normalized.split()):
            postings = self._quran_mask_postings.get(token, [])
            if len(postings) <= 24:
                candidate_indexes.update(postings)
        for index in sorted(candidate_indexes)[:36]:
            (
                ayah_normalized,
                _canonical_arabic,
                canonical_translations,
                _translation_sources,
            ) = self._quran_memory_index[index]
            if (
                not canonical_translations
                or len(ayah_normalized.split()) < 3
                or ayah_normalized not in masked
            ):
                continue
            placeholder = f"QURANSPAN{len(replacements) + 1}"
            masked = masked.replace(ayah_normalized, placeholder, 1)
            replacements[placeholder] = canonical_translations
            if len(replacements) >= 3:
                break
        return (masked, replacements) if replacements else (text, {})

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
        complete_query = self._remove_triggers(normalized, kind) or normalized
        # Preserve every quoted clause in a semantic unit. Selecting only the
        # text after the final ``قال`` hid earlier Quran/Hadith quotations when
        # the speaker introduced another source later in the same caption.
        if len(complete_query.split()) >= 2:
            if kind == "hadith" and complete_query.startswith("قال "):
                complete_query = complete_query.removeprefix("قال ").strip()
            return complete_query
        if kind == "quran":
            triggers = QURAN_TRIGGERS
        else:
            quote_triggers = HADITH_TRIGGERS[:7]
            triggers = (
                quote_triggers
                if any(
                    normalize_arabic(trigger) in normalized
                    for trigger in quote_triggers
                )
                else HADITH_TRIGGERS
            )
        trigger_ends = []
        for trigger in triggers:
            normalized_trigger = normalize_arabic(trigger)
            position = normalized.rfind(normalized_trigger)
            if position >= 0:
                trigger_ends.append(position + len(normalized_trigger))
        if trigger_ends:
            tail = self._remove_triggers(normalized[max(trigger_ends) :], kind)
            if kind == "hadith" and " قال " in f" {tail} ":
                quoted = tail.rsplit(" قال ", 1)[-1].strip()
                if 2 <= len(quoted.split()) <= 6 and len(tail.split()) <= 20:
                    return quoted
            if len(tail.split()) >= 2:
                return tail
        query = self._remove_triggers(normalized, kind) or normalized
        if kind == "hadith" and query.startswith("قال "):
            query = query.removeprefix("قال ").strip()
        if kind == "hadith" and query.startswith("و") and len(query.split()[0]) > 3:
            query = query[1:]
        return query

    def _word_order_score(
        self, query_tokens: list[str], candidate_tokens: list[str]
    ) -> float:
        if not query_tokens or not candidate_tokens:
            return 0.0
        positions = [
            query_tokens.index(token)
            for token in candidate_tokens
            if token in query_tokens
        ]
        if len(positions) < 2:
            return 0.0
        ordered = sum(
            1 for left, right in zip(positions, positions[1:]) if right >= left
        )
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

    def score(
        self,
        text: str,
        candidate: str,
        kind: str | None = None,
        asr_confidence: float = 0.94,
    ) -> float:
        normalized_text = normalize_arabic(text)
        source_trigger_score = 0.0
        if kind == "hadith":
            source_trigger_score = (
                1.0
                if any(
                    normalize_arabic(trigger) in normalized_text
                    for trigger in HADITH_TRIGGERS
                )
                else 0.0
            )
        normalized_text = self._remove_triggers(normalized_text, kind)
        normalized_candidate = normalize_arabic(candidate)
        if normalized_candidate in normalized_text:
            return 1.0
        if (
            kind == "hadith"
            and len(normalized_text.split()) >= 2
            and normalized_text in normalized_candidate
        ):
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
        if kind in {"quran", "hadith"} and window_similarity >= 0.70:
            candidate_tokens = normalized_candidate.split()
            query_length = len(normalized_text.split())
            best_window = max(
                (
                    candidate_tokens[start : start + size]
                    for size in range(
                        max(2, query_length - 1),
                        min(len(candidate_tokens), query_length + 1) + 1,
                    )
                    for start in range(max(1, len(candidate_tokens) - size + 1))
                ),
                key=lambda window: SequenceMatcher(
                    None, normalized_text, " ".join(window)
                ).ratio(),
                default=candidate_tokens,
            )
            normalized_candidate = " ".join(best_window)
        query_tokens = normalized_text.split()
        candidate_tokens = normalized_candidate.split()
        text_token_set = set(query_tokens)
        candidate_token_set = set(candidate_tokens)
        denominator = (
            min(len(text_token_set), len(candidate_token_set))
            if kind == "quran"
            else len(candidate_token_set)
        )
        token_score = len(text_token_set & candidate_token_set) / max(1, denominator)
        sequence_score = max(
            window_similarity,
            partial_similarity,
            SequenceMatcher(None, normalized_text, normalized_candidate).ratio(),
        )
        word_order = self._word_order_score(query_tokens, candidate_tokens)
        phrase_length = min(
            1.0, max(len(text_token_set & candidate_token_set), window_overlap * 3) / 3
        )
        if kind == "hadith":
            asr_variant_boost = (
                0.02
                if source_trigger_score
                and sequence_score >= 0.90
                and token_score >= 0.60
                else 0.0
            )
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

    def find_matches(
        self, text: str, include_phrases: bool = False, asr_confidence: float = 0.94
    ) -> list[dict]:
        matches = []
        for item in REFERENCE_CORPUS:
            if item["kind"] == "phrase" and not include_phrases:
                continue
            score = self.score(text, item["arabic"], item["kind"], asr_confidence)
            threshold = (
                0.90
                if item["kind"] == "quran"
                else 0.82
                if item["kind"] == "hadith"
                else 0.75
            )
            if score >= threshold:
                matches.append({**item, "confidence": score})
        sorted_matches = sorted(
            matches, key=lambda item: item["confidence"], reverse=True
        )
        for index, item in enumerate(sorted_matches):
            second = next(
                (
                    other
                    for other in sorted_matches
                    if other["kind"] == item["kind"] and other is not item
                ),
                None,
            )
            margin = item["confidence"] - second["confidence"] if second else 1.0
            item["status"] = self._confidence_status(
                item["kind"], item["confidence"], margin
            )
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
            normalized_candidate = normalize_arabic(
                item.canonical_arabic_text or item.excerpt
            )
            normalized_candidate = normalized_candidate.removeprefix(
                normalize_arabic("بسم الله الرحمن الرحيم") + " "
            )
            query_tokens = set(normalized_query.split())
            candidate_tokens = set(normalized_candidate.split())
            candidate_coverage = len(query_tokens & candidate_tokens) / max(
                1, len(candidate_tokens)
            )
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
        normalized_text = normalize_arabic(text)
        has_explicit_quran_trigger = any(
            normalize_arabic(trigger) in normalized_text for trigger in QURAN_TRIGGERS
        )
        has_explicit_hadith_trigger = any(
            normalize_arabic(trigger) in normalized_text
            for trigger in HADITH_TRIGGERS[:7]
        )
        quran_query = self._reference_query(text, "quran")
        hadith_query = self._reference_query(text, "hadith")
        # Retrieval considers the entire semantic unit. A trailing commentary
        # trigger such as "from the Quran" can make `_reference_query` return
        # only the words after that trigger; using that shortened tail for
        # postings used to hide an earlier multi-ayah recitation. Alignment and
        # scoring still decide which spans are genuine.
        quran_tokens = normalized_text.split()
        quran_scores = {}
        quran_candidates = {}
        # One OR-token FTS query already retrieves candidates for every part of
        # the semantic unit. Re-querying SQLite for each sliding window made
        # reference detection the slowest enrichment stage and amplified weak
        # short-phrase matches.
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
                " ".join(quran_tokens[start : start + size]) for start in starts
            )
        retrieval_windows = [
            window for window in quran_windows if len(window.split()) >= 6
        ]
        retrieved_quran = self.local_store.search_quran_windows(
            [quran_query, *retrieval_windows],
            limit_per_window=12,
            total_limit=192,
        )
        candidate_map = {ayah.ayah_key: ayah for ayah in retrieved_quran}
        retrieval_anchor_rank = {
            ayah.ayah_key: rank for rank, ayah in enumerate(retrieved_quran)
        }
        basmala = normalize_arabic("بسم الله الرحمن الرحيم") + " "
        rare_votes: Counter[str] = Counter()
        for token in set(quran_tokens):
            postings = self._quran_token_postings.get(token, [])
            if not postings or len(postings) > 80:
                continue
            weight = 1.0 / max(1, len(postings))
            for ayah_key in postings:
                rare_votes[ayah_key] += weight
        for ayah_key, _score in rare_votes.most_common(24):
            ayah = self._quran_by_key.get(ayah_key)
            if ayah is not None:
                candidate_map.setdefault(ayah_key, ayah)
        # Do not scan all 6,236 ayat here. Besides being unnecessary work on
        # every live segment, a Quran trigger made many incidental one- and
        # two-token verses look like exact candidates and they could displace a
        # real longer quotation at the alignment cap. FTS plus rare-token
        # postings already retrieve exact passages, including short unique
        # ayat, without that failure mode.
        retrieval_anchor_keys = set(candidate_map)
        # A semantic unit commonly contains several consecutive ayat. FTS may
        # retrieve the longest or least corrupted one while omitting its short
        # neighbours. Expand only around retrieved anchors, then require local
        # acoustic-text evidence below before admitting any neighbour.
        for anchor in list(candidate_map.values()):
            for delta in (-2, -1, 1, 2):
                neighbour = self._quran_by_location.get(
                    (anchor.surah_number, anchor.ayah_number + delta)
                )
                if neighbour is not None:
                    candidate_map.setdefault(neighbour.ayah_key, neighbour)
        query_token_set = set(quran_tokens)

        def retrieval_score(item) -> tuple[bool, float, float, float]:
            key, ayah = item
            comparison = normalize_arabic(ayah.text_uthmani).removeprefix(basmala)
            tokens = set(comparison.split())
            overlap = len(query_token_set & tokens)
            coverage = overlap / max(1, min(len(query_token_set), len(tokens)))
            return (
                bool(comparison and comparison in normalized_text),
                coverage,
                rare_votes.get(key, 0.0),
                fuzz.partial_ratio(quran_query, comparison) / 100,
            )

        # Keep enough candidates for multi-quotation lecture segments. A cap of
        # 24 dropped later, distinctive verses when an earlier long quotation
        # contributed many high-overlap neighbours (for example 35:28 after
        # 3:18). This is still a fixed, small alignment budget.
        candidate_map = dict(
            sorted(candidate_map.items(), key=retrieval_score, reverse=True)[:64]
        )

        quran_evidence: dict[str, dict] = {}
        normalized_window = normalize_arabic(quran_query)
        for ayah in candidate_map.values():
            if self._deadline_exceeded():
                break
            normalized_ayah = normalize_arabic(ayah.text_uthmani)
            comparison_ayah = normalized_ayah.removeprefix(
                normalize_arabic("بسم الله الرحمن الرحيم") + " "
            )
            located = self._locate_reference_span(text, comparison_ayah)
            detected = normalize_arabic(located[2]) if located else ""
            aligned = normalize_arabic(
                self._canonical_replacement(
                    located[2] if located else "",
                    ayah.text_uthmani,
                )
                or ""
            )
            alignment = (
                fuzz.ratio(detected, aligned) / 100 if detected and aligned else 0.0
            )
            localized_score = alignment * (
                0.90 + 0.10 * max(0.0, min(1.0, asr_confidence))
            )
            score = max(
                self.score(
                    quran_query,
                    comparison_ayah,
                    "quran",
                    asr_confidence,
                ),
                localized_score,
            )
            window_tokens = set(normalized_window.split())
            ayah_tokens = set(comparison_ayah.split())
            overlap = len(window_tokens & ayah_tokens)
            coverage = overlap / max(1, min(len(window_tokens), len(ayah_tokens)))
            detected_count = len(detected.split())
            canonical_count = len(comparison_ayah.split())
            replacement_count = len(aligned.split())
            canonical_coverage = replacement_count / max(1, canonical_count)
            complete_ayah = bool(
                comparison_ayah
                and comparison_ayah in normalized_text
                and detected == comparison_ayah
            )
            unique_complete_ayah = bool(
                complete_ayah
                and canonical_count >= 2
                and self._quran_text_frequency[comparison_ayah] == 1
            )
            robust_local = bool(
                detected_count >= 4
                and alignment >= 0.90
                and score >= 0.86
                and canonical_coverage >= (0.30 if detected_count >= 6 else 0.55)
                and (ayah.ayah_key in retrieval_anchor_keys or detected_count >= 6)
            )
            noisy_long_excerpt = bool(
                detected_count >= 6
                and alignment >= 0.84
                and score >= 0.82
                and canonical_coverage >= 0.30
                and ayah.ayah_key in retrieval_anchor_keys
            )
            short_retrieved_ayah = bool(
                ayah.ayah_key in retrieval_anchor_keys
                and (
                    (
                        detected_count >= 3
                        and alignment >= 0.92
                        and score >= 0.84
                        and canonical_coverage >= 0.70
                    )
                    or (
                        detected_count == 2
                        and retrieval_anchor_rank.get(ayah.ayah_key, 999) < 5
                        and len(quran_tokens) >= 4
                        and alignment >= 0.96
                        and score >= 0.75
                        and canonical_coverage >= 0.45
                    )
                )
            )
            reliable = bool(
                unique_complete_ayah
                or robust_local
                or noisy_long_excerpt
                or short_retrieved_ayah
                or (
                    has_explicit_quran_trigger
                    and overlap >= 4
                    and coverage >= 0.72
                    and alignment >= 0.86
                    and score >= 0.84
                )
            )
            quran_evidence[ayah.ayah_key] = {
                "ayah": ayah,
                "score": score,
                "alignment": alignment,
                "canonical_coverage": canonical_coverage,
                "detected_count": detected_count,
                "detected": detected,
                "start": located[0] if located else None,
                # A long, exact contiguous quotation remains strong evidence
                # even when it is a small fraction of a very long ayah.  The
                # old percentage-only gate rejected six exact words from
                # 16:72 because 6/21 is 28.6%, just below its 30% floor.
                "exact_long_excerpt": bool(
                    ayah.ayah_key in retrieval_anchor_keys
                    and (explicit_kind == "quran" or not has_explicit_hadith_trigger)
                    and detected_count >= 5
                    and detected == aligned
                    and alignment >= 0.99
                    and score >= 0.98
                ),
                "reliable": reliable,
            }

        exact_excerpt_counts = Counter(
            evidence["detected"]
            for evidence in quran_evidence.values()
            if evidence["exact_long_excerpt"] and evidence["detected"]
        )
        for evidence in quran_evidence.values():
            if (
                evidence["exact_long_excerpt"]
                and exact_excerpt_counts[evidence["detected"]] == 1
            ):
                evidence["reliable"] = True
        exact_long_excerpt_keys = {
            ayah_key
            for ayah_key, evidence in quran_evidence.items()
            if evidence["exact_long_excerpt"]
            and exact_excerpt_counts[evidence["detected"]] == 1
        }

        reliable_evidence = [
            evidence for evidence in quran_evidence.values() if evidence["reliable"]
        ]
        for ayah_key, evidence in quran_evidence.items():
            ayah = evidence["ayah"]
            reliable = evidence["reliable"]
            if not reliable and evidence["start"] is not None:
                # Recover a short, partially corrupted ayah only when a strong
                # match from the same local recitation sequence anchors it.
                # This admits e.g. one wrong word in a three-word ayah without
                # turning isolated generic religious phrases into citations.
                reliable = bool(
                    evidence["detected_count"] >= 2
                    and evidence["alignment"] >= 0.92
                    and evidence["score"] >= 0.78
                    and evidence["canonical_coverage"] >= 0.55
                    and any(
                        anchor["ayah"].surah_number == ayah.surah_number
                        and abs(anchor["ayah"].ayah_number - ayah.ayah_number) <= 2
                        and (
                            (
                                ayah.ayah_number > anchor["ayah"].ayah_number
                                and evidence["start"] >= anchor["start"]
                            )
                            or (
                                ayah.ayah_number < anchor["ayah"].ayah_number
                                and evidence["start"] <= anchor["start"]
                            )
                        )
                        for anchor in reliable_evidence
                        if anchor["start"] is not None
                    )
                )
            if reliable and evidence["score"] > quran_scores.get(ayah_key, 0):
                quran_scores[ayah_key] = evidence["score"]
                quran_candidates[ayah_key] = ayah
        for ayah_key, score in sorted(
            quran_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            if score >= 0.75:
                ayah = quran_candidates[ayah_key]
                matches.append(
                    ReferenceMatch(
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
                        translation_sources=self.local_store.quran_translation_sources(
                            ayah.ayah_key
                        ),
                        corpus_version="tanzil-pinned-v1",
                        source_attribution="Tanzil Project",
                    )
                )
        quran_matches = [item for item in matches if item.kind == "quran"]
        if not has_explicit_quran_trigger:
            matches = [
                item
                for item in matches
                if item.kind != "quran"
                or item.reference in exact_long_excerpt_keys
                or len(
                    set(quran_query.split())
                    & set(
                        normalize_arabic(
                            item.canonical_arabic_text or item.excerpt
                        ).split()
                    )
                )
                / max(
                    1,
                    len(
                        set(
                            normalize_arabic(
                                item.canonical_arabic_text or item.excerpt
                            ).split()
                        )
                    ),
                )
                >= 0.35
            ]
            quran_matches = [item for item in matches if item.kind == "quran"]
            repeated_phrases: dict[str, list[ReferenceMatch]] = defaultdict(list)
            for item in quran_matches:
                canonical = normalize_arabic(item.canonical_arabic_text or item.excerpt)
                canonical = canonical.removeprefix(basmala)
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
                # A lecture segment can quote Quran and then invoke the
                # Prophet in its commentary. Preserve exact ayat; discard only
                # weak Quran candidates caused by Hadith vocabulary.
                matches = [
                    item
                    for item in matches
                    if item.kind != "quran" or item.confidence >= 0.98
                ]
            elif len(quran_tokens) <= 5:
                best_quran = max(quran_matches, key=lambda item: item.confidence)
                matches = [
                    item
                    for item in matches
                    if item.kind != "quran" or item.reference == best_quran.reference
                ]
        # Quran owns verified overlapping spans. Remove those spans before the
        # Hadith retrieval query so tafsir/collection narrations containing an
        # ayah cannot compete with the ayah itself.
        quran_matches = self._discard_shadowed_quran_matches(
            self._annotate_reference_spans(
                text,
                [item for item in matches if item.kind == "quran"],
            )
        )
        quran_keys = {(item.kind, item.reference) for item in quran_matches}
        matches = [
            item
            for item in matches
            if item.kind != "quran" or (item.kind, item.reference) in quran_keys
        ]
        hadith_source = text
        for item in sorted(
            (
                item
                for item in quran_matches
                if item.start_char is not None and item.end_char is not None
                and len(normalize_arabic(item.detected_text or "").split()) >= 3
            ),
            key=lambda item: item.start_char or 0,
            reverse=True,
        ):
            hadith_source = (
                hadith_source[: item.start_char] + " " + hadith_source[item.end_char :]
            )
        hadith_query = self._reference_query(hadith_source, "hadith")
        normalized_hadith_query = normalize_arabic(hadith_query)
        generic_phrase = any(
            normalized_hadith_query == normalize_arabic(phrase)
            for phrase in GENERIC_HADITH_PHRASES
        )
        hadith_query_words = len(hadith_query.split())
        if (
            generic_phrase
            or hadith_query_words < 3
            or (
                hadith_query_words < 4
                and not has_explicit_hadith_trigger
                and explicit_kind != "hadith"
            )
        ):
            return sorted(
                matches,
                key=lambda item: item.confidence,
                reverse=True,
            )[:24]
        hadith_tokens = hadith_query.split()
        hadith_windows = [hadith_query]
        if len(hadith_tokens) > 8:
            for size in (6, 8, 12, 16):
                if len(hadith_tokens) < size:
                    continue
                stride = max(1, size // 3)
                starts = list(range(0, len(hadith_tokens) - size + 1, stride))
                final_start = len(hadith_tokens) - size
                if final_start not in starts:
                    starts.append(final_start)
                hadith_windows.extend(
                    " ".join(hadith_tokens[start : start + size]) for start in starts
                )
        hadith_candidate_map = (
            {
                candidate.hadith_key: candidate
                for candidate in self.local_store.search_hadith(
                    hadith_query,
                    # Retrieve a wider candidate set from the single rare-token
                    # query. Local alignment below is inexpensive and prevents a
                    # greeting at the start of a long segment from hiding a later
                    # distinctive matn.
                    limit=24,
                )
            }
            if hadith_query_words >= 4 or has_explicit_hadith_trigger
            else {}
        )
        hadith_candidates = sorted(
            hadith_candidate_map.values(),
            key=lambda candidate: (
                max(
                    fuzz.partial_ratio(
                        hadith_query,
                        normalize_arabic(candidate.arabic_text),
                    ),
                    fuzz.partial_ratio(
                        hadith_query,
                        normalize_arabic(candidate.arabic_matn or ""),
                    )
                    if candidate.arabic_matn
                    else 0,
                    fuzz.partial_ratio(
                        hadith_query,
                        normalize_arabic(candidate.arabic_title or ""),
                    )
                    if candidate.arabic_title
                    else 0,
                ),
                candidate.source_name.startswith("HadeethEnc reviewed"),
            ),
            reverse=True,
        )[:24]
        hadith_scores = []
        for hadith in hadith_candidates:
            if self._deadline_exceeded():
                break
            base_score = max(
                self.score(
                    hadith_query,
                    source,
                    "hadith",
                    asr_confidence,
                )
                for source in (
                    hadith.arabic_text,
                    hadith.arabic_matn or hadith.arabic_text,
                )
            )
            located_full = self._locate_reference_span(text, hadith.arabic_text)
            located_matn = (
                self._locate_reference_span(text, hadith.arabic_matn)
                if hadith.arabic_matn and hadith.arabic_matn != hadith.arabic_text
                else None
            )
            located_title = (
                self._locate_reference_span(text, hadith.arabic_title)
                if hadith.arabic_title
                else None
            )
            located_options = [
                (located_full, hadith.arabic_text),
                (located_matn, hadith.arabic_matn),
                (located_title, hadith.arabic_title),
            ]
            located_pair = max(
                ((item, source) for item, source in located_options if item and source),
                key=lambda pair: (
                    len(
                        self._remove_triggers(
                            normalize_arabic(pair[0][2]), "hadith"
                        ).split()
                    ),
                    -len(normalize_arabic(pair[0][2]).split()),
                ),
                default=(None, hadith.arabic_text),
            )
            located, comparison_source = located_pair
            aligned_text = normalize_arabic(located[2]) if located else ""
            aligned_canonical = normalize_arabic(
                self._canonical_replacement(
                    located[2] if located else "",
                    comparison_source or hadith.arabic_text,
                )
                or ""
            )
            local_alignment = (
                fuzz.ratio(aligned_text, aligned_canonical) / 100
                if aligned_text and aligned_canonical
                else 0.0
            )
            score = max(
                base_score,
                min(0.99, local_alignment * asr_confidence + 0.04),
            )
            if (
                is_reviewed_hadith_source(hadith.source_name)
                and hadith.arabic_title
                and len(hadith_query.split()) >= 3
            ):
                normalized_title = normalize_arabic(hadith.arabic_title)
                title_similarity, title_overlap = max(
                    (
                        best_window_similarity(window, normalized_title)
                        for window in hadith_windows
                    ),
                    key=lambda result: result[0] + result[1],
                )
                if title_similarity >= 0.75:
                    score = max(
                        score,
                        min(0.96, 0.72 + 0.25 * title_similarity),
                    )
            else:
                title_similarity = 0.0
                title_overlap = 0.0
            hadith_scores.append(
                (
                    hadith,
                    score,
                    title_similarity,
                    title_overlap,
                    located,
                    located_title,
                    aligned_text,
                    local_alignment,
                )
            )
        hadith_scores.sort(key=lambda item: item[1], reverse=True)
        for index, (
            hadith,
            score,
            title_similarity,
            title_overlap,
            located,
            located_title,
            aligned_text,
            local_alignment,
        ) in enumerate(hadith_scores):
            if score >= 0.82:
                if any(
                    aligned_text == normalize_arabic(phrase)
                    for phrase in GENERIC_HADITH_PHRASES
                ):
                    continue
                next_score = (
                    hadith_scores[index + 1][1]
                    if index + 1 < len(hadith_scores)
                    else 0.0
                )
                normalized_spoken = self._remove_triggers(
                    normalize_arabic(text), "hadith"
                )
                exact = normalized_spoken in {
                    normalize_arabic(hadith.arabic_text),
                    normalize_arabic(hadith.arabic_matn or ""),
                }
                normalized_hadith = normalize_arabic(hadith.arabic_text)
                normalized_matn = normalize_arabic(hadith.arabic_matn or "")
                normalized_title = normalize_arabic(hadith.arabic_title or "")
                located_title_words = (
                    len(normalize_arabic(located_title[2]).split())
                    if located_title
                    else 0
                )
                query_is_canonical_excerpt = len(hadith_query.split()) >= 2 and (
                    hadith_query in normalized_hadith or hadith_query in normalized_matn
                )
                query_is_reviewed_title_excerpt = (
                    is_reviewed_hadith_source(hadith.source_name)
                    and len(hadith_query.split()) >= 3
                    and bool(normalized_title)
                    and (hadith_query in normalized_title or title_similarity >= 0.84)
                )
                query_tokens = set(hadith_query.split())
                candidate_tokens = set(
                    (
                        normalized_title
                        if query_is_reviewed_title_excerpt
                        else (
                            normalized_matn
                            if hadith_query in normalized_matn
                            else normalized_hadith
                        )
                    ).split()
                )
                candidate_coverage = len(query_tokens & candidate_tokens) / max(
                    1, len(candidate_tokens)
                )
                partial_similarity = (
                    fuzz.partial_ratio(hadith_query, normalized_hadith) / 100
                )
                direct_quotation = (
                    (
                        query_is_reviewed_title_excerpt
                        and title_similarity >= 0.84
                        and title_overlap >= 0.40
                        and located_title_words >= 6
                    )
                    or (
                        is_reviewed_hadith_source(hadith.source_name)
                        and query_is_canonical_excerpt
                        and len(hadith_query.split()) >= 6
                    )
                    or (
                        query_is_canonical_excerpt
                        and len(hadith_query.split()) >= 6
                        and (candidate_coverage >= 0.65 or score - next_score >= 0.03)
                    )
                    or (
                        located is not None
                        and len(aligned_text.split()) >= 5
                        and local_alignment >= 0.90
                    )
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
                if (
                    hadith.source_name == "LK Hadith Corpus (Bukhari gold)"
                    or hadith.source_name.startswith("Open Hadith Data ODbL")
                    or hadith.source_name.startswith("QuranLab Arabic PD")
                    or is_reviewed_hadith_source(hadith.source_name)
                ) and (
                    exact
                    or query_is_canonical_excerpt
                    or (
                        is_reviewed_hadith_source(hadith.source_name)
                        and len(aligned_text.split()) >= 5
                        and local_alignment >= 0.93
                    )
                ):
                    status = "verified"
                elif hadith.source_name.startswith("LK Hadith Corpus"):
                    status = self._confidence_status(
                        "hadith", score, score - next_score
                    )
                else:
                    status = "probable"
                citation_title, citation = hadith_display_citation(hadith)
                matches.append(
                    ReferenceMatch(
                        kind="hadith",
                        title=citation_title,
                        reference=citation,
                        confidence=score,
                        excerpt=hadith.arabic_text,
                        status=status,
                        source_name=hadith.source_name,
                        source_url=hadith.source_url,
                        canonical_arabic_text=hadith.arabic_text,
                        canonical_arabic_title=hadith.arabic_title,
                        normalized_query=normalize_arabic(text),
                        translations=hadith.translations,
                        translation_sources=hadith.translation_sources,
                        translation_titles=hadith.translation_titles,
                        clause_alignments=list(hadith.clause_alignments),
                        start_char=(located[0] if located else None),
                        end_char=(located[1] if located else None),
                        detected_text=(located[2] if located else None),
                        source_attribution=hadith.source_attribution,
                        corpus_version=(
                            "1515f6cba21efed20d8916bf55acef1dffa0d2d5"
                            if hadith.source_name.startswith("Open Hadith Data ODbL")
                            else "local-hadith-v1"
                        ),
                    )
                )
        strong_hadith_spans = [
            (item.start_char, item.end_char)
            for item in matches
            if item.kind == "hadith"
            and item.confidence >= 0.85
            and item.start_char is not None
            and item.end_char is not None
            and len(normalize_arabic(item.detected_text or "").split()) >= 5
        ]
        if strong_hadith_spans:
            matches = [
                item
                for item in matches
                if not (
                    item.kind == "quran"
                    and item.start_char is not None
                    and item.end_char is not None
                    and len(normalize_arabic(item.detected_text or "").split()) < 3
                    and any(
                        hadith_start <= item.start_char
                        and hadith_end >= item.end_char
                        for hadith_start, hadith_end in strong_hadith_spans
                    )
                )
            ]
        return sorted(matches, key=lambda item: item.confidence, reverse=True)[:24]

    def _locate_reference_span(
        self, text: str, canonical: str
    ) -> tuple[int, int, str] | None:
        """Locate the best contiguous spoken span with local token alignment.

        The previous window heuristic rewarded surrounding words and could
        absorb a trailing ``آمين`` into a sacred quotation. Smith-Waterman
        style local alignment ends at the final supported source token, while
        still tolerating small ASR substitutions and omissions.
        """
        source_tokens = []
        for token in REFERENCE_TOKEN.finditer(text):
            normalized = normalize_arabic(token.group())
            if normalized:
                source_tokens.append((normalized, token.start(), token.end()))
        candidate_tokens = normalize_arabic(canonical).split()
        if not source_tokens or not candidate_tokens:
            return None

        source_words = [item[0] for item in source_tokens]
        rows = len(source_words) + 1
        columns = len(candidate_tokens) + 1
        scores = [[0.0] * columns for _ in range(rows)]
        pointers = [[0] * columns for _ in range(rows)]
        best_score = 0.0
        best_cell = (0, 0)
        for source_index, source_word in enumerate(source_words, start=1):
            if self._deadline_exceeded():
                return None
            for candidate_index, candidate_word in enumerate(candidate_tokens, start=1):
                similarity = fuzz.ratio(source_word, candidate_word) / 100
                token_score = (
                    2.0
                    if similarity == 1.0
                    else 1.25
                    if similarity >= 0.86
                    else 0.35
                    if similarity >= 0.74
                    else -1.1
                )
                choices = (
                    0.0,
                    scores[source_index - 1][candidate_index - 1] + token_score,
                    scores[source_index - 1][candidate_index] - 0.8,
                    scores[source_index][candidate_index - 1] - 0.8,
                )
                direction = max(range(4), key=choices.__getitem__)
                scores[source_index][candidate_index] = choices[direction]
                pointers[source_index][candidate_index] = direction
                if choices[direction] > best_score:
                    best_score = choices[direction]
                    best_cell = (source_index, candidate_index)

        source_index, candidate_index = best_cell
        source_end = source_index
        candidate_end = candidate_index
        supported = 0
        aligned = 0
        while (
            source_index > 0
            and candidate_index > 0
            and scores[source_index][candidate_index] > 0
        ):
            direction = pointers[source_index][candidate_index]
            if direction == 1:
                similarity = (
                    fuzz.ratio(
                        source_words[source_index - 1],
                        candidate_tokens[candidate_index - 1],
                    )
                    / 100
                )
                aligned += 1
                if similarity >= 0.74:
                    supported += 1
                source_index -= 1
                candidate_index -= 1
            elif direction == 2:
                source_index -= 1
            elif direction == 3:
                candidate_index -= 1
            else:
                break
        source_start = source_index
        candidate_start = candidate_index
        # Whisper occasionally splits one Quranic token into two words (for
        # example ``يا ليتها`` for ``ياليتها``). Extend the aligned character
        # range when joining the boundary words recreates the canonical token;
        # otherwise automatic correction would leave the first half behind.
        if (
            source_start > 0
            and source_start < len(source_words)
            and candidate_start < len(candidate_tokens)
            and fuzz.ratio(
                source_words[source_start - 1] + source_words[source_start],
                candidate_tokens[candidate_start],
            )
            >= 88
        ):
            source_start -= 1
        if (
            source_end < len(source_words)
            and source_end > 0
            and candidate_end > 0
            and fuzz.ratio(
                source_words[source_end - 1] + source_words[source_end],
                candidate_tokens[candidate_end - 1],
            )
            >= 88
        ):
            source_end += 1
        if supported < 2 or supported / max(1, aligned) < 0.55:
            return None
        start_char = source_tokens[source_start][1]
        end_char = source_tokens[source_end - 1][2]
        return start_char, end_char, text[start_char:end_char]

    @staticmethod
    def _strict_internal_canonical_gap(
        text: str,
        canonical: str,
        *,
        expected_source_boundary: int | None = None,
    ) -> tuple[int, int, str, str, int] | None:
        """Recover a short decoder omission between two exact Arabic anchors.

        This is deliberately much stricter than fuzzy reference matching. It
        permits canonical tokens to be missing *inside* an otherwise exact
        spoken span, but permits no source substitutions or source insertions.
        A long left anchor and a meaningful right anchor prevent a familiar
        opening phrase from pulling in an unrelated continuation.
        """

        def token_value(match) -> str:
            # ``REFERENCE_TOKEN`` includes the Arabic punctuation block so a
            # comma can be attached to a word. Punctuation is not an acoustic
            # token and must not break an otherwise exact anchor.
            return re.sub(
                r"[^\w]+",
                "",
                normalize_arabic(match.group()),
                flags=re.UNICODE,
            )

        source_pairs = [
            (match, token_value(match)) for match in REFERENCE_TOKEN.finditer(text)
        ]
        canonical_pairs = [
            (match, token_value(match)) for match in REFERENCE_TOKEN.finditer(canonical)
        ]
        source_spans = [match for match, value in source_pairs if value]
        source_tokens = [value for _match, value in source_pairs if value]
        canonical_spans = [match for match, value in canonical_pairs if value]
        canonical_tokens = [value for _match, value in canonical_pairs if value]
        if len(source_tokens) < 10 or len(canonical_tokens) < 11:
            return None

        source_count = len(source_tokens)
        canonical_count = len(canonical_tokens)
        left_matches = [[0] * (canonical_count + 1) for _ in range(source_count + 1)]
        for source_index in range(1, source_count + 1):
            source_value = source_tokens[source_index - 1]
            row = left_matches[source_index]
            previous = left_matches[source_index - 1]
            for canonical_index in range(1, canonical_count + 1):
                if source_value == canonical_tokens[canonical_index - 1]:
                    row[canonical_index] = previous[canonical_index - 1] + 1
        right_matches = [[0] * (canonical_count + 1) for _ in range(source_count + 1)]
        for source_index in range(source_count - 1, -1, -1):
            source_value = source_tokens[source_index]
            row = right_matches[source_index]
            following = right_matches[source_index + 1]
            for canonical_index in range(canonical_count - 1, -1, -1):
                if source_value == canonical_tokens[canonical_index]:
                    row[canonical_index] = following[canonical_index + 1] + 1

        best: tuple[int, int, int, int, int, int, int] | None = None
        # ``source_boundary`` has no missing source words. ``canonical_gap``
        # contains the one-to-four words the decoder failed to emit.
        for source_boundary in range(6, len(source_tokens) - 2):
            if (
                expected_source_boundary is not None
                and abs(source_boundary - expected_source_boundary) > 2
            ):
                continue
            for gap_start in range(6, len(canonical_tokens) - 1):
                for gap_size in range(1, 5):
                    right_start = gap_start + gap_size
                    if right_start >= len(canonical_tokens):
                        continue
                    left_count = left_matches[source_boundary][gap_start]
                    if left_count < 6:
                        continue
                    right_count = right_matches[source_boundary][right_start]
                    if right_count < 3 or left_count + right_count < 10:
                        continue
                    source_start = source_boundary - left_count
                    source_end = source_boundary + right_count
                    canonical_start = gap_start - left_count
                    canonical_end = right_start + right_count
                    distinct = len(set(source_tokens[source_start:source_end]))
                    if distinct < 6:
                        continue
                    quality = (
                        left_count + right_count,
                        min(left_count, right_count),
                        -gap_size,
                        source_start,
                        source_end,
                        canonical_start,
                        canonical_end,
                    )
                    if best is None or quality[:3] > best[:3]:
                        best = quality
        if best is None:
            return None
        (
            _,
            _,
            negative_gap_size,
            source_start,
            source_end,
            canonical_start,
            canonical_end,
        ) = best
        start_char = source_spans[source_start].start()
        end_char = source_spans[source_end - 1].end()
        canonical_start_char = canonical_spans[canonical_start].start()
        canonical_end_char = canonical_spans[canonical_end - 1].end()
        return (
            start_char,
            end_char,
            text[start_char:end_char],
            canonical[canonical_start_char:canonical_end_char],
            -negative_gap_size,
        )

    @staticmethod
    def _canonical_replacement(
        detected: str,
        canonical: str,
    ) -> str | None:
        """Return the canonical token window aligned to the spoken excerpt."""
        detected_tokens = normalize_arabic(detected).split()
        canonical_spans = list(REFERENCE_TOKEN.finditer(canonical))
        canonical_tokens = [
            normalize_arabic(match.group()) for match in canonical_spans
        ]
        if not detected_tokens or not canonical_tokens:
            return None
        target = " ".join(detected_tokens)
        best: tuple[float, int, int] | None = None
        for length in range(
            max(1, len(detected_tokens) - 2),
            min(len(canonical_tokens), len(detected_tokens) + 2) + 1,
        ):
            for start in range(len(canonical_tokens) - length + 1):
                end = start + length
                candidate = " ".join(canonical_tokens[start:end])
                similarity = SequenceMatcher(None, target, candidate).ratio()
                overlap = len(set(detected_tokens) & set(canonical_tokens[start:end]))
                score = 0.82 * similarity + 0.18 * (
                    overlap / max(1, min(len(detected_tokens), length))
                )
                if best is None or score > best[0]:
                    best = (score, start, end)
        if best is None or best[0] < 0.48:
            return None
        _, start, end = best
        return canonical[
            canonical_spans[start].start() : canonical_spans[end - 1].end()
        ].strip()

    def _annotate_reference_spans(
        self, text: str, matches: list[ReferenceMatch]
    ) -> list[ReferenceMatch]:
        for match in matches:
            canonical = match.canonical_arabic_text or match.excerpt
            located = (
                (match.start_char, match.end_char, match.detected_text)
                if match.start_char is not None
                and match.end_char is not None
                and match.detected_text
                else self._locate_reference_span(text, canonical)
            )
            if located:
                match.start_char, match.end_char, match.detected_text = located
                if match.kind == "hadith" and match.translations:
                    reviewed_alignment = self._reviewed_alignment_excerpts(match)
                    if reviewed_alignment:
                        (
                            match.canonical_translation_excerpts,
                            match.translation_excerpt_confidence,
                        ) = reviewed_alignment
                    else:
                        match.canonical_translation_excerpts = (
                            self._hadith_translation_excerpts(match)
                        )
                        if match.canonical_translation_excerpts:
                            match.translation_excerpt_confidence = (
                                1.0
                                if normalize_arabic(match.detected_text)
                                == normalize_arabic(canonical)
                                else 0.97
                            )
                elif match.kind == "quran" and match.translations:
                    match.canonical_translation_excerpts = {
                        locale: excerpt
                        for locale, translation in match.translations.items()
                        if (
                            excerpt := self._proportional_clause_excerpt(
                                match.detected_text,
                                canonical,
                                translation,
                            )
                        )
                    }
                    if match.canonical_translation_excerpts:
                        match.translation_excerpt_confidence = (
                            1.0
                            if normalize_arabic(match.detected_text)
                            == normalize_arabic(canonical)
                            else 0.98
                        )
        return matches

    @staticmethod
    def _discard_shadowed_quran_matches(
        matches: list[ReferenceMatch],
    ) -> list[ReferenceMatch]:
        """Drop generic Quran prefixes that shadow a longer exact quotation.

        Several ayat begin with the same address (for example ``ya ayyuha
        alladhina amanu ittaqu Allah``). Once a longer, exact ayah owns that
        source span, returning every ayah with the common prefix creates false
        citations and can mask real Hadith text downstream.
        """

        quran = [
            match
            for match in matches
            if match.kind == "quran"
            and match.start_char is not None
            and match.end_char is not None
        ]
        shadowed: set[tuple[str, str]] = set()
        for candidate in quran:
            candidate_text = normalize_arabic(candidate.detected_text or "")
            if not candidate_text:
                continue
            for owner in quran:
                owner_text = normalize_arabic(owner.detected_text or "")
                if owner is candidate or len(owner_text) <= len(candidate_text):
                    continue
                if (
                    owner.start_char <= candidate.start_char
                    and owner.end_char >= candidate.end_char
                    and owner_text.startswith(candidate_text)
                    and owner.confidence >= candidate.confidence
                ):
                    shadowed.add((candidate.kind, candidate.reference))
                    break
        return [
            match
            for match in matches
            if (match.kind, match.reference) not in shadowed
        ]

    @staticmethod
    def _reviewed_alignment_excerpts(
        match: ReferenceMatch,
    ) -> tuple[dict[str, str], float] | None:
        """Return only a complete, verbatim reviewed clause translation.

        A stored quote or clause alignment is safe to reuse only when the
        uttered Arabic covers that complete aligned unit.  A partial match
        deliberately falls through to local translation; slicing a target
        sentence proportionally could insert words the speaker did not say.
        """

        detected = normalize_arabic(match.detected_text or "")
        detected_tokens = detected.split()
        if not detected_tokens:
            return None
        ranked: list[tuple[dict[str, str], float]] = []
        for alignment in match.clause_alignments:
            source = normalize_arabic(str(alignment.get("arabic_text") or ""))
            source_tokens = source.split()
            translations = {
                locale: str(text).strip()
                for locale, text in (alignment.get("translations") or {}).items()
                if locale in {"en", "de"} and str(text).strip()
            }
            if not source_tokens or not translations:
                continue
            similarity = fuzz.ratio(detected, source) / 100
            length_ratio = min(len(detected_tokens), len(source_tokens)) / max(
                len(detected_tokens), len(source_tokens)
            )
            stored_confidence = float(alignment.get("confidence") or 0)
            complete = detected == source or (
                len(detected_tokens) >= 8
                and similarity >= 0.98
                and length_ratio >= 0.90
                and stored_confidence >= 0.96
            )
            if complete:
                ranked.append(
                    (
                        translations,
                        min(stored_confidence, similarity),
                    )
                )
        if not ranked:
            return None
        return max(ranked, key=lambda item: item[1])

    @staticmethod
    def _locate_query_span(
        text: str, normalized_query: str
    ) -> tuple[int, int, str] | None:
        source = [
            (normalize_arabic(match.group()), match.start(), match.end())
            for match in REFERENCE_TOKEN.finditer(text)
            if normalize_arabic(match.group())
        ]
        query_tokens = normalized_query.split()
        if len(query_tokens) < 2 or not source:
            return None
        best: tuple[float, int, int] | None = None
        for length in range(
            max(2, len(query_tokens) - 1),
            min(len(source), len(query_tokens) + 1) + 1,
        ):
            for start in range(len(source) - length + 1):
                end = start + length
                candidate = " ".join(token for token, _, _ in source[start:end])
                score = fuzz.ratio(normalized_query, candidate) / 100
                if best is None or score > best[0]:
                    best = (score, start, end)
        if best is None or best[0] < 0.72:
            return None
        _, start, end = best
        start_char = source[start][1]
        end_char = source[end - 1][2]
        return start_char, end_char, text[start_char:end_char]

    def _hadith_translation_excerpts(self, match: ReferenceMatch) -> dict[str, str]:
        """Return reviewed text only for a complete reviewed source unit.

        Clause-level reuse is handled first by
        ``_reviewed_alignment_excerpts``.  Without such an alignment, a
        partial Arabic quotation must be translated locally; inferring a
        target-language slice by relative position is not reliable enough to
        label it as reviewed.
        """
        detected = match.detected_text or ""
        source = match.canonical_arabic_text or match.excerpt
        detected_norm = normalize_arabic(detected)
        source_norm = normalize_arabic(source)
        if detected_norm and detected_norm == source_norm:
            return {
                locale: translation
                for locale, translation in match.translations.items()
                if locale in {"en", "de"} and translation
            }
        if match.canonical_arabic_title:
            title_norm = normalize_arabic(match.canonical_arabic_title)
            if detected_norm and detected_norm == title_norm:
                return {
                    locale: translation
                    for locale, translation in match.translation_titles.items()
                    if locale in {"en", "de"} and translation
                }
        return {}

    @staticmethod
    def _quoted_passages(text: str, arabic: bool = False) -> list[str]:
        """Return innermost quoted passages in reading order."""
        patterns = (
            (r"«([^»]+)»", r'"([^"]+)"')
            if arabic
            else (
                r"‚([^‘]+)‘",
                r"„([^“]+)“",
                r"“([^”]+)”",
                r'"([^"]+)"',
            )
        )
        spans: list[tuple[int, int, str]] = []
        for pattern in patterns:
            spans.extend(
                (
                    match.start(1),
                    match.end(1),
                    match.group(1).strip(),
                )
                for match in re.finditer(pattern, text, flags=re.DOTALL)
                if match.group(1).strip()
            )
        innermost = [
            (start, end, passage)
            for start, end, passage in spans
            if not any(
                other_start >= start
                and other_end <= end
                and (other_start, other_end) != (start, end)
                for other_start, other_end, _ in spans
            )
        ]
        return [
            passage
            for _, _, passage in sorted(
                set(innermost),
                key=lambda item: (item[0], item[1]),
            )
        ]

    @classmethod
    def _aligned_hadith_passages(
        cls,
        detected: str,
        canonical_arabic: str,
        reviewed_translation: str,
    ) -> tuple[str, str]:
        """Align the quoted matn before selecting a target-language excerpt."""
        source_passages = cls._quoted_passages(canonical_arabic, arabic=True)
        target_passages = cls._quoted_passages(reviewed_translation)
        if not source_passages or not target_passages:
            return canonical_arabic, reviewed_translation
        detected_normalized = normalize_arabic(detected)
        ranked = [
            (
                sum(
                    best_window_similarity(
                        detected_normalized,
                        normalize_arabic(passage),
                    )
                ),
                index,
            )
            for index, passage in enumerate(source_passages)
        ]
        score, source_index = max(ranked, default=(0.0, 0))
        if score < 0.75:
            return canonical_arabic, reviewed_translation
        target_index = min(source_index, len(target_passages) - 1)
        return source_passages[source_index], target_passages[target_index]

    @staticmethod
    def _clean_reviewed_excerpt(text: str) -> str:
        """Remove quotation decoration without changing reviewed wording."""
        cleaned = text.strip().strip(" \t\r\n\"'“”„‚‘’«»")
        # QuranEnc footnote markers describe the full verse and must not lead
        # a shorter spoken excerpt after proportional alignment.
        return re.sub(r"\s*\[\d+\]\s*", " ", cleaned).strip()

    @staticmethod
    def _proportional_clause_excerpt(
        detected: str,
        canonical_arabic: str,
        reviewed_translation: str,
        strict_span: bool = True,
    ) -> str:
        """Select verbatim reviewed clauses corresponding to a spoken Arabic span."""
        detected_tokens = normalize_arabic(detected).split()
        canonical_tokens = normalize_arabic(canonical_arabic).split()
        if not detected_tokens or not canonical_tokens:
            return ""
        normalized_detected = " ".join(detected_tokens)
        normalized_canonical = " ".join(canonical_tokens)
        if normalized_detected == normalized_canonical:
            return ReferenceService._clean_reviewed_excerpt(reviewed_translation)
        best: tuple[float, int, int] | None = None
        target = " ".join(detected_tokens)
        for length in range(
            max(1, len(detected_tokens) - 2),
            min(len(canonical_tokens), len(detected_tokens) + 2) + 1,
        ):
            for start in range(len(canonical_tokens) - length + 1):
                end = start + length
                candidate = " ".join(canonical_tokens[start:end])
                score = fuzz.ratio(target, candidate) / 100
                if best is None or score > best[0]:
                    best = (score, start, end)
        if best is None or best[0] < 0.92:
            return ""
        alignment_score, source_start, source_end = best
        source_coverage = (source_end - source_start) / len(canonical_tokens)
        if strict_span and source_coverage < 0.90:
            # Partial reviewed text is safe only at an actual Arabic clause
            # boundary. This permits a speaker to quote one complete clause
            # from a long Hadith while rejecting mid-clause token projection.
            normalized_clauses = [
                normalize_arabic(clause)
                for clause in re.split(r"[،؛,.!؟?:]+", canonical_arabic)
                if normalize_arabic(clause)
            ]
            detected_normalized = " ".join(detected_tokens)
            clause_aligned = any(
                (
                    detected_normalized == clause
                    or (
                        len(detected_tokens) >= 8
                        and best_window_similarity(
                            detected_normalized,
                            clause,
                        )[0]
                        >= 0.96
                    )
                )
                for clause in normalized_clauses
            )
            if not clause_aligned or alignment_score < 0.96:
                return ""
        target_words = list(
            re.finditer(r"[^\W_]+(?:[’'\-][^\W_]+)*", reviewed_translation)
        )
        if not target_words:
            return ""
        target_start = int(source_start / len(canonical_tokens) * len(target_words))
        target_end = max(
            target_start + 1,
            round(source_end / len(canonical_tokens) * len(target_words)),
        )
        target_end = min(len(target_words), target_end)
        raw_start = target_words[target_start].start()
        raw_end = target_words[target_end - 1].end()
        punctuation_boundaries = [0, len(reviewed_translation)]
        punctuation_boundaries.extend(
            match.end()
            for match in re.finditer(
                r"[,،;؛:.!؟?\n]+(?:[\"'“”„‚‘’«»]+)?",
                reviewed_translation,
            )
        )
        start_boundaries = list(punctuation_boundaries)
        semantic_boundaries: list[int] = []
        if strict_span:
            semantic_boundaries.extend(
                match.start()
                for match in re.finditer(
                    (
                        r"\b(?:So|Whoever|and\s+(?:he|she|whoever)\b|"
                        r"Wer(?:\s+also)?|und\s+wer)\b"
                    ),
                    reviewed_translation,
                    flags=re.IGNORECASE,
                )
            )
            start_boundaries.extend(semantic_boundaries)
        if not strict_span:
            conjunction_boundaries = [
                match.start()
                for match in re.finditer(
                    r"\b(?:and|und|but|aber|or|oder)\b",
                    reviewed_translation,
                    flags=re.IGNORECASE,
                )
            ]
            start_boundaries.extend(conjunction_boundaries)
            punctuation_boundaries.extend(conjunction_boundaries)
        punctuation_boundaries = sorted(set(punctuation_boundaries))
        start_boundaries = sorted(set(start_boundaries))
        source_lead = canonical_tokens[source_start].strip("،؛:.!؟?")
        if source_lead in {"فمن", "ومن"} and semantic_boundaries:
            start_boundaries = sorted(set(semantic_boundaries))
        suffix_excerpt = bool(
            not strict_span and source_start > 0 and source_end == len(canonical_tokens)
        )
        if suffix_excerpt:
            # For a verified suffix, start at the first punctuation boundary
            # after the proportional position. Choosing the nearest boundary
            # can pull in the preceding clause (for example German
            # ``Sie lachte`` before ``und da verkündeten Wir ...``).
            following_boundaries = [
                boundary for boundary in punctuation_boundaries if boundary >= raw_start
            ]
            start_char = min(following_boundaries, default=raw_start)
        else:
            start_char = min(
                start_boundaries,
                key=lambda boundary: abs(boundary - raw_start),
            )
        end_char = min(
            punctuation_boundaries,
            key=lambda boundary: abs(boundary - raw_end),
        )
        if end_char <= start_char:
            start_char, end_char = raw_start, raw_end
        excerpt = reviewed_translation[start_char:end_char].strip()
        selected_words = list(re.finditer(r"[^\W_]+(?:[’'\-][^\W_]+)*", excerpt))
        proportional_words = max(1, target_end - target_start)
        if (
            strict_span
            and source_end - source_start < 0.7 * len(canonical_tokens)
            and len(selected_words)
            > max(proportional_words * 2, proportional_words + 6)
        ):
            excerpt = reviewed_translation[raw_start:raw_end]
        return ReferenceService._clean_reviewed_excerpt(excerpt)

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
                match.start_char < chosen.end_char
                and match.end_char > chosen.start_char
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
                status=(
                    "probable"
                    if item.get("source_name", "").startswith("bundled_experimental")
                    else item.get("status", "verified")
                ),
                source_name=item.get("source_name", "local_reference_corpus"),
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
        selected: dict[tuple[str, str], ReferenceMatch] = {}
        for item in database + external + local:
            key = (item.kind, item.reference)
            current = selected.get(key)
            if current is None or self._reference_source_priority(
                item
            ) > self._reference_source_priority(current):
                selected[key] = item
        combined = list(selected.values())
        combined.sort(
            key=lambda item: (
                item.status == "verified" and bool(item.translations),
                item.source_name == "LK Hadith Corpus (Bukhari gold)",
                item.status == "verified",
                item.confidence,
            ),
            reverse=True,
        )
        return self._discard_shadowed_quran_matches(
            self._annotate_reference_spans(text, combined)
        )

    def detect_local(
        self,
        text: str,
        asr_confidence: float = 0.94,
        explicit_kind: str | None = None,
        deadline_seconds: float | None = None,
    ) -> list[ReferenceMatch]:
        """Live-path reference detection with no request-time network access."""
        previous_deadline = getattr(self._deadline_state, "value", None)
        self._deadline_state.value = (
            monotonic() + max(0.02, deadline_seconds)
            if deadline_seconds is not None
            else None
        )
        try:
            database = self._detect_local_database(text, asr_confidence, explicit_kind)
            selected: dict[tuple[str, str], ReferenceMatch] = {}
            for item in database:
                if self._deadline_exceeded():
                    break
                key = (item.kind, item.reference)
                current = selected.get(key)
                if current is None or self._reference_source_priority(
                    item
                ) > self._reference_source_priority(current):
                    selected[key] = item
            combined = list(selected.values())
            combined.sort(
                key=lambda item: (
                    item.status == "verified" and bool(item.translations),
                    item.source_name == "Tanzil",
                    item.source_name == "LK Hadith Corpus (Bukhari gold)",
                    item.confidence,
                ),
                reverse=True,
            )
            return self._discard_shadowed_quran_matches(
                self._annotate_reference_spans(text, combined)
            )
        finally:
            self._deadline_state.value = previous_deadline

    def detect_quran_fast(
        self,
        text: str,
        asr_confidence: float = 0.94,
    ) -> list[ReferenceMatch]:
        """Bounded in-memory Quran retrieval for the publication critical path."""

        normalized = normalize_arabic(text)
        tokens = normalized.split()
        if len(tokens) < 4:
            return []
        votes: Counter[str] = Counter()
        for size, weight, maximum_postings in ((4, 4.0, 100), (3, 2.0, 40)):
            for index in range(max(0, len(tokens) - size + 1)):
                postings = self._quran_shingle_postings.get(
                    tuple(tokens[index : index + size]), []
                )
                # Common three-word formulas retrieve too many unrelated
                # ayat. They add no useful discrimination and are skipped.
                if len(postings) > maximum_postings:
                    continue
                for ayah_key in postings:
                    votes[ayah_key] += weight
        for token in set(tokens):
            postings = self._quran_token_postings.get(token, [])
            if not postings or len(postings) > 100:
                continue
            weight = 1.0 / max(1, len(postings))
            for ayah_key in postings:
                votes[ayah_key] += weight
        matches: list[ReferenceMatch] = []
        for ayah_key, _vote in votes.most_common(12):
            if self._deadline_exceeded():
                break
            ayah = self._quran_by_key.get(ayah_key)
            if ayah is None:
                continue
            canonical = ayah.text_normalized.removeprefix(
                normalize_arabic("بسم الله الرحمن الرحيم") + " "
            )
            located = self._locate_reference_span(text, canonical)
            if located is None:
                continue
            detected = normalize_arabic(located[2])
            detected_count = len(detected.split())
            similarity, overlap = best_window_similarity(detected, canonical)
            aligned = self._canonical_replacement(located[2], ayah.text_uthmani)
            aligned_normalized = normalize_arabic(aligned or "")
            aligned_similarity = (
                fuzz.ratio(detected, aligned_normalized) / 100
                if aligned_normalized
                else 0.0
            )
            aligned_token_count = len(aligned_normalized.split())
            # Short complete ayat are valid references too. Four tokens still
            # require one exact Quran shingle, so this does not loosen fuzzy
            # matching for generic two- or three-word religious phrases.
            exact = bool(
                detected_count >= 4
                and (
                    detected in canonical
                    or (
                        detected_count >= 6
                        and aligned_token_count == detected_count
                        and aligned_similarity >= 0.975
                    )
                )
            )
            fuzzy = bool(
                detected_count >= 5
                and (
                    (similarity >= 0.90 and overlap >= 0.78)
                    or (_vote >= 4.0 and similarity >= 0.86 and overlap >= 0.90)
                )
            )
            if not exact and not fuzzy:
                continue
            confidence = min(
                1.0,
                (0.99 if exact else 0.74 * similarity + 0.24 * overlap)
                * (0.96 + 0.04 * max(0.0, min(1.0, asr_confidence))),
            )
            matches.append(
                ReferenceMatch(
                    kind="quran",
                    title="Qur'an",
                    reference=ayah.ayah_key,
                    confidence=confidence,
                    excerpt=ayah.text_uthmani,
                    status="verified" if confidence >= 0.96 else "probable",
                    source_name=ayah.source_name,
                    source_url=ayah.source_url,
                    canonical_arabic_text=ayah.text_uthmani,
                    normalized_query=normalized,
                    translations=self.local_store.quran_translations(ayah.ayah_key),
                    translation_sources=(
                        self.local_store.quran_translation_sources(ayah.ayah_key)
                    ),
                    detected_text=located[2],
                    start_char=located[0],
                    end_char=located[1],
                    corpus_version="tanzil-pinned-v1",
                    source_attribution="Tanzil Project",
                )
            )
        # Hydrate only the already selected Quran candidates. This keeps the
        # live pass bounded while still deriving clause-aligned reviewed
        # QuranEnc excerpts for protected bilingual translation runs.
        selected = sorted(
            matches,
            key=lambda item: item.confidence,
            reverse=True,
        )[:12]
        return self._annotate_reference_spans(text, selected)

    def detect_hadith_fast(
        self,
        text: str,
        asr_confidence: float = 0.94,
        *,
        allow_internal_gap_recovery: bool = False,
        internal_gap_after_token: int | None = None,
    ) -> list[ReferenceMatch]:
        """Retrieve and align only pre-clustered narration representatives."""

        normalized = normalize_arabic(text)
        tokens = normalized.split()
        if len(tokens) < 6 or any(
            normalized == normalize_arabic(phrase) for phrase in GENERIC_HADITH_PHRASES
        ):
            return []
        # Search all tokens once. The postings query is clause-independent, so
        # it retrieves quotations after every attribution phrase without one
        # additional SQLite round trip per occurrence of ``قال``. Candidate
        # alignment below still locates each quotation in its original clause.
        cleaned_full = self._remove_triggers(normalized, "hadith") or normalized
        candidates = {
            candidate.hadith_key: candidate
            for candidate in self.local_store.search_hadith_clusters(
                cleaned_full,
                limit=12,
            )
        }
        scored: list[tuple[float, ReferenceMatch]] = []
        for candidate in list(candidates.values())[:12]:
            if self._deadline_exceeded():
                break
            sources = list(
                dict.fromkeys(
                    source
                    for source in (
                        candidate.arabic_matn,
                        candidate.arabic_title,
                        candidate.arabic_text,
                    )
                    if source
                )
            )
            located_options = []
            for source in sources:
                if not source:
                    continue
                located = self._locate_reference_span(text, source)
                if located is not None:
                    detected = normalize_arabic(located[2])
                    distinctive = self._remove_triggers(detected, "hadith")
                    similarity, overlap = best_window_similarity(
                        detected,
                        normalize_arabic(source),
                    )
                    located_options.append(
                        (
                            located,
                            source,
                            (
                                False,
                                len(distinctive.split()) >= 3,
                                0.65 * similarity + 0.35 * overlap,
                                len(distinctive.split()),
                            ),
                            None,
                        )
                    )
                if allow_internal_gap_recovery:
                    gap_recovery = self._strict_internal_canonical_gap(
                        text,
                        source,
                        expected_source_boundary=internal_gap_after_token,
                    )
                    if gap_recovery is not None:
                        start, end, detected, replacement, missing_count = gap_recovery
                        located_options.append(
                            (
                                (start, end, detected),
                                source,
                                (
                                    True,
                                    True,
                                    1.0,
                                    len(normalize_arabic(detected).split()),
                                ),
                                (replacement, missing_count),
                            )
                        )
            located, source, _quality, gap_recovery = max(
                located_options,
                key=lambda item: item[2],
                default=(None, None, None, None),
            )
            if located is None or source is None:
                continue
            detected = normalize_arabic(located[2])
            distinctive_detected = self._remove_triggers(
                detected,
                "hadith",
            )
            canonical = normalize_arabic(source)
            detected_count = len(distinctive_detected.split())
            similarity, overlap = best_window_similarity(detected, canonical)
            # Retrieval is intentionally broader than automatic acceptance:
            # short/partial quotations must remain available to a reviewer,
            # while `_to_live_reference` still requires the stronger token,
            # alignment and provenance thresholds for public styling.
            minimum_similarity = 0.84 if detected_count <= 4 else 0.86
            if (
                detected_count < 3
                or (gap_recovery is None and similarity < minimum_similarity)
                or overlap < 0.30
            ):
                continue
            confidence = (
                min(0.995, 0.985 * (0.98 + 0.02 * asr_confidence))
                if gap_recovery is not None
                else min(
                    0.995,
                    (0.68 * similarity + 0.28 * overlap + 0.04)
                    * (0.96 + 0.04 * max(0.0, min(1.0, asr_confidence))),
                )
            )
            title, citation = hadith_display_citation(candidate)
            reviewed = bool(
                is_reviewed_hadith_source(candidate.source_name)
                or candidate.source_name.startswith("Open Hadith Data ODbL")
                or candidate.source_name == "LK Hadith Corpus (Bukhari gold)"
            )
            scored.append(
                (
                    confidence,
                    ReferenceMatch(
                        kind="hadith",
                        title=title,
                        reference=citation,
                        confidence=confidence,
                        excerpt=candidate.arabic_text,
                        status=(
                            "verified"
                            if reviewed and detected_count >= 8 and confidence >= 0.96
                            else "probable"
                        ),
                        source_name=candidate.source_name,
                        source_url=candidate.source_url,
                        canonical_arabic_text=candidate.arabic_text,
                        canonical_arabic_title=candidate.arabic_title,
                        normalized_query=normalized,
                        translations=candidate.translations,
                        translation_sources=candidate.translation_sources,
                        translation_titles=candidate.translation_titles,
                        detected_text=located[2],
                        start_char=located[0],
                        end_char=located[1],
                        alternate_references=list(
                            candidate.bibliographic_references[1:]
                        ),
                        source_attribution=candidate.source_attribution,
                        corpus_version="hadith-fast-clusters-v2",
                        clause_alignments=list(candidate.clause_alignments),
                        canonical_gap_recovery=gap_recovery is not None,
                        canonical_gap_token_count=(
                            gap_recovery[1] if gap_recovery is not None else 0
                        ),
                        canonical_gap_replacement_text=(
                            gap_recovery[0] if gap_recovery is not None else None
                        ),
                    ),
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        # Some corpora catalogue the same matn under different chapter rows.
        # Collapse candidates that align to the same spoken span, keeping the
        # strongest reviewed bilingual representative and all citations.
        collapsed: list[tuple[float, ReferenceMatch]] = []
        for score, item in scored:
            duplicate_index = next(
                (
                    index
                    for index, (_other_score, other) in enumerate(collapsed)
                    if item.start_char == other.start_char
                    and item.end_char == other.end_char
                    and fuzz.ratio(
                        normalize_arabic(item.detected_text or ""),
                        normalize_arabic(other.detected_text or ""),
                    )
                    >= 94
                ),
                None,
            )
            if duplicate_index is None:
                collapsed.append((score, item))
                continue
            other_score, other = collapsed[duplicate_index]
            citations = list(
                dict.fromkeys(
                    [
                        other.reference,
                        *other.alternate_references,
                        item.reference,
                        *item.alternate_references,
                    ]
                )
            )
            item_quality = (
                item.canonical_gap_recovery,
                item.source_name.startswith("HadeethEnc reviewed"),
                len(item.translations),
                bool(
                    re.search(
                        r"Bukhari|Muslim|Tirmidhi|Abi Dawud|Nasa'i|Ibn Majah",
                        item.reference,
                    )
                ),
                score,
            )
            other_quality = (
                other.canonical_gap_recovery,
                other.source_name.startswith("HadeethEnc reviewed"),
                len(other.translations),
                bool(
                    re.search(
                        r"Bukhari|Muslim|Tirmidhi|Abi Dawud|Nasa'i|Ibn Majah",
                        other.reference,
                    )
                ),
                other_score,
            )
            selected = item if item_quality > other_quality else other
            selected_score = max(score, other_score)
            collapsed[duplicate_index] = (
                selected_score,
                selected.model_copy(
                    update={
                        "confidence": selected_score,
                        "alternate_references": [
                            citation
                            for citation in citations
                            if citation != selected.reference
                        ],
                    }
                ),
            )
        return self._annotate_reference_spans(
            text,
            [item for _score, item in collapsed[:12]],
        )

    def detect_sacred_fast(
        self,
        text: str,
        asr_confidence: float = 0.94,
        deadline_seconds: float = 0.3,
        *,
        allow_internal_gap_recovery: bool = False,
        internal_gap_after_token: int | None = None,
    ) -> list[ReferenceMatch]:
        """Combined bounded Quran/Hadith pass for live enrichment."""

        previous_deadline = getattr(self._deadline_state, "value", None)
        overall_deadline = monotonic() + max(0.05, deadline_seconds)
        self._deadline_state.value = min(
            overall_deadline,
            # Quran has strict priority and long units can contain several
            # ayat. Give it most of the shared live budget; Hadith retrieval
            # consumes only the remainder and stops at the same hard limit.
            monotonic() + max(0.05, deadline_seconds * 0.72),
        )
        try:
            quran = self.detect_quran_fast(text, asr_confidence)
            hadith: list[ReferenceMatch] = []
            remaining = overall_deadline - monotonic()
            if remaining > 0.01:
                with self._hadith_fast_lock:
                    previous = self._hadith_fast_future
                    if previous is not None and previous.done():
                        try:
                            previous.result()
                        except Exception:
                            pass
                        previous = None
                        self._hadith_fast_future = None
                    hadith_future = None
                    if previous is None:

                        def bounded_hadith():
                            worker_previous = getattr(
                                self._deadline_state,
                                "value",
                                None,
                            )
                            self._deadline_state.value = overall_deadline
                            try:
                                return self.detect_hadith_fast(
                                    text,
                                    asr_confidence,
                                    allow_internal_gap_recovery=(
                                        allow_internal_gap_recovery
                                    ),
                                    internal_gap_after_token=(internal_gap_after_token),
                                )
                            finally:
                                self._deadline_state.value = worker_previous

                        self._hadith_fast_future = self._hadith_fast_executor.submit(
                            bounded_hadith
                        )
                        hadith_future = self._hadith_fast_future
                if hadith_future is not None:
                    try:
                        hadith = hadith_future.result(
                            timeout=max(0.001, remaining - 0.005)
                        )
                    except FutureTimeout:
                        # The single worker remains occupied until SQLite
                        # returns. Later live lookups skip it instead of
                        # accumulating behind stale alternate discovery.
                        hadith = []
                    except Exception:
                        hadith = []
            verified_quran_spans = [
                (item.start_char, item.end_char)
                for item in quran
                if item.status == "verified"
                and item.start_char is not None
                and item.end_char is not None
            ]
            hadith = [
                item
                for item in hadith
                if not any(
                    item.start_char is not None
                    and item.end_char is not None
                    and item.start_char < end
                    and item.end_char > start
                    for start, end in verified_quran_spans
                )
            ]
            return sorted(
                [*quran, *hadith],
                key=lambda item: (
                    item.status == "verified",
                    item.kind == "quran",
                    item.confidence,
                ),
                reverse=True,
            )[:24]
        finally:
            self._deadline_state.value = previous_deadline

    def completed_quran_prefix_split(
        self,
        text: str,
        *,
        max_suffix_tokens: int = 8,
        budget_seconds: float = 0.12,
    ) -> tuple[str, str, str] | None:
        """Split a completed ayah from a short following continuation.

        Acoustic finals can contain the end of one ayah and the first words
        of the next. `has_complete_quran_ending` cannot recognize that case
        because the full string no longer ends at the ayah boundary. Reuse the
        in-memory Quran alignment and require almost complete canonical
        coverage before making a semantic split.
        """

        previous_deadline = getattr(self._deadline_state, "value", None)
        local_deadline = monotonic() + max(0.03, budget_seconds)
        self._deadline_state.value = (
            min(previous_deadline, local_deadline)
            if previous_deadline is not None
            else local_deadline
        )
        try:
            candidates = self.detect_quran_fast(text, 0.94)
        finally:
            self._deadline_state.value = previous_deadline
        viable: list[tuple[int, float, ReferenceMatch]] = []
        basmala = normalize_arabic("بسم الله الرحمن الرحيم") + " "
        for candidate in candidates:
            if candidate.end_char is None or not candidate.detected_text:
                continue
            suffix = text[candidate.end_char :].strip()
            suffix_count = len(normalize_arabic(suffix).split())
            if suffix_count < 1 or suffix_count > max_suffix_tokens:
                continue
            canonical = normalize_arabic(
                candidate.canonical_arabic_text or candidate.excerpt
            ).removeprefix(basmala)
            detected = normalize_arabic(candidate.detected_text)
            canonical_count = len(canonical.split())
            detected_count = len(detected.split())
            similarity, _overlap = best_window_similarity(
                detected,
                canonical,
            )
            coverage = detected_count / max(1, canonical_count)
            if (
                detected_count >= 6
                and coverage >= 0.86
                and similarity >= 0.95
                and candidate.confidence >= 0.94
            ):
                viable.append(
                    (
                        candidate.end_char,
                        coverage + candidate.confidence,
                        candidate,
                    )
                )
        if not viable:
            return None
        end_char, _score, selected = max(
            viable,
            key=lambda item: (item[0], item[1]),
        )
        prefix = text[:end_char].strip()
        suffix = text[end_char:].strip()
        if not prefix or not suffix:
            return None
        return prefix, suffix, selected.reference

    def has_complete_quran_ending(self, text: str) -> bool:
        """Return whether stable speech ends with one complete pinned ayah.

        This is a boundary hint, not a public reference decision. It uses only
        the resident token/shingle indexes and never hydrates translations or
        scans the corpus, so it is safe to evaluate when a pause begins.
        """

        tokens = normalize_arabic(text).split()
        if len(tokens) < 3:
            return False
        votes: Counter[str] = Counter()
        start = max(0, len(tokens) - 80)
        for index in range(start, len(tokens) - 3):
            for ayah_key in self._quran_shingle_postings.get(
                tuple(tokens[index : index + 4]), []
            ):
                votes[ayah_key] += 4.0
        for token in set(tokens[-40:]):
            postings = self._quran_token_postings.get(token, [])
            if not postings or len(postings) > 100:
                continue
            for ayah_key in postings:
                votes[ayah_key] += 1.0 / max(1, len(postings))
        for ayah_key, _score in votes.most_common(8):
            ayah = self._quran_by_key.get(ayah_key)
            if ayah is None:
                continue
            canonical = ayah.text_normalized.removeprefix(
                normalize_arabic("بسم الله الرحمن الرحيم") + " "
            )
            canonical_tokens = canonical.split()
            if (
                len(canonical_tokens) >= 3
                and tokens[-len(canonical_tokens) :] == canonical_tokens
            ):
                return True
        return False

    def has_likely_quran_continuation(self, text: str) -> bool:
        """Return whether stable speech ends inside, rather than after, an ayah.

        This is deliberately only an endpointing hint. It uses the resident
        shingle index, requires a meaningful multi-token suffix, and never
        creates a public citation or changes the transcript.
        """

        tokens = normalize_arabic(text).split()
        # Four exact normalized tokens correspond to one resident Quran
        # shingle. That is enough for a private endpointing hint when the
        # shingle resolves inside an ayah; public styling/citation thresholds
        # remain much stricter and are unchanged.
        if len(tokens) < 4:
            return False
        votes: Counter[str] = Counter()
        start = max(0, len(tokens) - 64)
        for index in range(start, len(tokens) - 3):
            for ayah_key in self._quran_shingle_postings.get(
                tuple(tokens[index : index + 4]), []
            ):
                votes[ayah_key] += 4.0
        if not votes:
            return False
        for ayah_key, _score in votes.most_common(8):
            ayah = self._quran_by_key.get(ayah_key)
            if ayah is None:
                continue
            canonical = ayah.text_normalized.removeprefix(
                normalize_arabic("بسم الله الرحمن الرحيم") + " "
            ).split()
            maximum = min(48, len(tokens), len(canonical) - 1)
            for length in range(maximum, 3, -1):
                suffix = tokens[-length:]
                for offset in range(0, len(canonical) - length + 1):
                    if canonical[offset : offset + length] != suffix:
                        continue
                    if offset + length < len(canonical):
                        return True
                    break
        return False

    @staticmethod
    def _reference_source_priority(
        item: ReferenceMatch,
    ) -> tuple[bool, bool, bool, bool, float]:
        return (
            bool(item.translations),
            item.source_name.startswith("HadeethEnc reviewed"),
            is_reviewed_hadith_source(item.source_name) or item.source_name == "Tanzil",
            item.status == "verified",
            item.confidence,
        )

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
            data=urlencode(
                {"grant_type": "client_credentials", "scope": "content"}
            ).encode(),
            headers={
                "Authorization": f"Basic {auth}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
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

    def _search_quran_foundation(
        self, text: str, asr_confidence: float = 0.94
    ) -> list[ReferenceMatch]:
        client_id = os.getenv("QF_CLIENT_ID")
        if not client_id or not os.getenv("QF_CLIENT_SECRET"):
            return []
        query = " ".join(normalize_arabic(text).split()[:14])
        if len(query.split()) < 3:
            return []
        try:
            url = f"{self._quran_api_url()}/content/api/v4/search?{urlencode({'q': query, 'size': 3, 'page': 1, 'language': 'ar'})}"
            request = Request(
                url,
                headers={
                    "x-auth-token": self._quran_access_token(),
                    "x-client-id": client_id,
                },
            )
            with urlopen(request, timeout=10) as response:
                results = json.load(response).get("search", {}).get("results", [])
            matches = []
            for result in results:
                score = self.score(text, result["text"], "quran", asr_confidence)
                if score >= 0.75:
                    matches.append(
                        ReferenceMatch(
                            kind="quran",
                            title="Quran Foundation",
                            reference=result["verse_key"],
                            confidence=score,
                            excerpt=result["text"],
                            status=self._confidence_status("quran", score),
                            source_name="Quran Foundation",
                            canonical_arabic_text=result["text"],
                            normalized_query=normalize_arabic(text),
                        )
                    )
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
                    kind="hadith",
                    title=item.get("collection", "External Hadith search"),
                    reference=str(item.get("reference", "Search match")),
                    confidence=float(item.get("confidence", 0.8)),
                    excerpt=item.get("arabic", text),
                    status=self._confidence_status(
                        "hadith", float(item.get("confidence", 0.8))
                    ),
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
            raise RuntimeError(
                "No local Gemma model is installed or Ollama is not running"
            )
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
        return {
            "available": True,
            "model": self.model_name,
            "loaded": self.model is not None,
        }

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
                )
                if language == "ar"
                else None,
                word_timestamps=True,
                hallucination_silence_threshold=1.0,
            )
            items = list(segments)
        text = " ".join(
            item.text.strip() for item in items if item.text.strip()
        ).strip()
        confidence = 0.0
        if items:
            confidence = sum(
                max(0.0, min(1.0, 1.0 + item.avg_logprob)) for item in items
            ) / len(items)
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
