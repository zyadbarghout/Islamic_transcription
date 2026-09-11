from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


TranslationProviderName = Literal[
    "auto",
    "local",
    "microsoft",
    "google",
    "deepl",
    "libretranslate",
    "smartcat",
    "nllb",
    "hunyuan",
    "gemma",
]
TranscriptionProviderName = Literal[
    "auto",
    "huggingface",
    "cohere",
    "speechmatics",
    "whisper",
    "gemma",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Status(StrEnum):
    DRAFT = "draft"
    REVIEWED = "reviewed"
    PUBLISHED = "published"
    REJECTED = "rejected"


class LectureCreate(BaseModel):
    title: str = Field(min_length=2, max_length=160)
    speaker: str = Field(min_length=2, max_length=120)
    languages: list[str] = Field(default=["en", "de"])
    source_language: str = "ar"
    source_dialect: str | None = None
    moderator_enabled: bool = True
    reference_auto_accept_threshold: float = Field(default=0.80, ge=0.50, le=1.0)
    auto_segmentation_pause_seconds: float = Field(default=0.8, ge=0.3, le=3.0)
    whisper_model: str = "large-v3"
    transcription_provider: TranscriptionProviderName = "whisper"
    transcript_correction_provider: Literal["none", "gemma"] = "none"
    translation_provider: TranslationProviderName = "local"
    privacy_mode: bool = False


class LectureUpdate(BaseModel):
    source_language: str | None = None
    source_dialect: str | None = None
    languages: list[str] | None = None
    moderator_enabled: bool | None = None
    reference_auto_accept_threshold: float | None = Field(default=None, ge=0.50, le=1.0)
    auto_segmentation_pause_seconds: float | None = Field(default=None, ge=0.3, le=3.0)
    whisper_model: str | None = None
    transcription_provider: TranscriptionProviderName | None = None
    transcript_correction_provider: Literal["none", "gemma"] | None = None
    translation_provider: TranslationProviderName | None = None
    privacy_mode: bool | None = None


class Lecture(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    title: str
    speaker: str
    languages: list[str]
    source_language: str = "ar"
    source_dialect: str | None = None
    moderator_enabled: bool = True
    reference_auto_accept_threshold: float = Field(default=0.80, ge=0.50, le=1.0)
    auto_segmentation_pause_seconds: float = Field(default=0.8, ge=0.3, le=3.0)
    whisper_model: str = "large-v3"
    transcription_provider: TranscriptionProviderName = "whisper"
    transcript_correction_provider: Literal["none", "gemma"] = "none"
    translation_provider: TranslationProviderName = "local"
    privacy_mode: bool = False
    status: str = "live"
    start_time: datetime = Field(default_factory=utc_now)
    end_time: datetime | None = None


class Translation(BaseModel):
    language: str
    text: str
    provider: str = "local"
    used_placeholders: bool = False
    edited: bool = False
    retranslated: bool = False
    approved: bool = False


class ReferenceMatch(BaseModel):
    kind: str
    title: str
    reference: str
    confidence: float
    excerpt: str
    status: Literal[
        "verified", "probable", "admin_approved", "auto_applied", "rejected"
    ] = "verified"
    source_name: str = "local_corpus"
    source_url: str | None = None
    canonical_arabic_text: str | None = None
    canonical_arabic_title: str | None = None
    normalized_query: str | None = None
    translations: dict[str, str] = Field(default_factory=dict)
    translation_sources: dict[str, str] = Field(default_factory=dict)
    translation_excerpts: dict[str, str] = Field(default_factory=dict)
    translation_excerpt_sources: dict[str, str] = Field(default_factory=dict)
    translation_titles: dict[str, str] = Field(default_factory=dict)
    canonical_translation_excerpts: dict[str, str] = Field(default_factory=dict)
    detected_text: str | None = None
    start_char: int | None = None
    end_char: int | None = None
    suggestion_accepted: bool = False
    alternate_references: list[str] = Field(default_factory=list)
    source_attribution: str | None = None
    corpus_version: str | None = None
    translation_excerpt_confidence: float | None = Field(default=None, ge=0, le=1)
    clause_alignments: list[dict[str, Any]] = Field(default_factory=list)
    # A decoder can omit a short run while continuing to decode exact words
    # on both sides.  The live matcher records this separately from ordinary
    # fuzzy matching so canonical recovery remains narrow and auditable.
    canonical_gap_recovery: bool = False
    canonical_gap_token_count: int = Field(default=0, ge=0)
    canonical_gap_replacement_text: str | None = None


class SegmentCreate(BaseModel):
    arabic_text: str = Field(min_length=1)
    raw_text: str | None = None
    llm_corrected_text: str | None = None
    admin_corrected_text: str | None = None
    language: str | None = None
    speaker_id: str | None = None
    asr_model: str | None = None
    correction_model: str | None = None
    confidence: float = Field(default=0.94, ge=0, le=1)
    start_seconds: float = Field(default=0, ge=0)
    end_seconds: float = Field(default=0, ge=0)


class SegmentUpdate(BaseModel):
    arabic_text: str | None = None
    admin_corrected_text: str | None = None
    status: Status | None = None


class ReferenceCreate(BaseModel):
    kind: Literal["quran", "hadith"]
    excerpt: str = Field(min_length=1)


class ReferenceApply(BaseModel):
    kind: Literal["quran", "hadith"]
    reference: str
    publish: bool = False


class TranslationUpdate(BaseModel):
    text: str
    approved: bool = False


class RetranslateRequest(BaseModel):
    language: str
    provider: TranslationProviderName = "auto"


class Segment(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    lecture_id: UUID
    arabic_text: str
    raw_text: str | None = None
    llm_corrected_text: str | None = None
    admin_corrected_text: str | None = None
    normalized_text: str | None = None
    language: str = "ar"
    speaker_id: str | None = None
    asr_model: str | None = None
    correction_model: str | None = None
    confidence: float
    start_seconds: float = 0
    end_seconds: float = 0
    status: Status = Status.DRAFT
    created_at: datetime = Field(default_factory=utc_now)
    translations: list[Translation] = Field(default_factory=list)
    references: list[ReferenceMatch] = Field(default_factory=list)


class Event(BaseModel):
    type: str
    lecture_id: UUID
    payload: dict
    timestamp: datetime = Field(default_factory=utc_now)
