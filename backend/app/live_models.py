from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


LiveMode = Literal["local_only", "cloud_allowed"]
AsrEngine = Literal[
    "adaptive",
    "nemotron",
    "whisper_cpu",
    "whisperkit",
    "cohere_arabic",
    "speechmatics",
]
TranslationEngine = Literal[
    "local",
    "auto",
    "deepl",
    "microsoft",
    "google",
    "libretranslate",
    "smartcat",
]


# The one tested default (docs/evaluation.md). Anything else is chosen per
# session under Advanced in the studio.
DEFAULT_ASR_ENGINE: "AsrEngine" = "adaptive"
# DeepL (with previous-caption context) when a key is configured, otherwise the
# local Hy-MT model. "auto" only reaches the cloud when the mode allows it.
DEFAULT_TRANSLATION_ENGINE: "TranslationEngine" = "auto"
DEFAULT_MODE: "LiveMode" = "cloud_allowed"


def default_asr_engine() -> AsrEngine:
    return "whisper_cpu" if os.getenv("BAYAN_CPU_WHISPER_PATH") else DEFAULT_ASR_ENGINE


def default_translation_engine() -> TranslationEngine:
    return DEFAULT_TRANSLATION_ENGINE
InputProfile = Literal["line", "microphone"]
ReviewPolicy = Literal["fast_safe_auto", "review_all"]
TargetLocale = Literal["en", "de"]
SuggestionField = Literal[
    "arabic",
    "translation",
    "translation_en",
    "translation_de",
]
SessionStatus = Literal["preflight", "live", "ending", "ended"]
SegmentStage = Literal[
    "assembling",
    "final",
    "translating",
    "auto_pending",
    "queued",
    "review_required",
    "published",
    "failed",
]
BundleStatus = Literal[
    "preparing",
    "review_window",
    "held",
    "published",
    "failed",
]
ReferenceResolution = Literal["auto_verified", "ambiguous", "rejected"]
SemanticBoundaryKind = Literal["natural", "soft", "emergency"]
TranscriptVerificationStatus = Literal[
    "pending",
    "confirmed",
    "replaced",
    "timed_out",
    "review_required",
]
SourceStatus = Literal["provisional", "ready"]
CaptionDelivery = Literal["early", "verified"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


SpeechVoice = Literal["speaker", "neutral"]


class LiveSessionCreate(BaseModel):
    title: str = Field(min_length=2, max_length=160)
    speaker: str = Field(min_length=2, max_length=120)
    mode: LiveMode = DEFAULT_MODE
    asr_engine: AsrEngine = Field(default_factory=default_asr_engine)
    translation_engine: TranslationEngine = Field(default_factory=default_translation_engine)
    source_locale: str = Field(default="ar-SA", min_length=2, max_length=16)
    # target_locale remains for v2 clients created before multi-language output.
    target_locale: TargetLocale = "en"
    target_locales: list[TargetLocale] = Field(default_factory=list, max_length=2)
    input_profile: InputProfile = "line"
    review_policy: ReviewPolicy = "fast_safe_auto"
    auto_publish_delay_seconds: float = Field(default=0, ge=0, le=60)
    # Derived from the engine unless set explicitly: Verified transcription
    # waits for its check; engines without a check show captions at once.
    caption_delivery: CaptionDelivery | None = None
    phrase_hints: list[str] = Field(default_factory=list, max_length=100)
    # Spoken translation is off unless chosen: the published captions of
    # these locales are read aloud by the local TTS voice.
    spoken_locales: list[TargetLocale] = Field(default_factory=list, max_length=2)
    # "speaker": speech learns the voice of whoever is speaking in this
    # session's audio (video or microphone), but only once voice_consent is
    # confirmed; until then, and for "neutral", the built-in neutral voice.
    speech_voice: SpeechVoice = "speaker"
    voice_consent: bool = False

    @model_validator(mode="after")
    def normalize_target_locales(self):
        if self.asr_engine == "whisper_cpu":
            if "review_policy" not in self.model_fields_set:
                self.review_policy = "review_all"
            if ("translation_engine" not in self.model_fields_set
                    and self.mode == "cloud_allowed" and os.getenv("DEEPL_API_KEY")):
                self.translation_engine = "deepl"
        if self.caption_delivery is None:
            self.caption_delivery = "verified" if self.asr_engine == "adaptive" else "early"
        targets = self.target_locales or [self.target_locale]
        self.target_locales = list(dict.fromkeys(targets))
        self.target_locale = self.target_locales[0]
        self.spoken_locales = list(dict.fromkeys(self.spoken_locales))
        if any(locale not in self.target_locales for locale in self.spoken_locales):
            raise ValueError("Spoken languages must be caption languages")
        return self

    @field_validator("phrase_hints")
    @classmethod
    def clean_phrase_hints(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for value in values:
            normalized = " ".join(value.split())
            if normalized and normalized not in cleaned:
                cleaned.append(normalized[:120])
        return cleaned


class LiveSession(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    title: str
    speaker: str
    mode: LiveMode
    asr_engine: AsrEngine = "nemotron"
    translation_engine: TranslationEngine = "local"
    source_locale: str
    target_locale: TargetLocale = "en"
    target_locales: list[TargetLocale] = Field(default_factory=lambda: ["en"])
    input_profile: InputProfile
    review_policy: ReviewPolicy
    auto_publish_delay_seconds: float = Field(default=5, ge=0, le=60)
    caption_delivery: CaptionDelivery = "early"
    output_paused: bool = False
    output_token_version: int = 0
    # Last accepted absolute 16 kHz sample. This contains no audio and lets a
    # reconnect/restart preserve one monotonic media timeline.
    audio_sample_cursor: int = Field(default=0, ge=0)
    phrase_hints: list[str] = Field(default_factory=list)
    spoken_locales: list[TargetLocale] = Field(default_factory=list)
    speech_voice: SpeechVoice = "speaker"
    voice_consent: bool = False
    status: SessionStatus = "preflight"
    selected_asr: str = "unavailable"
    selected_translation: str = "unavailable"
    created_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    ended_at: datetime | None = None
    audience_token: str | None = None


class LiveReference(BaseModel):
    id: str = ""
    kind: Literal["quran", "hadith"]
    reference: str
    title: str
    confidence: float = Field(ge=0, le=1)
    status: str
    source_name: str
    source_url: str | None = None
    verification_url: str | None = None
    detected_text: str | None = None
    canonical_arabic_text: str | None = None
    canonical_replacement_text: str | None = None
    canonical_english_text: str | None = None
    canonical_translations: dict[TargetLocale, str] = Field(default_factory=dict)
    canonical_translation_replacements: dict[TargetLocale, str] = Field(
        default_factory=dict
    )
    canonical_translation_sources: dict[TargetLocale, str] = Field(default_factory=dict)
    start_char: int | None = None
    end_char: int | None = None
    exact: bool = False
    accepted: bool = False
    # A strict partial match may be safe to identify publicly without being
    # safe to replace with an entire canonical Arabic/translation excerpt.
    display_verified: bool = False
    decision: ReferenceResolution = "ambiguous"
    alternate_references: list[str] = Field(default_factory=list)
    corpus_version: str | None = None
    source_attribution: str | None = None
    translation_excerpt_confidence: float | None = Field(default=None, ge=0, le=1)
    canonical_gap_recovery: bool = False
    canonical_gap_token_count: int = Field(default=0, ge=0)


class CaptionTextRun(BaseModel):
    kind: Literal["speech", "quran", "hadith"] = "speech"
    text: str
    reference_id: str | None = None


class AsrCandidate(BaseModel):
    provider: str
    text: str
    latency_ms: int | None = None
    selected: bool = False


class StableAsrToken(BaseModel):
    """Transient timestamped token emitted by the native streaming decoder."""

    text: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    stable: bool = True
    posterior: float | None = Field(default=None, ge=0, le=1)


class CheckpointVerificationRecord(BaseModel):
    """Content-free audit trail for one transient acoustic verification."""

    checkpoint_id: str
    utterance_id: str | None = None
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    status: TranscriptVerificationStatus
    attempts: int = Field(default=1, ge=1)
    audio_complete: bool | None = None
    decoded_windows: int = Field(default=0, ge=0)
    retried_windows: int = Field(default=0, ge=0)
    queue_wait_ms: int | None = Field(default=None, ge=0)
    decode_ms: int | None = Field(default=None, ge=0)


class LiveDraft(BaseModel):
    """Persisted, text-only owner of speech not yet committed to a caption.

    Acoustic checkpoints and active streaming hypotheses remain separate so a
    growing partial can be revised without rewriting a completed caption.
    Audio is intentionally absent and remains owned by the transient pipeline.
    """

    id: UUID = Field(default_factory=uuid4)
    session_id: UUID
    revision: int = Field(default=1, ge=1)
    token_cursor: int = Field(default=0, ge=0)
    finalized_text: str = ""
    active_utterances: dict[str, str] = Field(default_factory=dict)
    active_revisions: dict[str, int] = Field(default_factory=dict)
    committed_prefixes: dict[str, str] = Field(default_factory=dict)
    stable_tokens: list[StableAsrToken] = Field(default_factory=list)
    asr_provider: str = "nemotron"
    checkpoint_verification: TranscriptVerificationStatus | None = None
    checkpoint_count: int = 0
    checkpoint_verifications: list[CheckpointVerificationRecord] = Field(
        default_factory=list
    )
    asr_candidates: list[AsrCandidate] = Field(default_factory=list)
    asr_uncertainty_reasons: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)
    start_seconds: float = Field(default=0, ge=0)
    end_seconds: float = Field(default=0, ge=0)
    asr_latency_ms: int | None = None
    stage_timings_ms: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @property
    def display_text(self) -> str:
        parts = [self.finalized_text, *self.active_utterances.values()]
        return " ".join(
            " ".join(part.split()) for part in parts if part.strip()
        ).strip()


class TranslationWarning(BaseModel):
    """A reviewable semantic concern attached to a usable model draft."""

    code: Literal[
        "missing_name",
        "missing_number",
        "missing_role",
        "missing_negation",
    ]
    message: str
    source_text: str | None = None
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)


class LiveSegment(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    session_id: UUID
    revision: int = 1
    # Permanent speech order assigned when a live-draft prefix is committed.
    # Legacy rows are backfilled additively by the store migration.
    semantic_sequence: int | None = Field(default=None, ge=1)
    # `processing_generation` identifies the exact source/model input bundle.
    # A late worker may commit only while this value is unchanged.
    processing_generation: int = Field(default=1, ge=1)
    ready_generation: int | None = Field(default=None, ge=1)
    stage: SegmentStage = "final"
    bundle_status: BundleStatus = "preparing"
    arabic_text: str
    # translation and translation_provider remain English compatibility fields.
    translation: str | None = None
    translations: dict[TargetLocale, str] = Field(default_factory=dict)
    asr_provider: str
    translation_provider: str | None = None
    translation_providers: dict[TargetLocale, str] = Field(default_factory=dict)
    translation_errors: dict[TargetLocale, str] = Field(default_factory=dict)
    translation_drafts: dict[TargetLocale, str] = Field(default_factory=dict)
    translation_warnings: dict[TargetLocale, list[TranslationWarning]] = Field(
        default_factory=dict
    )
    asr_candidates: list[AsrCandidate] = Field(default_factory=list)
    asr_uncertainty_reasons: list[str] = Field(default_factory=list)
    verification_status: TranscriptVerificationStatus = "pending"
    verification_provider: str | None = None
    source_status: SourceStatus = "provisional"
    source_ready_at: datetime | None = None
    boundary_reason: str | None = None
    boundary_confidence: float | None = Field(default=None, ge=0, le=1)
    boundary_kind: SemanticBoundaryKind | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    start_seconds: float = Field(default=0, ge=0)
    end_seconds: float = Field(default=0, ge=0)
    references: list[LiveReference] = Field(default_factory=list)
    review_reasons: list[str] = Field(default_factory=list)
    published: bool = False
    auto_publish_at: datetime | None = None
    review_deadline_at: datetime | None = None
    text_runs: list[CaptionTextRun] = Field(default_factory=list)
    translation_runs: dict[TargetLocale, list[CaptionTextRun]] = Field(
        default_factory=dict
    )
    stage_timings_ms: dict[str, int] = Field(default_factory=dict)
    endpoint_latency_ms: int | None = None
    asr_latency_ms: int | None = None
    translation_latency_ms: int | None = None
    translation_latencies_ms: dict[TargetLocale, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def sync_english_compatibility_fields(self):
        translations = dict(self.translations)
        providers = dict(self.translation_providers)
        latencies = dict(self.translation_latencies_ms)
        if self.translation and "en" not in translations:
            translations["en"] = self.translation
        if translations.get("en"):
            self.translation = translations["en"]
        if self.translation_provider and "en" not in providers:
            providers["en"] = self.translation_provider
        if providers.get("en"):
            self.translation_provider = providers["en"]
        if self.translation_latency_ms is not None and "en" not in latencies:
            latencies["en"] = self.translation_latency_ms
        if latencies.get("en") is not None:
            self.translation_latency_ms = latencies["en"]
        self.translations = translations
        self.translation_providers = providers
        self.translation_latencies_ms = latencies
        if self.review_deadline_at is None and self.auto_publish_at is not None:
            self.review_deadline_at = self.auto_publish_at
        if self.auto_publish_at is None and self.review_deadline_at is not None:
            self.auto_publish_at = self.review_deadline_at
        if self.bundle_status == "preparing":
            if self.published or self.stage == "published":
                self.bundle_status = "published"
            elif self.stage in {"auto_pending", "queued"}:
                self.bundle_status = "review_window"
            elif self.stage in {"review_required", "failed"}:
                self.bundle_status = "held"
        if self.ready_generation is None and (
            self.stage in {"auto_pending", "queued", "published"}
            or (
                self.stage == "review_required"
                and bool(self.translations or self.translation_drafts)
            )
        ):
            # Compatibility for pre-generation rows and explicit moderator
            # fixtures that already represent a fully processed bundle.
            self.ready_generation = self.processing_generation
        if not self.text_runs and self.arabic_text:
            self.text_runs = [CaptionTextRun(text=self.arabic_text)]
        for locale, translation in self.translations.items():
            if translation and not self.translation_runs.get(locale):
                self.translation_runs[locale] = [CaptionTextRun(text=translation)]
        return self


class LiveSegmentPatch(BaseModel):
    expected_revision: int = Field(ge=1)
    arabic_text: str | None = Field(default=None, min_length=1)
    translation: str | None = Field(default=None, min_length=1)
    translations: dict[TargetLocale, str] | None = None

    @field_validator("translations")
    @classmethod
    def clean_translations(
        cls, values: dict[TargetLocale, str] | None
    ) -> dict[TargetLocale, str] | None:
        if values is None:
            return None
        cleaned = {
            locale: text.strip()
            for locale, text in values.items()
            if text and text.strip()
        }
        if not cleaned:
            raise ValueError("translations must contain at least one non-empty value")
        return cleaned


class SegmentSuggestionRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    field: SuggestionField
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)
    include_model: bool = False

    @model_validator(mode="after")
    def valid_range(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class TextSuggestion(BaseModel):
    replacement: str
    source: Literal[
        "venue_hint",
        "terminology",
        "reference_candidate",
        "asr_candidate",
        "quran_vocabulary",
        "local_context",
    ]
    reason: str


class SegmentSuggestionResponse(BaseModel):
    segment_id: UUID
    revision: int
    field: SuggestionField
    selected_text: str
    start_char: int
    end_char: int
    suggestions: list[TextSuggestion] = Field(default_factory=list)


class ReferenceDecision(BaseModel):
    expected_revision: int = Field(ge=1)
    kind: Literal["quran", "hadith"]
    reference: str
    action: Literal["accept_citation", "replace_with_canonical"] = "accept_citation"


class SegmentDiscardRequest(BaseModel):
    expected_revision: int = Field(ge=1)


class SegmentHoldRequest(BaseModel):
    expected_revision: int = Field(ge=1)


class SegmentAttentionRequest(BaseModel):
    active: bool


class SegmentEditingRequest(BaseModel):
    expected_revision: int = Field(ge=1)


class ReferenceSearchRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    kind: Literal["quran", "hadith"]
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)

    @model_validator(mode="after")
    def valid_range(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class ReferenceSearchResponse(BaseModel):
    segment: LiveSegment
    matches: list[LiveReference] = Field(default_factory=list)


class EngineHypothesis(BaseModel):
    text: str
    final: bool
    provider: str
    checkpoint_verification: TranscriptVerificationStatus | None = None
    checkpoint_id: str | None = None
    verification_audio_complete: bool | None = None
    # The verifier covered the audio but its words lack content the live text
    # had (possibly only live stutter). Usable only if it wins the comparison.
    verification_content_doubt: bool = False
    verification_decoded_windows: int = Field(default=0, ge=0)
    verification_retried_windows: int = Field(default=0, ge=0)
    verification_queue_wait_ms: int | None = Field(default=None, ge=0)
    verification_decode_ms: int | None = Field(default=None, ge=0)
    # Prefix that agreed across consecutive native streaming passes. It is safe
    # for semantic preassembly but remains replaceable until the utterance final.
    stable_text: str = ""
    utterance_id: str | None = None
    # Internal ordering fences. They are never presented as provider
    # confidence and let the edge reject callbacks from a replaced capture or
    # an older decoder snapshot.
    capture_generation: int = Field(default=0, ge=0)
    stream_revision: int = Field(default=0, ge=0)
    confidence: float | None = None
    start_seconds: float = 0
    end_seconds: float = 0
    asr_latency_ms: int | None = None
    first_token_ms: int | None = None
    first_stable_token_ms: int | None = None
    chunk_inference_ms: int | None = None
    endpoint_to_final_ms: int | None = None
    # These remain null when the native decoder cannot expose meaningful
    # posterior probabilities; they are never synthesized as confidence.
    token_posterior_mean: float | None = Field(default=None, ge=0, le=1)
    token_posterior_p20: float | None = Field(default=None, ge=0, le=1)
    token_posterior_min: float | None = Field(default=None, ge=0, le=1)
    # Portion of the acoustic interval covered by emitted token timestamps.
    # This is an internal risk signal, not a provider confidence value.
    audio_coverage_ratio: float | None = Field(default=None, ge=0, le=1)
    transcript_revision_rate: float | None = Field(default=None, ge=0)
    stable_tokens: list[StableAsrToken] = Field(default_factory=list)
    candidates: list[AsrCandidate] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    # Describes why the acoustic ASR chunk ended. A forced boundary is never
    # treated as a semantic caption boundary by the live pipeline.
    boundary_reason: Literal[
        "silence",
        "soft",
        "forced",
        "emergency",
        "close",
    ] | None = None
    boundary_pause_seconds: float | None = Field(default=None, ge=0)


class SegmentRevision(BaseModel):
    segment_id: UUID
    revision: int
    arabic_text: str
    translations: dict[TargetLocale, str] = Field(default_factory=dict)
    occurred_at: datetime


class SegmentRestoreRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    source_revision: int = Field(ge=1)


class SessionPublicationPatch(BaseModel):
    auto_publish_delay_seconds: float | None = Field(default=None, ge=0, le=60)
    # Mute or unmute spoken translation per language during the session.
    spoken_locales: list[TargetLocale] | None = Field(default=None, max_length=2)

    @model_validator(mode="after")
    def require_a_change(self):
        if self.auto_publish_delay_seconds is None and self.spoken_locales is None:
            raise ValueError("Nothing to change")
        return self


class TranslationRetryRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    locales: list[TargetLocale] = Field(default_factory=list, max_length=2)


class TranslationCancelRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    locales: list[TargetLocale] = Field(min_length=1, max_length=2)


class LiveEvent(BaseModel):
    type: str
    session_id: UUID
    seq: int
    segment_id: UUID | None = None
    revision: int | None = None
    occurred_at: datetime
    payload: dict[str, Any] = Field(default_factory=dict)


class Readiness(BaseModel):
    ready: bool
    local_asr: dict[str, Any]
    nemotron_asr: dict[str, Any] = Field(default_factory=dict)
    cohere_asr: dict[str, Any]
    asr_engines: dict[str, dict[str, Any]] = Field(default_factory=dict)
    local_translation: dict[str, Any]
    translation_engines: dict[str, dict[str, Any]] = Field(default_factory=dict)
    references: dict[str, Any]
    relay: dict[str, Any]
    tts: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)
