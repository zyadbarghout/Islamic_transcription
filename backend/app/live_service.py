from __future__ import annotations

import asyncio
import inspect
import ipaddress
import os
import re
import socket
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, UUID, uuid5

from fastapi.concurrency import run_in_threadpool

from .asr_selection import AsrSelectionPolicy
from .live_broker import LiveEventBroker
from .live_models import (
    AsrCandidate,
    CaptionTextRun,
    EngineHypothesis,
    LiveReference,
    LiveSegment,
    LiveSession,
    LiveSessionCreate,
    StableAsrToken,
    TargetLocale,
)
from .live_providers import (
    CohereArabicClient,
    LocalNemotronClient,
    LocalWhisperKitClient,
    SpeechProviderFactory,
    SpeechSessionCallbacks,
    SileroVad,
    TranslationBatchResult,
    TranslationProviderSet,
    is_non_speech_transcript,
)
from .live_store import LiveStore, RevisionConflict
from .live_suggestions import ReviewSuggestionService
from .semantic_boundaries import (
    SemanticBoundaryDecision,
    TokenBoundaryReconciliation,
    boundary_tokens,
    looks_incomplete,
    score_boundary,
    starts_new_discourse,
    reconcile_token_boundary,
    right_context_continues,
    right_context_confirms_boundary,
    typical_pause_seconds,
)
from .services import normalize_arabic, references


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _PauseCandidate:
    start_seconds: float
    end_seconds: float
    duration_seconds: float


_SEMANTIC_TRAILING_WORDS = {
    "أن",
    "إن",
    "إلى",
    "ثم",
    "حتى",
    "عن",
    "على",
    "عند",
    "في",
    "قال",
    "قالت",
    "كان",
    "كانت",
    "كما",
    "كي",
    "لأن",
    "لكن",
    "ما",
    "متى",
    "من",
    "و",
    "ولا",
    "يا",
}
_SEMANTIC_TRAILING_PHRASES = (
    "أخرج الإمام",
    "أخرج الحافظ",
    "أخرج الشيخ",
    "أخبرنا الإمام",
    "حدثنا الإمام",
    "رحمه الله",
    "رضي الله",
    "قال الإمام",
    "قال النبي",
    "قال رسول",
    "من حديث",
    "عن أبي",
    "عن ابن",
)
_SEMANTIC_TITLES = {
    "الإمام",
    "الحافظ",
    "الشيخ",
    "النبي",
    "الصحابي",
    "العلامة",
}
_NORMALIZED_SEMANTIC_TRAILING_WORDS = {
    normalize_arabic(value) for value in _SEMANTIC_TRAILING_WORDS
}
_NORMALIZED_SEMANTIC_TRAILING_PHRASES = tuple(
    normalize_arabic(value) for value in _SEMANTIC_TRAILING_PHRASES
)
_NORMALIZED_SEMANTIC_TITLES = {normalize_arabic(value) for value in _SEMANTIC_TITLES}


def semantic_unit_looks_incomplete(text: str) -> bool:
    """Compatibility wrapper for the content-driven Arabic boundary model."""

    return looks_incomplete(text)


def join_semantic_arabic(left: str, right: str) -> str:
    """Join ordered ASR chunks while reconciling the handoff overlap.

    Native managers deliberately decode the same short audio tail.  Besides
    exact repeated words, the first manager can expose only a prefix of the
    word that the second manager completes (``وأست`` -> ``وأستعينه``).  Repair
    that revision before it can become semantic-caption content.
    """

    left_words = left.strip().split()
    right_words = right.strip().split()
    if not left_words:
        return " ".join(right_words)
    if not right_words:
        return " ".join(left_words)
    maximum = min(8, len(left_words), len(right_words))
    # Prefer the longest overlap whose final token is a completed revision of
    # the first manager's suffix.  A one-character extension is accepted only
    # when an earlier token also anchors the overlap (``أشهد أن``/``أشهد أنه``)
    # or for the small set of observed sacred-name stems.  This avoids turning
    # unrelated words such as ``قال``/``قالت`` into a silent replacement.
    for size in range(maximum, 0, -1):
        left_tokens = [normalize_arabic(word) for word in left_words[-size:]]
        right_tokens = [normalize_arabic(word) for word in right_words[:size]]
        if not all(left_tokens) or not all(right_tokens):
            continue
        anchored = left_tokens[:-1] == right_tokens[:-1]
        fragment = left_tokens[-1]
        completed = right_tokens[-1]
        extension = len(completed) - len(fragment)
        known_short_fragment = fragment in {"الل", "محم", "الارحا", "والارحا"}
        if (
            anchored
            and completed.startswith(fragment)
            and extension > 0
            and (
                len(fragment) >= 3 and extension >= 2
                or size >= 2
                or known_short_fragment
                or len(fragment) == 1
            )
        ):
            left_words[-1] = right_words[size - 1]
            right_words = right_words[size:]
            if not right_words:
                return " ".join(left_words)
            break

    maximum = min(8, len(left_words), len(right_words))
    overlap = 0
    # A single repeated word may be genuine rhetoric at a breath boundary
    # (for example الله ... الله or ومن ... ومن). Dropping it is silent data
    # loss. Require at least two agreeing words before treating text as audio
    # overlap; an occasional one-word duplicate is safer and reviewable.
    for size in range(maximum, 1, -1):
        left_tokens = [normalize_arabic(word) for word in left_words[-size:]]
        right_tokens = [normalize_arabic(word) for word in right_words[:size]]
        differences = [
            index
            for index, (left_token, right_token) in enumerate(
                zip(left_tokens, right_tokens, strict=True)
            )
            if left_token != right_token
        ]
        fuzzy_handoff = bool(
            len(differences) == 1
            and any(
                left_token == right_token
                for left_token, right_token in zip(
                    left_tokens,
                    right_tokens,
                    strict=True,
                )
            )
            and len(left_tokens[differences[0]]) >= 4
            and len(left_tokens[differences[0]])
            == len(right_tokens[differences[0]])
            and SequenceMatcher(
                None,
                left_tokens[differences[0]],
                right_tokens[differences[0]],
                autojunk=False,
            ).ratio()
            >= 0.75
        )
        if all(left_tokens) and (
            left_tokens == right_tokens or fuzzy_handoff
        ):
            overlap = size
            break
    return " ".join(left_words + right_words[overlap:])


def asr_signal_timings(hypothesis: EngineHypothesis) -> dict[str, int]:
    """Serialize uncalibrated ASR risk signals without calling them confidence."""
    values = {
        "asr_token_posterior_mean_milli": hypothesis.token_posterior_mean,
        "asr_token_posterior_p20_milli": hypothesis.token_posterior_p20,
        "asr_token_posterior_min_milli": hypothesis.token_posterior_min,
        "asr_audio_coverage_milli": hypothesis.audio_coverage_ratio,
        "asr_revision_rate_milli": hypothesis.transcript_revision_rate,
        "asr_tail_token_posterior_milli": (
            hypothesis.stable_tokens[-1].posterior
            if hypothesis.stable_tokens
            else None
        ),
    }
    return {
        key: round(value * 1000)
        for key, value in values.items()
        if value is not None
    }


def merge_asr_signal_timings(
    existing: dict[str, int],
    incoming: dict[str, int],
) -> dict[str, int]:
    merged = dict(existing)
    for key, value in incoming.items():
        if key == "asr_tail_token_posterior_milli":
            # This signal describes the current visible tail, so a completed
            # continuation must replace rather than inherit an older weak tail.
            merged[key] = value
        elif key == "asr_revision_rate_milli":
            merged[key] = max(value, merged.get(key, value))
        else:
            # A semantic unit is only as reliable as its weakest acoustic part.
            merged[key] = min(value, merged.get(key, value))
    return merged


_ASR_GENERATED_CITATION = re.compile(
    r"[\[\(（]\s*[\u0600-\u06ff][\u0600-\u06ff\sـًٌٍَُِّْٰٕٔ]*" r"\s*[:：]\s*[\d٠-٩]+\s*[\]\)）]"
)


def sanitize_asr_transcript(text: str) -> str:
    """Remove formatting/citations that cannot be present in spoken audio."""

    cleaned = _ASR_GENERATED_CITATION.sub(" ", text)
    cleaned = cleaned.replace("﴿", " ").replace("﴾", " ")
    return " ".join(cleaned.split())


def verifier_repetition_hallucination(text: str) -> bool:
    """Reject obvious specialist decoder loops without rejecting rhetoric."""

    tokens = normalize_arabic(text).split()
    if len(tokens) < 12:
        return False
    # Cohere occasionally emits the same two- or three-word decoder phrase
    # until its token limit. Four occurrences in a short live unit cannot be a
    # useful correction, while ordinary sermon repetition remains unaffected.
    for size in (3, 2):
        counts: dict[tuple[str, ...], int] = defaultdict(int)
        for index in range(len(tokens) - size + 1):
            counts[tuple(tokens[index : index + size])] += 1
        if counts and max(counts.values()) >= 4:
            return True
    return False


def venue_lan_url() -> str | None:
    configured = os.getenv("VENUE_LAN_URL", "").strip().rstrip("/")
    if configured:
        return configured
    candidates: list[str] = []
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # UDP connect selects the active route without sending application
            # data. It works for Wi-Fi, Ethernet, and phone-hotspot subnets.
            probe.connect(("1.1.1.1", 80))
            candidates.append(str(probe.getsockname()[0]))
        finally:
            probe.close()
    except OSError:
        pass
    try:
        candidates.extend(
            item[4][0]
            for item in socket.getaddrinfo(
                socket.gethostname(),
                None,
                socket.AF_INET,
                socket.SOCK_STREAM,
            )
        )
    except OSError:
        pass
    for candidate in dict.fromkeys(candidates):
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if (
            address.version == 4
            and not address.is_loopback
            and not address.is_unspecified
        ):
            port = int(os.getenv("VENUE_LAN_PORT", "8000"))
            return f"http://{address}:{port}"
    return None


def venue_tls_ca_path() -> Path:
    return (
        Path(
            os.getenv(
                "VENUE_TLS_CA_PATH",
                ROOT / "data" / "certs" / "venue-ca.crt",
            )
        )
        .expanduser()
        .resolve()
    )


def venue_tls_status(lan_url: str | None = None) -> dict[str, Any]:
    http_url = lan_url or venue_lan_url()
    if not http_url:
        return {
            "tls_ready": False,
            "secure_lan_url": None,
            "ca_profile_url": None,
            "ca_certificate_url": None,
        }
    configured = os.getenv("VENUE_HTTPS_URL", "").strip().rstrip("/")
    parsed = urlsplit(http_url)
    hostname = parsed.hostname
    if not hostname:
        return {
            "tls_ready": False,
            "secure_lan_url": None,
            "ca_profile_url": None,
            "ca_certificate_url": None,
        }
    tls_port = int(os.getenv("VENUE_TLS_PORT", "8443"))
    secure_url = configured or f"https://{hostname}:{tls_port}"
    certificate = (
        Path(
            os.getenv(
                "VENUE_TLS_CERT_PATH",
                ROOT / "data" / "certs" / "venue-server.crt",
            )
        )
        .expanduser()
        .resolve()
    )
    marker = certificate.with_name("venue-server-address.txt")
    try:
        certificate_address = marker.read_text().strip()
    except OSError:
        certificate_address = ""
    tls_ready = (
        certificate.is_file()
        and venue_tls_ca_path().is_file()
        and certificate_address == hostname
    )
    return {
        "tls_ready": tls_ready,
        "secure_lan_url": secure_url if tls_ready else None,
        "ca_profile_url": f"{http_url}/api/v2/network/venue-ca.mobileconfig"
        if tls_ready
        else None,
        "ca_certificate_url": f"{http_url}/api/v2/network/venue-ca.crt"
        if tls_ready
        else None,
    }


class TextRelay:
    async def status(self) -> dict:
        lan_url = venue_lan_url()
        return {
            "configured": bool(lan_url),
            "mode": "venue_lan",
            "lan_url": lan_url,
            **venue_tls_status(lan_url),
        }

    async def publish(self, event: dict[str, Any]) -> None:
        # Audience WebSockets are served directly by the venue-edge API.
        # Keep this no-op interface so publication never acquires a network
        # dependency and pipeline call sites remain simple.
        return


class LivePipeline:
    def __init__(
        self,
        store: LiveStore,
        broker: LiveEventBroker,
        translations: TranslationProviderSet,
        relay: TextRelay,
        adaptive_finalizer: CohereArabicClient | None = None,
    ) -> None:
        self.store = store
        self.broker = broker
        self.translations = translations
        self.relay = relay
        self.adaptive_finalizer = adaptive_finalizer
        self.asr_selector = AsrSelectionPolicy()
        self._pending_final_audio: dict[tuple[UUID, str], bytearray] = {}
        self._semantic_audio: dict[UUID, bytearray] = {}
        # Adaptive verification consumes a continuous copy of accepted PCM.
        # It is deliberately independent of VAD so quiet speech that the live
        # endpoint detector missed is still available to the specialist.
        self._continuous_audio: dict[UUID, bytearray] = {}
        self._continuous_audio_start_sample: dict[UUID, int] = {}
        self._continuous_audio_total_samples: dict[UUID, int] = {}
        self._continuous_audio_consumed_samples: dict[UUID, int] = {}
        self._enrichment_tasks: set[asyncio.Task] = set()
        self._background_reference_tasks: set[asyncio.Task] = set()
        # Deep alternate discovery is deliberately off the publication path,
        # but every completed segment must get a turn. The former "two active
        # or drop" policy silently skipped later Quran/Hadith quotations when
        # a sermon produced captions faster than corpus searches completed.
        self._reference_discovery_slot = asyncio.Semaphore(1)
        self._reference_discovery_max_pending = max(
            1,
            min(2, int(os.getenv("REFERENCE_DISCOVERY_MAX_PENDING", "1"))),
        )
        self._task_sessions: dict[asyncio.Task, UUID] = {}
        self._task_segments: dict[asyncio.Task, UUID] = {}
        self._segment_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._bundle_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._publication_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._semantic_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._semantic_pending: dict[UUID, UUID] = {}
        self._semantic_candidates: dict[UUID, SemanticBoundaryDecision] = {}
        self._semantic_best_token_boundary: dict[
            UUID, TokenBoundaryReconciliation
        ] = {}
        self._semantic_settle_tasks: dict[UUID, asyncio.Task] = {}
        self._semantic_hard_deadline_tasks: dict[UUID, asyncio.Task] = {}
        self._semantic_wait_degraded: set[UUID] = set()
        self._pause_profiles: dict[UUID, deque[float]] = defaultdict(
            lambda: deque(maxlen=24)
        )
        self._pause_candidates: dict[UUID, deque[_PauseCandidate]] = defaultdict(
            lambda: deque(maxlen=48)
        )
        self._stable_token_ledgers: dict[UUID, list[StableAsrToken]] = defaultdict(list)
        self._auto_publish_tasks: dict[UUID, asyncio.Task] = {}
        self._latest_speech_started: dict[UUID, float] = {}
        self._latest_speech_ended: dict[UUID, float] = {}
        self._sessions_with_audio_gap: set[UUID] = set()
        self._last_partial_event_at: dict[tuple[UUID, str], float] = {}
        self.semantic_soft_tokens = max(
            24, int(os.getenv("SEMANTIC_SOFT_TOKENS", "48"))
        )
        self.semantic_max_tokens = max(
            self.semantic_soft_tokens + 12,
            int(os.getenv("SEMANTIC_MAX_TOKENS", "80")),
        )
        self.semantic_natural_min_tokens = max(
            10, int(os.getenv("SEMANTIC_NATURAL_MIN_TOKENS", "20"))
        )
        # Acoustic pauses create chunks; this fixed, cancellable grace joins
        # adjacent chunks into a thought. It replaces cadence-derived delays,
        # which oscillated between premature captions and very long units as
        # VAD estimates changed during the same speaker.
        self.semantic_grace_seconds = max(
            0.5, float(os.getenv("SEMANTIC_UNIT_GRACE_SECONDS", "1.5"))
        )
        self.semantic_incomplete_grace_seconds = max(
            self.semantic_grace_seconds,
            float(os.getenv("SEMANTIC_INCOMPLETE_GRACE_SECONDS", "3.0")),
        )
        self.semantic_explicit_grace_seconds = max(
            0.25, float(os.getenv("SEMANTIC_EXPLICIT_GRACE_SECONDS", "0.35"))
        )
        self.semantic_hard_deadline_seconds = max(
            self.semantic_incomplete_grace_seconds + 1.0,
            float(os.getenv("SEMANTIC_HARD_DEADLINE_SECONDS", "15")),
        )
        self.semantic_audio_capacity_seconds = max(
            30.0,
            float(os.getenv("SEMANTIC_AUDIO_CAPACITY_SECONDS", "90")),
        )
        self.reference_live_budget_seconds = max(
            0.2,
            float(os.getenv("REFERENCE_LIVE_BUDGET_SECONDS", "0.3")),
        )

    async def retain_final_audio(
        self,
        session_id: UUID,
        hypothesis: EngineHypothesis,
        pcm: bytes,
    ) -> None:
        """Keep bounded, transient audio until adaptive semantic review."""
        if not hypothesis.utterance_id:
            return
        session = self.store.session(session_id)
        if session.asr_engine != "adaptive":
            return
        maximum = int(self.semantic_audio_capacity_seconds * 16_000 * 2)
        # Prefer the continuous capture slice. The per-utterance PCM remains a
        # compatibility fallback for tests and non-v2 adapters. Because the
        # boundary timestamp is measured on the same 16 kHz session clock,
        # this slice includes pauses, VAD false negatives and boundary words.
        retained = self._consume_continuous_audio(
            session_id,
            through_sample=max(0, round(hypothesis.end_seconds * 16_000)),
        )
        if not retained and pcm:
            retained = bytearray(pcm[-maximum:])
        if not retained:
            return
        elif len(retained) > maximum:
            excess = len(retained) - maximum
            for index in range(excess):
                retained[index] = 0
            del retained[:excess]
        key = (session_id, hypothesis.utterance_id)
        previous = self._pending_final_audio.pop(key, None)
        if previous is not None:
            self._erase_audio(previous)
        self._pending_final_audio[key] = retained

    def retain_stream_audio(self, session_id: UUID, pcm: bytes) -> None:
        """Retain bounded accepted PCM without waiting for ASR or VAD."""
        if not pcm:
            return
        try:
            session = self.store.session(session_id)
        except KeyError:
            return
        if session.asr_engine != "adaptive":
            return
        audio = self._continuous_audio.setdefault(session_id, bytearray())
        audio.extend(pcm)
        samples = len(pcm) // 2
        self._continuous_audio_total_samples[session_id] = (
            self._continuous_audio_total_samples.get(session_id, 0) + samples
        )
        self._continuous_audio_start_sample.setdefault(session_id, 0)
        self._continuous_audio_consumed_samples.setdefault(session_id, 0)
        maximum = int(self.semantic_audio_capacity_seconds * 16_000 * 2)
        if len(audio) > maximum:
            excess = len(audio) - maximum
            excess -= excess % 2
            for index in range(excess):
                audio[index] = 0
            del audio[:excess]
            self._continuous_audio_start_sample[session_id] += excess // 2

    def _consume_continuous_audio(
        self,
        session_id: UUID,
        *,
        through_sample: int,
    ) -> bytearray:
        audio = self._continuous_audio.get(session_id)
        if not audio:
            return bytearray()
        start_sample = self._continuous_audio_start_sample.get(session_id, 0)
        consumed = max(
            start_sample,
            self._continuous_audio_consumed_samples.get(session_id, start_sample),
        )
        available_end = start_sample + len(audio) // 2
        end_sample = min(max(consumed, through_sample), available_end)
        start_offset = max(0, (consumed - start_sample) * 2)
        end_offset = max(start_offset, (end_sample - start_sample) * 2)
        retained = bytearray(audio[start_offset:end_offset])
        self._continuous_audio_consumed_samples[session_id] = end_sample
        # Erase acknowledged prefix while retaining a small continuity tail.
        keep_from_sample = max(start_sample, end_sample - int(0.75 * 16_000))
        trim_bytes = max(0, (keep_from_sample - start_sample) * 2)
        if trim_bytes:
            for index in range(trim_bytes):
                audio[index] = 0
            del audio[:trim_bytes]
            self._continuous_audio_start_sample[session_id] = keep_from_sample
        return retained

    def release_stream_audio(self, session_id: UUID) -> None:
        audio = self._continuous_audio.pop(session_id, None)
        if audio is not None:
            self._erase_audio(audio)
        self._continuous_audio_start_sample.pop(session_id, None)
        self._continuous_audio_total_samples.pop(session_id, None)
        self._continuous_audio_consumed_samples.pop(session_id, None)

    def mark_audio_gap(self, session_id: UUID) -> None:
        self._sessions_with_audio_gap.add(session_id)

    @staticmethod
    def _detect_references_bounded(
        text: str,
        confidence: float,
        deadline_seconds: float,
    ):
        detector = references.detect_local
        if getattr(detector, "__self__", None) is not references:
            return detector(text, confidence)
        # The critical path retrieves only resident Quran postings and the
        # pre-clustered Hadith representatives. Comprehensive alternate-source
        # discovery remains outside publication.
        return references.detect_sacred_fast(
            text,
            confidence,
            deadline_seconds,
        )

    @staticmethod
    def _erase_audio(audio: bytearray) -> None:
        for index in range(len(audio)):
            audio[index] = 0
        audio.clear()

    def _attach_semantic_audio(
        self,
        session_id: UUID,
        segment_id: UUID,
        utterance_id: str | None,
    ) -> None:
        if not utterance_id:
            return
        audio = self._pending_final_audio.pop((session_id, utterance_id), None)
        if audio is None:
            return
        target = self._semantic_audio.setdefault(segment_id, bytearray())
        target.extend(audio)
        self._erase_audio(audio)
        maximum = int(self.semantic_audio_capacity_seconds * 16_000 * 2)
        if len(target) > maximum:
            excess = len(target) - maximum
            for index in range(excess):
                target[index] = 0
            del target[:excess]

    def _track_enrichment(
        self,
        task: asyncio.Task,
        session_id: UUID,
        segment_id: UUID,
    ) -> None:
        self._enrichment_tasks.add(task)
        self._task_sessions[task] = session_id
        self._task_segments[task] = segment_id

        def finished(completed: asyncio.Task) -> None:
            self._enrichment_tasks.discard(completed)
            self._task_sessions.pop(completed, None)
            self._task_segments.pop(completed, None)

        task.add_done_callback(finished)

    def _continue_reference_discovery(
        self,
        segment_id: UUID,
        lookup_task: asyncio.Task,
    ) -> None:
        async def finish() -> None:
            try:
                raw = await lookup_task
                current = self.store.segment(segment_id)
                discovered = self._resolve_live_references(
                    current.arabic_text,
                    [
                        self._to_live_reference(current.arabic_text, item)
                        for item in raw
                        if item.kind in {"quran", "hadith"}
                    ],
                )
                discovered = [
                    item.model_copy(
                        update={
                            "accepted": False,
                            # Late resolution can identify and style a strict
                            # sacred span, but it can never rewrite wording that
                            # the audience has already received.
                            "display_verified": bool(
                                item.display_verified or item.accepted
                            ),
                            "decision": (
                                "auto_verified"
                                if item.display_verified or item.accepted
                                else "ambiguous"
                            ),
                        }
                    )
                    for item in discovered
                ]
                protected = [
                    item
                    for item in current.references
                    if item.accepted or item.display_verified
                ]
                if protected:
                    existing = {(item.kind, item.reference) for item in protected}
                    discovered = [
                        *protected,
                        *[
                            item
                            for item in discovered
                            if (item.kind, item.reference) not in existing
                        ],
                    ]
                if not discovered:
                    return
                updated = self.store.update_segment(
                    current.id,
                    references=discovered,
                    text_runs=self._text_runs(current.arabic_text, discovered),
                )
                self.broker.publish(
                    current.session_id,
                    "reference.candidates",
                    {"segment": updated.model_dump(mode="json"), "background": True},
                    segment_id=updated.id,
                    revision=updated.revision,
                )
                if any(item.display_verified for item in discovered):
                    self.broker.publish(
                        current.session_id,
                        "reference.resolved",
                        {
                            "segment": updated.model_dump(mode="json"),
                            "late_metadata_only": True,
                        },
                        segment_id=updated.id,
                        revision=updated.revision,
                        audience_visible=current.published,
                    )
                    if current.published:
                        self.broker.publish(
                            current.session_id,
                            "segment.revised",
                            {
                                "segment": updated.model_dump(mode="json"),
                                "late_metadata_only": True,
                            },
                            segment_id=updated.id,
                            revision=updated.revision,
                            audience_visible=True,
                        )
            except (Exception, asyncio.CancelledError):
                return

        task = asyncio.create_task(finish())
        self._background_reference_tasks.add(task)
        task.add_done_callback(self._background_reference_tasks.discard)

    def _schedule_deep_reference_discovery(self, segment: LiveSegment) -> None:
        active = [task for task in self._background_reference_tasks if not task.done()]
        if len(active) >= self._reference_discovery_max_pending:
            return

        async def lookup_in_order():
            async with self._reference_discovery_slot:
                return await run_in_threadpool(
                    references.detect_local,
                    segment.arabic_text,
                    segment.confidence if segment.confidence is not None else 0.8,
                    None,
                    3.0,
                )

        lookup = asyncio.create_task(lookup_in_order())
        self._continue_reference_discovery(segment.id, lookup)

    def _cancel_auto_publish(self, segment_id: UUID) -> None:
        task = self._auto_publish_tasks.pop(segment_id, None)
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def _schedule_auto_publish(
        self,
        segment_id: UUID,
        deadline: datetime,
    ) -> None:
        self._cancel_auto_publish(segment_id)
        task = asyncio.create_task(
            self._release_auto_publish_after(segment_id, deadline)
        )
        self._auto_publish_tasks[segment_id] = task

        def finished(completed: asyncio.Task) -> None:
            if self._auto_publish_tasks.get(segment_id) is completed:
                self._auto_publish_tasks.pop(segment_id, None)

        task.add_done_callback(finished)

    async def _release_auto_publish_after(
        self,
        segment_id: UUID,
        deadline: datetime,
    ) -> None:
        delay = max(
            0.0,
            (deadline - datetime.now(timezone.utc)).total_seconds(),
        )
        await asyncio.sleep(delay)
        try:
            initial = self.store.segment(segment_id)
        except KeyError:
            return
        async with self._publication_locks[initial.session_id]:
            try:
                segment = self.store.segment(segment_id)
            except KeyError:
                return
            if (
                segment.published
                or segment.stage != "auto_pending"
                or segment.auto_publish_at != deadline
            ):
                return
            updated = self.store.update_segment(
                segment.id,
                stage="queued",
            )
            self.broker.publish(
                updated.session_id,
                "segment.queued",
                {"segment": updated.model_dump(mode="json")},
                segment_id=updated.id,
                revision=updated.revision,
            )
            await self._flush_publication_queue_locked(updated.session_id)

    async def resume_auto_publish(self, session_id: UUID) -> None:
        """Restore persisted grace-period timers after an edge restart."""
        for segment in self.store.segments(session_id):
            if (
                not segment.published
                and segment.stage == "auto_pending"
                and segment.auto_publish_at is not None
            ):
                self._schedule_auto_publish(
                    segment.id,
                    segment.auto_publish_at,
                )
        await self._flush_publication_queue(session_id)

    async def update_publication_delay(
        self,
        session_id: UUID,
        delay_seconds: float,
    ) -> LiveSession:
        """Persist a new review window and reschedule every active countdown."""

        session = self.store.set_auto_publish_delay(session_id, delay_seconds)
        changed_at = datetime.now(timezone.utc)
        self.broker.publish(
            session_id,
            "session.publication_settings_changed",
            {"session": session.model_dump(mode="json")},
        )
        async with self._publication_locks[session_id]:
            for segment in self.store.segments(session_id):
                if segment.published or segment.stage != "auto_pending":
                    continue
                self._cancel_auto_publish(segment.id)
                deadline = (
                    changed_at + timedelta(seconds=delay_seconds)
                    if delay_seconds > 0
                    else None
                )
                updated = self.store.update_segment(
                    segment.id,
                    stage="auto_pending" if deadline else "queued",
                    auto_publish_at=deadline,
                    review_deadline_at=deadline,
                    stage_timings_ms={
                        **segment.stage_timings_ms,
                        "review_window": delay_seconds * 1000,
                    },
                )
                self.broker.publish(
                    session_id,
                    "segment.auto_publish_rescheduled",
                    {
                        "segment": updated.model_dump(mode="json"),
                        "auto_publish_delay_seconds": delay_seconds,
                    },
                    segment_id=updated.id,
                    revision=updated.revision,
                )
                if deadline is not None:
                    self._schedule_auto_publish(updated.id, deadline)
            if delay_seconds == 0:
                await self._flush_publication_queue_locked(session_id)
        return session

    async def drain(self, session_id: UUID, timeout: float = 3.5) -> None:
        await self.flush_semantic_units(session_id)
        tasks = [
            task
            for task in self._enrichment_tasks
            if self._task_sessions.get(task) == session_id
        ]
        if not tasks:
            self._stable_token_ledgers.pop(session_id, None)
            self._pause_candidates.pop(session_id, None)
            self._semantic_best_token_boundary.pop(session_id, None)
            return
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in done:
            try:
                task.result()
            except Exception:
                pass
        self._stable_token_ledgers.pop(session_id, None)
        self._pause_candidates.pop(session_id, None)
        self._semantic_best_token_boundary.pop(session_id, None)
        # Pending enrichment continues off the audio critical path and remains
        # visible as review-required if a provider misses its deadline.

    async def speech_started(
        self,
        session_id: UUID,
        started_at: float,
    ) -> None:
        self._cancel_semantic_settle(session_id)
        async with self._semantic_locks[session_id]:
            self._latest_speech_started[session_id] = started_at
            previous_end = self._latest_speech_ended.get(session_id)
            if previous_end is not None and started_at > previous_end:
                pause = started_at - previous_end
                self._pause_profiles[session_id].append(pause)
                self._pause_candidates[session_id].append(
                    _PauseCandidate(previous_end, started_at, pause)
                )
                pending_id = self._semantic_pending.get(session_id)
                candidate = self._semantic_candidates.get(session_id)
                if pending_id is not None and candidate is not None:
                    current = self.store.segment(pending_id)
                    confirmed = score_boundary(
                        current.arabic_text,
                        pause_seconds=pause,
                        typical_pause=typical_pause_seconds(
                            self._pause_profiles[session_id]
                        ),
                        boundary_reason=(
                            "emergency"
                            if candidate.kind == "emergency"
                            else None
                        ),
                    )
                    self._semantic_candidates[session_id] = confirmed
                    # Resumed speech supplies the context needed to decide the
                    # candidate. Do not publish the preceding words at the
                    # instant a new phrase begins; the next acoustic final can
                    # either confirm a new discourse unit or merge it.

    async def speech_ended(
        self,
        session_id: UUID,
        ended_at: float,
        _reason: str,
    ) -> None:
        async with self._semantic_locks[session_id]:
            self._latest_speech_ended[session_id] = ended_at

    async def pause_candidate(
        self,
        session_id: UUID,
        start_seconds: float,
        end_seconds: float,
    ) -> None:
        """Record a short physical pause even when ASR keeps one stream open."""

        if end_seconds <= start_seconds:
            return
        duration = end_seconds - start_seconds
        async with self._semantic_locks[session_id]:
            self._pause_profiles[session_id].append(duration)
            self._pause_candidates[session_id].append(
                _PauseCandidate(start_seconds, end_seconds, duration)
            )

    def _retire_token_timeline(
        self,
        session_id: UUID,
        through_seconds: float,
    ) -> None:
        """Erase token timing and pauses owned by a completed semantic unit."""

        self._stable_token_ledgers[session_id] = [
            token
            for token in self._stable_token_ledgers[session_id]
            if token.end_seconds > through_seconds + 0.02
        ]
        self._pause_candidates[session_id] = deque(
            (
                candidate
                for candidate in self._pause_candidates[session_id]
                if candidate.end_seconds > through_seconds + 0.02
            ),
            maxlen=48,
        )

    def _finalize_semantic_locked(
        self,
        session_id: UUID,
        segment_id: UUID,
        decision: SemanticBoundaryDecision | None = None,
    ) -> LiveSegment:
        self._cancel_semantic_settle(session_id)
        self._cancel_semantic_hard_deadline(session_id)
        self._semantic_pending.pop(session_id, None)
        self._semantic_candidates.pop(session_id, None)
        self._semantic_best_token_boundary.pop(session_id, None)
        current = self.store.segment(segment_id)
        if current.stage != "assembling":
            return current
        decision = decision or score_boundary(current.arabic_text)
        semantic_wait_ms = max(
            0,
            int(
                (datetime.now(timezone.utc) - current.created_at).total_seconds()
                * 1000
            ),
        )
        segment = self.store.update_segment(
            current.id,
            stage="final",
            boundary_reason=decision.reason,
            boundary_confidence=decision.score,
            boundary_kind=decision.kind,
            verification_status=(
                "pending"
                if self.store.session(session_id).asr_engine == "adaptive"
                else "confirmed"
            ),
            stage_timings_ms={
                **current.stage_timings_ms,
                "semantic_unit_wait": semantic_wait_ms,
                **(
                    {
                        "semantic_boundary_pause": int(
                            decision.pause_seconds * 1000
                        )
                    }
                    if decision.pause_seconds is not None
                    else {}
                ),
                **(
                    {
                        "semantic_typical_pause": int(
                            decision.typical_pause_seconds * 1000
                        )
                    }
                    if decision.typical_pause_seconds is not None
                    else {}
                ),
            },
        )
        self._retire_token_timeline(session_id, segment.end_seconds)
        self.broker.publish(
            session_id,
            "semantic.unit_ready",
            {
                "segment": segment.model_dump(mode="json"),
                "boundary": {
                    "reason": decision.reason,
                    "confidence": decision.score,
                    "kind": decision.kind,
                },
            },
            segment_id=segment.id,
            revision=segment.revision,
        )
        # Compatibility event for existing v2 clients during the additive
        # transition to semantic.unit_ready.
        self.broker.publish(
            session_id,
            "semantic.ready",
            {"segment": segment.model_dump(mode="json")},
            segment_id=segment.id,
            revision=segment.revision,
        )
        return segment

    def _split_completed_quran_suffix_locked(
        self,
        session_id: UUID,
        segment_id: UUID,
        *,
        utterance_id: str | None = None,
    ) -> tuple[LiveSegment, LiveSegment] | None:
        """Finalize a completed ayah and carry its short suffix forward."""

        current = self.store.segment(segment_id)
        if current.stage != "assembling":
            return None
        split = references.completed_quran_prefix_split(current.arabic_text)
        if split is None:
            return None
        prefix, suffix, ayah_reference = split
        total_tokens = max(1, len(boundary_tokens(current.arabic_text)))
        suffix_tokens = max(1, len(boundary_tokens(suffix)))
        prefix_ratio = max(
            0.05,
            min(0.95, (total_tokens - suffix_tokens) / total_tokens),
        )
        original_end = current.end_seconds
        boundary_seconds = current.start_seconds + (
            (original_end - current.start_seconds) * prefix_ratio
        )

        retained_audio = self._semantic_audio.pop(current.id, None)
        suffix_audio: bytearray | None = None
        if retained_audio and len(retained_audio) >= 4:
            cut = max(
                2,
                min(
                    len(retained_audio) - 2,
                    int(len(retained_audio) * prefix_ratio),
                ),
            )
            cut -= cut % 2
            prefix_audio = bytearray(retained_audio[:cut])
            suffix_audio = bytearray(retained_audio[cut:])
            self._erase_audio(retained_audio)
            if prefix_audio:
                self._semantic_audio[current.id] = prefix_audio
        elif retained_audio:
            self._erase_audio(retained_audio)

        current = self.store.update_segment(
            current.id,
            arabic_text=prefix,
            end_seconds=boundary_seconds,
        )
        scored_boundary = score_boundary(
            prefix,
            completed_sacred_text=True,
        )
        boundary = SemanticBoundaryDecision(
            score=scored_boundary.score,
            reason=f"completed_quran_verse:{ayah_reference}",
            kind=scored_boundary.kind,
            incomplete=scored_boundary.incomplete,
            token_count=scored_boundary.token_count,
            continuation_likely=scored_boundary.continuation_likely,
            pause_seconds=scored_boundary.pause_seconds,
            typical_pause_seconds=scored_boundary.typical_pause_seconds,
        )
        completed = self._finalize_semantic_locked(
            session_id,
            current.id,
            boundary,
        )
        session = self.store.session(session_id)
        continuation = LiveSegment(
            session_id=session_id,
            arabic_text=suffix,
            stage="assembling",
            asr_provider=current.asr_provider,
            asr_uncertainty_reasons=current.asr_uncertainty_reasons,
            review_reasons=current.review_reasons,
            verification_status=(
                "pending" if session.asr_engine == "adaptive" else "confirmed"
            ),
            confidence=current.confidence,
            start_seconds=boundary_seconds,
            end_seconds=original_end,
            stage_timings_ms={
                key: value
                for key, value in current.stage_timings_ms.items()
                if key.startswith("asr_")
            },
        )
        self.store.create_segment(continuation)
        if suffix_audio:
            self._semantic_audio[continuation.id] = suffix_audio
        self._semantic_pending[session_id] = continuation.id
        continuation_decision = score_boundary(
            suffix,
            continuing_sacred_text=references.has_likely_quran_continuation(
                suffix
            ),
        )
        self._semantic_candidates[session_id] = continuation_decision
        self._ensure_semantic_hard_deadline(session_id, continuation.id)
        self._schedule_semantic_settle(
            session_id,
            continuation.id,
            continuation_decision,
        )
        self.broker.publish(
            session_id,
            "asr.final",
            {
                "segment": continuation.model_dump(mode="json"),
                "semantic_pending": True,
                "utterance_id": utterance_id,
                "carried_after_quran": ayah_reference,
            },
            segment_id=continuation.id,
            revision=continuation.revision,
        )
        return completed, continuation

    def _split_reconciled_locked(
        self,
        session_id: UUID,
        segment_id: UUID,
        reconciliation: TokenBoundaryReconciliation,
        *,
        boundary_seconds: float | None,
        utterance_id: str | None,
    ) -> tuple[LiveSegment, LiveSegment] | None:
        """Split an assembling unit at a semantic token position."""

        current = self.store.segment(segment_id)
        if current.stage != "assembling" or not reconciliation.confirmed:
            return None
        prefix = reconciliation.left_text.strip()
        suffix = reconciliation.right_text.strip()
        if not prefix or not suffix:
            return None
        total_tokens = max(1, len(boundary_tokens(current.arabic_text)))
        prefix_tokens = max(1, len(boundary_tokens(prefix)))
        ratio = max(0.05, min(0.95, prefix_tokens / total_tokens))
        original_end = current.end_seconds
        if (
            boundary_seconds is None
            or boundary_seconds <= current.start_seconds
            or boundary_seconds >= original_end
        ):
            boundary_seconds = current.start_seconds + (
                (original_end - current.start_seconds) * ratio
            )
        else:
            ratio = max(
                0.05,
                min(
                    0.95,
                    (boundary_seconds - current.start_seconds)
                    / max(0.001, original_end - current.start_seconds),
                ),
            )

        retained_audio = self._semantic_audio.pop(current.id, None)
        suffix_audio: bytearray | None = None
        if retained_audio and len(retained_audio) >= 4:
            bridge = int(0.35 * 16_000 * 2)
            cut = max(2, min(len(retained_audio) - 2, int(len(retained_audio) * ratio)))
            cut -= cut % 2
            prefix_audio = bytearray(retained_audio[: min(len(retained_audio), cut + bridge)])
            suffix_audio = bytearray(retained_audio[max(0, cut - bridge) :])
            self._erase_audio(retained_audio)
            if prefix_audio:
                self._semantic_audio[current.id] = prefix_audio
        elif retained_audio:
            self._erase_audio(retained_audio)

        current = self.store.update_segment(
            current.id,
            arabic_text=prefix,
            end_seconds=boundary_seconds,
        )
        scored = score_boundary(prefix)
        boundary = SemanticBoundaryDecision(
            score=reconciliation.score,
            reason=reconciliation.reason,
            kind=(
                "soft"
                if reconciliation.reason.startswith("long_unit_")
                else "natural"
            ),
            incomplete=scored.incomplete,
            token_count=scored.token_count,
            continuation_likely=False,
        )
        completed = self._finalize_semantic_locked(session_id, current.id, boundary)
        session = self.store.session(session_id)
        continuation = LiveSegment(
            session_id=session_id,
            arabic_text=suffix,
            stage="assembling",
            asr_provider=current.asr_provider,
            asr_uncertainty_reasons=current.asr_uncertainty_reasons,
            review_reasons=current.review_reasons,
            verification_status=(
                "pending" if session.asr_engine == "adaptive" else "confirmed"
            ),
            confidence=current.confidence,
            start_seconds=boundary_seconds,
            end_seconds=original_end,
            stage_timings_ms={
                **{
                    key: value
                    for key, value in current.stage_timings_ms.items()
                    if key.startswith("asr_")
                },
                "semantic_reassigned_tokens": len(boundary_tokens(suffix)),
            },
        )
        self.store.create_segment(continuation)
        if suffix_audio:
            self._semantic_audio[continuation.id] = suffix_audio
        self._semantic_pending[session_id] = continuation.id
        continuation_decision = score_boundary(
            suffix,
            continuing_sacred_text=references.has_likely_quran_continuation(suffix),
        )
        self._semantic_candidates[session_id] = continuation_decision
        self._ensure_semantic_hard_deadline(session_id, continuation.id)
        self._schedule_semantic_settle(
            session_id,
            continuation.id,
            continuation_decision,
        )
        self.broker.publish(
            session_id,
            "asr.final",
            {
                "segment": continuation.model_dump(mode="json"),
                "semantic_pending": True,
                "utterance_id": utterance_id,
                "token_timeline_reconciled": True,
            },
            segment_id=continuation.id,
            revision=continuation.revision,
        )
        return completed, continuation

    def _cancel_semantic_settle(self, session_id: UUID) -> None:
        task = self._semantic_settle_tasks.pop(session_id, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    def _cancel_semantic_hard_deadline(self, session_id: UUID) -> None:
        task = self._semantic_hard_deadline_tasks.pop(session_id, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    def _ensure_semantic_hard_deadline(
        self,
        session_id: UUID,
        segment_id: UUID,
    ) -> None:
        existing = self._semantic_hard_deadline_tasks.get(session_id)
        if existing is not None and not existing.done():
            return

        async def force_settle() -> None:
            try:
                await asyncio.sleep(self.semantic_hard_deadline_seconds)
                while True:
                    wait_for_acoustic_final = False
                    async with self._semantic_locks[session_id]:
                        pending_id = self._semantic_pending.get(session_id)
                        if pending_id != segment_id:
                            return
                        current = self.store.segment(segment_id)
                        latest_start = self._latest_speech_started.get(session_id)
                        latest_end = self._latest_speech_ended.get(session_id)
                        acoustic_continuation_started = bool(
                            latest_start is not None
                            and latest_start >= current.end_seconds - 0.05
                        )
                        acoustic_continuation_active = bool(
                            acoustic_continuation_started
                            and (latest_end is None or latest_end < latest_start)
                        )
                        acoustic_final_not_attached = bool(
                            acoustic_continuation_started
                            and latest_end is not None
                            and latest_end >= latest_start
                            and current.end_seconds < latest_end - 0.05
                        )
                        if acoustic_continuation_active or acoustic_final_not_attached:
                            # The deadline protects liveness; it is not
                            # permission to publish behind a live decoder. Wait
                            # until the active acoustic stream's final has been
                            # appended, otherwise its words appear in neither
                            # semantic unit and its audio is excluded from
                            # Cohere verification.
                            wait_for_acoustic_final = True
                        else:
                            decision = self._semantic_candidates.get(session_id)
                            if decision is None:
                                decision = score_boundary(current.arabic_text)
                            if decision.incomplete or decision.continuation_likely:
                                # A deadline is a liveness watchdog, not evidence that
                                # an explicitly dependent Arabic/Quran tail became a
                                # complete thought. Keep it in the live unit so the
                                # recovered ASR stream can append the missing words.
                                self._semantic_wait_degraded.add(session_id)
                                self.broker.publish(
                                    session_id,
                                    "pipeline.degraded",
                                    {
                                        "component": "semantic_assembly",
                                        "reason": (
                                            "incomplete_semantic_unit_waiting_for_continuation"
                                        ),
                                    },
                                )
                                return
                            quran_split = self._split_completed_quran_suffix_locked(
                                session_id,
                                segment_id,
                            )
                            if quran_split is not None:
                                segment, _continuation = quran_split
                            else:
                                bounded = SemanticBoundaryDecision(
                                    score=max(0.56, decision.score),
                                    reason=(
                                        f"{decision.reason}+semantic_hard_deadline"
                                    ),
                                    kind="soft",
                                    incomplete=decision.incomplete,
                                    token_count=decision.token_count,
                                    continuation_likely=decision.continuation_likely,
                                    pause_seconds=decision.pause_seconds,
                                    typical_pause_seconds=decision.typical_pause_seconds,
                                )
                                segment = self._finalize_semantic_locked(
                                    session_id,
                                    segment_id,
                                    bounded,
                                )
                    if wait_for_acoustic_final:
                        await asyncio.sleep(0.12)
                        continue
                    break
                task = asyncio.create_task(self.enrich(segment.id))
                self._track_enrichment(task, session_id, segment.id)
            except (asyncio.CancelledError, KeyError):
                return
            finally:
                if (
                    self._semantic_hard_deadline_tasks.get(session_id)
                    is asyncio.current_task()
                ):
                    self._semantic_hard_deadline_tasks.pop(session_id, None)

        self._semantic_hard_deadline_tasks[session_id] = asyncio.create_task(
            force_settle()
        )

    def _schedule_semantic_settle(
        self,
        session_id: UUID,
        segment_id: UUID,
        decision: SemanticBoundaryDecision,
    ) -> None:
        self._cancel_semantic_settle(session_id)
        segment = self.store.segment(segment_id)
        latest_start = self._latest_speech_started.get(session_id)
        if (
            latest_start is not None
            and latest_start >= segment.end_seconds - 0.05
        ):
            # A later acoustic phrase has already begun. Its final transcript
            # must be considered before the earlier candidate can be closed;
            # otherwise a quick ASR final can publish behind active speech.
            return
        if decision.incomplete or decision.continuation_likely:
            # A timer is never sufficient evidence for an incomplete Arabic
            # construction. Right-hand stable tokens or the bounded semantic
            # safeguard must resolve it.
            return
        tail_posterior = segment.stage_timings_ms.get(
            "asr_tail_token_posterior_milli"
        )
        if tail_posterior is not None and tail_posterior < 450:
            # A low-posterior final word is often a syllable-level fragment
            # that Nemotron happened to mark stable at the manager handoff.
            # Right context (or the emergency semantic safeguard) must resolve
            # it before the unit leaves the live field.
            return
        explicit_boundary = bool(
            "terminal_punctuation" in decision.reason
            or "completed_quran_verse" in decision.reason
        )
        if not explicit_boundary and decision.token_count < 6:
            # Very short ordinary fragments are almost always a clipped
            # handoff word or the first half of a paired formula.  Keep them in
            # the live unit until right context arrives instead of flashing a
            # tiny review tab and leaving the following caption oversized.
            return
        settle_decision = decision
        if explicit_boundary:
            delay = self.semantic_explicit_grace_seconds
        else:
            # Scale the no-resume wait to this speaker's cadence. A pause much
            # longer than their median closes a strong clause promptly; a
            # short breath leaves more room for the continuation. This timer
            # is cancelled as soon as speech resumes, at which point stable
            # right-hand words make the semantic decision instead.
            pause = decision.pause_seconds or 0.0
            typical = decision.typical_pause_seconds or 0.5
            required_pause = max(0.8, typical * 1.85)
            if decision.token_count < min(12, self.semantic_natural_min_tokens):
                # A short but plausible clause needs a clearly exceptional
                # pause.  This remains responsive when the speaker genuinely
                # stops, while routine breaths wait for semantic right context.
                required_pause = max(required_pause, 1.25, typical * 2.25)
            # Even when the physical pause was already long, allow the standby
            # manager enough wall-clock time to decode its first stable right
            # context. In the venue trace that token arrived about 1.4 seconds
            # after the preceding final; settling at 0.95 seconds exposed a
            # clipped word and only repaired it after publication.
            delay = max(self.semantic_grace_seconds, required_pause - pause)
            settle_decision = score_boundary(
                segment.arabic_text,
                pause_seconds=max(pause, required_pause),
                typical_pause=typical,
            )
            if settle_decision.score < 0.82:
                return

        async def settle() -> None:
            try:
                await asyncio.sleep(delay)
                await self.flush_semantic_unit(
                    session_id,
                    expected_segment_id=segment_id,
                    decision=settle_decision,
                )
            except asyncio.CancelledError:
                return
            finally:
                if self._semantic_settle_tasks.get(session_id) is asyncio.current_task():
                    self._semantic_settle_tasks.pop(session_id, None)

        self._semantic_settle_tasks[session_id] = asyncio.create_task(settle())

    async def flush_semantic_unit(
        self,
        session_id: UUID,
        *,
        expected_segment_id: UUID | None = None,
        decision: SemanticBoundaryDecision | None = None,
    ) -> LiveSegment | None:
        segment: LiveSegment | None = None
        async with self._semantic_locks[session_id]:
            segment_id = self._semantic_pending.get(session_id)
            if segment_id is None:
                return None
            if expected_segment_id is not None and segment_id != expected_segment_id:
                return None
            quran_split = self._split_completed_quran_suffix_locked(
                session_id,
                segment_id,
            )
            if quran_split is not None:
                segment, _continuation = quran_split
            else:
                segment = self._finalize_semantic_locked(
                    session_id,
                    segment_id,
                    decision or self._semantic_candidates.get(session_id),
                )
        task = asyncio.create_task(self.enrich(segment.id))
        self._track_enrichment(task, session_id, segment.id)
        return segment

    async def flush_semantic_units(self, session_id: UUID) -> None:
        """Finalize RAM state and any persisted pre-restart semantic units."""

        await self.flush_semantic_unit(session_id)
        assembling = [
            segment
            for segment in self.store.segments(session_id)
            if not segment.published and segment.stage == "assembling"
        ]
        for current in assembling:
            decision = score_boundary(current.arabic_text, boundary_reason="close")
            async with self._semantic_locks[session_id]:
                self._semantic_pending[session_id] = current.id
                quran_split = self._split_completed_quran_suffix_locked(
                    session_id,
                    current.id,
                )
                if quran_split is not None:
                    segment, _continuation = quran_split
                else:
                    segment = self._finalize_semantic_locked(
                        session_id,
                        current.id,
                        decision,
                    )
            task = asyncio.create_task(self.enrich(segment.id))
            self._track_enrichment(task, session_id, segment.id)

    async def _publish_ready_segment(self, segment: LiveSegment) -> LiveSegment:
        self._cancel_auto_publish(segment.id)
        updated = self.store.update_segment(
            segment.id,
            published=True,
            stage="published",
            bundle_status="published",
            review_reasons=[],
            auto_publish_at=None,
            review_deadline_at=None,
        )
        event = self.broker.publish(
            updated.session_id,
            "segment.published",
            {"segment": updated.model_dump(mode="json")},
            segment_id=updated.id,
            revision=updated.revision,
            audience_visible=True,
        )
        await self.relay.publish(event.model_dump(mode="json"))
        return updated

    async def discard_segment(
        self,
        segment_id: UUID,
        expected_revision: int,
    ) -> None:
        segment = self.store.segment(segment_id)
        if segment.revision != expected_revision:
            raise RevisionConflict(
                f"Expected revision {expected_revision}, " f"found {segment.revision}"
            )
        self._cancel_auto_publish(segment_id)
        tasks = [
            task
            for task in self._enrichment_tasks
            if self._task_segments.get(task) == segment_id
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        async with self._semantic_locks[segment.session_id]:
            if self._semantic_pending.get(segment.session_id) == segment_id:
                self._semantic_pending.pop(segment.session_id, None)
                self._semantic_candidates.pop(segment.session_id, None)
        removed = self.store.delete_segment(
            segment_id,
            expected_revision=expected_revision,
        )
        self.store.audit(
            removed.session_id,
            "segment.discarded",
            "moderator",
            {
                "segment_id": str(removed.id),
                "revision": removed.revision,
                "was_published": removed.published,
            },
        )
        event = self.broker.publish(
            removed.session_id,
            "segments.discarded",
            {
                "segment_ids": [str(removed.id)],
                "was_published": removed.published,
            },
            audience_visible=True,
        )
        await self.relay.publish(event.model_dump(mode="json"))
        await self._flush_publication_queue(removed.session_id)

    async def hold_auto_publish(
        self,
        segment_id: UUID,
        expected_revision: int,
    ) -> LiveSegment:
        initial = self.store.segment(segment_id)
        async with self._publication_locks[initial.session_id]:
            segment = self.store.segment(segment_id)
            if segment.revision != expected_revision:
                raise RevisionConflict(
                    f"Expected revision {expected_revision}, "
                    f"found {segment.revision}"
                )
            if segment.published:
                raise RuntimeError("This caption has already been published")
            if (
                segment.stage == "review_required"
                and "moderator_editing" in segment.review_reasons
            ):
                # An explicit Hold while a field is being edited converts the
                # temporary edit pause into a durable reviewer decision.
                updated = self.store.update_segment(
                    segment.id,
                    review_reasons=list(
                        dict.fromkeys(
                            [
                                *[
                                    reason
                                    for reason in segment.review_reasons
                                    if reason != "moderator_editing"
                                ],
                                "moderator_hold",
                            ]
                        )
                    ),
                )
                self.broker.publish(
                    updated.session_id,
                    "segment.review_held",
                    {"segment": updated.model_dump(mode="json")},
                    segment_id=updated.id,
                    revision=updated.revision,
                )
                return updated
            if segment.stage not in {"auto_pending", "queued"}:
                return segment
            self._cancel_auto_publish(segment.id)
            updated = self.store.update_segment(
                segment.id,
                stage="review_required",
                bundle_status="held",
                auto_publish_at=None,
                review_deadline_at=None,
                review_reasons=list(
                    dict.fromkeys([*segment.review_reasons, "moderator_hold"])
                ),
            )
            self.store.audit(
                updated.session_id,
                "segment.auto_publish_held",
                "moderator",
                {
                    "segment_id": str(updated.id),
                    "revision": updated.revision,
                },
            )
            self.broker.publish(
                updated.session_id,
                "segment.auto_publish_held",
                {"segment": updated.model_dump(mode="json")},
                segment_id=updated.id,
                revision=updated.revision,
            )
            self.broker.publish(
                updated.session_id,
                "segment.review_held",
                {"segment": updated.model_dump(mode="json")},
                segment_id=updated.id,
                revision=updated.revision,
            )
            return updated

    async def pause_auto_publish_for_editing(
        self,
        segment_id: UUID,
        expected_revision: int,
    ) -> LiveSegment:
        """Pause a countdown after the first keystroke, without a manual hold.

        Navigation, focusing a field, and selecting text never call this method.
        A successful revision removes the temporary marker and starts a fresh
        review window.  If the browser disappears mid-edit, the caption remains
        safely paused instead of publishing an incomplete local draft.
        """

        initial = self.store.segment(segment_id)
        async with self._publication_locks[initial.session_id]:
            segment = self.store.segment(segment_id)
            if segment.revision != expected_revision:
                raise RevisionConflict(
                    f"Expected revision {expected_revision}, "
                    f"found {segment.revision}"
                )
            if segment.published:
                raise RuntimeError("This caption has already been published")
            if "moderator_hold" in segment.review_reasons:
                return segment
            if "moderator_editing" in segment.review_reasons:
                return segment
            if not (
                segment.stage == "auto_pending"
                or (segment.stage == "queued" and segment.auto_publish_at is not None)
            ):
                return segment
            self._cancel_auto_publish(segment.id)
            updated = self.store.update_segment(
                segment.id,
                stage="review_required",
                bundle_status="held",
                auto_publish_at=None,
                review_deadline_at=None,
                review_reasons=list(
                    dict.fromkeys([*segment.review_reasons, "moderator_editing"])
                ),
            )
            self.broker.publish(
                updated.session_id,
                "segment.editing_started",
                {"segment": updated.model_dump(mode="json")},
                segment_id=updated.id,
                revision=updated.revision,
            )
            return updated

    async def resume_auto_publish_after_editing(
        self,
        segment_id: UUID,
        expected_revision: int,
    ) -> LiveSegment:
        """Release a temporary edit pause when the draft was left unchanged."""

        initial = self.store.segment(segment_id)
        async with self._publication_locks[initial.session_id]:
            segment = self.store.segment(segment_id)
            if segment.revision != expected_revision:
                raise RevisionConflict(
                    f"Expected revision {expected_revision}, "
                    f"found {segment.revision}"
                )
            if "moderator_editing" not in segment.review_reasons:
                return segment
            session = self.store.session(segment.session_id)
            reasons = [
                reason
                for reason in segment.review_reasons
                if reason != "moderator_editing"
            ]
            complete = all(
                segment.translations.get(locale) for locale in session.target_locales
            )
            automatic = bool(
                session.review_policy == "fast_safe_auto"
                and complete
                and not reasons
            )
            deadline = (
                datetime.now(timezone.utc)
                + timedelta(seconds=session.auto_publish_delay_seconds)
                if automatic and session.auto_publish_delay_seconds > 0
                else None
            )
            updated = self.store.update_segment(
                segment.id,
                stage=(
                    "auto_pending"
                    if automatic and deadline is not None
                    else "queued"
                    if automatic
                    else "review_required"
                ),
                bundle_status="review_window" if automatic else "held",
                review_reasons=reasons,
                auto_publish_at=deadline,
                review_deadline_at=deadline,
            )
            self.broker.publish(
                updated.session_id,
                "segment.editing_finished",
                {"segment": updated.model_dump(mode="json")},
                segment_id=updated.id,
                revision=updated.revision,
            )
            if deadline is not None:
                self._schedule_auto_publish(updated.id, deadline)
            elif automatic:
                await self._flush_publication_queue_locked(updated.session_id)
            return self.store.segment(updated.id)

    async def _flush_publication_queue_locked(
        self, session_id: UUID
    ) -> list[LiveSegment]:
        published: list[LiveSegment] = []
        while True:
            pending = [
                segment
                for segment in self.store.segments(session_id)
                if not segment.published
            ]
            if not pending or pending[0].stage != "queued":
                break
            published.append(await self._publish_ready_segment(pending[0]))
        return published

    async def _flush_publication_queue(self, session_id: UUID) -> list[LiveSegment]:
        async with self._publication_locks[session_id]:
            return await self._flush_publication_queue_locked(session_id)

    def _record_stable_tokens(
        self,
        session_id: UUID,
        tokens: list[StableAsrToken],
    ) -> None:
        """Merge decoder tokens into one monotonic cross-manager timeline.

        A handoff manager can replay a short piece of the preceding manager's
        audio.  Its token timestamps therefore overlap the existing ledger.
        Match that overlap by normalized identity and time, and treat strongly
        overlapping alternatives as revisions of one spoken token rather than
        appending both versions.  This keeps manager ownership out of semantic
        caption ownership.
        """

        if not tokens:
            return
        ledger = self._stable_token_ledgers[session_id]
        for token in tokens:
            normalized = normalize_arabic(token.text)
            if not normalized:
                continue
            duplicate_index = next(
                (
                    index
                    for index, existing in enumerate(ledger)
                    if normalize_arabic(existing.text) == normalized
                    and abs(existing.start_seconds - token.start_seconds) <= 0.18
                    and abs(existing.end_seconds - token.end_seconds) <= 0.28
                ),
                None,
            )
            if duplicate_index is None:
                token_duration = max(
                    0.04, token.end_seconds - token.start_seconds
                )
                token_midpoint = (
                    token.start_seconds + token.end_seconds
                ) / 2
                revised_index = next(
                    (
                        index
                        for index, existing in enumerate(ledger)
                        if abs(
                            (
                                existing.start_seconds
                                + existing.end_seconds
                            )
                            / 2
                            - token_midpoint
                        )
                        <= 0.12
                        and (
                            max(
                                0.0,
                                min(existing.end_seconds, token.end_seconds)
                                - max(
                                    existing.start_seconds,
                                    token.start_seconds,
                                ),
                            )
                            / min(
                                token_duration,
                                max(
                                    0.04,
                                    existing.end_seconds
                                    - existing.start_seconds,
                                ),
                            )
                        )
                        >= 0.65
                    ),
                    None,
                )
                if revised_index is None:
                    ledger.append(token)
                else:
                    existing = ledger[revised_index]
                    existing_posterior = existing.posterior or 0.0
                    token_posterior = token.posterior or 0.0
                    if (
                        not existing.stable
                        or (
                            token.stable
                            and token_posterior >= existing_posterior + 0.05
                        )
                    ):
                        ledger[revised_index] = token
            elif token.stable:
                ledger[duplicate_index] = token
        ledger.sort(key=lambda item: (item.start_seconds, item.end_seconds))
        newest = ledger[-1].end_seconds
        self._stable_token_ledgers[session_id] = [
            token for token in ledger if token.end_seconds >= newest - 120
        ]

    @staticmethod
    def _trim_timed_single_word_replay(
        current: LiveSegment,
        incoming_text: str,
        hypothesis: EngineHypothesis,
    ) -> str:
        """Remove a one-word replay only when audio time proves it is overlap."""

        left_words = current.arabic_text.split()
        right_words = incoming_text.split()
        if not left_words or not right_words or not hypothesis.stable_tokens:
            return incoming_text
        first_token = hypothesis.stable_tokens[0]
        if first_token.start_seconds >= current.end_seconds - 0.05:
            return incoming_text
        if normalize_arabic(left_words[-1]) != normalize_arabic(right_words[0]):
            return incoming_text
        return " ".join(right_words[1:])

    def _aligned_token_timeline(
        self,
        session_id: UUID,
        segment: LiveSegment,
    ) -> tuple[list[StableAsrToken], dict[int, int]]:
        """Align transient decoder tokens with persisted caption words.

        The ledger can contain tokens from both native managers and small
        verification overlaps.  Sequence alignment yields a monotonic mapping
        from ledger indexes to the current assembling caption's word indexes
        without changing the caption text itself.
        """

        words = segment.arabic_text.split()
        if not words:
            return [], {}
        timeline = [
            token
            for token in self._stable_token_ledgers[session_id]
            if token.end_seconds >= segment.start_seconds - 0.18
            and token.start_seconds <= segment.end_seconds + 0.18
        ]
        if not timeline:
            return [], {}
        ledger_words = [normalize_arabic(token.text) for token in timeline]
        caption_words = [normalize_arabic(word) for word in words]
        matcher = SequenceMatcher(
            None,
            ledger_words,
            caption_words,
            autojunk=False,
        )
        mapping: dict[int, int] = {}
        for ledger_start, caption_start, size in matcher.get_matching_blocks():
            for offset in range(size):
                mapping[ledger_start + offset] = caption_start + offset
        return timeline, mapping

    @staticmethod
    def _caption_boundary_for_timeline_index(
        timeline_index: int,
        mapping: dict[int, int],
    ) -> int | None:
        """Map a pause between decoder tokens to a caption word boundary."""

        before = [
            (ledger_index, caption_index)
            for ledger_index, caption_index in mapping.items()
            if ledger_index < timeline_index
        ]
        after = [
            (ledger_index, caption_index)
            for ledger_index, caption_index in mapping.items()
            if ledger_index >= timeline_index
        ]
        left_boundary = (
            max(before, key=lambda item: item[0])[1] + 1 if before else None
        )
        right_boundary = (
            min(after, key=lambda item: item[0])[1] if after else None
        )
        if left_boundary is not None and right_boundary is not None:
            if left_boundary == right_boundary:
                return left_boundary
            # An unmatched decoder revision may sit beside the pause.  Prefer
            # the first matched word after it while preserving monotonicity.
            if abs(left_boundary - right_boundary) <= 1:
                return right_boundary
            return None
        return left_boundary if left_boundary is not None else right_boundary

    def _token_pause_indices(
        self,
        session_id: UUID,
        segment: LiveSegment,
        hypothesis: EngineHypothesis,
        left_count: int,
    ) -> tuple[dict[int, float], dict[int, float]]:
        pauses: dict[int, float] = {}
        boundary_times: dict[int, float] = {}
        words = segment.arabic_text.split()
        timeline, mapping = self._aligned_token_timeline(session_id, segment)
        # Every matched token start is a usable audio cut point even when the
        # semantic winner is not the strongest physical pause.
        for ledger_index, word_index in mapping.items():
            if 0 < word_index < len(words):
                boundary_times.setdefault(
                    word_index,
                    timeline[ledger_index].start_seconds,
                )
        retained: deque[_PauseCandidate] = deque(maxlen=48)
        for candidate in self._pause_candidates[session_id]:
            if candidate.end_seconds > segment.end_seconds + 0.25:
                retained.append(candidate)
                continue
            if candidate.end_seconds < segment.start_seconds - 0.25:
                continue
            # Keep pauses belonging to the current assembling unit.  A medium
            # candidate may need several later words before it can be safely
            # promoted, potentially after another acoustic final.
            retained.append(candidate)
            timeline_index = next(
                (
                    index
                    for index, token in enumerate(timeline)
                    if token.start_seconds >= candidate.end_seconds - 0.08
                ),
                None,
            )
            if timeline_index is None or timeline_index <= 0:
                continue
            caption_index = self._caption_boundary_for_timeline_index(
                timeline_index,
                mapping,
            )
            if (
                caption_index is None
                or caption_index <= 0
                or caption_index >= len(words)
            ):
                continue
            pauses[caption_index] = max(
                pauses.get(caption_index, 0.0),
                candidate.duration_seconds,
            )
            boundary_times[caption_index] = candidate.start_seconds
        self._pause_candidates[session_id] = retained
        if hypothesis.boundary_pause_seconds and left_count > 0 and not pauses:
            pauses[left_count] = max(
                pauses.get(left_count, 0.0), hypothesis.boundary_pause_seconds
            )
            boundary_times.setdefault(left_count, hypothesis.start_seconds)
        return pauses, boundary_times

    async def partial(self, session_id: UUID, hypothesis: EngineHypothesis) -> None:
        self._record_stable_tokens(session_id, hypothesis.stable_tokens)
        key = (session_id, hypothesis.utterance_id or "")
        now = time.monotonic()
        if now - self._last_partial_event_at.get(key, 0.0) < 0.5:
            return
        self._last_partial_event_at[key] = now
        if (hypothesis.stable_text or "").strip():
            # Stable speech from the standby manager is continuation evidence,
            # even when it is only one word (for example ``حتى``).  Speech can
            # begin during the replay overlap *before* the previous final
            # schedules its settle task, so the speech-start callback alone
            # cannot prevent that newly-created timer from firing.  Cancelling
            # here closes that race and lets the following stable words decide
            # semantic ownership instead of finalizing a clipped prefix.
            self._cancel_semantic_settle(session_id)
        completed = await self._confirm_semantic_boundary_from_partial(
            session_id,
            hypothesis,
        )
        self.broker.publish(
            session_id,
            "asr.partial",
            {
                "text": hypothesis.text,
                "stable_text": hypothesis.stable_text,
                "utterance_id": hypothesis.utterance_id,
                "provider": hypothesis.provider,
                "confidence": hypothesis.confidence,
                "start_seconds": hypothesis.start_seconds,
                "end_seconds": hypothesis.end_seconds,
                "decode_latency_ms": hypothesis.asr_latency_ms,
                "first_token_ms": hypothesis.first_token_ms,
                "first_stable_token_ms": hypothesis.first_stable_token_ms,
                "chunk_inference_ms": hypothesis.chunk_inference_ms,
            },
        )
        if completed is not None:
            task = asyncio.create_task(self.enrich(completed.id))
            self._track_enrichment(task, session_id, completed.id)

    async def _confirm_semantic_boundary_from_partial(
        self,
        session_id: UUID,
        hypothesis: EngineHypothesis,
    ) -> LiveSegment | None:
        """Resolve token ownership as soon as stable right context arrives.

        A standby manager starts with replayed audio, so its nominal start time
        can precede the preceding acoustic final.  That overlap must not make
        us ignore its genuinely new stable words.  Evaluate the combined token
        timeline, but persist only words already present in an acoustic final.
        """

        stable = " ".join((hypothesis.stable_text or "").split()).strip()
        if len(boundary_tokens(stable)) < 2:
            return None
        async with self._semantic_locks[session_id]:
            pending_id = self._semantic_pending.get(session_id)
            if pending_id is None:
                return None
            current = self.store.segment(pending_id)
            if current.stage != "assembling":
                return None
            decision = self._semantic_candidates.get(session_id)
            if decision is None:
                return None
            current_words = current.arabic_text.split()
            combined_text = join_semantic_arabic(current.arabic_text, stable)
            combined_words = combined_text.split()
            overlap_reconciled = len(combined_words) < (
                len(current_words) + len(stable.split())
            )
            projected = current.model_copy(
                update={
                    "arabic_text": combined_text,
                    "end_seconds": max(current.end_seconds, hypothesis.end_seconds),
                }
            )
            pause_indices, boundary_times = self._token_pause_indices(
                session_id,
                projected,
                hypothesis,
                len(current_words),
            )
            reconciliation = reconcile_token_boundary(
                combined_text,
                acoustic_seam=len(current_words),
                pause_candidates=pause_indices,
                window_tokens=24,
                typical_pause=typical_pause_seconds(
                    self._pause_profiles[session_id]
                ),
            )
            if (
                reconciliation is not None
                and reconciliation.confirmed
                and reconciliation.split_index <= len(current_words)
            ):
                split_index = reconciliation.split_index
                if split_index < len(current_words):
                    # The right-context partial is evidence only.  Carry the
                    # words already owned by the current acoustic finals into
                    # the next assembling unit; its later final will append the
                    # still-developing words exactly once.
                    owned_reconciliation = TokenBoundaryReconciliation(
                        split_index=split_index,
                        left_text=" ".join(current_words[:split_index]),
                        right_text=" ".join(current_words[split_index:]),
                        score=reconciliation.score,
                        margin=reconciliation.margin,
                        confirmed=True,
                        reason=reconciliation.reason,
                    )
                    split = self._split_reconciled_locked(
                        session_id,
                        current.id,
                        owned_reconciliation,
                        boundary_seconds=boundary_times.get(split_index),
                        utterance_id=hypothesis.utterance_id,
                    )
                    if split is not None:
                        return split[0]
                else:
                    scored = score_boundary(current.arabic_text)
                    confirmed = SemanticBoundaryDecision(
                        score=reconciliation.score,
                        reason=reconciliation.reason,
                        kind="natural",
                        incomplete=scored.incomplete,
                        token_count=scored.token_count,
                        continuation_likely=False,
                        pause_seconds=decision.pause_seconds,
                        typical_pause_seconds=decision.typical_pause_seconds,
                    )
                    return self._finalize_semantic_locked(
                        session_id,
                        current.id,
                        confirmed,
                    )

            if right_context_continues(stable) or overlap_reconciled:
                # The new manager is completing the current thought or revising
                # its last overlap word.  Do not let the old no-resume timer
                # publish the left side while these stable words are visible.
                self._cancel_semantic_settle(session_id)
                return None
            continuing_quran = references.has_likely_quran_continuation(
                current.arabic_text
            )
            completed_quran = references.has_complete_quran_ending(
                current.arabic_text
            )
            if not right_context_confirms_boundary(
                current.arabic_text,
                stable,
                decision,
                continuing_sacred_text=continuing_quran,
                completed_sacred_text=completed_quran,
            ):
                return None
            confirmed = SemanticBoundaryDecision(
                score=max(0.78, decision.score),
                reason=f"{decision.reason}+stable_right_context",
                kind="natural",
                incomplete=False,
                token_count=decision.token_count,
                continuation_likely=False,
                pause_seconds=decision.pause_seconds,
                typical_pause_seconds=decision.typical_pause_seconds,
            )
            return self._finalize_semantic_locked(
                session_id,
                current.id,
                confirmed,
            )

    async def final(
        self,
        session_id: UUID,
        hypothesis: EngineHypothesis,
        *,
        wait_for_continuation: bool = False,
    ) -> LiveSegment:
        text = " ".join(hypothesis.text.split())
        if not text:
            raise ValueError("Final transcript is empty")
        self._last_partial_event_at.pop(
            (session_id, hypothesis.utterance_id or ""),
            None,
        )
        if wait_for_continuation:
            return await self._semantic_final(session_id, hypothesis, text)
        segment = LiveSegment(
            session_id=session_id,
            arabic_text=text,
            stage="final",
            asr_provider=hypothesis.provider,
            asr_candidates=hypothesis.candidates,
            asr_uncertainty_reasons=hypothesis.uncertainty_reasons,
            review_reasons=hypothesis.uncertainty_reasons,
            confidence=hypothesis.confidence,
            start_seconds=hypothesis.start_seconds,
            end_seconds=hypothesis.end_seconds,
            asr_latency_ms=hypothesis.asr_latency_ms,
            stage_timings_ms={
                **asr_signal_timings(hypothesis),
                **{
                    key: value
                    for key, value in {
                        "asr_first_token": hypothesis.first_token_ms,
                        "asr_first_stable_token": hypothesis.first_stable_token_ms,
                        "asr_chunk_inference": hypothesis.chunk_inference_ms,
                        "asr_endpoint_to_final": hypothesis.endpoint_to_final_ms,
                    }.items()
                    if value is not None
                },
            },
        )
        self.store.create_segment(segment)
        self.broker.publish(
            session_id,
            "asr.final",
            {
                "segment": segment.model_dump(mode="json"),
                "utterance_id": hypothesis.utterance_id,
            },
            segment_id=segment.id,
            revision=segment.revision,
        )
        task = asyncio.create_task(self.enrich(segment.id))
        self._track_enrichment(task, session_id, segment.id)
        return segment

    async def _semantic_final(
        self,
        session_id: UUID,
        hypothesis: EngineHypothesis,
        text: str,
    ) -> LiveSegment:
        flush_now = False
        finalized_before: LiveSegment | None = None
        finalized_quran: LiveSegment | None = None
        finalized_reconciled: LiveSegment | None = None
        reconciliation = None
        reconciliation_boundary_times: dict[int, float] = {}
        self._record_stable_tokens(session_id, hypothesis.stable_tokens)
        if session_id in self._sessions_with_audio_gap:
            hypothesis.uncertainty_reasons = list(
                dict.fromkeys(
                    [*hypothesis.uncertainty_reasons, "asr_audio_gap"]
                )
            )
            self._sessions_with_audio_gap.discard(session_id)
        hypothesis.uncertainty_reasons = [
            reason
            for reason in hypothesis.uncertainty_reasons
            if reason != "asr_forced_boundary"
        ]
        async with self._semantic_locks[session_id]:
            self._cancel_semantic_settle(session_id)
            pending_id = self._semantic_pending.get(session_id)
            current = self.store.segment(pending_id) if pending_id is not None else None
            acoustic_seam = (
                len(current.arabic_text.split())
                if current is not None and current.stage == "assembling"
                else 0
            )
            if current is not None and current.stage == "assembling":
                text = self._trim_timed_single_word_replay(
                    current,
                    text,
                    hypothesis,
                )
                merged_candidates = []
                existing_candidates = {
                    candidate.provider: candidate
                    for candidate in current.asr_candidates
                }
                for candidate in hypothesis.candidates:
                    earlier = existing_candidates.get(candidate.provider)
                    if earlier is None:
                        continue
                    merged_candidates.append(
                        candidate.model_copy(
                            update={
                                "text": join_semantic_arabic(
                                    earlier.text,
                                    candidate.text,
                                ),
                                "latency_ms": (
                                    (earlier.latency_ms or 0)
                                    + (candidate.latency_ms or 0)
                                )
                                or None,
                                "selected": (earlier.selected or candidate.selected),
                            }
                        )
                    )
                confidences = [
                    value
                    for value in (current.confidence, hypothesis.confidence)
                    if value is not None
                ]
                segment = self.store.update_segment(
                    current.id,
                    arabic_text=join_semantic_arabic(
                        current.arabic_text,
                        text,
                    ),
                    asr_provider=(
                        current.asr_provider
                        if current.asr_provider == hypothesis.provider
                        else (f"{current.asr_provider} + " f"{hypothesis.provider}")
                    ),
                    asr_candidates=merged_candidates,
                    asr_uncertainty_reasons=list(
                        dict.fromkeys(
                            [
                                *current.asr_uncertainty_reasons,
                                *hypothesis.uncertainty_reasons,
                            ]
                        )
                    ),
                    review_reasons=list(
                        dict.fromkeys(
                            [
                                *current.review_reasons,
                                *hypothesis.uncertainty_reasons,
                            ]
                        )
                    ),
                    verification_status=(
                        "pending"
                        if self.store.session(session_id).asr_engine == "adaptive"
                        else "confirmed"
                    ),
                    confidence=min(confidences) if confidences else None,
                    end_seconds=max(
                        current.end_seconds,
                        hypothesis.end_seconds,
                    ),
                    asr_latency_ms=(
                        (current.asr_latency_ms or 0) + (hypothesis.asr_latency_ms or 0)
                    )
                    or None,
                    stage_timings_ms={
                        **merge_asr_signal_timings(
                            current.stage_timings_ms,
                            asr_signal_timings(hypothesis),
                        ),
                        **{
                            key: value
                            for key, value in {
                                "asr_first_token": hypothesis.first_token_ms,
                                "asr_first_stable_token": hypothesis.first_stable_token_ms,
                                "asr_chunk_inference": hypothesis.chunk_inference_ms,
                                "asr_endpoint_to_final": hypothesis.endpoint_to_final_ms,
                            }.items()
                            if value is not None
                        },
                    },
                )
            else:
                first_stable_start = (
                    hypothesis.stable_tokens[0].start_seconds
                    if hypothesis.stable_tokens
                    else hypothesis.start_seconds
                )
                segment = LiveSegment(
                    session_id=session_id,
                    arabic_text=text,
                    stage="assembling",
                    asr_provider=hypothesis.provider,
                    asr_candidates=hypothesis.candidates,
                    asr_uncertainty_reasons=hypothesis.uncertainty_reasons,
                    review_reasons=hypothesis.uncertainty_reasons,
                    verification_status=(
                        "pending"
                        if self.store.session(session_id).asr_engine == "adaptive"
                        else "confirmed"
                    ),
                    confidence=hypothesis.confidence,
                    start_seconds=first_stable_start,
                    end_seconds=hypothesis.end_seconds,
                    asr_latency_ms=hypothesis.asr_latency_ms,
                    stage_timings_ms={
                        **asr_signal_timings(hypothesis),
                        **{
                            key: value
                            for key, value in {
                                "asr_first_token": hypothesis.first_token_ms,
                                "asr_first_stable_token": hypothesis.first_stable_token_ms,
                                "asr_chunk_inference": hypothesis.chunk_inference_ms,
                                "asr_endpoint_to_final": hypothesis.endpoint_to_final_ms,
                            }.items()
                            if value is not None
                        },
                    },
                )
                self.store.create_segment(segment)
                self._semantic_pending[session_id] = segment.id
                self._ensure_semantic_hard_deadline(
                    session_id,
                    segment.id,
                )

            if session_id in self._semantic_wait_degraded:
                self._semantic_wait_degraded.discard(session_id)
                self.broker.publish(
                    session_id,
                    "pipeline.recovered",
                    {"component": "semantic_assembly"},
                )

            self._attach_semantic_audio(
                session_id,
                segment.id,
                hypothesis.utterance_id,
            )
            pause_indices, reconciliation_boundary_times = self._token_pause_indices(
                session_id,
                segment,
                hypothesis,
                acoustic_seam,
            )
            reconciliation = reconcile_token_boundary(
                segment.arabic_text,
                acoustic_seam=acoustic_seam,
                pause_candidates=pause_indices,
                window_tokens=24,
                typical_pause=typical_pause_seconds(
                    self._pause_profiles[session_id]
                ),
            )
            if (
                reconciliation is not None
                and references.has_likely_quran_continuation(
                    reconciliation.left_text
                )
                and not references.has_complete_quran_ending(
                    reconciliation.left_text
                )
            ):
                reconciliation = None
            combined_token_count = len(boundary_tokens(segment.arabic_text))
            previous_best = self._semantic_best_token_boundary.get(session_id)
            if (
                reconciliation is not None
                and (
                    previous_best is None
                    or reconciliation.score > previous_best.score
                )
            ):
                self._semantic_best_token_boundary[session_id] = reconciliation
                previous_best = reconciliation
            if (
                previous_best is not None
                and not previous_best.confirmed
                and combined_token_count >= self.semantic_soft_tokens
            ):
                words = segment.arabic_text.split()
                if 2 <= previous_best.split_index <= len(words) - 3:
                    reconciliation = TokenBoundaryReconciliation(
                        split_index=previous_best.split_index,
                        left_text=" ".join(
                            words[: previous_best.split_index]
                        ).strip(),
                        right_text=" ".join(
                            words[previous_best.split_index :]
                        ).strip(),
                        score=previous_best.score,
                        margin=previous_best.margin,
                        confirmed=False,
                        reason=previous_best.reason,
                    )
            if (
                reconciliation is not None
                and not reconciliation.confirmed
                and not looks_incomplete(reconciliation.left_text)
                and (
                    (
                        combined_token_count >= self.semantic_soft_tokens
                        and reconciliation.score >= 0.64
                    )
                    or (
                        combined_token_count >= self.semantic_max_tokens
                        and reconciliation.score >= 0.56
                    )
                )
            ):
                reconciliation = TokenBoundaryReconciliation(
                    split_index=reconciliation.split_index,
                    left_text=reconciliation.left_text,
                    right_text=reconciliation.right_text,
                    score=reconciliation.score,
                    margin=reconciliation.margin,
                    confirmed=True,
                    reason=(
                        "long_unit_best_available_break:"
                        if combined_token_count >= self.semantic_max_tokens
                        else "long_unit_best_break:"
                    )
                    + reconciliation.reason,
                )
            quran_split = self._split_completed_quran_suffix_locked(
                session_id,
                segment.id,
                utterance_id=hypothesis.utterance_id,
            )
            semantic_split_handled = False
            if quran_split is not None:
                finalized_quran, segment = quran_split
                semantic_split_handled = True
            elif reconciliation is not None and reconciliation.confirmed:
                reconciled_split = self._split_reconciled_locked(
                    session_id,
                    segment.id,
                    reconciliation,
                    boundary_seconds=reconciliation_boundary_times.get(
                        reconciliation.split_index
                    ),
                    utterance_id=hypothesis.utterance_id,
                )
                if reconciled_split is not None:
                    finalized_reconciled, segment = reconciled_split
                    semantic_split_handled = True
            if not semantic_split_handled:
                self.broker.publish(
                    session_id,
                    "asr.final",
                    {
                        "segment": segment.model_dump(mode="json"),
                        "semantic_pending": True,
                        "utterance_id": hypothesis.utterance_id,
                    },
                    segment_id=segment.id,
                    revision=segment.revision,
                )
                pause_profile = self._pause_profiles[session_id]
                if hypothesis.boundary_pause_seconds:
                    pause_profile.append(hypothesis.boundary_pause_seconds)
                completed_quran = references.has_complete_quran_ending(
                    segment.arabic_text
                )
                continuing_quran = bool(
                    not completed_quran
                    and references.has_likely_quran_continuation(segment.arabic_text)
                )
                decision = score_boundary(
                    segment.arabic_text,
                    pause_seconds=hypothesis.boundary_pause_seconds,
                    typical_pause=typical_pause_seconds(pause_profile),
                    boundary_reason=hypothesis.boundary_reason,
                    completed_sacred_text=completed_quran,
                    continuing_sacred_text=continuing_quran,
                )
                self._semantic_candidates[session_id] = decision
                flush_now = bool(
                    hypothesis.boundary_reason == "close"
                    or decision.kind == "emergency"
                    or (
                        decision.kind == "soft"
                        and decision.score >= 0.55
                        and decision.token_count >= self.semantic_soft_tokens
                    )
                )
                if not flush_now:
                    # Every acoustic final gets a deterministic semantic grace.
                    # Syntax chooses the longer or shorter grace; it no longer
                    # decides whether a caption is allowed to settle at all.
                    self._schedule_semantic_settle(
                        session_id,
                        segment.id,
                        decision,
                    )
        for completed in (
            finalized_before,
            finalized_quran,
            finalized_reconciled,
        ):
            if completed is None:
                continue
            task = asyncio.create_task(self.enrich(completed.id))
            self._track_enrichment(task, session_id, completed.id)
        if flush_now:
            await self.flush_semantic_unit(
                session_id,
                expected_segment_id=segment.id,
            )
            return self.store.segment(segment.id)
        return segment

    async def _maybe_adaptive_refine(
        self,
        segment: LiveSegment,
        *,
        sacred_near_match: bool = False,
        sacred_reference_scores: dict[tuple[str, str], float] | None = None,
    ) -> tuple[LiveSegment, bool]:
        """Verify every completed semantic unit in the Verified mode."""

        audio = self._semantic_audio.pop(segment.id, None)
        if audio is None:
            if self.store.session(segment.session_id).asr_engine == "adaptive":
                segment = self.store.update_segment(
                    segment.id,
                    verification_status="confirmed",
                    verification_provider=segment.asr_provider,
                )
            return segment, False
        try:
            session = self.store.session(segment.session_id)
            if session.asr_engine != "adaptive" or self.adaptive_finalizer is None:
                if session.asr_engine != "adaptive":
                    segment = self.store.update_segment(
                        segment.id,
                        verification_status="confirmed",
                        verification_provider=segment.asr_provider,
                    )
                return segment, False
            triggers = list(segment.asr_uncertainty_reasons)
            if sacred_near_match:
                triggers.append("asr_sacred_text_near_match")
            risk = self.asr_selector.verification_decision(
                segment,
                sacred_near_match=sacred_near_match,
                force=True,
            )
            segment = self.store.update_segment(
                segment.id,
                stage_timings_ms={
                    **segment.stage_timings_ms,
                    "asr_risk_score_milli": round(risk.risk_score * 1000),
                },
            )
            status = await self.adaptive_finalizer.status()
            if not status.get("available"):
                current = self.store.update_segment(
                    segment.id,
                    verification_status="timed_out",
                    verification_provider=segment.asr_provider,
                )
                self._publish_verification(current, similarity=None, changed=False)
                return current, False
            started = time.perf_counter()
            try:
                # Verified mode means verification, not a two-second best
                # effort. The sidecar owns a bounded transport timeout, while
                # the pipeline lets every serial semantic-unit request finish.
                # Cancelling at two seconds previously left the shielded local
                # request running, opened its circuit, and caused every unit
                # behind it to be skipped as "timed out".
                cohere = await self.adaptive_finalizer.transcribe(
                    bytes(audio),
                    session.source_locale,
                    None,
                )
            except Exception:
                # An optional refinement miss is telemetry, not a pipeline
                # incident and must never replace a healthy Nemotron result.
                current = self.store.segment(segment.id)
                updated = self.store.update_segment(
                        current.id,
                        verification_status="timed_out",
                        verification_provider=current.asr_provider,
                        stage_timings_ms={
                            **current.stage_timings_ms,
                            "cohere_invocation": int(
                                (time.perf_counter() - started) * 1000
                            ),
                        },
                    )
                self._publish_verification(updated, similarity=None, changed=False)
                return updated, False

            nemo_tokens = normalize_arabic(segment.arabic_text).split()
            cohere_text = sanitize_asr_transcript(cohere.text)
            if (segment.boundary_reason or "").startswith(
                "completed_quran_verse:"
            ):
                # The transient verification audio is divided without word
                # timestamps, so it deliberately carries a tiny edge overlap.
                # Never let that overlap move the next ayah/speech words back
                # into the completed Quran unit.
                cohere_split = references.completed_quran_prefix_split(
                    cohere_text,
                    max_suffix_tokens=10,
                )
                if cohere_split is not None:
                    cohere_prefix, _cohere_suffix, cohere_reference = cohere_split
                    expected_reference = segment.boundary_reason.partition(":")[2]
                    if cohere_reference == expected_reference:
                        cohere_text = cohere_prefix
            cohere_tokens = normalize_arabic(cohere_text).split()
            if verifier_repetition_hallucination(cohere_text) or not cohere_tokens or (
                len(cohere_tokens) < 0.8 * max(1, len(nemo_tokens))
            ):
                current = self.store.segment(segment.id)
                updated = self.store.update_segment(
                        current.id,
                        verification_status="confirmed",
                        verification_provider=current.asr_provider,
                        stage_timings_ms={
                            **current.stage_timings_ms,
                            "cohere_invocation": int(
                                (time.perf_counter() - started) * 1000
                            ),
                        },
                    )
                self._publish_verification(updated, similarity=None, changed=False)
                return updated, False
            sacred_reference_score = 0.0
            cohere_sacred_score = 0.0
            if sacred_reference_scores:
                try:
                    cohere_references = await asyncio.wait_for(
                        run_in_threadpool(
                            self._detect_references_bounded,
                            cohere_text,
                            cohere.confidence if cohere.confidence is not None else 0.8,
                            self.reference_live_budget_seconds * 0.9,
                        ),
                        timeout=self.reference_live_budget_seconds,
                    )
                    cohere_scores = {
                        (item.kind, item.reference): item.confidence
                        for item in cohere_references
                        if item.kind in {"quran", "hadith"}
                    }
                    strongest_key = max(
                        sacred_reference_scores,
                        key=sacred_reference_scores.__getitem__,
                    )
                    sacred_reference_score = sacred_reference_scores[strongest_key]
                    cohere_sacred_score = cohere_scores.get(strongest_key, 0.0)
                except Exception:
                    sacred_reference_score = max(sacred_reference_scores.values())
                    cohere_sacred_score = 0.0
            similarity = SequenceMatcher(
                None,
                nemo_tokens,
                cohere_tokens,
                autojunk=False,
            ).ratio()
            if nemo_tokens == cohere_tokens:
                # The specialist confirmed the streaming result.  Keeping two
                # visually identical candidates turns a successful confidence
                # check into pointless moderator work, so resolve the ASR risk
                # here and retain one authoritative transcript.
                confirmed = self.store.update_segment(
                    segment.id,
                    asr_candidates=[],
                    asr_uncertainty_reasons=[],
                    review_reasons=[
                        reason
                        for reason in segment.review_reasons
                        if not reason.startswith("asr_")
                    ],
                    verification_status="confirmed",
                    verification_provider=cohere.provider,
                    stage_timings_ms={
                        **segment.stage_timings_ms,
                        "cohere_invocation": int(
                            (time.perf_counter() - started) * 1000
                        ),
                    },
                )
                self._publish_verification(confirmed, similarity=1.0, changed=False)
                return confirmed, False
            selection = self.asr_selector.choose_candidate(
                segment,
                cohere_text,
                # Verified mode prefers the specialist when it is complete
                # and does not weaken a sacred-text match. The selector still
                # rejects critical-token loss and holds material disagreement.
                risk_score=max(0.50, risk.risk_score),
                nemo_sacred_score=sacred_reference_score,
                cohere_sacred_score=cohere_sacred_score,
            )
            disagreement = selection.hold
            reasons = list(segment.asr_uncertainty_reasons)
            if disagreement:
                reasons.append("asr_engine_disagreement")
            candidates = [
                candidate.model_copy(
                    update={
                        "selected": bool(
                            not selection.use_cohere
                            and candidate.provider == segment.asr_provider
                        )
                    }
                )
                for candidate in segment.asr_candidates
            ]
            if not candidates:
                candidates.append(
                    AsrCandidate(
                        provider=segment.asr_provider,
                        text=segment.arabic_text,
                        latency_ms=segment.asr_latency_ms,
                        selected=not selection.use_cohere,
                    )
                )
            if not any(
                normalize_arabic(candidate.text) == normalize_arabic(cohere_text)
                for candidate in candidates
            ):
                candidates.append(
                    AsrCandidate(
                        provider=cohere.provider,
                        text=cohere_text,
                        latency_ms=cohere.asr_latency_ms,
                        selected=selection.use_cohere,
                    )
                )
            refined = self.store.update_segment(
                segment.id,
                arabic_text=(
                    cohere_text if selection.use_cohere else segment.arabic_text
                ),
                asr_provider=(
                    cohere.provider if selection.use_cohere else segment.asr_provider
                ),
                asr_candidates=candidates,
                asr_uncertainty_reasons=(
                    ["asr_engine_disagreement"] if disagreement else []
                ),
                review_reasons=list(
                    dict.fromkeys(
                        [
                            *[
                                reason
                                for reason in segment.review_reasons
                                if not reason.startswith("asr_")
                            ],
                            *(["asr_engine_disagreement"] if disagreement else []),
                        ]
                    )
                ),
                verification_status=(
                    "review_required"
                    if disagreement
                    else "replaced"
                    if selection.use_cohere
                    else "confirmed"
                ),
                verification_provider=(
                    cohere.provider if selection.use_cohere else segment.asr_provider
                ),
                asr_latency_ms=(
                    cohere.asr_latency_ms
                    if selection.use_cohere
                    else segment.asr_latency_ms
                ),
                stage_timings_ms={
                    **segment.stage_timings_ms,
                    "cohere_invocation": int(
                        (time.perf_counter() - started) * 1000
                    ),
                    "asr_candidate_advantage_milli": round(
                        selection.advantage * 1000
                    ),
                },
            )
            self.store.audit(
                segment.session_id,
                "asr.adaptive_refined",
                "pipeline",
                {
                    "segment_id": str(segment.id),
                    "triggers": triggers,
                    "normalized_similarity": round(similarity, 4),
                    "held_for_disagreement": disagreement,
                    "selector_version": self.asr_selector.version,
                    "risk_score": round(risk.risk_score, 4),
                    "candidate_advantage": selection.advantage,
                    "selected_provider": (
                        cohere.provider
                        if selection.use_cohere
                        else segment.asr_provider
                    ),
                    "selection_reason": selection.reason,
                },
            )
            self._publish_verification(
                refined,
                similarity=similarity,
                changed=selection.use_cohere,
            )
            return refined, selection.use_cohere
        finally:
            self._erase_audio(audio)

    def _publish_verification(
        self,
        segment: LiveSegment,
        *,
        similarity: float | None,
        changed: bool,
    ) -> None:
        selected = segment.arabic_text.split()
        alternative = next(
            (
                candidate.text.split()
                for candidate in segment.asr_candidates
                if normalize_arabic(candidate.text)
                != normalize_arabic(segment.arabic_text)
            ),
            [],
        )
        changed_tokens: list[dict[str, Any]] = []
        if alternative:
            matcher = SequenceMatcher(
                None,
                [normalize_arabic(token) for token in selected],
                [normalize_arabic(token) for token in alternative],
                autojunk=False,
            )
            for operation, left_start, left_end, right_start, right_end in matcher.get_opcodes():
                if operation == "equal":
                    continue
                changed_tokens.append(
                    {
                        "operation": operation,
                        "selected": selected[left_start:left_end],
                        "alternative": alternative[right_start:right_end],
                    }
                )
        self.broker.publish(
            segment.session_id,
            "asr.verification_ready",
            {
                "segment": segment.model_dump(mode="json"),
                "status": segment.verification_status,
                "changed": changed,
                "normalized_similarity": similarity,
                "changed_tokens": changed_tokens,
            },
            segment_id=segment.id,
            revision=segment.revision,
        )

    async def enrich(
        self,
        segment_id: UUID,
        moderator_translations: dict[TargetLocale, str] | None = None,
        requested_locales: list[TargetLocale] | None = None,
        announce_start: bool = True,
        approved_reference: LiveReference | None = None,
        preserve_publication: bool = False,
    ) -> LiveSegment:
        """Process semantic bundles in source order while using both MT slots."""
        session_id = self.store.segment(segment_id).session_id
        async with self._bundle_locks[session_id]:
            return await self._enrich_bundle(
                segment_id,
                moderator_translations=moderator_translations,
                requested_locales=requested_locales,
                announce_start=announce_start,
                approved_reference=approved_reference,
                preserve_publication=preserve_publication,
            )

    async def _enrich_bundle(
        self,
        segment_id: UUID,
        moderator_translations: dict[TargetLocale, str] | None = None,
        requested_locales: list[TargetLocale] | None = None,
        announce_start: bool = True,
        approved_reference: LiveReference | None = None,
        preserve_publication: bool = False,
    ) -> LiveSegment:
        async with self._segment_locks[segment_id]:
            enrichment_started = time.perf_counter()
            segment = self.store.segment(segment_id)
            session = self.store.session(segment.session_id)
            if (
                segment.bundle_status != "preparing"
                or segment.review_deadline_at is not None
            ):
                segment = self.store.update_segment(
                    segment.id,
                    bundle_status="preparing",
                    review_deadline_at=None,
                )
            ordered_segments = self.store.segments(session.id)
            current_index = next(
                (
                    index
                    for index, item in enumerate(ordered_segments)
                    if item.id == segment.id
                ),
                len(ordered_segments),
            )
            # Context follows the actual speech order. A reviewer countdown on
            # the previous unit must not deprive the next translation of it.
            previous_segments = ordered_segments[:current_index]
            previous = {}
            for locale in session.target_locales:
                prior = next(
                    (
                        item
                        for item in reversed(previous_segments)
                        if item.translations.get(locale) and item.stage != "assembling"
                    ),
                    None,
                )
                previous[locale] = (
                    f"Previous Arabic: {prior.arabic_text}\n"
                    f"Previous {locale} translation: {prior.translations[locale]}"
                    if prior is not None
                    else ""
                )
            early_locales: set[TargetLocale] = set()
            reference_started = time.perf_counter()
            reference_lookup_task = asyncio.create_task(
                run_in_threadpool(
                    self._detect_references_bounded,
                    segment.arabic_text,
                    segment.confidence if segment.confidence is not None else 0.8,
                    self.reference_live_budget_seconds * 0.9,
                )
            )
            done, _pending = await asyncio.wait(
                {reference_lookup_task},
                timeout=self.reference_live_budget_seconds,
            )
            if done:
                try:
                    raw_references = reference_lookup_task.result()
                except Exception as exc:
                    raw_references = exc
            else:
                raw_references = TimeoutError("Reference live budget exceeded")
                self._continue_reference_discovery(
                    segment.id,
                    reference_lookup_task,
                )
            reference_latency_ms = int((time.perf_counter() - reference_started) * 1000)
            live_references: list[LiveReference] = []
            if not isinstance(raw_references, BaseException):
                live_references = self._resolve_live_references(
                    segment.arabic_text,
                    [
                        self._to_live_reference(segment.arabic_text, item)
                        for item in raw_references
                        if item.kind in {"quran", "hadith"}
                    ],
                )
            sacred_near_match = any(
                item.confidence >= 0.86
                and not item.accepted
                and not item.display_verified
                for item in live_references
            )
            segment, refined = await self._maybe_adaptive_refine(
                segment,
                sacred_near_match=sacred_near_match,
                sacred_reference_scores={
                    (item.kind, item.reference): item.confidence
                    for item in live_references
                },
            )
            if refined:
                # The Arabic changed materially, so offsets and sacred scores
                # from the Nemotron candidate are no longer valid. Repeat only
                # the bounded candidate lookup for this exceptional path.
                try:
                    refreshed = await asyncio.wait_for(
                        run_in_threadpool(
                            self._detect_references_bounded,
                            segment.arabic_text,
                            segment.confidence if segment.confidence is not None else 0.8,
                            self.reference_live_budget_seconds * 0.9,
                        ),
                        timeout=self.reference_live_budget_seconds,
                    )
                    live_references = self._resolve_live_references(
                        segment.arabic_text,
                        [
                            self._to_live_reference(segment.arabic_text, item)
                            for item in refreshed
                            if item.kind in {"quran", "hadith"}
                        ],
                    )
                except Exception:
                    live_references = []
                reference_latency_ms = int(
                    (time.perf_counter() - reference_started) * 1000
                )
            if approved_reference:
                found_approved = False
                live_references = [
                    item.model_copy(
                        update={
                            "accepted": (
                                item.kind == approved_reference.kind
                                and item.reference == approved_reference.reference
                            ),
                            "decision": (
                                "auto_verified"
                                if item.kind == approved_reference.kind
                                and item.reference == approved_reference.reference
                                else item.decision
                            ),
                        }
                    )
                    for item in live_references
                ]
                found_approved = any(item.accepted for item in live_references)
                if not found_approved:
                    live_references.append(
                        approved_reference.model_copy(
                            update={
                                "accepted": True,
                                "decision": "auto_verified",
                            }
                        )
                    )

            corrected_arabic, live_references = self._apply_automatic_arabic(
                segment.arabic_text, live_references
            )
            if corrected_arabic != segment.arabic_text:
                segment = self.store.update_segment(
                    segment.id,
                    arabic_text=corrected_arabic,
                    references=live_references,
                    text_runs=self._text_runs(corrected_arabic, live_references),
                )
                self.store.audit(
                    segment.session_id,
                    "reference.auto_applied",
                    "pipeline",
                    {
                        "segment_id": str(segment.id),
                        "references": [
                            item.reference for item in live_references if item.accepted
                        ],
                    },
                )
                self.broker.publish(
                    segment.session_id,
                    "segment.revised",
                    {"segment": segment.model_dump(mode="json")},
                    segment_id=segment.id,
                    revision=segment.revision,
                )

            requested_scope = set(
                session.target_locales
                if requested_locales is None
                else requested_locales
            )
            requested_for_engine = [
                locale
                for locale in session.target_locales
                if locale in requested_scope
                if not (moderator_translations or {}).get(locale)
            ]
            translation_source = segment.arabic_text
            approved_replacements: dict[str, dict[str, str]] = {}
            protected_references = [
                item
                for item in live_references
                if (
                    item.accepted
                    or (
                        item.kind == "quran"
                        and item.display_verified
                        and item.confidence >= 0.98
                        and (item.translation_excerpt_confidence or 0) >= 0.98
                    )
                )
                and item.start_char is not None
                and item.end_char is not None
                and all(
                    item.canonical_translation_replacements.get(locale)
                    or (
                        normalize_arabic(item.detected_text or "")
                        == normalize_arabic(item.canonical_arabic_text or "")
                        and item.canonical_translations.get(locale)
                    )
                    for locale in requested_for_engine
                )
            ]
            for index, item in enumerate(
                sorted(
                    protected_references,
                    key=lambda reference: reference.start_char or 0,
                    reverse=True,
                ),
                start=1,
            ):
                placeholder = f"REFERENCESPAN{index + len(approved_replacements)}"
                start = item.start_char or 0
                end = item.end_char or start
                translation_source = (
                    translation_source[:start] + placeholder + translation_source[end:]
                )
                approved_replacements[placeholder] = {
                    locale: (
                        item.canonical_translation_replacements.get(locale)
                        or item.canonical_translations[locale]
                    )
                    for locale in requested_for_engine
                }
            translation_input, sacred_replacements = references.mask_exact_quran_spans(
                translation_source
            )
            sacred_replacements = {
                **sacred_replacements,
                **approved_replacements,
            }
            retained_translations = {
                locale: text
                for locale, text in segment.translations.items()
                if locale not in requested_for_engine and text
            }
            retained_providers = {
                locale: provider
                for locale, provider in segment.translation_providers.items()
                if locale in retained_translations
            }
            retained_latencies = {
                locale: latency
                for locale, latency in segment.translation_latencies_ms.items()
                if locale in retained_translations
            }
            retained_drafts = {
                locale: draft
                for locale, draft in segment.translation_drafts.items()
                if locale not in requested_for_engine and draft
            }
            retained_warnings = {
                locale: warnings
                for locale, warnings in segment.translation_warnings.items()
                if locale not in requested_for_engine and warnings
            }
            if requested_for_engine:
                # Verification and the fast sacred-text pass can revise the
                # provisional Nemotron text. Only label the caption as
                # translating once its final Arabic source is fixed and the
                # translation request is actually about to start.
                if segment.stage != "translating":
                    segment = self.store.update_segment(
                        segment.id,
                        stage="translating",
                        bundle_status="preparing",
                        review_deadline_at=None,
                    )
                if announce_start:
                    self.broker.publish(
                        session.id,
                        "translation.started",
                        {"segment": segment.model_dump(mode="json")},
                        segment_id=segment.id,
                        revision=segment.revision,
                    )
                translation_session = session.model_copy(
                    update={
                        "target_locale": requested_for_engine[0],
                        "target_locales": requested_for_engine,
                    }
                )
                translation_method = self.translations.translate_many
                translation_kwargs: dict[str, Any] = {
                    "usage_text": segment.arabic_text,
                }
                if "fallback_translations" in inspect.signature(
                    translation_method
                ).parameters:
                    translation_kwargs["fallback_translations"] = (
                        retained_translations
                    )
                if "recovery_drafts" in inspect.signature(
                    translation_method
                ).parameters:
                    translation_kwargs["recovery_drafts"] = {
                        locale: segment.translation_drafts[locale]
                        for locale in requested_for_engine
                        if segment.translation_drafts.get(locale)
                    }
                if "recovery_warnings" in inspect.signature(
                    translation_method
                ).parameters:
                    translation_kwargs["recovery_warnings"] = {
                        locale: segment.translation_warnings[locale]
                        for locale in requested_for_engine
                        if segment.translation_warnings.get(locale)
                    }
                translation_task = asyncio.create_task(
                    translation_method(
                        translation_input,
                        translation_session,
                        previous,
                        sacred_replacements,
                        **translation_kwargs,
                    )
                )
                result = await asyncio.gather(
                    translation_task, return_exceptions=True
                )
                translation_result = result[0]
            else:
                translation_result = TranslationBatchResult({}, {}, {}, {})

            if isinstance(translation_result, TranslationBatchResult):
                generated = translation_result
                manual = moderator_translations or {}
                translation_result = TranslationBatchResult(
                    translations={
                        **retained_translations,
                        **generated.translations,
                        **manual,
                    },
                    providers={
                        **retained_providers,
                        **generated.providers,
                        **{locale: "moderator" for locale in manual},
                    },
                    latencies_ms={
                        **retained_latencies,
                        **generated.latencies_ms,
                    },
                    errors={
                        locale: error
                        for locale, error in generated.errors.items()
                        if locale not in retained_translations and locale not in manual
                    },
                    drafts={
                        **retained_drafts,
                        **generated.drafts,
                    },
                    warnings={
                        **retained_warnings,
                        **generated.warnings,
                    },
                    queue_wait_ms=generated.queue_wait_ms,
                    decode_ms=generated.decode_ms,
                )

            review_reasons = self._review_reasons(
                session, segment, live_references, translation_result
            )
            translations: dict[TargetLocale, str] = {}
            translation_providers: dict[TargetLocale, str] = {}
            translation_latencies: dict[TargetLocale, int] = {}
            translation_errors: dict[TargetLocale, str] = {}
            translation_drafts: dict[TargetLocale, str] = {}
            translation_warnings = {}
            if isinstance(translation_result, TranslationBatchResult):
                translations = dict(translation_result.translations)
                translation_providers = dict(translation_result.providers)
                translation_latencies = dict(translation_result.latencies_ms)
                translation_errors = dict(translation_result.errors)
                translation_drafts = dict(translation_result.drafts)
                translation_warnings = dict(translation_result.warnings)
            elif isinstance(translation_result, BaseException):
                translation_errors = {
                    locale: self.translations._translation_error(
                        "pipeline", translation_result
                    )
                    for locale in requested_for_engine
                }

            whole_utterance_reference = next(
                (
                    item
                    for item in live_references
                    if item.accepted
                    and normalize_arabic(item.detected_text or "")
                    == normalize_arabic(segment.arabic_text)
                    and item.canonical_translations
                ),
                None,
            )
            if whole_utterance_reference:
                for locale in session.target_locales:
                    canonical = (
                        whole_utterance_reference.canonical_translation_replacements.get(
                            locale
                        )
                        or whole_utterance_reference.canonical_translations.get(locale)
                    )
                    if canonical:
                        translations[locale] = canonical
                        translation_providers[locale] = (
                            "canonical:quranenc"
                            if whole_utterance_reference.kind == "quran"
                            else "canonical:hadeethenc"
                        )
                        translation_drafts.pop(locale, None)
                        translation_warnings.pop(locale, None)
                        translation_errors.pop(locale, None)
                canonical_reasons = {
                    f"translation_{locale}_unavailable" for locale in translations
                }
                review_reasons = [
                    reason
                    for reason in review_reasons
                    if reason != "translation_unavailable"
                    and reason not in canonical_reasons
                ]

            has_all_translations = all(
                bool(translations.get(locale)) for locale in session.target_locales
            )
            ready_for_automatic_publication = (
                not preserve_publication
                and session.review_policy == "fast_safe_auto"
                and has_all_translations
                and not review_reasons
            )
            auto_publish_delay_seconds = session.auto_publish_delay_seconds
            auto_publish_at = (
                datetime.now(timezone.utc)
                + timedelta(seconds=auto_publish_delay_seconds)
                if (ready_for_automatic_publication and auto_publish_delay_seconds > 0)
                else None
            )
            automatic_publication_delayed = auto_publish_at is not None
            total_translation_latency = int(
                (time.perf_counter() - enrichment_started) * 1000
            )
            for locale in translations:
                translation_latencies.setdefault(locale, total_translation_latency)
            updated = self.store.update_segment(
                segment.id,
                references=live_references,
                text_runs=self._text_runs(segment.arabic_text, live_references),
                translation_runs=self._translation_runs(translations, live_references),
                review_reasons=list(dict.fromkeys(review_reasons)),
                translation=translations.get("en"),
                translations=translations,
                translation_provider=translation_providers.get("en"),
                translation_providers=translation_providers,
                translation_errors=translation_errors,
                translation_drafts=translation_drafts,
                translation_warnings=translation_warnings,
                translation_latency_ms=translation_latencies.get("en"),
                translation_latencies_ms=translation_latencies,
                stage=(
                    "published"
                    if preserve_publication
                    else "auto_pending"
                    if automatic_publication_delayed
                    else "queued"
                    if ready_for_automatic_publication
                    else "review_required"
                ),
                bundle_status=(
                    "published"
                    if preserve_publication
                    else "review_window"
                    if ready_for_automatic_publication
                    else "held"
                ),
                published=preserve_publication,
                auto_publish_at=(None if preserve_publication else auto_publish_at),
                review_deadline_at=(None if preserve_publication else auto_publish_at),
                stage_timings_ms={
                    **segment.stage_timings_ms,
                    "reference_lookup": reference_latency_ms,
                    "translation_queue_wait": (
                        translation_result.queue_wait_ms
                        if isinstance(translation_result, TranslationBatchResult)
                        else 0
                    ),
                    "translation_decode": (
                        translation_result.decode_ms
                        if isinstance(translation_result, TranslationBatchResult)
                        else 0
                    ),
                    "enrichment_total": total_translation_latency,
                    "review_window": int(auto_publish_delay_seconds * 1000)
                    if ready_for_automatic_publication
                    else 0,
                },
            )
            if live_references:
                self.broker.publish(
                    session.id,
                    "reference.resolved",
                    {"segment": updated.model_dump(mode="json")},
                    segment_id=updated.id,
                    revision=updated.revision,
                )
                self.broker.publish(
                    session.id,
                    "reference.candidates",
                    {"segment": updated.model_dump(mode="json")},
                    segment_id=updated.id,
                    revision=updated.revision,
                )
            if translations and (not early_locales or whole_utterance_reference):
                self.broker.publish(
                    session.id,
                    "translation.ready",
                    {"segment": updated.model_dump(mode="json")},
                    segment_id=updated.id,
                    revision=updated.revision,
                )
            missing_translations = [
                locale
                for locale in session.target_locales
                if not translations.get(locale)
            ]
            draft_locales = [
                locale for locale in missing_translations if translation_drafts.get(locale)
            ]
            if draft_locales:
                self.broker.publish(
                    session.id,
                    "translation.draft_ready",
                    {
                        "segment": updated.model_dump(mode="json"),
                        "locales": draft_locales,
                    },
                    segment_id=updated.id,
                    revision=updated.revision,
                )
            failed_locales = [
                locale for locale in missing_translations if locale not in draft_locales
            ]
            if failed_locales:
                self.broker.publish(
                    session.id,
                    "translation.failed",
                    {
                        "segment": updated.model_dump(mode="json"),
                        "locales": failed_locales,
                        "errors": {
                            locale: translation_errors.get(
                                locale, "translation unavailable"
                            )
                            for locale in failed_locales
                        },
                    },
                    segment_id=updated.id,
                    revision=updated.revision,
                )
            event_type = (
                "segment.revised"
                if preserve_publication
                else "segment.auto_publish_scheduled"
                if automatic_publication_delayed
                else "segment.queued"
                if ready_for_automatic_publication
                else "segment.review_required"
            )
            self.broker.publish(
                session.id,
                event_type,
                {"segment": updated.model_dump(mode="json")},
                segment_id=updated.id,
                revision=updated.revision,
                audience_visible=preserve_publication,
            )
            if ready_for_automatic_publication:
                self.broker.publish(
                    session.id,
                    "segment.bundle_ready",
                    {"segment": updated.model_dump(mode="json")},
                    segment_id=updated.id,
                    revision=updated.revision,
                )
            if ready_for_automatic_publication:
                if auto_publish_at is not None:
                    self._schedule_auto_publish(
                        updated.id,
                        auto_publish_at,
                    )
                else:
                    await self._flush_publication_queue(session.id)
            # Start low-priority alternate discovery only after the complete
            # bundle is persisted. Previously it could publish late reference
            # candidates while translation was still decoding, after which
            # this function overwrote them with its older empty snapshot.
            self._schedule_deep_reference_discovery(updated)
            return self.store.segment(updated.id)

    async def revise(
        self,
        segment_id: UUID,
        arabic_text: str | None,
        translation: str | None,
        translations: dict[TargetLocale, str] | None,
        expected_revision: int,
    ) -> LiveSegment:
        original = self.store.segment(segment_id)
        normalized_arabic = (
            " ".join(arabic_text.split()) if arabic_text is not None else None
        )
        normalized_translations = {
            locale: text.strip()
            for locale, text in (translations or {}).items()
            if text.strip()
        }
        if translation is not None:
            normalized_translations["en"] = translation.strip()
        arabic_changed = (
            normalized_arabic is not None and normalized_arabic != original.arabic_text
        )
        changed_translations = {
            locale: text
            for locale, text in normalized_translations.items()
            if text != original.translations.get(locale, "")
        }
        if not arabic_changed and not changed_translations:
            return original

        session = self.store.session(original.session_id)
        was_automatically_pending = bool(
            original.bundle_status == "review_window"
            and original.stage in {"auto_pending", "queued"}
        )
        temporary_edit_pause = "moderator_editing" in original.review_reasons
        explicitly_held = "moderator_hold" in original.review_reasons
        self._cancel_auto_publish(segment_id)
        changes: dict[str, Any] = {
            "published": False,
            "auto_publish_at": None,
            "review_deadline_at": None,
            "bundle_status": "preparing" if arabic_changed else "held",
        }
        resumed_deadline: datetime | None = None
        publish_immediately = False
        if arabic_text is not None:
            changes["arabic_text"] = normalized_arabic
        if arabic_changed:
            changes["stage"] = "final"
            # A normal correction supersedes the uncertain ASR wording and gets
            # a fresh automatic review window after re-enrichment.  Only the
            # reviewer's explicit Hold survives the edit.
            changes["review_reasons"] = (
                ["moderator_hold"] if explicitly_held else []
            )
            changes["references"] = []
            changes["text_runs"] = []
            changes["translation_runs"] = {}
            changes["asr_candidates"] = []
            changes["asr_uncertainty_reasons"] = []
            changes["translation"] = None
            changes["translations"] = {}
            changes["translation_provider"] = None
            changes["translation_providers"] = {}
            changes["translation_errors"] = {}
            changes["translation_drafts"] = {}
            changes["translation_warnings"] = {}
            changes["translation_latency_ms"] = None
            changes["translation_latencies_ms"] = {}
        if changed_translations:
            revised_translations = {} if arabic_changed else dict(original.translations)
            revised_translations.update(changed_translations)
            revised_providers = (
                {} if arabic_changed else dict(original.translation_providers)
            )
            revised_providers.update(
                {locale: "moderator" for locale in changed_translations}
            )
            changes["translations"] = revised_translations
            changes["translation"] = revised_translations.get("en")
            changes["translation_providers"] = revised_providers
            changes["translation_provider"] = revised_providers.get("en")
            changes["translation_runs"] = self._translation_runs(
                revised_translations,
                original.references,
            )
            changes["translation_errors"] = {
                locale: error
                for locale, error in original.translation_errors.items()
                if locale not in changed_translations
            }
            changes["translation_drafts"] = {
                locale: draft
                for locale, draft in original.translation_drafts.items()
                if locale not in changed_translations
            }
            changes["translation_warnings"] = {
                locale: warnings
                for locale, warnings in original.translation_warnings.items()
                if locale not in changed_translations
            }
            revised_reasons = [
                reason
                for reason in original.review_reasons
                if reason
                not in {
                    f"translation_{locale}_unavailable"
                    for locale in changed_translations
                }
                | {
                    f"translation_{locale}_review_required"
                    for locale in changed_translations
                }
            ]
            if all(
                revised_translations.get(locale) for locale in session.target_locales
            ):
                revised_reasons = [
                    reason
                    for reason in revised_reasons
                    if reason != "translation_unavailable"
                ]
            revised_reasons = [
                reason
                for reason in revised_reasons
                if reason != "moderator_editing"
            ]
            changes["review_reasons"] = revised_reasons
            if not arabic_changed:
                complete = all(
                    revised_translations.get(locale)
                    for locale in session.target_locales
                )
                resume_automatic = bool(
                    session.review_policy == "fast_safe_auto"
                    and not explicitly_held
                    and complete
                    and not revised_reasons
                    and (was_automatically_pending or temporary_edit_pause)
                )
                if resume_automatic:
                    resumed_deadline = (
                        datetime.now(timezone.utc)
                        + timedelta(seconds=session.auto_publish_delay_seconds)
                        if session.auto_publish_delay_seconds > 0
                        else None
                    )
                    changes.update(
                        {
                            "stage": (
                                "auto_pending"
                                if resumed_deadline is not None
                                else "queued"
                            ),
                            "bundle_status": "review_window",
                            "auto_publish_at": resumed_deadline,
                            "review_deadline_at": resumed_deadline,
                        }
                    )
                    publish_immediately = resumed_deadline is None
                else:
                    changes["stage"] = "review_required"
                    changes["bundle_status"] = "held"
                    if explicitly_held:
                        changes["review_reasons"] = list(
                            dict.fromkeys(
                                [*revised_reasons, "moderator_hold"]
                            )
                        )
        updated = self.store.update_segment(
            segment_id, expected_revision=expected_revision, **changes
        )
        self.store.audit(
            updated.session_id,
            "segment.revised",
            "moderator",
            {"segment_id": str(updated.id), "revision": updated.revision},
        )
        self.broker.publish(
            updated.session_id,
            "segment.revised",
            {"segment": updated.model_dump(mode="json")},
            segment_id=updated.id,
            revision=updated.revision,
        )
        if arabic_changed:
            task = asyncio.create_task(
                self.enrich(
                    updated.id,
                    moderator_translations=(
                        changed_translations if changed_translations else None
                    ),
                )
            )
            self._track_enrichment(task, updated.session_id, updated.id)
        elif resumed_deadline is not None:
            self._schedule_auto_publish(updated.id, resumed_deadline)
        elif publish_immediately:
            await self._flush_publication_queue(updated.session_id)
        return self.store.segment(updated.id)

    async def retry_translations(
        self,
        segment_id: UUID,
        expected_revision: int,
        requested_locales: list[TargetLocale] | None = None,
    ) -> LiveSegment:
        segment = self.store.segment(segment_id)
        if segment.revision != expected_revision:
            raise RevisionConflict(
                f"Expected revision {expected_revision}, found {segment.revision}"
            )
        session = self.store.session(segment.session_id)
        if session.status == "ended":
            raise RuntimeError("Translations cannot be retried after the session ends")
        if (
            segment.stage in {"final", "translating"}
            or self._segment_locks[segment_id].locked()
        ):
            raise RuntimeError("This caption is already being translated")
        missing = [
            locale
            for locale in session.target_locales
            if not segment.translations.get(locale)
        ]
        if requested_locales:
            requested = list(dict.fromkeys(requested_locales))
            invalid = set(requested) - set(session.target_locales)
            if invalid:
                raise RuntimeError("Requested translation language is not enabled")
            missing = [locale for locale in missing if locale in requested]
        if not missing:
            raise RuntimeError("The requested translation is already available")
        updated = self.store.update_segment(
            segment.id,
            expected_revision=expected_revision,
            stage="translating",
            bundle_status="preparing",
            auto_publish_at=None,
            review_deadline_at=None,
            translation_errors={
                locale: error
                for locale, error in segment.translation_errors.items()
                if locale not in missing
            },
            review_reasons=[
                reason
                for reason in segment.review_reasons
                if reason != "translation_unavailable"
                and not (
                    reason.startswith("translation_")
                    and reason.endswith("_unavailable")
                )
            ]
            + ["moderator_hold"],
        )
        self.store.audit(
            updated.session_id,
            "translation.retrying",
            "moderator",
            {
                "segment_id": str(updated.id),
                "revision": updated.revision,
                "locales": missing,
            },
        )
        self.broker.publish(
            updated.session_id,
            "translation.retrying",
            {
                "segment": updated.model_dump(mode="json"),
                "locales": missing,
            },
            segment_id=updated.id,
            revision=updated.revision,
        )
        task = asyncio.create_task(
            self.enrich(
                updated.id,
                requested_locales=missing,
                announce_start=False,
            )
        )
        self._track_enrichment(task, updated.session_id, updated.id)
        return updated

    async def cancel_translations(
        self,
        segment_id: UUID,
        expected_revision: int,
        locales: list[TargetLocale],
    ) -> LiveSegment:
        segment = self.store.segment(segment_id)
        if segment.revision != expected_revision:
            raise RevisionConflict(
                f"Expected revision {expected_revision}, found {segment.revision}"
            )
        session = self.store.session(segment.session_id)
        cancelled = [
            locale
            for locale in dict.fromkeys(locales)
            if locale in session.target_locales and not segment.translations.get(locale)
        ]
        if not cancelled:
            raise RuntimeError("No requested translation is currently pending")
        tasks = [
            task
            for task in self._enrichment_tasks
            if self._task_segments.get(task) == segment_id and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        current = self.store.segment(segment_id)
        errors = dict(current.translation_errors)
        reasons = list(current.review_reasons)
        for locale in cancelled:
            errors[locale] = "moderator: translation cancelled"
            reasons.append(f"translation_{locale}_unavailable")
        updated = self.store.update_segment(
            segment_id,
            stage="review_required",
            bundle_status="held",
            auto_publish_at=None,
            review_deadline_at=None,
            translation_errors=errors,
            review_reasons=list(dict.fromkeys(reasons)),
        )
        self.broker.publish(
            session.id,
            "translation.cancelled",
            {
                "segment": updated.model_dump(mode="json"),
                "locales": cancelled,
            },
            segment_id=updated.id,
            revision=updated.revision,
        )
        remaining = [
            locale
            for locale in session.target_locales
            if locale not in cancelled and not updated.translations.get(locale)
        ]
        if remaining:
            task = asyncio.create_task(
                self.enrich(
                    updated.id,
                    requested_locales=remaining,
                    announce_start=False,
                )
            )
            self._track_enrichment(task, session.id, updated.id)
        return updated

    async def publish_segment(
        self, segment_id: UUID, expected_revision: int
    ) -> LiveSegment:
        initial = self.store.segment(segment_id)
        async with self._publication_locks[initial.session_id]:
            segment = self.store.segment(segment_id)
            if segment.revision != expected_revision:
                raise RevisionConflict(
                    f"Expected revision {expected_revision}, found {segment.revision}"
                )
            session = self.store.session(segment.session_id)
            pending = [
                item for item in self.store.segments(session.id) if not item.published
            ]
            if not pending or pending[0].id != segment.id:
                raise RuntimeError(
                    "An earlier caption must be reviewed and published first"
                )
            if segment.stage in {"final", "translating"}:
                raise RuntimeError("This caption is still being processed")
            accepted_draft_locales = [
                locale
                for locale in session.target_locales
                if not segment.translations.get(locale)
                and segment.translation_drafts.get(locale)
            ]
            if accepted_draft_locales:
                # An explicit Publish click is the moderator's acceptance of
                # exactly what is visible. Promote warning-held drafts without
                # forcing a no-op edit, while keeping genuine missing outputs
                # blocked below.
                accepted_translations = {
                    **segment.translations,
                    **{
                        locale: segment.translation_drafts[locale]
                        for locale in accepted_draft_locales
                    },
                }
                accepted_providers = {
                    **segment.translation_providers,
                    **{
                        locale: "moderator:accepted-warning-draft"
                        for locale in accepted_draft_locales
                    },
                }
                accepted_drafts = {
                    locale: draft
                    for locale, draft in segment.translation_drafts.items()
                    if locale not in accepted_draft_locales
                }
                accepted_warnings = {
                    locale: warnings
                    for locale, warnings in segment.translation_warnings.items()
                    if locale not in accepted_draft_locales
                }
                accepted_errors = {
                    locale: error
                    for locale, error in segment.translation_errors.items()
                    if locale not in accepted_draft_locales
                }
                cleared_reasons = {
                    "translation_unavailable",
                    *{
                        f"translation_{locale}_unavailable"
                        for locale in accepted_draft_locales
                    },
                    *{
                        f"translation_{locale}_review_required"
                        for locale in accepted_draft_locales
                    },
                }
                segment = self.store.update_segment(
                    segment.id,
                    translation=accepted_translations.get("en"),
                    translations=accepted_translations,
                    translation_provider=accepted_providers.get("en"),
                    translation_providers=accepted_providers,
                    translation_drafts=accepted_drafts,
                    translation_warnings=accepted_warnings,
                    translation_errors=accepted_errors,
                    review_reasons=[
                        reason
                        for reason in segment.review_reasons
                        if reason not in cleared_reasons
                    ],
                )
                self.store.audit(
                    segment.session_id,
                    "translation.warning_draft_accepted",
                    "moderator",
                    {
                        "segment_id": str(segment.id),
                        "locales": accepted_draft_locales,
                    },
                )
            missing = [
                locale
                for locale in session.target_locales
                if not segment.translations.get(locale)
            ]
            if missing:
                raise RuntimeError(
                    "Translations are required before publication: "
                    + ", ".join(missing)
                )
            updated = await self._publish_ready_segment(segment)
            self.store.audit(
                updated.session_id,
                "segment.published",
                "moderator",
                {"segment_id": str(updated.id), "revision": updated.revision},
            )
            await self._flush_publication_queue_locked(session.id)
            return self.store.segment(updated.id)

    async def search_reference_span(
        self,
        segment_id: UUID,
        expected_revision: int,
        kind: str,
        start_char: int,
        end_char: int,
    ) -> tuple[LiveSegment, list[LiveReference]]:
        """Search a reviewer-selected Arabic span in one local sacred corpus."""

        segment = self.store.segment(segment_id)
        if segment.revision != expected_revision:
            raise RevisionConflict(
                f"Expected revision {expected_revision}, found {segment.revision}"
            )
        if kind not in {"quran", "hadith"}:
            raise ValueError("kind must be quran or hadith")
        if start_char < 0 or end_char <= start_char or end_char > len(
            segment.arabic_text
        ):
            raise ValueError("The selected Arabic range is no longer valid")
        selected_text = segment.arabic_text[start_char:end_char]
        selected_tokens = normalize_arabic(selected_text).split()
        minimum_tokens = 3 if kind == "quran" else 4
        if len(selected_tokens) < minimum_tokens:
            raise ValueError(
                f"Select at least {minimum_tokens} Arabic words for {kind} search"
            )

        raw_matches = await run_in_threadpool(
            references.detect_local,
            selected_text,
            segment.confidence if segment.confidence is not None else 0.9,
            kind,
        )
        candidates: list[LiveReference] = []
        for match in raw_matches:
            if match.kind != kind:
                continue
            candidate = self._to_live_reference(selected_text, match)
            relative_start = candidate.start_char
            relative_end = candidate.end_char
            if relative_start is None or relative_end is None:
                continue
            absolute_start = start_char + relative_start
            absolute_end = start_char + relative_end
            candidate = candidate.model_copy(
                update={
                    "id": str(
                        uuid5(
                            NAMESPACE_URL,
                            (
                                f"iltp:{candidate.kind}:{candidate.reference}:"
                                f"{absolute_start}:{absolute_end}"
                            ),
                        )
                    ),
                    "start_char": absolute_start,
                    "end_char": absolute_end,
                    "detected_text": segment.arabic_text[
                        absolute_start:absolute_end
                    ],
                }
            )
            candidates.append(candidate)

        resolved = self._resolve_live_references(segment.arabic_text, candidates)
        # A manually targeted Hadith lookup still cannot override a Quran span
        # that has already been verified from Tanzil.
        protected_quran = [
            item
            for item in segment.references
            if item.kind == "quran"
            and (item.accepted or item.display_verified)
            and item.start_char is not None
            and item.end_char is not None
        ]
        if kind == "hadith" and protected_quran:
            resolved = [
                item.model_copy(
                    update={
                        "accepted": False,
                        "display_verified": False,
                        "decision": "rejected",
                    }
                )
                if item.start_char is not None
                and item.end_char is not None
                and any(
                    item.start_char < quran.end_char
                    and item.end_char > quran.start_char
                    for quran in protected_quran
                )
                else item
                for item in resolved
            ]

        retained = [
            item
            for item in segment.references
            if item.kind != kind
            or item.start_char is None
            or item.end_char is None
            or item.end_char <= start_char
            or item.start_char >= end_char
        ]
        merged = sorted(
            [*retained, *resolved[:6]],
            key=lambda item: (
                item.start_char if item.start_char is not None else len(segment.arabic_text),
                0 if item.kind == "quran" else 1,
                -item.confidence,
            ),
        )
        updated = self.store.update_segment(
            segment.id,
            expected_revision=expected_revision,
            references=merged,
            text_runs=self._text_runs(segment.arabic_text, merged),
            translation_runs=self._translation_runs(segment.translations, merged),
        )
        self.store.audit(
            updated.session_id,
            "reference.manual_search",
            "moderator",
            {
                "segment_id": str(updated.id),
                "kind": kind,
                "start_char": start_char,
                "end_char": end_char,
                "matches": len(resolved),
            },
        )
        self.broker.publish(
            updated.session_id,
            "reference.candidates",
            {
                "segment": updated.model_dump(mode="json"),
                "manual": True,
                "kind": kind,
            },
            segment_id=updated.id,
            revision=updated.revision,
            audience_visible=updated.published,
        )
        return updated, resolved[:6]

    async def accept_reference(
        self,
        segment_id: UUID,
        expected_revision: int,
        kind: str,
        reference: str,
        action: str = "accept_citation",
    ) -> LiveSegment:
        segment = self.store.segment(segment_id)
        if segment.revision != expected_revision:
            raise RevisionConflict(
                f"Expected revision {expected_revision}, found {segment.revision}"
            )
        matches = [
            item.model_copy(
                update={"accepted": item.kind == kind and item.reference == reference}
            )
            for item in segment.references
        ]
        accepted = next((item for item in matches if item.accepted), None)
        if accepted is None:
            raise KeyError(reference)
        if action == "replace_with_canonical":
            replacement = (accepted.canonical_replacement_text or "").strip()
            start = accepted.start_char
            end = accepted.end_char
            session = self.store.session(segment.session_id)
            if (
                not replacement
                or start is None
                or end is None
                or start < 0
                or end <= start
                or end > len(segment.arabic_text)
            ):
                raise RuntimeError(
                    "This reference does not have a safe aligned text replacement"
                )
            corrected_arabic = (
                segment.arabic_text[:start] + replacement + segment.arabic_text[end:]
            )
            reviewed_locales = [
                locale
                for locale in session.target_locales
                if accepted.canonical_translation_replacements.get(locale)
            ]
            # A reviewed rendering is language-specific. Keep an existing local
            # rendering for languages that the corpus does not cover instead of
            # blocking the Arabic correction or pretending that a translation is
            # canonical when it is not.
            retained_translations = {
                locale: text
                for locale, text in segment.translations.items()
                if locale not in reviewed_locales and text
            }
            retained_providers = {
                locale: provider
                for locale, provider in segment.translation_providers.items()
                if locale in retained_translations
            }
            retained_latencies = {
                locale: latency
                for locale, latency in segment.translation_latencies_ms.items()
                if locale in retained_translations
            }
            revised = self.store.update_segment(
                segment_id,
                expected_revision=expected_revision,
                arabic_text=" ".join(corrected_arabic.split()),
                stage="translating",
                bundle_status="preparing",
                auto_publish_at=None,
                review_deadline_at=None,
                references=[],
                review_reasons=[],
                translation=retained_translations.get("en"),
                translations=retained_translations,
                translation_provider=retained_providers.get("en"),
                translation_providers=retained_providers,
                translation_errors={
                    locale: error
                    for locale, error in segment.translation_errors.items()
                    if locale in retained_translations
                },
                translation_latency_ms=retained_latencies.get("en"),
                translation_latencies_ms=retained_latencies,
                published=False,
            )
            self.store.audit(
                revised.session_id,
                "reference.canonical_text_applied",
                "moderator",
                {
                    "segment_id": str(segment_id),
                    "kind": kind,
                    "reference": reference,
                },
            )
            self.broker.publish(
                revised.session_id,
                "segment.revised",
                {"segment": revised.model_dump(mode="json")},
                segment_id=revised.id,
                revision=revised.revision,
            )
            approved = accepted.model_copy(
                update={
                    "accepted": True,
                    "detected_text": replacement,
                    "start_char": start,
                    "end_char": start + len(replacement),
                }
            )
            enriched = await self.enrich(
                revised.id,
                requested_locales=reviewed_locales,
                approved_reference=approved,
            )
            refreshed_matches = [
                item.model_copy(
                    update={
                        "accepted": (item.kind == kind and item.reference == reference)
                    }
                )
                for item in enriched.references
            ]
            if not any(item.accepted for item in refreshed_matches):
                refreshed_matches.append(
                    accepted.model_copy(
                        update={
                            "accepted": True,
                            "detected_text": replacement,
                            "start_char": start,
                            "end_char": start + len(replacement),
                        }
                    )
                )
            updated = self.store.update_segment(
                enriched.id,
                references=refreshed_matches,
                text_runs=self._text_runs(enriched.arabic_text, refreshed_matches),
                translation_runs=self._translation_runs(
                    enriched.translations, refreshed_matches
                ),
                review_reasons=self._accepted_reference_reasons(
                    enriched.review_reasons, kind
                ),
            )
            self.broker.publish(
                updated.session_id,
                "segment.revised",
                {"segment": updated.model_dump(mode="json")},
                segment_id=updated.id,
                revision=updated.revision,
            )
            return updated
        session = self.store.session(segment.session_id)
        reviewed_locales = [
            locale
            for locale in session.target_locales
            if accepted.canonical_translation_replacements.get(locale)
        ]
        whole_utterance_quran = (
            accepted.kind == "quran"
            and accepted.exact
            and normalize_arabic(accepted.detected_text or "")
            == normalize_arabic(segment.arabic_text)
        )
        if reviewed_locales and not whole_utterance_quran:
            # Accepting a citation should also use the reviewed corpus wording
            # for every language in which an aligned excerpt exists. The spoken
            # Arabic remains untouched; only the referenced span is protected
            # while the surrounding commentary is translated again.
            staged = self.store.update_segment(
                segment_id,
                expected_revision=expected_revision,
                stage="translating",
                bundle_status="preparing",
                auto_publish_at=None,
                review_deadline_at=None,
                references=matches,
                review_reasons=self._accepted_reference_reasons(
                    segment.review_reasons, kind
                ),
            )
            approved = accepted.model_copy(update={"accepted": True})
            enriched = await self.enrich(
                staged.id,
                requested_locales=reviewed_locales,
                approved_reference=approved,
                preserve_publication=segment.published,
            )
            refreshed_matches = [
                item.model_copy(
                    update={
                        "accepted": (item.kind == kind and item.reference == reference)
                    }
                )
                for item in enriched.references
            ]
            if not any(item.accepted for item in refreshed_matches):
                refreshed_matches.append(approved)
            updated = self.store.update_segment(
                enriched.id,
                references=refreshed_matches,
                text_runs=self._text_runs(enriched.arabic_text, refreshed_matches),
                translation_runs=self._translation_runs(
                    enriched.translations, refreshed_matches
                ),
                review_reasons=self._accepted_reference_reasons(
                    enriched.review_reasons, kind
                ),
            )
            self.store.audit(
                updated.session_id,
                "reference.accepted",
                "moderator",
                {
                    "segment_id": str(segment_id),
                    "kind": kind,
                    "reference": reference,
                    "reviewed_translation_locales": reviewed_locales,
                },
            )
            self.broker.publish(
                updated.session_id,
                "reference.accepted",
                {
                    "segment": updated.model_dump(mode="json"),
                    "kind": kind,
                    "reference": reference,
                },
                segment_id=updated.id,
                revision=updated.revision,
            )
            return updated
        translations = dict(segment.translations)
        providers = dict(segment.translation_providers)
        if (
            accepted.kind == "quran"
            and accepted.exact
            and accepted.canonical_translations
        ):
            if normalize_arabic(accepted.detected_text or "") == normalize_arabic(
                segment.arabic_text
            ):
                translations.update(accepted.canonical_translations)
                providers.update(
                    {
                        locale: "canonical:quranenc"
                        for locale in accepted.canonical_translations
                    }
                )
        updated = self.store.update_segment(
            segment_id,
            expected_revision=expected_revision,
            references=matches,
            text_runs=self._text_runs(segment.arabic_text, matches),
            translation=translations.get("en"),
            translations=translations,
            translation_runs=self._translation_runs(translations, matches),
            translation_provider=providers.get("en"),
            translation_providers=providers,
            review_reasons=self._accepted_reference_reasons(
                segment.review_reasons, kind
            ),
        )
        self.store.audit(
            updated.session_id,
            "reference.accepted",
            "moderator",
            {"segment_id": str(segment_id), "kind": kind, "reference": reference},
        )
        self.broker.publish(
            updated.session_id,
            "segment.revised",
            {"segment": updated.model_dump(mode="json")},
            segment_id=updated.id,
            revision=updated.revision,
        )
        return updated

    @staticmethod
    def _accepted_reference_reasons(reasons: list[str], kind: str) -> list[str]:
        resolved = (
            {"sacred_text_candidate", "embedded_quran_requires_review"}
            if kind == "quran"
            else {"hadith_requires_review"}
        )
        return [reason for reason in reasons if reason not in resolved]

    @staticmethod
    def _to_live_reference(text: str, match) -> LiveReference:
        detected = match.detected_text or ""
        canonical = match.canonical_arabic_text or match.excerpt or ""
        detected_norm = normalize_arabic(detected)
        canonical_norm = normalize_arabic(canonical)
        aligned = LivePipeline._canonical_replacement(detected, canonical)
        aligned_norm = normalize_arabic(aligned or "")
        span_similarity = (
            SequenceMatcher(None, detected_norm, aligned_norm).ratio()
            if aligned_norm
            else 0.0
        )
        exact = bool(
            match.status == "verified"
            and match.confidence >= 0.96
            and (detected_norm == canonical_norm or span_similarity >= 0.96)
        )
        source_url = match.source_url
        return LiveReference(
            id=str(
                uuid5(
                    NAMESPACE_URL,
                    f"iltp:{match.kind}:{match.reference}:{match.start_char}:{match.end_char}",
                )
            ),
            kind=match.kind,
            reference=match.reference,
            title=match.title,
            confidence=match.confidence,
            status=match.status,
            source_name=match.source_name,
            source_url=source_url,
            verification_url=(
                LivePipeline._recognized_hadith_url(match.reference)
                if match.kind == "hadith"
                else None
            ),
            detected_text=match.detected_text,
            canonical_arabic_text=match.canonical_arabic_text,
            canonical_replacement_text=aligned,
            canonical_english_text=match.translations.get("en"),
            canonical_translations={
                locale: translation
                for locale, translation in match.translations.items()
                if locale in {"en", "de"} and translation
            },
            canonical_translation_replacements={
                locale: translation
                for locale, translation in (
                    match.canonical_translation_excerpts or {}
                ).items()
                if locale in {"en", "de"} and translation
            },
            canonical_translation_sources={
                locale: source
                for locale, source in match.translation_sources.items()
                if locale in {"en", "de"} and source
            },
            start_char=match.start_char,
            end_char=match.end_char,
            exact=exact,
            decision="ambiguous",
            alternate_references=list(getattr(match, "alternate_references", []) or []),
            corpus_version=getattr(match, "corpus_version", None),
            source_attribution=getattr(match, "source_attribution", None),
            translation_excerpt_confidence=getattr(
                match, "translation_excerpt_confidence", None
            ),
        )

    @staticmethod
    def _recognized_hadith_url(reference: str) -> str | None:
        """Build a read-only verification link without a live API lookup."""
        primary = reference.split(" · ", 1)[0].strip()
        collections = {
            "Sahih al-Bukhari": "bukhari",
            "Bukhari": "bukhari",
            "Sahih Muslim": "muslim",
            "Jami' al-Tirmidhi": "tirmidhi",
            "Sunan Abi Dawud": "abudawud",
            "Sunan an-Nasa'i (al-Mujtaba)": "nasai",
            "Sunan an-Nasa'i": "nasai",
            "Sunan Ibn Majah": "ibnmajah",
            "Muwatta Malik": "malik",
            "Sunan al-Darimi": "darimi",
            "Musnad Ahmad": "ahmad",
        }
        for collection, slug in collections.items():
            match = re.fullmatch(
                rf"{re.escape(collection)}\s+([0-9]+[a-zA-Z]?)",
                primary,
            )
            if match:
                return f"https://sunnah.com/{slug}:{match.group(1)}"
        return None

    @staticmethod
    def _resolve_live_references(
        text: str,
        candidates: list[LiveReference],
    ) -> list[LiveReference]:
        """Consolidate duplicates and mark only strict matches automatic."""

        grouped: dict[tuple[str, int | None, int | None], list[LiveReference]] = {}
        for candidate in candidates:
            key = (candidate.kind, candidate.start_char, candidate.end_char)
            grouped.setdefault(key, []).append(candidate)

        resolved: list[LiveReference] = []
        generic_hadith = {
            normalize_arabic("لا إله إلا الله وحده لا شريك له"),
            normalize_arabic("سبحان الله والحمد لله"),
            normalize_arabic("الله أكبر"),
            normalize_arabic("السلام عليكم ورحمة الله وبركاته"),
        }
        for group in grouped.values():
            group.sort(
                key=lambda item: (
                    bool(item.canonical_translation_replacements),
                    item.source_name.startswith("HadeethEnc reviewed"),
                    item.source_name.startswith("Reviewed corpus · "),
                    item.source_name == "Tanzil",
                    item.confidence,
                ),
                reverse=True,
            )
            primary = group[0]
            recovered_quran_tail = False
            if (
                primary.kind == "quran"
                and primary.source_name == "Tanzil"
                and primary.status == "verified"
                and primary.confidence >= 0.98
                and primary.start_char is not None
                and primary.end_char is not None
                and primary.canonical_arabic_text
                and primary.canonical_replacement_text
            ):
                canonical_spans = list(
                    re.finditer(
                        r"[\w\u0600-\u06ff]+",
                        primary.canonical_arabic_text,
                        flags=re.UNICODE,
                    )
                )
                canonical_tokens = [
                    normalize_arabic(match.group()) for match in canonical_spans
                ]
                replacement_tokens = normalize_arabic(
                    primary.canonical_replacement_text
                ).split()
                replacement_start = next(
                    (
                        index
                        for index in range(
                            len(canonical_tokens) - len(replacement_tokens) + 1
                        )
                        if canonical_tokens[
                            index : index + len(replacement_tokens)
                        ]
                        == replacement_tokens
                    ),
                    None,
                )
                source_spans = list(
                    re.finditer(r"[\w\u0600-\u06ff]+", text, flags=re.UNICODE)
                )
                next_source = next(
                    (
                        match
                        for match in source_spans
                        if match.start() >= primary.end_char
                    ),
                    None,
                )
                # Recover one trailing ASR substitution only when five or more
                # preceding Quran tokens agree exactly and the missing token is
                # the end of the verified Tanzil verse. This corrects e.g.
                # ``... إسحاق إخوة`` -> ``... إسحاق يعقوب`` without absorbing
                # additions such as ``آمين`` after an already complete match.
                if (
                    replacement_start is not None
                    # This recovery is intentionally limited to an exact
                    # trailing clause within a longer verse.  When speech
                    # starts at the beginning of a short verse, one wrong
                    # final word is not enough evidence to rewrite it.
                    and replacement_start > 0
                    and len(replacement_tokens) >= 5
                    and replacement_start + len(replacement_tokens)
                    == len(canonical_tokens) - 1
                    and next_source is not None
                    and next_source.start() - primary.end_char <= 3
                ):
                    canonical_start = canonical_spans[replacement_start].start()
                    canonical_end = canonical_spans[-1].end()
                    extended_canonical = primary.canonical_arabic_text[
                        canonical_start:canonical_end
                    ]
                    extended_detected = text[
                        primary.start_char : next_source.end()
                    ]
                    detected_tokens = normalize_arabic(extended_detected).split()
                    expected_tokens = normalize_arabic(extended_canonical).split()
                    if (
                        len(detected_tokens) == len(expected_tokens)
                        and detected_tokens[:-1] == expected_tokens[:-1]
                        and detected_tokens[-1] != expected_tokens[-1]
                    ):
                        excerpts = dict(primary.canonical_translation_replacements)
                        for locale, translation in primary.canonical_translations.items():
                            excerpt = references._proportional_clause_excerpt(
                                extended_canonical,
                                primary.canonical_arabic_text,
                                translation,
                                strict_span=False,
                            )
                            if excerpt:
                                excerpts[locale] = excerpt
                        primary = primary.model_copy(
                            update={
                                "detected_text": extended_detected,
                                "end_char": next_source.end(),
                                "canonical_replacement_text": extended_canonical,
                                "canonical_translation_replacements": excerpts,
                                "translation_excerpt_confidence": 0.98,
                            }
                        )
                        recovered_quran_tail = bool(
                            all(
                                excerpts.get(locale)
                                for locale in primary.canonical_translations
                            )
                        )
            detected = normalize_arabic(primary.detected_text or "")
            evidence_candidates = [
                item
                for item in group
                if item.status == "verified"
                and item.confidence >= 0.96
                and SequenceMatcher(
                    None,
                    normalize_arabic(item.detected_text or ""),
                    normalize_arabic(item.canonical_replacement_text or ""),
                ).ratio()
                >= 0.96
            ]
            exact_evidence = max(
                evidence_candidates,
                key=lambda item: item.confidence,
                default=None,
            )
            cluster_verified = bool(
                primary.kind == "hadith"
                and exact_evidence is not None
                and primary.confidence >= 0.94
                and len(detected.split()) >= 8
                and len(set(detected.split())) >= 6
            )
            if cluster_verified and exact_evidence is not None:
                # Keep reviewed translations/provenance from the multilingual
                # cluster record, but take Arabic correction boundaries from
                # the exact numbered narration variant the speaker used.
                primary = primary.model_copy(
                    update={
                        "status": "verified",
                        "confidence": max(
                            primary.confidence,
                            exact_evidence.confidence,
                        ),
                        "canonical_arabic_text": (exact_evidence.canonical_arabic_text),
                        "canonical_replacement_text": (
                            exact_evidence.canonical_replacement_text
                        ),
                    }
                )

            # Collection snapshots can use internal sequence numbers that do
            # not match recognized print/website numbering. Within one
            # collection prefer reviewed official mappings, then the pinned
            # QuranLab canonical edition, and use Open Hadith as retrieval
            # evidence only when no recognized mapping is available.
            citation_candidates = [primary, *group[1:]]
            by_collection: dict[str, LiveReference] = {}
            for item in citation_candidates:
                collection = item.title.casefold().strip()
                priority = (
                    4
                    if item.source_name.startswith("HadeethEnc reviewed")
                    else 3
                    if item.source_name.startswith("Reviewed corpus · ")
                    else 2
                    if item.source_name.startswith("QuranLab Arabic PD")
                    else 1
                    if item.source_name.startswith("Open Hadith Data ODbL")
                    else 0
                )
                current = by_collection.get(collection)
                current_priority = (
                    4
                    if current and current.source_name.startswith("HadeethEnc reviewed")
                    else 3
                    if current and current.source_name.startswith("Reviewed corpus · ")
                    else 2
                    if current and current.source_name.startswith("QuranLab Arabic PD")
                    else 1
                    if current
                    and current.source_name.startswith("Open Hadith Data ODbL")
                    else 0
                )
                if current is None or priority > current_priority:
                    by_collection[collection] = item
            alternatives = list(
                dict.fromkeys(
                    [
                        *primary.alternate_references,
                        *(
                            item.reference
                            for item in by_collection.values()
                            if item.reference != primary.reference
                        ),
                    ]
                )
            )
            canonical = normalize_arabic(
                primary.canonical_replacement_text
                or primary.canonical_arabic_text
                or ""
            )
            canonical_source = normalize_arabic(primary.canonical_arabic_text or "")
            token_count = len(detected.split())
            distinct_count = len(set(detected.split()))
            similarity = SequenceMatcher(None, detected, canonical).ratio()
            whole_source = detected == canonical_source
            canonical_coverage = len(canonical.split()) / max(
                1, len(canonical_source.split())
            )
            competing = [
                item
                for item in group[1:]
                if SequenceMatcher(
                    None,
                    normalize_arabic(primary.canonical_replacement_text or ""),
                    normalize_arabic(item.canonical_replacement_text or ""),
                ).ratio()
                < 0.90
            ]
            clear_margin = bool(
                not competing
                or primary.confidence - max(item.confidence for item in competing)
                >= 0.03
            )
            score_margin = (
                1.0
                if not competing
                else primary.confidence - max(item.confidence for item in competing)
            )
            offset_exact = bool(
                primary.start_char is not None
                and primary.end_char is not None
                and 0 <= primary.start_char < primary.end_char <= len(text)
                and normalize_arabic(text[primary.start_char : primary.end_char])
                == detected
            )
            if primary.kind == "quran":
                automatic = bool(
                    recovered_quran_tail
                    or (
                        primary.source_name == "Tanzil"
                        and primary.status == "verified"
                        and primary.confidence >= 0.90
                        and clear_margin
                        and (
                            whole_source
                            or (
                                token_count >= 3
                                and canonical_coverage >= 0.90
                                and similarity >= 0.93
                            )
                        )
                    )
                )
                display_verified = bool(
                    automatic
                    or (
                        offset_exact
                        and primary.source_name == "Tanzil"
                        and primary.status == "verified"
                        and primary.confidence >= 0.90
                        and clear_margin
                        and (
                            (
                                token_count >= 4
                                and similarity >= 0.90
                                and canonical_coverage
                                >= (0.30 if token_count >= 6 else 0.50)
                            )
                            or (
                                token_count >= 2
                                and similarity >= 0.96
                                and canonical_coverage >= 0.55
                                and primary.confidence >= 0.93
                            )
                            or (
                                # Exact, uniquely retrieved partial quotations
                                # should be styled and cited even when the full
                                # ayah is long. They remain display-only: no
                                # unspoken Arabic or canonical translation is
                                # substituted automatically.
                                token_count >= 6
                                and similarity >= 0.99
                                and primary.confidence >= 0.98
                            )
                        )
                    )
                )
            else:
                generic = any(
                    detected == phrase or detected in phrase or phrase in detected
                    for phrase in generic_hadith
                )
                automatic = bool(
                    primary.status == "verified"
                    and primary.confidence >= 0.96
                    and (clear_margin or cluster_verified)
                    and not generic
                    and (
                        (
                            token_count >= 8
                            and distinct_count >= 6
                            and similarity >= 0.96
                            and bool(primary.canonical_translation_replacements)
                        )
                        or (whole_source and token_count >= 3)
                    )
                    and not primary.source_name.startswith("bundled_experimental")
                )
                display_verified = bool(
                    automatic
                    or (
                        offset_exact
                        and primary.status == "verified"
                        and primary.confidence >= 0.98
                        and token_count >= 8
                        and distinct_count >= 6
                        and similarity >= 0.98
                        and score_margin >= 0.04
                        and not generic
                        and not primary.source_name.startswith("bundled_experimental")
                    )
                )
            resolved.append(
                primary.model_copy(
                    update={
                        "accepted": automatic,
                        "display_verified": display_verified,
                        "decision": ("auto_verified" if automatic else "ambiguous"),
                        "alternate_references": alternatives,
                        "exact": automatic,
                    }
                )
            )

        resolved.sort(
            key=lambda item: (
                item.start_char if item.start_char is not None else len(text),
                0 if item.kind == "quran" else 1,
                -item.confidence,
            )
        )
        claimed_ranges: list[tuple[int, int, str]] = []
        output: list[LiveReference] = []
        decision_order = sorted(
            resolved,
            key=lambda item: (
                0 if item.kind == "quran" else 1,
                -len(normalize_arabic(item.detected_text or "").split()),
                -item.confidence,
                item.start_char if item.start_char is not None else len(text),
            ),
        )
        for item in decision_order:
            start = item.start_char
            end = item.end_char
            if (
                (item.accepted or item.display_verified)
                and start is not None
                and end is not None
            ):
                overlap = next(
                    (
                        kind
                        for current_start, current_end, kind in claimed_ranges
                        if start < current_end and end > current_start
                    ),
                    None,
                )
                if overlap is not None:
                    item = item.model_copy(
                        update={
                            "accepted": False,
                            "display_verified": False,
                            "decision": "rejected",
                        }
                    )
                else:
                    claimed_ranges.append((start, end, item.kind))
            output.append(item)
        return sorted(
            output,
            key=lambda item: (
                item.start_char if item.start_char is not None else len(text),
                0 if item.kind == "quran" else 1,
                -item.confidence,
            ),
        )[:12]

    @staticmethod
    def _text_runs(
        text: str,
        references_: list[LiveReference],
    ) -> list[CaptionTextRun]:
        runs: list[CaptionTextRun] = []
        cursor = 0
        accepted = sorted(
            (
                item
                for item in references_
                if (item.accepted or item.display_verified)
                and item.start_char is not None
                and item.end_char is not None
            ),
            key=lambda item: item.start_char or 0,
        )
        for reference in accepted:
            start = reference.start_char or 0
            end = reference.end_char or start
            if start < cursor or end <= start or end > len(text):
                continue
            if start > cursor:
                runs.append(CaptionTextRun(text=text[cursor:start]))
            runs.append(
                CaptionTextRun(
                    kind=reference.kind,
                    text=text[start:end],
                    reference_id=reference.id,
                )
            )
            cursor = end
        if cursor < len(text):
            runs.append(CaptionTextRun(text=text[cursor:]))
        return runs or [CaptionTextRun(text=text)]

    @staticmethod
    def _apply_automatic_arabic(
        text: str,
        references_: list[LiveReference],
    ) -> tuple[str, list[LiveReference]]:
        accepted = sorted(
            (
                item
                for item in references_
                if item.accepted
                and item.start_char is not None
                and item.end_char is not None
                and item.canonical_replacement_text
            ),
            key=lambda item: item.start_char or 0,
        )
        if not accepted:
            return text, references_
        pieces: list[str] = []
        cursor = 0
        output_length = 0
        updated_positions: dict[str, tuple[int, int]] = {}
        for item in accepted:
            start = item.start_char or 0
            end = item.end_char or start
            if start < cursor or end <= start or end > len(text):
                continue
            prefix = text[cursor:start]
            replacement = item.canonical_replacement_text or text[start:end]
            pieces.extend((prefix, replacement))
            replacement_start = output_length + len(prefix)
            replacement_end = replacement_start + len(replacement)
            updated_positions[item.id] = (
                replacement_start,
                replacement_end,
            )
            output_length = replacement_end
            cursor = end
        pieces.append(text[cursor:])
        corrected = "".join(pieces)
        if corrected == text:
            return text, references_
        replacements = [
            (
                item.start_char or 0,
                item.end_char or 0,
                len(item.canonical_replacement_text or "")
                - ((item.end_char or 0) - (item.start_char or 0)),
            )
            for item in accepted
        ]

        def shifted(position: int) -> int:
            return position + sum(
                delta for _start, end, delta in replacements if end <= position
            )

        updated: list[LiveReference] = []
        for item in references_:
            if item.id in updated_positions:
                start, end = updated_positions[item.id]
                updated.append(
                    item.model_copy(update={"start_char": start, "end_char": end})
                )
            elif item.start_char is not None and item.end_char is not None:
                updated.append(
                    item.model_copy(
                        update={
                            "start_char": shifted(item.start_char),
                            "end_char": shifted(item.end_char),
                        }
                    )
                )
            else:
                updated.append(item)
        # Keep offsets stable for typed text runs. ASR already normalizes its
        # own whitespace; collapsing it here would shift reference positions.
        return corrected, updated

    @staticmethod
    def _translation_runs(
        translations: dict[TargetLocale, str],
        references_: list[LiveReference],
    ) -> dict[TargetLocale, list[CaptionTextRun]]:
        output: dict[TargetLocale, list[CaptionTextRun]] = {}
        accepted = [
            item
            for item in references_
            if item.accepted
            or (
                item.kind == "quran"
                and item.display_verified
                and item.confidence >= 0.98
                and (item.translation_excerpt_confidence or 0) >= 0.98
            )
        ]
        for locale, text in translations.items():
            spans: list[tuple[int, int, LiveReference]] = []
            for reference in accepted:
                excerpt = reference.canonical_translation_replacements.get(locale) or (
                    reference.canonical_translations.get(locale)
                    if normalize_arabic(reference.detected_text or "")
                    == normalize_arabic(reference.canonical_arabic_text or "")
                    else ""
                )
                if not excerpt:
                    continue
                start = text.find(excerpt)
                if start >= 0:
                    spans.append((start, start + len(excerpt), reference))
            cursor = 0
            runs: list[CaptionTextRun] = []
            for start, end, reference in sorted(spans, key=lambda item: item[0]):
                if start < cursor:
                    continue
                if start > cursor:
                    runs.append(CaptionTextRun(text=text[cursor:start]))
                runs.append(
                    CaptionTextRun(
                        kind=reference.kind,
                        text=text[start:end],
                        reference_id=reference.id,
                    )
                )
                cursor = end
            if cursor < len(text):
                runs.append(CaptionTextRun(text=text[cursor:]))
            output[locale] = runs or [CaptionTextRun(text=text)]
        return output

    @staticmethod
    def _canonical_replacement(detected: str, canonical: str) -> str | None:
        detected_tokens = normalize_arabic(detected).split()
        canonical_spans = list(
            re.finditer(r"[\w\u0600-\u06ff]+", canonical, flags=re.UNICODE)
        )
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

    @staticmethod
    def _review_reasons(
        session: LiveSession,
        segment: LiveSegment,
        matches: list[LiveReference],
        translation_result: Any,
    ) -> list[str]:
        reasons: list[str] = [
            reason for reason in segment.review_reasons if reason == "moderator_hold"
        ]
        reasons.extend(segment.asr_uncertainty_reasons)
        if session.review_policy == "review_all":
            reasons.append("review_all")
        if segment.confidence is not None and segment.confidence < 0.65:
            reasons.append("low_asr_confidence")
        # Reference ambiguity is recorded on the reference itself. It does not
        # block ordinary speech or silently create a public citation. The
        # reviewer can inspect candidates after holding the five-second window.
        if isinstance(translation_result, BaseException):
            reasons.append("translation_unavailable")
        elif isinstance(translation_result, TranslationBatchResult):
            for locale in session.target_locales:
                if not translation_result.translations.get(locale):
                    reasons.append(
                        f"translation_{locale}_review_required"
                        if translation_result.drafts.get(locale)
                        else f"translation_{locale}_unavailable"
                    )
        return reasons


class LiveAudioStream:
    bytes_per_second = 16_000 * 2
    # Reconnect/finalizer audio remains transient. The larger capacity supports
    # content-driven semantic units without converting a normal long sentence
    # into an edge-buffer overflow.
    # Reconnect replay and semantic verification are different buffers. The
    # replay ring keeps only recent packets; LivePipeline independently keeps
    # a bounded continuous semantic-audio copy for adaptive verification.
    max_buffer_bytes = 30 * bytes_per_second

    @dataclass
    class Packet:
        seq: int
        pcm: bytearray
        dropped: bool = False

    def __init__(
        self,
        session: LiveSession,
        pipeline: LivePipeline,
        broker: LiveEventBroker,
        factory: SpeechProviderFactory,
    ) -> None:
        self.session = session
        self.pipeline = pipeline
        self.broker = broker
        self.factory = factory
        self.engine = None
        self.ring: deque[LiveAudioStream.Packet] = deque()
        self._ring_bytes = 0
        self._queued_bytes = 0
        queue_seconds = max(
            30,
            int(os.getenv("AUDIO_INGEST_QUEUE_SECONDS", "90")),
        )
        self._queue: asyncio.Queue[LiveAudioStream.Packet | None] = asyncio.Queue(
            maxsize=queue_seconds * 10
        )
        self._worker: asyncio.Task | None = None
        self._processing_seq: int | None = None
        self._accepting = True
        self.last_seq: int | None = None
        self._reorder: dict[int, bytearray] = {}
        self._packet_lock = asyncio.Lock()
        self._gap_task: asyncio.Task | None = None
        self.reorder_window_packets = 20
        self.reorder_wait_seconds = 0.25
        self._degraded_reasons: set[str] = set()
        self._overflow_reported = False
        self._accepted_bytes = 0
        self._committed_bytes = 0
        self._dropped_bytes = 0
        self._committed_seq: int | None = None
        self._accepted_packet_bytes: dict[int, int] = {}
        self._committed_packets: set[int] = set()

    @property
    def buffered_seconds(self) -> float:
        return self._queued_bytes / self.bytes_per_second

    @property
    def audio_metrics(self) -> dict[str, int | float | None]:
        coverage = (
            self._committed_bytes / self._accepted_bytes
            if self._accepted_bytes
            else 1.0
        )
        return {
            "accepted_bytes": self._accepted_bytes,
            "committed_bytes": self._committed_bytes,
            "dropped_bytes": self._dropped_bytes,
            "coverage_ratio": min(1.0, coverage),
            "last_accepted_seq": self.last_seq,
            "last_committed_seq": self._committed_seq,
        }

    async def start(self) -> None:
        callbacks = SpeechSessionCallbacks(
            on_hypothesis=self._hypothesis,
            on_degraded=self._degraded,
            on_recovered=self._recovered,
            on_audio_finalized=self._audio_finalized,
            on_audio_gap=self._audio_gap,
            on_speech_started=self._speech_started,
            on_speech_ended=self._speech_ended,
            on_pause_candidate=self._pause_candidate,
            on_final_audio=self._final_audio,
        )
        self.engine = await self.factory.create(self.session, callbacks)
        self._worker = asyncio.create_task(self._run())
        # Starting a new stream is an authoritative readiness boundary. Emit
        # recovery even after an edge-process restart so replayed transient
        # failures cannot remain visible after the local engine is healthy.
        await self._recovered("local_asr", force=True)
        if getattr(self.engine, "final_client", None) is not None:
            await self._recovered("cohere_finalizer", force=True)

    async def push(self, seq: int, pcm: bytes) -> int:
        """Accept a sequenced packet and return the cumulative accepted seq."""
        if not self._accepting:
            raise RuntimeError("Capture has been replaced or stopped")
        async with self._packet_lock:
            if self.last_seq is not None and seq <= self.last_seq:
                # Reconnect replay can contain packets already accepted after
                # the browser's last ACK. They are acknowledgable duplicates,
                # not gaps and must never reach ASR twice.
                return self.last_seq
            expected = seq if self.last_seq is None else self.last_seq + 1
            if seq > expected:
                self._reorder.setdefault(seq, bytearray(pcm))
                if seq - expected > self.reorder_window_packets:
                    self._commit_real_gap_locked(expected)
                elif self._gap_task is None or self._gap_task.done():
                    self._gap_task = asyncio.create_task(
                        self._resolve_reorder_gap(expected)
                    )
                return self.last_seq if self.last_seq is not None else -1
            self._accept_packet_locked(seq, pcm)
            self._drain_reorder_locked()
            return self.last_seq if self.last_seq is not None else -1

    def _accept_packet_locked(self, seq: int, pcm: bytes | bytearray) -> None:
        self.last_seq = seq
        packet = self.Packet(seq=seq, pcm=bytearray(pcm))
        self._accepted_bytes += len(packet.pcm)
        self._accepted_packet_bytes[seq] = len(packet.pcm)
        self.pipeline.retain_stream_audio(self.session.id, bytes(packet.pcm))
        self.ring.append(packet)
        self._ring_bytes += len(packet.pcm)
        self._queued_bytes += len(packet.pcm)
        while self._ring_bytes > self.max_buffer_bytes and self.ring:
            dropped_packet = self.ring.popleft()
            dropped_bytes = len(dropped_packet.pcm)
            self._ring_bytes -= dropped_bytes
            already_consumed = bool(
                (
                    self._committed_seq is not None
                    and dropped_packet.seq <= self._committed_seq
                )
                or dropped_packet.seq == self._processing_seq
            )
            if not dropped_packet.dropped and not already_consumed:
                dropped_packet.dropped = True
                self._queued_bytes = max(0, self._queued_bytes - dropped_bytes)
                self._report_overflow(dropped_bytes)
            self._erase(dropped_packet.pcm)
        try:
            self._queue.put_nowait(packet)
        except asyncio.QueueFull:
            packet.dropped = True
            self._queued_bytes = max(0, self._queued_bytes - len(packet.pcm))
            if self.ring and self.ring[-1] is packet:
                self.ring.pop()
            self._ring_bytes = max(0, self._ring_bytes - len(packet.pcm))
            self._erase(packet.pcm)
            self._report_overflow(len(pcm))

    def _drain_reorder_locked(self) -> None:
        while self.last_seq is not None and self.last_seq + 1 in self._reorder:
            seq = self.last_seq + 1
            pcm = self._reorder.pop(seq)
            self._accept_packet_locked(seq, pcm)
            self._erase(pcm)
        if not self._reorder and self._gap_task is not None:
            if self._gap_task is not asyncio.current_task():
                self._gap_task.cancel()
            self._gap_task = None

    async def _resolve_reorder_gap(self, expected: int) -> None:
        await asyncio.sleep(self.reorder_wait_seconds)
        async with self._packet_lock:
            if not self._reorder:
                return
            current_expected = (
                self.last_seq + 1 if self.last_seq is not None else expected
            )
            if current_expected in self._reorder:
                self._drain_reorder_locked()
                return
            self._commit_real_gap_locked(current_expected)

    def _commit_real_gap_locked(self, expected: int) -> None:
        if not self._reorder:
            return
        received = min(self._reorder)
        event = self.broker.publish(
            self.session.id,
            "audio.gap",
            {"expected_seq": expected, "received_seq": received},
            audience_visible=True,
        )
        self.pipeline.mark_audio_gap(self.session.id)
        asyncio.create_task(self.pipeline.relay.publish(event.model_dump(mode="json")))
        self.last_seq = received - 1
        self._drain_reorder_locked()

    async def close(self, *, drain: bool = True) -> None:
        if not self._accepting and self._worker is None:
            return
        self._accepting = False
        if self._gap_task is not None:
            self._gap_task.cancel()
            self._gap_task = None
        for pcm in self._reorder.values():
            self._erase(pcm)
        self._reorder.clear()
        if drain and self._worker is not None:
            try:
                await asyncio.wait_for(self._queue.join(), timeout=8)
            except TimeoutError:
                await self._degraded("speech_engine:drain_timeout")
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
            self._worker = None
        if self.engine is not None:
            await self.engine.close()
            self.engine = None
        self._clear_ring()
        self.pipeline.release_stream_audio(self.session.id)

    async def _run(self) -> None:
        while True:
            packet = await self._queue.get()
            if packet is None:
                self._queue.task_done()
                return
            try:
                if packet.dropped:
                    continue
                self._processing_seq = packet.seq
                self._queued_bytes = max(0, self._queued_bytes - len(packet.pcm))
                await self.engine.push(bytes(packet.pcm), packet.seq)
                self._record_committed(packet.seq, len(packet.pcm))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._degraded(f"speech_engine:{type(exc).__name__}")
                await self._restart_and_replay()
            finally:
                self._processing_seq = None
                self._queue.task_done()

    async def _restart_and_replay(self) -> None:
        replay_through = self._processing_seq
        previous = self.engine
        self.engine = None
        if previous is not None:
            try:
                await previous.close()
            except Exception:
                pass
        try:
            callbacks = SpeechSessionCallbacks(
                on_hypothesis=self._hypothesis,
                on_degraded=self._degraded,
                on_recovered=self._recovered,
                on_audio_finalized=self._audio_finalized,
                on_audio_gap=self._audio_gap,
                on_speech_started=self._speech_started,
                on_speech_ended=self._speech_ended,
                on_pause_candidate=self._pause_candidate,
                on_final_audio=self._final_audio,
            )
            replacement = await self.factory.create(self.session, callbacks)
            self.engine = replacement
            retained = [
                (packet.seq, bytes(packet.pcm))
                for packet in self.ring
                if not packet.dropped
                and packet.pcm
                and replay_through is not None
                and packet.seq <= replay_through
            ]
            for seq, pcm in retained:
                await replacement.push(pcm, seq)
                self._record_committed(seq, len(pcm))
            await self._recovered("speech_engine")
        except Exception as exc:
            await self._degraded(f"speech_engine:restart:{type(exc).__name__}")

    def _record_committed(self, seq: int, byte_count: int) -> None:
        """Account each accepted packet once, including successful replay."""
        if seq in self._committed_packets:
            return
        self._committed_packets.add(seq)
        self._committed_bytes += self._accepted_packet_bytes.get(seq, byte_count)
        self._committed_seq = (
            seq if self._committed_seq is None else max(self._committed_seq, seq)
        )

    def _report_overflow(self, dropped_bytes: int) -> None:
        self._dropped_bytes += max(0, dropped_bytes)
        self.pipeline.mark_audio_gap(self.session.id)
        if self._overflow_reported:
            return
        self._overflow_reported = True
        event = self.broker.publish(
            self.session.id,
            "audio.gap",
            {
                "reason": "edge_buffer_overflow",
                "dropped_bytes": dropped_bytes,
            },
            audience_visible=True,
        )
        asyncio.create_task(self.pipeline.relay.publish(event.model_dump(mode="json")))

    @staticmethod
    def _erase(value: bytearray) -> None:
        for index in range(len(value)):
            value[index] = 0
        value.clear()

    def _clear_ring(self, through_seq: int | None = None) -> None:
        while self.ring and (through_seq is None or self.ring[0].seq <= through_seq):
            packet = self.ring.popleft()
            self._ring_bytes -= len(packet.pcm)
            self._erase(packet.pcm)
        self._ring_bytes = max(0, self._ring_bytes)

    async def _hypothesis(self, hypothesis: EngineHypothesis) -> None:
        # Provider clients already reject known silence/noise annotations, but
        # keep this delivery-boundary guard so no future adapter can publish a
        # model control token as spoken Arabic.
        raw_text = hypothesis.text
        hypothesis.text = sanitize_asr_transcript(hypothesis.text)
        if hypothesis.final and hypothesis.text != " ".join(raw_text.split()):
            hypothesis.uncertainty_reasons = list(
                dict.fromkeys(
                    [
                        *hypothesis.uncertainty_reasons,
                        "asr_sanitizer_removed_content",
                    ]
                )
            )
        hypothesis.candidates = [
            candidate.model_copy(
                update={"text": sanitize_asr_transcript(candidate.text)}
            )
            for candidate in hypothesis.candidates
            if sanitize_asr_transcript(candidate.text)
        ]
        if is_non_speech_transcript(hypothesis.text):
            return
        if hypothesis.final:
            await self.pipeline.final(
                self.session.id,
                hypothesis,
                wait_for_continuation=True,
            )
            self._overflow_reported = False
        else:
            await self.pipeline.partial(self.session.id, hypothesis)

    async def _final_audio(
        self,
        hypothesis: EngineHypothesis,
        pcm: bytes,
    ) -> None:
        await self.pipeline.retain_final_audio(self.session.id, hypothesis, pcm)

    async def _speech_started(self, started_at: float) -> None:
        await self.pipeline.speech_started(self.session.id, started_at)

    async def _speech_ended(
        self,
        ended_at: float,
        reason: str,
    ) -> None:
        await self.pipeline.speech_ended(
            self.session.id,
            ended_at,
            reason,
        )

    async def _pause_candidate(
        self,
        start_seconds: float,
        end_seconds: float,
    ) -> None:
        await self.pipeline.pause_candidate(
            self.session.id,
            start_seconds,
            end_seconds,
        )

    async def _audio_finalized(self, through_seq: int | None) -> None:
        self._clear_ring(through_seq)
        self._overflow_reported = False

    async def _audio_gap(self, reason: str, dropped_bytes: int) -> None:
        self.pipeline.mark_audio_gap(self.session.id)
        event = self.broker.publish(
            self.session.id,
            "audio.gap",
            {
                "reason": reason,
                "dropped_bytes": dropped_bytes,
            },
            audience_visible=True,
        )
        asyncio.create_task(self.pipeline.relay.publish(event.model_dump(mode="json")))

    async def _degraded(self, reason: str) -> None:
        if reason not in self._degraded_reasons:
            self._degraded_reasons.add(reason)
            event = self.broker.publish(
                self.session.id,
                "pipeline.degraded",
                {
                    "reason": reason,
                    "component": reason.split(":", 1)[0],
                    "active_reasons": sorted(self._degraded_reasons),
                },
                audience_visible=True,
            )
            asyncio.create_task(
                self.pipeline.relay.publish(event.model_dump(mode="json"))
            )

    async def _recovered(self, component: str, *, force: bool = False) -> None:
        resolved = {
            reason
            for reason in self._degraded_reasons
            if reason == component or reason.startswith(f"{component}:")
        }
        if resolved:
            self._degraded_reasons.difference_update(resolved)
        if resolved or force:
            event = self.broker.publish(
                self.session.id,
                "pipeline.recovered",
                {
                    "component": component,
                    "remaining_reasons": sorted(self._degraded_reasons),
                },
                audience_visible=True,
            )
            asyncio.create_task(
                self.pipeline.relay.publish(event.model_dump(mode="json"))
            )


class CaptureConflict(RuntimeError):
    def __init__(self, owner_label: str) -> None:
        super().__init__(f"Audio capture is active on {owner_label}")
        self.owner_label = owner_label


@dataclass
class ActiveAudioLease:
    capture_id: str
    owner_label: str
    stream: LiveAudioStream
    generation: int
    expiry_task: asyncio.Task | None = None


class LiveRuntime:
    def __init__(self) -> None:
        self.store = LiveStore()
        self.broker = LiveEventBroker(self.store)
        self.nemotron_asr = LocalNemotronClient()
        self.local_asr = LocalWhisperKitClient()
        self.cohere_asr = CohereArabicClient()
        self.translations = TranslationProviderSet()
        self.suggestions = ReviewSuggestionService(
            self.translations,
            normalize_arabic,
            references.quran_vocabulary_rows,
        )
        self.speech_factory = SpeechProviderFactory(
            self.local_asr,
            self.cohere_asr,
            nemotron_client=self.nemotron_asr,
            semantic_completion_probe=references.has_complete_quran_ending,
            semantic_continuation_probe=references.has_likely_quran_continuation,
        )
        self.relay = TextRelay()
        self.pipeline = LivePipeline(
            self.store,
            self.broker,
            self.translations,
            self.relay,
            adaptive_finalizer=self.cohere_asr,
        )
        self._active_audio: dict[UUID, ActiveAudioLease] = {}
        self._audio_lock = asyncio.Lock()
        self._capture_generation = 0
        self._model_warm_tasks: dict[UUID, asyncio.Task[bool]] = {}

    async def reconcile_pipeline_state(self) -> None:
        """Close stale transient ASR incidents after an edge restart."""
        active_sessions = [
            session for session in self.store.sessions() if session.status != "ended"
        ]
        if not active_sessions:
            return
        nemotron_status, local_status, cohere_status = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
        )
        for session in active_sessions:
            if session.asr_engine == "adaptive":
                # A restarted API no longer owns the previous session lease.
                # Re-establish it so selective refinement is warm, while still
                # allowing Nemotron to continue if the optional model cannot
                # be loaded.
                await self.cohere_asr.warm_for_session(str(session.id))
                cohere_status = await self.cohere_asr.status()
            await self.pipeline.flush_semantic_units(session.id)
            await self.pipeline.resume_auto_publish(session.id)
            if session.status != "live":
                continue
            remaining = []
            if session.asr_engine == "cohere_arabic" and not cohere_status["available"]:
                remaining.append("cohere_finalizer:unavailable")
            primary_ready = (
                nemotron_status["available"]
                if session.asr_engine in {"adaptive", "nemotron"}
                else local_status["available"]
            )
            if primary_ready or (
                session.asr_engine == "adaptive" and local_status["available"]
            ):
                self.broker.publish(
                    session.id,
                    "pipeline.recovered",
                    {
                        "component": "local_asr",
                        "remaining_reasons": remaining,
                    },
                    audience_visible=True,
                )
            if session.asr_engine == "cohere_arabic" and cohere_status["available"]:
                self.broker.publish(
                    session.id,
                    "pipeline.recovered",
                    {
                        "component": "cohere_finalizer",
                        "remaining_reasons": [],
                    },
                    audience_visible=True,
                )

    async def prepare_session(self, session: LiveSession) -> None:
        if session.asr_engine == "adaptive":
            existing = self._model_warm_tasks.get(session.id)
            if existing is None or existing.done():
                self._model_warm_tasks[session.id] = asyncio.create_task(
                    self.cohere_asr.warm_for_session(str(session.id))
                )

    async def session_models_ready(self, session: LiveSession) -> bool:
        nemotron, translation = await asyncio.gather(
            self.nemotron_asr.status(),
            self.translations.local_status(),
        )
        if not nemotron.get("available") or not (
            translation.get("available") and translation.get("license_accepted")
        ):
            return False
        if session.asr_engine != "adaptive":
            return True
        warm_task = self._model_warm_tasks.get(session.id)
        if warm_task is not None and not warm_task.done():
            return False
        if warm_task is not None:
            try:
                if not warm_task.result():
                    return False
            except Exception:
                return False
        return bool((await self.cohere_asr.status()).get("available"))

    async def release_session_models(self, session: LiveSession) -> None:
        warm_task = self._model_warm_tasks.pop(session.id, None)
        if warm_task is not None and not warm_task.done():
            warm_task.cancel()
            await asyncio.gather(warm_task, return_exceptions=True)
        if session.asr_engine == "adaptive":
            await self.cohere_asr.release_session(str(session.id))
        if not any(
            active.status != "ended"
            and active.id != session.id
            and active.asr_engine in {"whisperkit", "cohere_arabic", "adaptive"}
            for active in self.store.sessions()
        ):
            await self.local_asr.stop_recovery()

    async def shutdown(self) -> None:
        await self.cohere_asr.stop()
        await self.local_asr.stop_recovery()

    async def select_engines(self, body: LiveSessionCreate) -> tuple[str, str]:
        nemotron_asr, local_asr, cohere_asr = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
        )
        local_translation = await self.translations.local_status()
        if body.asr_engine == "nemotron" and nemotron_asr["available"]:
            selected_asr = f"nemotron:{self.nemotron_asr.model}"
        elif body.asr_engine == "adaptive" and nemotron_asr["available"]:
            selected_asr = f"nemotron:{self.nemotron_asr.model}:adaptive"
        elif body.asr_engine == "adaptive" and local_asr["available"]:
            selected_asr = f"whisperkit-recovery:{self.local_asr.model}"
        elif not local_asr["available"]:
            selected_asr = "unavailable"
        elif body.asr_engine == "cohere_arabic" and cohere_asr["available"]:
            selected_asr = (
                f"whisperkit:{self.local_asr.model}"
                f" + cohere-final:{self.cohere_asr.model}"
            )
        else:
            selected_asr = f"whisperkit:{self.local_asr.model}"
        return (
            selected_asr,
            self.translations.provider_name
            if local_translation["available"] and local_translation["license_accepted"]
            else "unavailable",
        )

    async def readiness(self) -> dict[str, Any]:
        nemotron_asr, local_asr, cohere_asr, local_translation = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
            self.translations.local_status(),
        )
        reference_status = await run_in_threadpool(references.status)
        vad = SileroVad()
        local_asr["vad"] = {
            "available": vad.available,
            "provider": "silero-onnx" if vad.available else "adaptive-energy-fallback",
            "model_path": str(vad.path),
        }
        warnings: list[str] = []
        if not nemotron_asr["available"]:
            if local_asr["available"]:
                warnings.append(
                    "Nemotron is not ready; WhisperKit recovery is available"
                )
            else:
                warnings.append("No local streaming speech engine is available")
        if not vad.available:
            warnings.append(
                "Silero VAD weights are absent; adaptive energy VAD is active"
            )
        if not nemotron_asr["available"] and not local_asr["available"]:
            warnings.append("No speech engine is available")
        elif (
            not cohere_asr.get("configured")
            and cohere_asr.get("device_check", {}).get("valid")
        ):
            warnings.append(
                "Accuracy specialist unavailable · Nemotron result remains active"
            )
        if not (
            local_translation["available"] and local_translation["license_accepted"]
        ):
            warnings.append("No translation engine is available")
        relay_status = await self.relay.status()
        if not relay_status["configured"] and not relay_status["lan_url"]:
            warnings.append(
                "Venue LAN address was not detected; audience access is local only"
            )
        elif not relay_status["tls_ready"]:
            warnings.append(
                "Phone microphone access needs venue HTTPS; restart the LAN proxy"
            )
        return {
            "ready": not any(warning.startswith("No ") for warning in warnings),
            "local_asr": local_asr,
            "nemotron_asr": nemotron_asr,
            "cohere_asr": cohere_asr,
            "local_translation": local_translation,
            "references": reference_status,
            "relay": relay_status,
            "warnings": warnings,
        }

    async def open_audio(
        self,
        session: LiveSession,
        capture_id: str,
        owner_label: str,
        *,
        takeover: bool = False,
    ) -> LiveAudioStream:
        previous: ActiveAudioLease | None = None
        async with self._audio_lock:
            current = self._active_audio.get(session.id)
            if current and current.capture_id == capture_id:
                if current.expiry_task is not None:
                    current.expiry_task.cancel()
                    current.expiry_task = None
                return current.stream
            if current and not takeover:
                raise CaptureConflict(current.owner_label)
            if current:
                previous = current
            stream = LiveAudioStream(
                session, self.pipeline, self.broker, self.speech_factory
            )
            await stream.start()
            self._capture_generation += 1
            lease = ActiveAudioLease(
                capture_id=capture_id,
                owner_label=owner_label[:80],
                stream=stream,
                generation=self._capture_generation,
            )
            self._active_audio[session.id] = lease
        if previous is not None:
            asyncio.create_task(previous.stream.close(drain=False))
            self.broker.publish(
                session.id,
                "capture.handed_off",
                {
                    "from": previous.owner_label,
                    "to": owner_label[:80],
                },
            )
        else:
            self.broker.publish(
                session.id,
                "capture.acquired",
                {"owner": owner_label[:80]},
            )
        return stream

    def owns_audio(
        self,
        session_id: UUID,
        capture_id: str,
        stream: LiveAudioStream,
    ) -> bool:
        current = self._active_audio.get(session_id)
        return bool(
            current and current.capture_id == capture_id and current.stream is stream
        )

    async def close_audio(
        self,
        session_id: UUID,
        capture_id: str,
        *,
        stopped: bool,
    ) -> None:
        async with self._audio_lock:
            current = self._active_audio.get(session_id)
            if current is None or current.capture_id != capture_id:
                return
            if stopped:
                self._active_audio.pop(session_id, None)
            else:
                if current.expiry_task is not None:
                    current.expiry_task.cancel()
                current.expiry_task = asyncio.create_task(
                    self._expire_audio(
                        session_id,
                        capture_id,
                        current.generation,
                    )
                )
                return
        await current.stream.close()

    async def stop_session_audio(self, session_id: UUID) -> None:
        async with self._audio_lock:
            current = self._active_audio.pop(session_id, None)
            if current and current.expiry_task is not None:
                current.expiry_task.cancel()
        if current is not None:
            await current.stream.close()

    async def _expire_audio(
        self,
        session_id: UUID,
        capture_id: str,
        generation: int,
    ) -> None:
        await asyncio.sleep(6)
        stream: LiveAudioStream | None = None
        async with self._audio_lock:
            current = self._active_audio.get(session_id)
            if (
                current
                and current.capture_id == capture_id
                and current.generation == generation
            ):
                self._active_audio.pop(session_id, None)
                stream = current.stream
        if stream is not None:
            await stream.close()


# Imported by the API router. Tests can replace its components independently.
live_runtime = LiveRuntime()
