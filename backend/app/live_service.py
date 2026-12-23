from __future__ import annotations

import asyncio
import hashlib
import json
import inspect
import ipaddress
import os
import re
import socket
import time
from collections import defaultdict, deque
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi.concurrency import run_in_threadpool

from .audio_coverage import AudioCoverageLedger
from .asr_selection import (
    AsrSelectionPolicy,
    obvious_correction,
    trim_previous_verification_overlap,
    trim_unowned_edges,
)
from .caption_outputs import CaptionOutputs, is_error_evidence, output_status, source_key
from .caption_boundaries import choose_caption_boundaries
from .system_memory import memory_status
from .speech_output import SpeechOutputs
from .voice_capture import VoiceCapture
from sacrebleu.metrics import CHRF
from .review_corrections import rebase_candidates
from .live_broker import LiveEventBroker
from .live_models import (
    AsrCandidate,
    CaptionTextRun,
    CheckpointVerificationRecord,
    EngineHypothesis,
    LiveDraft,
    LiveReference,
    LiveSegment,
    LiveSession,
    LiveSessionCreate,
    StableAsrToken,
    TargetLocale,
)
from .live_providers import (
    CohereArabicClient,
    IncompleteVerification,
    LocalNemotronClient,
    LocalTtsClient,
    LocalWhisperKitClient,
    SpeechProviderFactory,
    SpeechmaticsBatchClient,
    SpeechSessionCallbacks,
    SileroVad,
    TranslationBatchResult,
    TranslationProviderSet,
    is_non_speech_transcript,
    mark_vocatives,
)
from .translation.base import TranslationRequest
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
    rank_token_boundary_candidates,
    right_context_continues,
    right_context_confirms_boundary,
    typical_pause_seconds,
)
from .khutbah_formulas import repair_formulas
from .services import normalize_arabic, references


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _PauseCandidate:
    start_seconds: float
    end_seconds: float
    duration_seconds: float


@dataclass
class _RetryAudioInterval:
    checkpoint_id: str
    utterance_id: str | None
    start_seconds: float
    end_seconds: float
    baseline_text: str
    pcm: bytearray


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
                len(fragment) >= 3
                and extension >= 2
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
            and len(left_tokens[differences[0]]) == len(right_tokens[differences[0]])
            and SequenceMatcher(
                None,
                left_tokens[differences[0]],
                right_tokens[differences[0]],
                autojunk=False,
            ).ratio()
            >= 0.75
        )
        if all(left_tokens) and (left_tokens == right_tokens or fuzzy_handoff):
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
            hypothesis.stable_tokens[-1].posterior if hypothesis.stable_tokens else None
        ),
    }
    return {
        key: round(value * 1000) for key, value in values.items() if value is not None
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
        # The LAN proxy derives this address from the active physical macOS
        # interface. Prefer it over a UDP route, which can point at a VPN utun
        # interface and disagree with the certificate used by venue phones.
        candidates.append(marker.read_text().strip())
    except OSError:
        pass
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
    # Do not resolve the Mac hostname here. ``getaddrinfo(gethostname())`` can
    # enter mDNS and block indefinitely when the active network/VPN changes.
    # This helper is reached by the async readiness endpoint, so that one
    # synchronous lookup used to freeze the only Uvicorn worker. The proxy's
    # marker and the non-I/O UDP route probe already cover the supported venue
    # network paths; returning no LAN URL is safer than taking the API down.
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
            local_probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                local_probe.bind((candidate, 0))
            except OSError:
                continue
            finally:
                local_probe.close()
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


REVIEW_HOLD_MAX_SECONDS = 5.0
# The only reasons a caption is held in the default mode: a person asked for
# it. Everything else is published, marked when there is evidence of an error.
HOLD_REASONS = frozenset({
    "moderator_hold", "moderator_editing", "review_all", "session_ended_before_publication",
})
# A decoder mid-sentence reports progress about every second and is forced to
# finalize within 30 s. Twenty seconds of silence from it while audio keeps
# arriving means it is stuck (seen: a sentence hand-off that never resolved,
# 35 minutes of a session lost while the studio still showed "listening").
ENGINE_STALL_SECONDS = 20.0
# A Quran citation needs a considerable quotation. Short verses and common
# phrases matched by chance ("أو نذراً", two words, was shown as Quran 77:6).
# The basmala (four words) still counts.
MIN_QURAN_REFERENCE_TOKENS = 4
# A single packet normally takes milliseconds; never let one hang the stream.
ENGINE_PUSH_TIMEOUT_SECONDS = 15.0
TRANSLATION_AGREEMENT_MIN_CHRF = 65.0
_CHRF = CHRF()
_NEGATION = re.compile(r"\b(not|no|never|nothing|none|nobody|neither|nor|without|cannot)\b|n't\b", re.I)


def _english_negations(text: str) -> list[str]:
    return sorted(match.group(0).lower() for match in _NEGATION.finditer(text))

# A gap this long between two decoded words counts as a pause candidate.
TOKEN_PAUSE_MIN_SECONDS = 0.30
# While a reviewer's pointer rests on a caption its countdowns stop. The studio
# renews this lease while the pointer stays, so a closed laptop or dropped
# connection cannot freeze the audience feed.
ATTENTION_LEASE_SECONDS = 30.0
# A session left "live" with no activity this long is a forgotten one, not
# a khutbah to resume: an API restart does not load its models.
STALE_SESSION_HOURS = 6
# A 30-minute khutbah in English and German uses roughly 50,000 DeepL
# characters including speculative translations that Cohere then changes.
DEEPL_CHARACTERS_PER_SERMON = 50_000
DEEPL_LOW_QUOTA_CHARACTERS = 2 * DEEPL_CHARACTERS_PER_SERMON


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
        self._reference_cache: OrderedDict[tuple, list] = OrderedDict()
        self._reference_cache_lock = RLock()
        self._pending_final_audio_start: dict[tuple[UUID, str], float] = {}
        self._early_translation_tasks: dict[tuple[UUID, int], asyncio.Task] = {}
        # Per session: uncertainty reason -> (start, end) of the audio it came from.
        self._draft_reason_scope: dict[UUID, dict[str, tuple[float, float]]] = {}
        # Pause indices known only from word timestamps (no measured silence).
        self._weak_pause_indices: dict[UUID, set[int]] = {}
        self._verification_offline_sessions: set[UUID] = set()
        self._verification_warm_attempted_at: dict[UUID, float] = {}
        self._speculative_translation_stats: dict[str, int] = {"reused": 0, "discarded": 0}
        self.asr_selector = AsrSelectionPolicy()
        self._pending_final_audio: dict[tuple[UUID, str], bytearray] = {}
        self._semantic_audio: dict[UUID, bytearray] = {}
        self._semantic_audio_start_seconds: dict[UUID, float] = {}
        self._semantic_retry_audio: dict[UUID, list[_RetryAudioInterval]] = {}
        self._checkpoint_tails: dict[tuple[UUID, int], tuple[float, bytearray, str]] = {}
        # Verified mode checks each committed caption with Cohere by default.
        # Per-checkpoint verification (true) made captions ~22-27 s long and
        # put them on screen ~11 s after their last word; per caption keeps
        # Fast-mode boundaries: dev WER 14.3% -> 9.8% for about +1.2 s.
        # Verified mode checks each committed caption. Checking acoustic
        # checkpoints instead measured worse on every axis (dev split: 8.7% WER
        # with ~27 s captions vs 7.5% with ~9 s); kept only for tests.
        self.checkpoint_verification_enabled = False
        # Adaptive verification consumes a continuous copy of accepted PCM.
        # It is deliberately independent of VAD so quiet speech that the live
        # endpoint detector missed is still available to the specialist.
        self._continuous_audio: dict[tuple[UUID, int], bytearray] = {}
        self._continuous_audio_start_sample: dict[tuple[UUID, int], int] = {}
        self._continuous_audio_total_samples: dict[tuple[UUID, int], int] = {}
        self._continuous_audio_consumed_samples: dict[tuple[UUID, int], int] = {}
        self._enrichment_tasks: set[asyncio.Task] = set()
        self._supervisor_tasks: set[asyncio.Task] = set()
        self._background_reference_tasks: set[asyncio.Task] = set()
        self._background_reference_segments: dict[asyncio.Task, UUID] = {}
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
        self._task_generations: dict[asyncio.Task, int] = {}
        self._task_registry: dict[tuple[UUID, UUID, int, str], asyncio.Task] = {}
        self._segment_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        # Processing serialization is deliberately distinct from the short
        # mutation lock: model inference must never block reviewer edits.
        self._processing_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._bundle_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._publication_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._semantic_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._semantic_pending: dict[UUID, UUID] = {}
        self._semantic_candidates: dict[UUID, SemanticBoundaryDecision] = {}
        self._semantic_best_token_boundary: dict[UUID, TokenBoundaryReconciliation] = {}
        self._semantic_settle_tasks: dict[UUID, asyncio.Task] = {}
        self._semantic_hard_deadline_tasks: dict[UUID, asyncio.Task] = {}
        # Sessions currently waiting for a sentence to continue. This is normal
        # speech, reported as semantic.waiting, never as a degraded pipeline.
        self._semantic_wait_degraded: set[UUID] = set()
        self._pause_profiles: dict[UUID, deque[float]] = defaultdict(
            lambda: deque(maxlen=24)
        )
        self._pause_candidates: dict[UUID, deque[_PauseCandidate]] = defaultdict(
            lambda: deque(maxlen=48)
        )
        self._stable_token_ledgers: dict[UUID, list[StableAsrToken]] = defaultdict(list)
        # Checkpoint handoffs may assign the final a new utterance ID. Track
        # each live partial's audio interval so that finalization can retire
        # the older manager's hypothesis for the same accepted PCM.
        self._active_utterance_ranges: dict[UUID, dict[str, tuple[float, float]]] = defaultdict(dict)
        self._retired_utterances: dict[UUID, set[str]] = defaultdict(set)
        # Retired utterance -> the standby utterance that inherited its live
        # words. The retired manager's final still commits those words, so
        # the successor must then own them as an already-committed prefix.
        self._rebound_utterances: dict[UUID, dict[str, str]] = defaultdict(dict)
        # A forced active-speech handoff can end with a decoder word-piece that
        # only the overlapping manager can complete. It remains transient and
        # may not authorize a semantic caption or appear as a clipped word.
        self._edge_tail_pending: set[UUID] = set()
        # A native manager handoff owns accepted overlap/continuation audio
        # before its first stable token exists. Semantic timers may not commit
        # the preceding caption during that unresolved ownership interval.
        self._acoustic_handoff_pending: set[UUID] = set()
        self._auto_publish_tasks: dict[UUID, asyncio.Task] = {}
        # Reviewer attention (pointer over a caption): lease expiry (monotonic),
        # when it began, total paused seconds, the paused auto-publish time,
        # and the lease watcher.
        self._attention: dict[UUID, float] = {}
        self.outputs = CaptionOutputs(store, broker, self._attention.__contains__)
        self._attention_started: dict[UUID, datetime] = {}
        self._attention_paused_seconds: dict[UUID, float] = {}
        self._paused_countdowns: dict[UUID, float] = {}
        self._attention_watchers: dict[UUID, asyncio.Task] = {}
        # Publication is chronological, but a caption waiting for a human may
        # hold the audience feed only this long. It is then skipped on air and
        # stays reviewable; nothing unverified is published. At 15 s, captions
        # behind a hold reached the audience at 9.3 s median instead of 4.8 s
        # (real-time dev run); 5 s still allows a one-key approval.
        self.review_hold_max_seconds = REVIEW_HOLD_MAX_SECONDS
        self._review_hold_wakeups: dict[UUID, asyncio.Task] = {}
        self._review_hold_skipped: dict[UUID, set[UUID]] = defaultdict(set)
        self._latest_speech_started: dict[UUID, float] = {}
        self._latest_speech_ended: dict[UUID, float] = {}
        self._sessions_with_audio_gap: set[UUID] = set()
        # Sample ranges are the authority for whether submitted model audio
        # actually covers a caption. This is content-free and survives capture
        # reconnects while every PCM owner remains transient and bounded.
        self._audio_coverage: dict[UUID, AudioCoverageLedger] = {}
        self._last_partial_event_at: dict[tuple[UUID, str], float] = {}
        self.semantic_soft_tokens = max(
            24, int(os.getenv("SEMANTIC_SOFT_TOKENS", "32"))
        )
        self.semantic_max_tokens = max(
            self.semantic_soft_tokens + 12,
            int(os.getenv("SEMANTIC_MAX_TOKENS", "52")),
        )
        self.semantic_natural_min_tokens = max(
            10, int(os.getenv("SEMANTIC_NATURAL_MIN_TOKENS", "16"))
        )
        # Token reconciliation may repair ownership at an acoustic seam, but
        # it must never visibly repartition most of an already stable passage.
        # Only a short dependent tail is allowed to move into Live. Exact
        # completed-Quran splitting remains a separate, canonical operation.
        self.semantic_reassignment_max_tail_tokens = max(
            2, int(os.getenv("SEMANTIC_REASSIGNMENT_MAX_TAIL_TOKENS", "6"))
        )
        self.semantic_reassignment_min_left_tokens = max(
            6, int(os.getenv("SEMANTIC_REASSIGNMENT_MIN_LEFT_TOKENS", "8"))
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
        self.acoustic_checkpoint_request = None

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
        maximum = int(self.semantic_audio_capacity_seconds * 16_000) * 2
        # Prefer the continuous capture slice. The per-utterance PCM remains a
        # compatibility fallback for tests and non-v2 adapters. Because the
        # boundary timestamp is measured on the same 16 kHz session clock,
        # this slice includes pauses, VAD false negatives and boundary words.
        capture_key = (session_id, hypothesis.capture_generation)
        retained_start = max(
            self._continuous_audio_start_sample.get(capture_key, 0),
            self._continuous_audio_consumed_samples.get(capture_key, 0),
        ) / 16_000
        retained = self._consume_continuous_audio(
            session_id,
            hypothesis.capture_generation,
            through_sample=max(0, round(hypothesis.end_seconds * 16_000)),
        )
        if not retained and pcm and capture_key not in self._continuous_audio_total_samples:
            retained = bytearray(pcm[-maximum:])
            retained_start = max(0, hypothesis.end_seconds - len(retained) / 32_000)
        if not retained:
            return
        elif len(retained) > maximum:
            excess = len(retained) - maximum
            excess -= excess % 2
            retained[:excess] = bytes(excess)
            del retained[:excess]
            retained_start += excess / 32_000
            self._sessions_with_audio_gap.add(session_id)
        key = (session_id, hypothesis.utterance_id)
        previous = self._pending_final_audio.pop(key, None)
        if previous is not None:
            self._erase_audio(previous)
        self._pending_final_audio[key] = retained
        self._pending_final_audio_start[key] = retained_start

    def retain_stream_audio(
        self,
        session_id: UUID,
        capture_generation: int | bytes,
        pcm: bytes | None = None,
        *,
        origin_seconds: float = 0.0,
    ) -> None:
        """Retain bounded accepted PCM without waiting for ASR or VAD."""
        if pcm is None:
            pcm = bytes(capture_generation)
            capture_generation = 0
        if not pcm:
            return
        try:
            session = self.store.session(session_id)
        except KeyError:
            return
        if session.asr_engine != "adaptive":
            return
        key = (session_id, capture_generation)
        audio = self._continuous_audio.setdefault(key, bytearray())
        audio.extend(pcm)
        samples = len(pcm) // 2
        origin_sample = max(0, round(origin_seconds * 16_000))
        self._continuous_audio_total_samples[key] = (
            self._continuous_audio_total_samples.get(key, origin_sample) + samples
        )
        self._continuous_audio_start_sample.setdefault(key, origin_sample)
        self._continuous_audio_consumed_samples.setdefault(key, origin_sample)
        maximum = int(self.semantic_audio_capacity_seconds * 16_000) * 2
        if len(audio) > maximum:
            excess = len(audio) - maximum
            excess -= excess % 2
            audio[:excess] = bytes(excess)
            del audio[:excess]
            self._continuous_audio_start_sample[key] += excess // 2
            self._sessions_with_audio_gap.add(session_id)

    def _consume_continuous_audio(
        self,
        session_id: UUID,
        capture_generation: int,
        *,
        through_sample: int,
    ) -> bytearray:
        key = (session_id, capture_generation)
        audio = self._continuous_audio.get(key)
        if not audio:
            return bytearray()
        start_sample = self._continuous_audio_start_sample.get(key, 0)
        consumed = max(
            start_sample,
            self._continuous_audio_consumed_samples.get(key, start_sample),
        )
        available_end = start_sample + len(audio) // 2
        end_sample = min(max(consumed, through_sample), available_end)
        start_offset = max(0, (consumed - start_sample) * 2)
        end_offset = max(start_offset, (end_sample - start_sample) * 2)
        retained = bytearray(audio[start_offset:end_offset])
        self._continuous_audio_consumed_samples[key] = end_sample
        # Erase acknowledged prefix while retaining a small continuity tail.
        keep_from_sample = max(start_sample, end_sample - int(0.75 * 16_000))
        trim_bytes = max(0, (keep_from_sample - start_sample) * 2)
        if trim_bytes:
            audio[:trim_bytes] = bytes(trim_bytes)
            del audio[:trim_bytes]
            self._continuous_audio_start_sample[key] = keep_from_sample
        return retained

    def release_stream_audio(
        self,
        session_id: UUID,
        capture_generation: int | None = None,
    ) -> None:
        keys = [
            key
            for key in self._continuous_audio
            if key[0] == session_id
            and (capture_generation is None or key[1] == capture_generation)
        ]
        for key in keys:
            audio = self._continuous_audio.pop(key, None)
            if audio is not None:
                self._erase_audio(audio)
            self._continuous_audio_start_sample.pop(key, None)
            self._continuous_audio_total_samples.pop(key, None)
            self._continuous_audio_consumed_samples.pop(key, None)
        for key in list(self._checkpoint_tails):
            if key[0] == session_id and (capture_generation is None or key[1] == capture_generation):
                _end, tail, _text = self._checkpoint_tails.pop(key)
                self._erase_audio(tail)

    async def _adaptive_transcribe(
        self,
        pcm: bytes,
        locale: str,
        baseline_text: str,
    ) -> EngineHypothesis:
        if self.adaptive_finalizer is None:
            raise RuntimeError("Accuracy specialist is not configured")
        method = self.adaptive_finalizer.transcribe
        parameters = inspect.signature(method).parameters.values()
        supports_baseline = any(
            parameter.name == "baseline_text"
            or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
        if supports_baseline:
            return await method(
                pcm,
                locale,
                None,
                baseline_text=baseline_text,
            )
        return await method(pcm, locale, None)

    async def verify_acoustic_checkpoint(self, session_id: UUID, hypothesis: EngineHypothesis) -> EngineHypothesis:
        """Verify bounded acoustic subparts before waiting for a semantic caption.

        The native final worker preserves checkpoint order; streaming partials
        from the next manager remain independent while this request is running.
        No caption or semantic boundary is created by verification itself.
        """
        session = self.store.session(session_id)
        checkpoint_id = hypothesis.checkpoint_id or str(uuid4())
        if not self.checkpoint_verification_enabled or session.asr_engine != "adaptive":
            return hypothesis
        if hypothesis.checkpoint_verification is not None:
            # Adaptive provider finalization starts Cohere beside Nemotron at
            # the acoustic boundary. Reuse that result instead of submitting
            # the same PCM for a second, later specialist pass.
            self.broker.publish(session_id, "asr.checkpoint_verified", {
                "utterance_id": hypothesis.utterance_id,
                "status": hypothesis.checkpoint_verification,
                "provider": hypothesis.provider,
                "elapsed_ms": hypothesis.asr_latency_ms,
                "checkpoint_id": checkpoint_id,
                "start_seconds": hypothesis.start_seconds,
                "end_seconds": hypothesis.end_seconds,
                "attempt": 1,
                "queue_wait_ms": hypothesis.verification_queue_wait_ms,
                "audio_complete": hypothesis.verification_audio_complete,
            })
            return hypothesis.model_copy(update={"checkpoint_id": checkpoint_id})
        if "cohere" in hypothesis.provider.lower():
            return hypothesis.model_copy(update={
                "checkpoint_id": checkpoint_id,
                "checkpoint_verification": "confirmed",
            })
        key = (session_id, hypothesis.utterance_id or "")
        audio = self._pending_final_audio.get(key)
        start = self._pending_final_audio_start.get(key, hypothesis.start_seconds)
        if not audio or self.adaptive_finalizer is None:
            return hypothesis.model_copy(update={
                "checkpoint_id": checkpoint_id,
                "checkpoint_verification": "timed_out",
            })
        retained = bytearray(audio)
        tail_key = (session_id, hypothesis.capture_generation)
        previous = self._checkpoint_tails.pop(tail_key, None)
        previous_text = ""
        if previous is not None:
            end, tail, previous_text = previous
            if abs(end - start) < 0.03:
                retained[:0] = tail
            self._erase_audio(tail)
        next_tail = bytearray(audio[-20800:])  # 650 ms, never an extra caption
        self._checkpoint_tails[tail_key] = (start + len(audio) / 32000, next_tail, hypothesis.text)
        started = time.perf_counter()
        self.broker.publish(session_id, "asr.checkpoint_verifying", {
            "checkpoint_id": checkpoint_id,
            "utterance_id": hypothesis.utterance_id, "start_seconds": start,
            "end_seconds": hypothesis.end_seconds, "attempt": 1,
        })
        result = hypothesis.model_copy(update={
            "checkpoint_id": checkpoint_id,
            "checkpoint_verification": "timed_out",
        })
        try:
            cohere = await self._adaptive_transcribe(
                bytes(retained),
                session.source_locale,
                hypothesis.text,
            )
            self.broker.publish(
                session_id,
                "pipeline.recovered",
                {
                    "component": "cohere_finalizer",
                    "remaining_reasons": [],
                },
            )
            text = sanitize_asr_transcript(cohere.text)
            if previous_text:
                text = trim_previous_verification_overlap(previous_text, text, hypothesis.text, max_tokens=3)
            text = trim_unowned_edges(hypothesis.text, text, previous_text=previous_text or "")
            if not text or is_non_speech_transcript(text) or verifier_repetition_hallucination(text):
                return result
            baseline = LiveSegment(session_id=session_id, arabic_text=hypothesis.text,
                asr_provider=hypothesis.provider, start_seconds=hypothesis.start_seconds,
                end_seconds=hypothesis.end_seconds)
            decision = self.asr_selector.choose_candidate(baseline, text, risk_score=0.6)
            identical = normalize_arabic(text) == normalize_arabic(hypothesis.text)
            selected = text if decision.use_cohere else hypothesis.text
            status = "review_required" if decision.hold and not identical else "confirmed" if identical else "replaced" if decision.use_cohere else "confirmed"
            reasons = [reason for reason in hypothesis.uncertainty_reasons
                       if not decision.use_cohere or reason in {"asr_audio_gap", "audio_gap"}]
            if decision.hold and not identical:
                reasons.append("asr_disagreement")
            result = hypothesis.model_copy(update={
                "text": selected, "stable_text": selected,
                "provider": cohere.provider if decision.use_cohere else hypothesis.provider,
                "confidence": cohere.confidence if decision.use_cohere else hypothesis.confidence,
                "checkpoint_verification": status,
                "checkpoint_id": checkpoint_id,
                "verification_audio_complete": cohere.verification_audio_complete,
                "verification_decoded_windows": cohere.verification_decoded_windows,
                "verification_retried_windows": cohere.verification_retried_windows,
                "verification_queue_wait_ms": cohere.verification_queue_wait_ms,
                "verification_decode_ms": cohere.verification_decode_ms,
                "uncertainty_reasons": list(dict.fromkeys(reasons)),
                "candidates": [] if identical else [
                    AsrCandidate(text=hypothesis.text, provider=hypothesis.provider, selected=not decision.use_cohere),
                    AsrCandidate(text=text, provider=cohere.provider, selected=decision.use_cohere,
                        latency_ms=round((time.perf_counter() - started) * 1000)),
                ],
            })
            self._checkpoint_tails[tail_key] = (start + len(audio) / 32000, next_tail, selected)
            return result
        except asyncio.CancelledError:
            raise
        except IncompleteVerification as exc:
            result = result.model_copy(update={
                "verification_audio_complete": bool(
                    exc.evidence.get("audio_complete", False)
                ),
                "verification_decoded_windows": int(
                    exc.evidence.get("decoded_windows", 0) or 0
                ),
                "verification_retried_windows": int(
                    exc.evidence.get("retried_windows", 0) or 0
                ),
                "verification_queue_wait_ms": int(
                    exc.evidence.get("queue_wait_ms", 0) or 0
                ),
                "verification_decode_ms": int(
                    exc.evidence.get("decode_ms", 0) or 0
                ),
            })
            return result
        except Exception:
            # A verification failure keeps the live words and the next window
            # still gets a fresh attempt. It never kills speech capture.
            return result
        finally:
            self._erase_audio(retained)
            self.broker.publish(session_id, "asr.checkpoint_verified", {
                "checkpoint_id": checkpoint_id,
                "utterance_id": hypothesis.utterance_id,
                "status": result.checkpoint_verification,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "start_seconds": start,
                "end_seconds": hypothesis.end_seconds,
                "attempt": 1,
                "queue_wait_ms": result.verification_queue_wait_ms,
                "audio_complete": result.verification_audio_complete,
                "decoded_windows": result.verification_decoded_windows,
                "retried_windows": result.verification_retried_windows,
            })

    def release_final_audio(
        self,
        session_id: UUID,
        utterance_id: str | None,
    ) -> None:
        if not utterance_id:
            return
        audio = self._pending_final_audio.pop((session_id, utterance_id), None)
        self._pending_final_audio_start.pop((session_id, utterance_id), None)
        if audio is not None:
            self._erase_audio(audio)

    def mark_audio_gap(self, session_id: UUID) -> None:
        self._sessions_with_audio_gap.add(session_id)

    def audio_coverage_ledger(
        self,
        session_id: UUID,
        *,
        origin_sample: int = 0,
    ) -> AudioCoverageLedger:
        ledger = self._audio_coverage.get(session_id)
        if ledger is None:
            ledger = AudioCoverageLedger(origin_sample)
            self._audio_coverage[session_id] = ledger
        return ledger

    def _detect_references_bounded(
        self,
        text: str,
        confidence: float,
        deadline_seconds: float,
        allow_internal_gap_recovery: bool = False,
        internal_gap_after_token: int | None = None,
    ):
        detector = references.detect_local
        if getattr(detector, "__self__", None) is not references:
            return detector(text, confidence)
        corpus_path = getattr(references.local_store, "db_path", None)
        corpus_version = corpus_path.stat().st_mtime_ns if corpus_path and corpus_path.exists() else 0
        # Results contain source-text character offsets, so the exact source
        # remains part of the key.  The other inputs also affect acceptance
        # and must not accidentally reuse a result produced under a looser
        # confidence/budget policy.
        key = (
            text,
            corpus_version,
            round(max(0.0, min(1.0, confidence)), 2),
            "critical" if deadline_seconds < 0.1 else "standard",
            bool(allow_internal_gap_recovery),
            internal_gap_after_token,
        )
        with self._reference_cache_lock:
            cached = self._reference_cache.get(key)
        if cached is not None:
            return cached
        # The critical path retrieves only resident Quran postings and the
        # pre-clustered Hadith representatives. Comprehensive alternate-source
        # discovery remains outside publication.
        result = references.detect_sacred_fast(
            text,
            confidence,
            deadline_seconds,
            allow_internal_gap_recovery=allow_internal_gap_recovery,
            internal_gap_after_token=internal_gap_after_token,
        )
        with self._reference_cache_lock:
            self._reference_cache[key] = result
            while len(self._reference_cache) > 64:
                self._reference_cache.popitem(last=False)
        return result

    @staticmethod
    def _erase_audio(audio: bytearray) -> None:
        audio[:] = bytes(len(audio))
        audio.clear()

    def _attach_semantic_audio(
        self,
        session_id: UUID,
        segment_id: UUID,
        utterance_id: str | None,
        *,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        baseline_text: str = "",
        checkpoint_id: str | None = None,
        verification_status: str | None = None,
    ) -> None:
        if not utterance_id:
            return
        audio = self._pending_final_audio.pop((session_id, utterance_id), None)
        start_seconds = self._pending_final_audio_start.pop((session_id, utterance_id), start_seconds)
        if audio is None:
            return
        if verification_status == "timed_out":
            interval_start = max(0.0, start_seconds or 0.0)
            interval_end = max(
                interval_start,
                end_seconds
                if end_seconds is not None
                else interval_start + len(audio) / 32_000,
            )
            self._semantic_retry_audio.setdefault(segment_id, []).append(
                _RetryAudioInterval(
                    checkpoint_id=checkpoint_id or str(uuid4()),
                    utterance_id=utterance_id,
                    start_seconds=interval_start,
                    end_seconds=interval_end,
                    baseline_text=" ".join(baseline_text.split()),
                    pcm=audio,
                )
            )
            return
        target = self._semantic_audio.setdefault(segment_id, bytearray())
        if start_seconds is not None:
            self._semantic_audio_start_seconds.setdefault(
                segment_id,
                max(0.0, start_seconds),
            )
        target.extend(audio)
        self._erase_audio(audio)
        maximum = int(self.semantic_audio_capacity_seconds * 16_000) * 2
        if len(target) > maximum:
            excess = len(target) - maximum
            # Trim on a whole-sample boundary; an odd cut misaligns every
            # later int16 sample sent to the verifier.
            excess -= excess % 2
            target[:excess] = bytes(excess)
            del target[:excess]
            self._semantic_audio_start_seconds[segment_id] = self._semantic_audio_start_seconds.get(segment_id, 0) + excess / 32_000
            self._sessions_with_audio_gap.add(session_id)

    @staticmethod
    def _draft_display_text(draft: LiveDraft | None) -> str:
        if draft is None:
            return ""
        combined = " ".join(draft.finalized_text.split())
        for active in draft.active_utterances.values():
            combined = " ".join(part for part in (combined, active.strip()) if part)
        return combined.strip()

    @staticmethod
    def _uncommitted_text(text: str, prefix: str) -> str:
        if not prefix:
            return text
        words, owned = text.split(), prefix.split()
        # Same-utterance snapshots are cumulative. This is ownership trimming,
        # not fuzzy deduplication of two separately spoken phrases.
        normalized = [normalize_arabic(word) for word in words]
        previous = [normalize_arabic(word) for word in owned]
        matcher = SequenceMatcher(None, previous, normalized, autojunk=False)
        matches = [b for b in matcher.get_matching_blocks() if b.size and b.a + b.size == len(previous)]
        if matches:
            boundary = matches[-1].b + matches[-1].size
            return " ".join(words[boundary:])
        # A corrected final word in the owned prefix still has a deterministic
        # edit-alignment boundary when its immediate left anchor survived.
        for tag, left, right, start, end in matcher.get_opcodes():
            if (tag == "replace" and right == len(previous) and right - left <= 2
                    and end - start <= right - left + 1 and left > 0
                    and previous[left - 1] == normalized[start - 1]):
                return " ".join(words[end:])
        # Stable text normally matches exactly. A radically revised prefix
        # cannot be safely re-owned; retain the current live view until final.
        return ""

    def _draft_payload(self, draft: LiveDraft | None) -> dict[str, Any] | None:
        if draft is None:
            return None
        display_text = self._draft_display_text(draft)
        if draft.session_id in self._edge_tail_pending and display_text:
            display_text = " ".join(display_text.split()[:-1])
        return {
            **draft.model_dump(mode="json"),
            "text": display_text,
        }

    @staticmethod
    def _draft_projection(draft: LiveDraft) -> LiveSegment:
        """Expose existing token/pause helpers to the text-only live draft."""

        return LiveSegment(
            id=draft.id,
            session_id=draft.session_id,
            arabic_text=draft.finalized_text,
            stage="assembling",
            asr_provider=draft.asr_provider,
            asr_candidates=draft.asr_candidates,
            asr_uncertainty_reasons=draft.asr_uncertainty_reasons,
            review_reasons=draft.asr_uncertainty_reasons,
            confidence=draft.confidence,
            start_seconds=draft.start_seconds,
            end_seconds=draft.end_seconds,
            asr_latency_ms=draft.asr_latency_ms,
            stage_timings_ms=draft.stage_timings_ms,
        )

    def _scope_draft_reasons(self, session_id: UUID, hypothesis: EngineHypothesis) -> list[str]:
        """Remember which stretch of audio each uncertainty reason came from."""

        scope = self._draft_reason_scope.setdefault(session_id, {})
        for reason in hypothesis.uncertainty_reasons:
            start, end = scope.get(reason, (hypothesis.start_seconds, hypothesis.end_seconds))
            scope[reason] = (min(start, hypothesis.start_seconds), max(end, hypothesis.end_seconds))
        return list(hypothesis.uncertainty_reasons)

    def _split_draft_reasons(
        self, session_id: UUID, reasons: list[str], boundary_seconds: float,
    ) -> tuple[list[str], list[str]]:
        """Reasons for the committed caption and for the remaining draft.

        A reason raised by one acoustic utterance (a sparse stretch across the
        sitting between the khutbahs, an audio gap) belongs only to captions
        that overlap that utterance. Copying it to every later caption held
        most of a second khutbah on a real recording. Reasons with unknown
        scope (for example after a restart) stay on both sides.
        """

        scope = self._draft_reason_scope.get(session_id, {})
        prefix = [r for r in reasons if r not in scope or scope[r][0] < boundary_seconds - 0.05]
        remainder = [r for r in reasons if r not in scope or scope[r][1] > boundary_seconds + 0.05]
        for reason in list(scope):
            if reason not in remainder:
                scope.pop(reason, None)
        return prefix, remainder

    def _save_partial_draft_locked(
        self,
        session_id: UUID,
        hypothesis: EngineHypothesis,
    ) -> LiveDraft | None:
        stable = " ".join((hypothesis.stable_text or "").split()).strip()
        if not stable:
            return self.store.live_draft(session_id)
        current = self.store.live_draft(session_id)
        utterance_id = hypothesis.utterance_id or "legacy-active"
        if utterance_id in self._retired_utterances[session_id]:
            return self.store.live_draft(session_id)
        if current is None:
            current = LiveDraft(
                session_id=session_id,
                asr_provider=hypothesis.provider,
                start_seconds=(
                    hypothesis.stable_tokens[0].start_seconds
                    if hypothesis.stable_tokens
                    else hypothesis.start_seconds
                ),
                end_seconds=hypothesis.end_seconds,
            )
        previous_revision = current.active_revisions.get(utterance_id, -1)
        committed_prefixes = dict(current.committed_prefixes)
        stable = self._uncommitted_text(stable, committed_prefixes.get(utterance_id, ""))
        if hypothesis.stream_revision < previous_revision:
            return current
        active = dict(current.active_utterances)
        active_revisions = dict(current.active_revisions)
        existing_range = self._active_utterance_ranges[session_id].get(utterance_id)
        inherited_start = min(
            hypothesis.start_seconds,
            existing_range[0] if existing_range else hypothesis.start_seconds,
        )
        if utterance_id not in active:
            new_words = normalize_arabic(stable).split()
            if len(new_words) >= 8:
                for old_id, old_text in list(active.items()):
                    old_range = self._active_utterance_ranges[session_id].get(old_id)
                    old_words = normalize_arabic(old_text).split()
                    if (not old_range or len(old_words) < 8
                            or committed_prefixes.get(old_id)
                            or not old_range[0] - 0.2 <= hypothesis.start_seconds <= old_range[1] + 2.0):
                        continue
                    blocks = [block for block in SequenceMatcher(
                        None, old_words, new_words, autojunk=False
                    ).get_matching_blocks() if block.size]
                    matched = sum(block.size for block in blocks)
                    if (not blocks or blocks[0].a > 1 or blocks[0].b > 1
                            or matched / min(len(old_words), len(new_words)) < 0.85):
                        continue
                    # The standby decoder replayed the previous manager's
                    # cumulative hypothesis under a new ID. Rebind its one
                    # visual owner now; waiting for the final causes a full
                    # duplicate to flash in the live draft.
                    if len(old_words) > len(normalize_arabic(stable).split()):
                        stable = old_text
                    inherited_start = min(inherited_start, old_range[0])
                    active.pop(old_id, None)
                    active_revisions.pop(old_id, None)
                    self._active_utterance_ranges[session_id].pop(old_id, None)
                    self._retired_utterances[session_id].add(old_id)
                    self._rebound_utterances[session_id][old_id] = utterance_id
        previous = current.active_utterances.get(utterance_id, "")
        if previous and stable.startswith(previous):
            chosen = stable
        elif previous and previous.startswith(stable):
            chosen = previous
        elif previous:
            # Streaming revisions may disagree at the unstable edge. Retain
            # the longer stable view until the acoustic final resolves it.
            chosen = (
                previous if len(previous.split()) >= len(stable.split()) else stable
            )
        else:
            chosen = stable
        active[utterance_id] = chosen
        active_revisions[utterance_id] = hypothesis.stream_revision
        self._active_utterance_ranges[session_id][utterance_id] = (
            inherited_start,
            max(hypothesis.end_seconds, existing_range[1] if existing_range else 0),
        )
        tokens = self._stable_token_ledgers[session_id]
        updated = current.model_copy(
            update={
                "active_utterances": active,
                "active_revisions": active_revisions,
                "committed_prefixes": committed_prefixes,
                "stable_tokens": tokens,
                "end_seconds": max(current.end_seconds, hypothesis.end_seconds),
            }
        )
        saved = self.store.save_live_draft(
            updated,
            expected_revision=current.revision
            if self.store.live_draft(session_id)
            else 0,
        )
        self._semantic_pending[session_id] = saved.id
        return saved

    def _save_final_draft_locked(
        self,
        session_id: UUID,
        hypothesis: EngineHypothesis,
        text: str,
    ) -> LiveDraft:
        current = self.store.live_draft(session_id)
        if current is None:
            current = LiveDraft(
                session_id=session_id,
                asr_provider=hypothesis.provider,
                start_seconds=(
                    hypothesis.stable_tokens[0].start_seconds
                    if hypothesis.stable_tokens
                    else hypothesis.start_seconds
                ),
                end_seconds=hypothesis.end_seconds,
            )
        owned_prefix = current.committed_prefixes.get(hypothesis.utterance_id or "", "")
        remaining_text = self._uncommitted_text(text, owned_prefix)
        if owned_prefix and not remaining_text and current.active_utterances.get(hypothesis.utterance_id or ""):
            # Never erase the last visible tail merely because a radically
            # different final cannot be anchored to already committed words.
            remaining_text = current.active_utterances[hypothesis.utterance_id]
        text = remaining_text
        finalized_through = current.stage_timings_ms.get("asr_finalized_through", 0) / 1000
        if not owned_prefix and finalized_through and current.finalized_text:
            # Active partials extend draft.end_seconds; that is NOT evidence
            # that a repeated word belongs to the preceding acoustic final.
            projection = self._draft_projection(current).model_copy(update={
                "arabic_text": current.finalized_text, "end_seconds": finalized_through,
            })
            text = self._trim_timed_single_word_replay(projection, text, hypothesis)
        active = dict(current.active_utterances)
        active_revisions = dict(current.active_revisions)
        retired = {hypothesis.utterance_id} if hypothesis.utterance_id else set()
        final_tokens = normalize_arabic(text).split()
        for active_id, active_text in active.items():
            if active_id in retired or not active_text.strip():
                continue
            interval = self._active_utterance_ranges[session_id].get(active_id)
            if interval is None or not (
                hypothesis.start_seconds - 0.15 <= interval[0]
                and interval[1] <= hypothesis.end_seconds + 0.15
            ):
                continue
            live_tokens = normalize_arabic(active_text).split()
            if not live_tokens or not final_tokens:
                continue
            blocks = [
                block for block in SequenceMatcher(
                    None, live_tokens, final_tokens, autojunk=False
                ).get_matching_blocks() if block.size
            ]
            matched = sum(block.size for block in blocks)
            # A covered interval alone is insufficient: the standby manager
            # can already hold words just beyond the verification frontier.
            if (matched / len(live_tokens) >= 0.80
                    and max((block.a + block.size for block in blocks), default=0)
                    >= len(live_tokens) - 1):
                retired.add(active_id)
        for active_id in retired:
            active.pop(active_id, None)
            active_revisions.pop(active_id, None)
            self._active_utterance_ranges[session_id].pop(active_id, None)
        self._retired_utterances[session_id].update(retired)
        committed_prefixes = {
            key: value
            for key, value in current.committed_prefixes.items()
            if key not in retired
        }
        successor = (
            self._rebound_utterances[session_id].pop(hypothesis.utterance_id, None)
            if hypothesis.utterance_id
            else None
        )
        if successor and successor in active and text.strip():
            # The successor's live text started with the words this final has
            # just committed. Strip them now and from its later cumulative
            # partials, otherwise they appear twice in the live draft.
            owned = " ".join(
                part for part in (committed_prefixes.get(successor, ""), text) if part
            )
            committed_prefixes[successor] = owned
            active[successor] = self._uncommitted_text(active[successor], text)
        candidates_by_provider = {
            candidate.provider: candidate for candidate in current.asr_candidates
        }
        for candidate in hypothesis.candidates:
            earlier = candidates_by_provider.get(candidate.provider)
            candidates_by_provider[candidate.provider] = candidate.model_copy(
                update={
                    "text": join_semantic_arabic(
                        earlier.text if earlier else "",
                        candidate.text,
                    ),
                    "latency_ms": (
                        (earlier.latency_ms or 0) + (candidate.latency_ms or 0)
                        if earlier
                        else candidate.latency_ms
                    ),
                    "selected": bool(
                        candidate.selected or (earlier and earlier.selected)
                    ),
                }
            )
        confidences = [
            value
            for value in (current.confidence, hypothesis.confidence)
            if value is not None
        ]
        merged_text = (
            join_semantic_arabic(current.finalized_text, text)
            if not owned_prefix and hypothesis.start_seconds < finalized_through - 0.05
            else " ".join(part for part in (current.finalized_text, text) if part)
        )
        checkpoint_states = [value for value in (current.checkpoint_verification, hypothesis.checkpoint_verification) if value]
        if current.finalized_text and current.checkpoint_verification is None:
            checkpoint_states.append("timed_out")
        checkpoint_state = next((value for value in ("review_required", "timed_out", "pending", "replaced", "confirmed") if value in checkpoint_states), None)
        checkpoint_records = list(current.checkpoint_verifications)
        if hypothesis.checkpoint_verification is not None:
            checkpoint_id = hypothesis.checkpoint_id or str(uuid4())
            record = CheckpointVerificationRecord(
                checkpoint_id=checkpoint_id,
                utterance_id=hypothesis.utterance_id,
                start_seconds=max(0.0, hypothesis.start_seconds),
                end_seconds=max(hypothesis.start_seconds, hypothesis.end_seconds),
                status=hypothesis.checkpoint_verification,
                attempts=1,
                audio_complete=hypothesis.verification_audio_complete,
                decoded_windows=hypothesis.verification_decoded_windows,
                retried_windows=hypothesis.verification_retried_windows,
                queue_wait_ms=hypothesis.verification_queue_wait_ms,
                decode_ms=hypothesis.verification_decode_ms,
            )
            checkpoint_records = [
                existing
                for existing in checkpoint_records
                if existing.checkpoint_id != checkpoint_id
            ]
            checkpoint_records.append(record)
        updated = current.model_copy(
            update={
                "finalized_text": merged_text,
                "checkpoint_verification": checkpoint_state,
                "checkpoint_count": (
                    len(checkpoint_records)
                    if checkpoint_records
                    else current.checkpoint_count
                    + int(hypothesis.checkpoint_verification is not None)
                ),
                "checkpoint_verifications": checkpoint_records,
                "active_utterances": active,
                "active_revisions": active_revisions,
                "committed_prefixes": committed_prefixes,
                "stable_tokens": self._stable_token_ledgers[session_id],
                "asr_provider": (
                    current.asr_provider
                    if current.finalized_text
                    and current.asr_provider == hypothesis.provider
                    else hypothesis.provider
                    if not current.finalized_text
                    else f"{current.asr_provider} + {hypothesis.provider}"
                ),
                "asr_candidates": list(candidates_by_provider.values()),
                "asr_uncertainty_reasons": list(
                    dict.fromkeys(
                        [
                            *current.asr_uncertainty_reasons,
                            *self._scope_draft_reasons(session_id, hypothesis),
                        ]
                    )
                ),
                "confidence": min(confidences) if confidences else None,
                "end_seconds": max(current.end_seconds, hypothesis.end_seconds),
                "asr_latency_ms": (
                    (current.asr_latency_ms or 0) + (hypothesis.asr_latency_ms or 0)
                )
                or None,
                "stage_timings_ms": {
                    **merge_asr_signal_timings(
                        current.stage_timings_ms,
                        asr_signal_timings(hypothesis),
                    ),
                    "asr_finalized_through": int(max(finalized_through, hypothesis.end_seconds) * 1000),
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
            }
        )
        saved = self.store.save_live_draft(
            updated,
            expected_revision=current.revision
            if self.store.live_draft(session_id)
            else 0,
        )
        self._semantic_pending[session_id] = saved.id
        return saved

    def _rank_draft_boundaries(
        self,
        session_id: UUID,
        draft: LiveDraft,
        hypothesis: EngineHypothesis,
        *,
        acoustic_seam: int | None = None,
        acoustic_checkpoint: bool = False,
    ) -> tuple[list[TokenBoundaryReconciliation], dict[int, float]]:
        """Return only current, semantically meaningful commit candidates."""

        combined_text = self._draft_display_text(draft)
        if self._token_boundaries_enabled(self.store.session(session_id)):
            projection = self._draft_projection(draft).model_copy(update={"arabic_text": combined_text})
            pauses, times = self._token_pause_indices(session_id, projection, hypothesis, len(draft.finalized_text.split()))
            quran = references.completed_quran_prefix_split(combined_text)
            ranked = choose_caption_boundaries(
                combined_text, pauses, times,
                typical_pause=typical_pause_seconds(self._pause_profiles[session_id]),
                quran_prefix_count=len(quran[0].split()) if quran else None,
                start_seconds=projection.start_seconds,
                weak_pauses=self._weak_pause_indices.get(session_id, set()),
            )
            if ranked:
                # Only actual indexed quotation spans protect a boundary. A
                # suspected attribution must not shelter unlimited commentary.
                try:
                    matches = self._detect_references_bounded(combined_text, 0.8, 0.045)
                    protected = [(match.start_char, match.end_char) for match in matches
                                 if match.confidence >= 0.96 and match.start_char is not None and match.end_char is not None
                                 and len(normalize_arabic(match.detected_text or "").split()) >= 6]
                    positions = [match.start() for match in re.finditer(r"\S+", combined_text)]
                    ranked = [candidate for candidate in ranked if not any(
                        start < positions[candidate.split_index] < end for start, end in protected
                    )]
                except Exception:
                    pass  # Retrieval is advisory; linguistic ownership remains valid.
            if quran:
                ranked = [TokenBoundaryReconciliation(
                    split_index=c.split_index, left_text=c.left_text, right_text=c.right_text,
                    score=c.score, margin=c.margin, confirmed=c.confirmed,
                    reason=f"completed_quran_verse:{quran[2]}" if c.split_index == len(quran[0].split()) else c.reason,
                ) for c in ranked]
            return ranked, times
        finalized_count = len(draft.finalized_text.split())
        if finalized_count < 2 or len(combined_text.split()) < 4:
            return [], {}
        # Include active stable right context in the transient projection.
        # Using finalized_text alone made the pause immediately before an
        # active utterance unmappable, so a clearly new discourse partial
        # could not commit the completed prefix until another acoustic final.
        projection = self._draft_projection(draft).model_copy(
            update={"arabic_text": combined_text}
        )
        seam = finalized_count if acoustic_seam is None else acoustic_seam
        pauses, boundary_times = self._token_pause_indices(
            session_id,
            projection,
            hypothesis,
            seam,
        )
        words = combined_text.split()
        total = len(words)
        # A native final can deliver ten or more stable words atomically. The
        # former six-word horizon then expired a genuine pause before Python
        # ever had a chance to observe it. Rank around the *real* pre-final
        # seam as well as the current tail and every recent timestamped pause.
        # This keeps the horizon short during partials while ensuring a single
        # checkpoint cannot skip it altogether.
        scan_seams = {max(2, min(finalized_count, seam)), finalized_count}
        scan_seams.update(
            index
            for index in pauses
            if 2 <= index <= finalized_count and index >= max(2, finalized_count - 32)
        )
        ranked_by_index: dict[int, TokenBoundaryReconciliation] = {}
        typical_pause = typical_pause_seconds(self._pause_profiles[session_id])
        for scan_seam in scan_seams:
            for candidate in rank_token_boundary_candidates(
                combined_text,
                acoustic_seam=scan_seam,
                pause_candidates=pauses,
                window_tokens=24,
                min_right_tokens=2,
                typical_pause=typical_pause,
            ):
                previous = ranked_by_index.get(candidate.split_index)
                if previous is None or candidate.score > previous.score:
                    ranked_by_index[candidate.split_index] = candidate
        ranked = list(ranked_by_index.values())
        quran_prefix = references.completed_quran_prefix_split(combined_text)
        quran_prefix_count = (
            len(quran_prefix[0].split()) if quran_prefix is not None else None
        )
        eligible: list[TokenBoundaryReconciliation] = []
        for candidate in ranked:
            left_count = candidate.split_index
            right_count = total - left_count
            if left_count > finalized_count or right_count < 2:
                continue
            completed_quran_prefix = bool(
                quran_prefix_count is not None
                and candidate.split_index == quran_prefix_count
            )
            explicit = bool(
                "terminal_punctuation" in candidate.reason
                or completed_quran_prefix
                or references.has_complete_quran_ending(candidate.left_text)
            )
            meaningful = bool(
                candidate.split_index in pauses
                or explicit
                or starts_new_discourse(candidate.right_text)
                or "independent_right_clause" in candidate.reason
            )
            if not meaningful:
                continue
            if references.has_likely_quran_continuation(
                candidate.left_text
            ) and not references.has_complete_quran_ending(candidate.left_text):
                continue
            left_decision = score_boundary(candidate.left_text)
            short_complete = bool(
                explicit
                or (
                    left_count >= 8
                    and left_decision.score >= 0.90
                    and not left_decision.incomplete
                    and starts_new_discourse(candidate.right_text)
                )
            )
            if left_count < 12 and not short_complete:
                continue
            long_safeguard = total > self.semantic_soft_tokens
            emergency_safeguard = total > self.semantic_max_tokens
            near_tail = right_count <= (28 if emergency_safeguard else 20)
            observed_in_checkpoint = bool(
                acoustic_checkpoint
                and acoustic_seam is not None
                and acoustic_seam - 24 <= candidate.split_index <= finalized_count
                and right_count <= 18
            )
            # Partials retain the strict 2-6-word confirmation horizon. A
            # completed native checkpoint may reveal the same horizon in one
            # atomic update, so permit that first observation up to 18 words.
            # Once a draft is unusually long, only a recent near-tail clause
            # can be selected; an old pause can never create a tiny caption.
            if right_count > 6 and not observed_in_checkpoint and not (
                long_safeguard and near_tail
            ):
                continue
            if long_safeguard and not near_tail:
                continue
            # Clear boundaries need only a short look-ahead.  A close runner-
            # up means ownership is still ambiguous, so wait for one extra
            # stable word (four rather than three) before committing.
            required_right = 2 if explicit else 3 if candidate.margin >= 0.12 else 4
            candidate_score = max(
                candidate.score,
                0.99 if completed_quran_prefix else 0.0,
            )
            required_score = (
                0.60
                if emergency_safeguard
                else 0.68
                if long_safeguard
                else 0.78
            )
            if right_count < required_right or candidate_score < required_score:
                continue
            if left_decision.incomplete or left_decision.continuation_likely:
                continue
            # Interior semantic ownership also owns verification audio. Never
            # estimate that cut from word counts; wait until token timing gives
            # us an exact boundary.
            if right_count and candidate.split_index not in boundary_times:
                continue
            eligible.append(
                TokenBoundaryReconciliation(
                    split_index=candidate.split_index,
                    left_text=candidate.left_text,
                    right_text=candidate.right_text,
                    score=candidate_score,
                    margin=candidate.margin,
                    confirmed=True,
                    reason=(
                        f"completed_quran_verse:{quran_prefix[2]}"
                        if completed_quran_prefix and quran_prefix is not None
                        else (
                            "long_unit_tail_break:"
                            if long_safeguard
                            else "commit_horizon:"
                        )
                        + candidate.reason
                    ),
                )
            )
        # Semantic score decides. Near-equal candidates prefer a useful body
        # close to twenty words. Once the draft has crossed the preferred
        # range, prefer the newest safe candidate so only a small tail remains
        # Live instead of moving an old passage backwards.
        eligible.sort(
            key=lambda item: (
                round(item.score / 0.04),
                (item.split_index if total > 28 else -abs(item.split_index - 20)),
                item.split_index,
            ),
            reverse=True,
        )
        if len(eligible) > 1 and eligible[0].score - eligible[1].score < 0.06:
            comparable = [
                item for item in eligible if eligible[0].score - item.score < 0.06
            ]
            comparable.sort(
                key=(
                    (lambda item: (-item.split_index,))
                    if total > 28
                    else (lambda item: (abs(item.split_index - 20), -item.split_index))
                )
            )
            eligible = [
                comparable[0],
                *[item for item in eligible if item != comparable[0]],
            ]
        return eligible, boundary_times

    def _move_draft_audio_to_segment(
        self,
        session_id: UUID,
        segment_id: UUID,
        *,
        boundary_seconds: float,
        has_remainder: bool,
    ) -> None:
        retry_intervals = self._semantic_retry_audio.pop(session_id, [])
        if retry_intervals:
            prefix_intervals: list[_RetryAudioInterval] = []
            suffix_intervals: list[_RetryAudioInterval] = []
            for interval in retry_intervals:
                if not has_remainder or interval.end_seconds <= boundary_seconds + 0.02:
                    prefix_intervals.append(interval)
                    continue
                if interval.start_seconds >= boundary_seconds - 0.02:
                    suffix_intervals.append(interval)
                    continue
                duration = max(
                    0.001,
                    interval.end_seconds - interval.start_seconds,
                )
                ratio = max(
                    0.0,
                    min(1.0, (boundary_seconds - interval.start_seconds) / duration),
                )
                cut = round(len(interval.pcm) * ratio)
                cut -= cut % 2
                words = interval.baseline_text.split()
                word_cut = max(0, min(len(words), round(len(words) * ratio)))
                prefix_pcm = bytearray(interval.pcm[:cut])
                suffix_pcm = bytearray(interval.pcm[cut:])
                self._erase_audio(interval.pcm)
                if prefix_pcm:
                    prefix_intervals.append(
                        _RetryAudioInterval(
                            checkpoint_id=interval.checkpoint_id,
                            utterance_id=interval.utterance_id,
                            start_seconds=interval.start_seconds,
                            end_seconds=boundary_seconds,
                            baseline_text=" ".join(words[:word_cut]),
                            pcm=prefix_pcm,
                        )
                    )
                if suffix_pcm:
                    suffix_intervals.append(
                        _RetryAudioInterval(
                            checkpoint_id=interval.checkpoint_id,
                            utterance_id=interval.utterance_id,
                            start_seconds=boundary_seconds,
                            end_seconds=interval.end_seconds,
                            baseline_text=" ".join(words[word_cut:]),
                            pcm=suffix_pcm,
                        )
                    )
            if prefix_intervals:
                self._semantic_retry_audio[segment_id] = prefix_intervals
            if suffix_intervals:
                self._semantic_retry_audio[session_id] = suffix_intervals
        audio = self._semantic_audio.pop(session_id, None)
        audio_start = self._semantic_audio_start_seconds.pop(session_id, None)
        if audio is None:
            return
        if not has_remainder:
            self._semantic_audio[segment_id] = audio
            if audio_start is not None:
                self._semantic_audio_start_seconds[segment_id] = audio_start
            return
        if audio_start is None or boundary_seconds <= audio_start:
            # An interior commit without an absolute cut point is forbidden by
            # the caller. Preserve all audio with the live suffix as the safest
            # privacy/verification behavior.
            self._semantic_audio[session_id] = audio
            return
        cut = round((boundary_seconds - audio_start) * 16_000 * 2)
        cut = max(2, min(len(audio) - 2, cut - (cut % 2)))
        bridge = int(0.35 * 16_000 * 2)
        prefix = bytearray(audio[: min(len(audio), cut + bridge)])
        suffix_start = max(0, cut - bridge)
        suffix = bytearray(audio[suffix_start:])
        self._erase_audio(audio)
        if prefix:
            self._semantic_audio[segment_id] = prefix
            self._semantic_audio_start_seconds[segment_id] = audio_start
        if suffix:
            self._semantic_audio[session_id] = suffix
            self._semantic_audio_start_seconds[session_id] = (
                audio_start + suffix_start / (16_000 * 2)
            )

    def _commit_draft_locked(
        self,
        session_id: UUID,
        *,
        split_index: int,
        decision: SemanticBoundaryDecision,
        boundary_seconds: float | None = None,
        hold_incomplete: bool = False,
    ) -> tuple[LiveSegment, LiveDraft | None] | None:
        draft = self.store.live_draft(session_id)
        if draft is None:
            return None
        session = self.store.session(session_id)
        early = self._token_boundaries_enabled(session)
        draft_text = (
            self._draft_display_text(draft)
            if early or not draft.finalized_text
            else draft.finalized_text
        )
        words = draft_text.split()
        if split_index <= 0 or split_index > len(words):
            return None
        prefix = " ".join(words[:split_index]).strip()
        suffix = " ".join(words[split_index:]).strip()
        if not prefix:
            return None
        if suffix and (
            boundary_seconds is None
            or boundary_seconds <= draft.start_seconds
            or boundary_seconds >= draft.end_seconds
        ):
            # Never estimate an interior media boundary by token count.
            return None
        boundary_seconds = boundary_seconds or draft.end_seconds
        session = self.store.session(session_id)

        def split_asr_candidate(
            candidate: AsrCandidate,
        ) -> tuple[AsrCandidate | None, AsrCandidate | None]:
            candidate_words = candidate.text.split()
            if not suffix:
                return candidate, None
            if not candidate_words:
                return None, None
            source_tokens = [normalize_arabic(word) for word in words]
            candidate_tokens = [
                normalize_arabic(word) for word in candidate_words
            ]
            mapped_boundary: int | None = None
            left_edge: int | None = None
            right_edge: int | None = None
            for block in SequenceMatcher(
                None,
                source_tokens,
                candidate_tokens,
                autojunk=False,
            ).get_matching_blocks():
                if block.a <= split_index <= block.a + block.size:
                    mapped_boundary = block.b + split_index - block.a
                    break
                if block.a + block.size <= split_index:
                    left_edge = block.b + block.size
                elif block.a >= split_index and right_edge is None:
                    right_edge = block.b
            if mapped_boundary is None:
                if left_edge is not None and right_edge is not None:
                    mapped_boundary = round((left_edge + right_edge) / 2)
                elif left_edge is not None:
                    mapped_boundary = left_edge
                elif right_edge is not None:
                    mapped_boundary = right_edge
                else:
                    mapped_boundary = round(
                        len(candidate_words) * split_index / max(1, len(words))
                    )
            mapped_boundary = max(0, min(len(candidate_words), mapped_boundary))
            candidate_prefix = " ".join(
                candidate_words[:mapped_boundary]
            ).strip()
            candidate_suffix = " ".join(
                candidate_words[mapped_boundary:]
            ).strip()
            return (
                candidate.model_copy(update={"text": candidate_prefix})
                if candidate_prefix
                else None,
                candidate.model_copy(update={"text": candidate_suffix})
                if candidate_suffix
                else None,
            )

        split_candidates = [
            split_asr_candidate(candidate) for candidate in draft.asr_candidates
        ]
        prefix_asr_candidates = [
            candidate for candidate, _ in split_candidates if candidate is not None
        ]
        remainder_asr_candidates = [
            candidate for _, candidate in split_candidates if candidate is not None
        ]
        prefix_checkpoint_records = [
            record
            for record in draft.checkpoint_verifications
            if record.start_seconds < boundary_seconds + 0.02
            and record.end_seconds >= draft.start_seconds - 0.02
        ]
        remainder_checkpoint_records = [
            record
            for record in draft.checkpoint_verifications
            if record.end_seconds > boundary_seconds - 0.02
        ]

        def checkpoint_status(
            records: list[CheckpointVerificationRecord],
            fallback: str | None = None,
        ) -> str | None:
            states = [record.status for record in records]
            if not states and fallback:
                states.append(fallback)
            return next(
                (
                    value
                    for value in (
                        "review_required",
                        "timed_out",
                        "pending",
                        "replaced",
                        "confirmed",
                    )
                    if value in states
                ),
                None,
            )

        prefix_checkpoint_status = checkpoint_status(
            prefix_checkpoint_records,
            draft.checkpoint_verification
            if not draft.checkpoint_verifications
            else None,
        )
        remainder_checkpoint_status = checkpoint_status(
            remainder_checkpoint_records
        )
        remainder_tokens = [
            token
            for token in draft.stable_tokens
            if token.start_seconds >= boundary_seconds - 0.02
        ]
        stage_timings = dict(draft.stage_timings_ms)
        prefix_checkpoint_count = (
            len(prefix_checkpoint_records)
            if draft.checkpoint_verifications
            else draft.checkpoint_count
        )
        if prefix_checkpoint_count:
            stage_timings["cohere_checkpoint_count"] = prefix_checkpoint_count
        (
            unexplained_gap_ms,
            unexplained_gap_after_token,
        ) = self._largest_unexplained_stable_gap(
            session_id,
            draft,
            boundary_seconds,
        )
        if unexplained_gap_ms:
            stage_timings["asr_unexplained_stable_gap_ms"] = unexplained_gap_ms
        if unexplained_gap_after_token is not None:
            stage_timings[
                "asr_unexplained_gap_after_token"
            ] = unexplained_gap_after_token
        prefix_reasons, remainder_reasons = self._split_draft_reasons(
            session_id, draft.asr_uncertainty_reasons, boundary_seconds,
        )
        segment = LiveSegment(
            id=draft.id,
            session_id=session_id,
            arabic_text=prefix,
            stage="review_required" if hold_incomplete else "final",
            bundle_status="held" if hold_incomplete else "preparing",
            asr_provider=draft.asr_provider,
            asr_candidates=prefix_asr_candidates,
            asr_uncertainty_reasons=prefix_reasons,
            review_reasons=(
                list(
                    dict.fromkeys(
                        [*prefix_reasons, "incomplete_session_end"]
                    )
                )
                if hold_incomplete
                else prefix_reasons
            ),
            verification_status=(
                "review_required"
                if hold_incomplete
                else prefix_checkpoint_status
                if prefix_checkpoint_status is not None
                else "pending"
                if session.asr_engine == "adaptive"
                else "confirmed"
            ),
            verification_provider=(
                draft.asr_provider if prefix_checkpoint_status else None
            ),
            confidence=draft.confidence,
            start_seconds=draft.start_seconds,
            end_seconds=boundary_seconds,
            asr_latency_ms=draft.asr_latency_ms,
            stage_timings_ms=stage_timings,
            boundary_reason=decision.reason,
            boundary_confidence=decision.score,
            boundary_kind=decision.kind,
        )
        active = dict(draft.active_utterances)
        active_revisions = dict(draft.active_revisions)
        committed_prefixes = dict(draft.committed_prefixes)
        if early:
            finalized_words = draft.finalized_text.split()
            remaining_to_claim = max(0, split_index - len(finalized_words))
            for utterance_id, live_text in active.items():
                live_words = live_text.split()
                claim = min(remaining_to_claim, len(live_words))
                if claim:
                    committed_prefixes[utterance_id] = " ".join(filter(None, (
                        committed_prefixes.get(utterance_id, ""), " ".join(live_words[:claim])
                    )))
                    active[utterance_id] = " ".join(live_words[claim:])
                    remaining_to_claim -= claim
            # `suffix` above includes the active words. They must live in
            # active_utterances only, otherwise the acoustic final appends
            # them for a second time.
            suffix = " ".join(finalized_words[min(split_index, len(finalized_words)):])
        remainder: LiveDraft | None = None
        if suffix or any(active.values()) or committed_prefixes:
            remainder = draft.model_copy(
                update={
                    "id": uuid4(),
                    "token_cursor": draft.token_cursor + split_index,
                    "finalized_text": suffix,
                    "active_utterances": active,
                    "active_revisions": active_revisions,
                    "committed_prefixes": committed_prefixes,
                    "stable_tokens": remainder_tokens,
                    "checkpoint_verification": remainder_checkpoint_status,
                    "checkpoint_count": len(remainder_checkpoint_records),
                    "checkpoint_verifications": remainder_checkpoint_records,
                    "asr_candidates": remainder_asr_candidates,
                    "asr_uncertainty_reasons": remainder_reasons,
                    "start_seconds": boundary_seconds,
                    "stage_timings_ms": {
                        key: value
                        for key, value in draft.stage_timings_ms.items()
                        if key.startswith("asr_")
                    },
                }
            )
        committed, saved_remainder = self.store.commit_live_draft(
            expected_revision=draft.revision,
            segment=segment,
            remainder=remainder,
        )
        if saved_remainder is None:
            self._semantic_pending.pop(session_id, None)
        else:
            self._semantic_pending[session_id] = saved_remainder.id
        self._move_draft_audio_to_segment(
            session_id,
            committed.id,
            boundary_seconds=boundary_seconds,
            has_remainder=saved_remainder is not None,
        )
        self._retire_token_timeline(session_id, boundary_seconds)
        self._semantic_candidates.pop(session_id, None)
        self._semantic_best_token_boundary.pop(session_id, None)
        self._cancel_semantic_settle(session_id)
        self._cancel_semantic_hard_deadline(session_id)
        payload = {
            "segment": committed.model_dump(mode="json"),
            "boundary": {
                "reason": decision.reason,
                "confidence": decision.score,
                "kind": decision.kind,
            },
            "committed_token_range": {
                "start": draft.token_cursor,
                "end": draft.token_cursor + split_index,
            },
            "live_draft": self._draft_payload(saved_remainder),
            "draft_revision": (
                saved_remainder.revision
                if saved_remainder is not None
                else draft.revision + 1
            ),
        }
        self.broker.publish(
            session_id,
            "semantic.unit_ready",
            payload,
            segment_id=committed.id,
            revision=committed.revision,
        )
        self.broker.publish(
            session_id,
            "semantic.ready",
            payload,
            segment_id=committed.id,
            revision=committed.revision,
        )
        return committed, saved_remainder

    def _largest_unexplained_stable_gap(
        self,
        session_id: UUID,
        draft: LiveDraft,
        boundary_seconds: float,
    ) -> tuple[int, int | None]:
        """Measure decoder silence that was not an acoustic pause.

        This content-free signal distinguishes a speaker omitting words from a
        streaming decoder failing to emit words while voiced audio continued.
        It is used only to unlock strict, bracketed corpus recovery.
        """

        tokens = sorted(
            (
                token
                for token in draft.stable_tokens
                if token.stable
                and token.end_seconds >= draft.start_seconds - 0.05
                and token.start_seconds <= boundary_seconds + 0.05
            ),
            key=lambda token: (token.start_seconds, token.end_seconds),
        )
        largest = 0.0
        largest_after_token: int | None = None
        pauses = self._pause_candidates.get(session_id, ())
        for index, (left, right) in enumerate(zip(tokens, tokens[1:])):
            gap_start = left.end_seconds
            gap_end = right.start_seconds
            gap = gap_end - gap_start
            if gap <= 0.15:
                continue
            covered = sorted(
                (
                    max(gap_start, pause.start_seconds),
                    min(gap_end, pause.end_seconds),
                )
                for pause in pauses
                if pause.end_seconds > gap_start and pause.start_seconds < gap_end
            )
            acoustic_silence = 0.0
            cursor = gap_start
            for start, end in covered:
                if end <= start:
                    continue
                start = max(start, cursor)
                if end > start:
                    acoustic_silence += end - start
                    cursor = end
            unexplained = max(0.0, gap - acoustic_silence)
            if unexplained > largest:
                largest = unexplained
                largest_after_token = sum(
                    len(normalize_arabic(token.text).split())
                    for token in tokens[: index + 1]
                )
        return round(largest * 1000), largest_after_token

    def _unexplained_stable_gap_ms(
        self,
        session_id: UUID,
        draft: LiveDraft,
        boundary_seconds: float,
    ) -> int:
        """Compatibility accessor for content-free decoder-gap telemetry."""

        return self._largest_unexplained_stable_gap(
            session_id,
            draft,
            boundary_seconds,
        )[0]

    def _track_enrichment(
        self,
        task: asyncio.Task,
        session_id: UUID,
        segment_id: UUID,
    ) -> None:
        self._enrichment_tasks.add(task)
        self._task_sessions[task] = session_id
        self._task_segments[task] = segment_id
        try:
            generation = self.store.segment(segment_id).processing_generation
        except KeyError:
            generation = 1
        self._task_generations[task] = generation
        registry_key = (session_id, segment_id, generation, "enrichment")
        self._task_registry[registry_key] = task

        def finished(completed: asyncio.Task) -> None:
            self._enrichment_tasks.discard(completed)
            self._task_sessions.pop(completed, None)
            self._task_segments.pop(completed, None)
            self._task_generations.pop(completed, None)
            if self._task_registry.get(registry_key) is completed:
                self._task_registry.pop(registry_key, None)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None and not isinstance(error, RevisionConflict):
                supervisor = asyncio.create_task(
                    self._hold_after_task_failure(
                        session_id,
                        segment_id,
                        "enrichment",
                        error,
                    )
                )
                self._supervisor_tasks.add(supervisor)
                supervisor.add_done_callback(self._supervisor_tasks.discard)

        task.add_done_callback(finished)

    def _continue_reference_discovery(
        self,
        segment_id: UUID,
        lookup_task: asyncio.Task,
        *,
        processing_generation: int | None = None,
        arabic_fingerprint: str | None = None,
    ) -> None:
        async def finish() -> None:
            try:
                raw = await lookup_task
                current = self.store.segment(segment_id)
                if (
                    processing_generation is not None
                    and current.processing_generation != processing_generation
                ) or (
                    arabic_fingerprint is not None
                    and normalize_arabic(current.arabic_text) != arabic_fingerprint
                ):
                    return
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
                    expected_processing_generation=processing_generation,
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
                    for output in self.outputs.published(current.session_id):
                        if output.segment_id == updated.id and output.arabic_text == updated.arabic_text:
                            self.outputs.offer(updated, output.locale, output.text, status=output.status,
                                               translation_runs=output.translation_runs)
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
        self._background_reference_segments[task] = segment_id

        def completed(done: asyncio.Task) -> None:
            self._background_reference_tasks.discard(done)
            self._background_reference_segments.pop(done, None)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(completed)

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
        self._continue_reference_discovery(
            segment.id,
            lookup,
            processing_generation=segment.processing_generation,
            arabic_fingerprint=normalize_arabic(segment.arabic_text),
        )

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
        if self._attention_active(segment_id):
            # The reviewer is looking at it: keep the time, start on leave.
            self._paused_countdowns[segment_id] = max(
                0.0, (deadline - datetime.now(timezone.utc)).total_seconds()
            )
            return
        task = asyncio.create_task(
            self._release_auto_publish_after(segment_id, deadline)
        )
        self._auto_publish_tasks[segment_id] = task

        def finished(completed: asyncio.Task) -> None:
            if self._auto_publish_tasks.get(segment_id) is completed:
                self._auto_publish_tasks.pop(segment_id, None)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                supervisor = asyncio.create_task(
                    self._hold_after_task_failure(
                        None,
                        segment_id,
                        "auto_publication",
                        error,
                    )
                )
                self._supervisor_tasks.add(supervisor)
                supervisor.add_done_callback(self._supervisor_tasks.discard)

        task.add_done_callback(finished)

    async def _hold_after_task_failure(
        self,
        session_id: UUID | None,
        segment_id: UUID,
        stage: str,
        error: BaseException,
    ) -> None:
        """Turn an unhandled worker failure into visible, recoverable state."""

        try:
            initial = self.store.segment(segment_id)
        except KeyError:
            return
        audio = self._semantic_audio.pop(segment_id, None)
        if audio is not None:
            self._erase_audio(audio)
        for interval in self._semantic_retry_audio.pop(segment_id, []):
            self._erase_audio(interval.pcm)
        resolved_session_id = session_id or initial.session_id
        async with self._publication_locks[resolved_session_id]:
            async with self._segment_locks[segment_id]:
                try:
                    current = self.store.segment(segment_id)
                except KeyError:
                    return
                if current.published:
                    return
                reason = f"{stage}_failed"
                updated = self.store.update_segment(
                    current.id,
                    stage="review_required",
                    bundle_status="held",
                    auto_publish_at=None,
                    review_deadline_at=None,
                    review_reasons=list(
                        dict.fromkeys([*current.review_reasons, reason])
                    ),
                )
        self.broker.publish(
            resolved_session_id,
            "pipeline.degraded",
            {
                "segment": updated.model_dump(mode="json"),
                "stage": stage,
                "recoverable": True,
                "error_type": type(error).__name__,
            },
            segment_id=updated.id,
            revision=updated.revision,
        )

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

    def _attention_active(self, segment_id: UUID) -> bool:
        expiry = self._attention.get(segment_id)
        return expiry is not None and time.monotonic() < expiry

    async def pause_countdown(self, segment_id: UUID) -> LiveSegment:
        """Stop this caption's countdowns while the reviewer points at it."""

        initial = self.store.segment(segment_id)
        async with self._publication_locks[initial.session_id]:
            segment = self.store.segment(segment_id)
            if segment.id not in self._attention:
                self._attention_started[segment.id] = datetime.now(timezone.utc)
            self._attention[segment.id] = time.monotonic() + ATTENTION_LEASE_SECONDS
            if (
                not segment.published
                and segment.stage == "auto_pending"
                and segment.auto_publish_at is not None
                and segment.id not in self._paused_countdowns
            ):
                self._cancel_auto_publish(segment.id)
                self._paused_countdowns[segment.id] = max(
                    0.0,
                    (segment.auto_publish_at - datetime.now(timezone.utc)).total_seconds(),
                )
            watcher = self._attention_watchers.get(segment.id)
            if watcher is None or watcher.done():
                self._attention_watchers[segment.id] = asyncio.create_task(
                    self._expire_attention(segment.id)
                )
            return segment

    async def _expire_attention(self, segment_id: UUID) -> None:
        while True:
            expiry = self._attention.get(segment_id)
            if expiry is None:
                return
            remaining = expiry - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(remaining + 0.05)
        self._attention_watchers.pop(segment_id, None)
        try:
            await self.resume_countdown(segment_id)
        except KeyError:
            return

    async def resume_countdown(self, segment_id: UUID) -> LiveSegment:
        """Continue a paused countdown from where it stopped."""

        initial = self.store.segment(segment_id)
        async with self._publication_locks[initial.session_id]:
            segment = self.store.segment(segment_id)
            self._attention.pop(segment.id, None)
            watcher = self._attention_watchers.pop(segment.id, None)
            if watcher is not None and watcher is not asyncio.current_task():
                watcher.cancel()
            started = self._attention_started.pop(segment.id, None)
            if started is not None:
                self._attention_paused_seconds[segment.id] = self._attention_paused_seconds.get(
                    segment.id, 0.0
                ) + (datetime.now(timezone.utc) - started).total_seconds()
            remaining = self._paused_countdowns.pop(segment.id, None)
            if (
                remaining is not None
                and not segment.published
                and segment.stage == "auto_pending"
            ):
                # Leave at least a second so a reviewer who just moved away
                # can still come back before it goes out.
                deadline = datetime.now(timezone.utc) + timedelta(seconds=max(1.0, remaining))
                segment = self.store.update_segment(
                    segment.id,
                    auto_publish_at=deadline,
                    review_deadline_at=deadline,
                )
                self.broker.publish(
                    segment.session_id,
                    "segment.auto_publish_rescheduled",
                    {"segment": segment.model_dump(mode="json")},
                    segment_id=segment.id,
                    revision=segment.revision,
                )
                self._schedule_auto_publish(segment.id, deadline)
            if started is not None:
                self.outputs.resume_countdown(segment, started)
            await self._flush_publication_queue_locked(segment.session_id)
            return self.store.segment(segment.id)

    async def resume_auto_publish(self, session_id: UUID) -> None:
        """Restore persisted grace-period timers after an edge restart."""
        self.outputs.flush(session_id)
        for segment in self.store.segments(session_id, published=False):
            if (
                segment.stage == "auto_pending"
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

        async with self._publication_locks[session_id]:
            session = self.store.set_auto_publish_delay(session_id, delay_seconds)
            changed_at = datetime.now(timezone.utc)
            for segment in self.store.segments(session_id, published=False):
                if segment.stage != "auto_pending":
                    continue
                self._cancel_auto_publish(segment.id)
                deadline = (
                    changed_at + timedelta(seconds=delay_seconds)
                    if delay_seconds > 0
                    else None
                )
                updated = self.store.update_segment(
                    segment.id,
                    require_mutable_session=True,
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
        self.broker.publish(
            session_id,
            "session.publication_settings_changed",
            {"session": session.model_dump(mode="json")},
        )
        self.outputs.reschedule(session_id, delay_seconds)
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
            self._edge_tail_pending.discard(session_id)
            self._acoustic_handoff_pending.discard(session_id)
            return
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in done:
            try:
                task.result()
            except Exception:
                pass
        pending_segments = {task: self._task_segments.get(task) for task in pending}
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            for task in pending:
                segment_id = pending_segments.get(task)
                if segment_id is not None:
                    await self._hold_after_task_failure(
                        session_id,
                        segment_id,
                        "session_ending",
                        TimeoutError("Model work did not quiesce before session end"),
                    )
        self._stable_token_ledgers.pop(session_id, None)
        self._active_utterance_ranges.pop(session_id, None)
        self._retired_utterances.pop(session_id, None)
        self._rebound_utterances.pop(session_id, None)
        self._review_hold_skipped.pop(session_id, None)
        hold_wakeup = self._review_hold_wakeups.pop(session_id, None)
        if hold_wakeup is not None:
            hold_wakeup.cancel()
        self._pause_candidates.pop(session_id, None)
        self._semantic_best_token_boundary.pop(session_id, None)
        self._edge_tail_pending.discard(session_id)
        self._acoustic_handoff_pending.discard(session_id)
        # No model task is allowed to outlive the ending transition.

    def clear_session_transient(self, session_id: UUID) -> None:
        """Erase all RAM-only audio and completed per-session coordination state."""

        hold_wakeup = self._review_hold_wakeups.pop(session_id, None)
        if hold_wakeup is not None:
            hold_wakeup.cancel()
        self._review_hold_skipped.pop(session_id, None)
        self._verification_offline_sessions.discard(session_id)
        self._verification_warm_attempted_at.pop(session_id, None)
        self._draft_reason_scope.pop(session_id, None)
        self._weak_pause_indices.pop(session_id, None)
        for segment_id in [
            key for key in (*self._attention, *self._attention_paused_seconds, *self._paused_countdowns)
        ]:
            try:
                owner = self.store.segment(segment_id).session_id
            except KeyError:
                owner = session_id
            if owner == session_id:
                self._attention.pop(segment_id, None)
                self._attention_started.pop(segment_id, None)
                self._attention_paused_seconds.pop(segment_id, None)
                self._paused_countdowns.pop(segment_id, None)
                watcher = self._attention_watchers.pop(segment_id, None)
                if watcher is not None:
                    watcher.cancel()

        self.outputs.close_session(session_id)
        for task_map in (
            self._semantic_settle_tasks,
            self._semantic_hard_deadline_tasks,
        ):
            task = task_map.pop(session_id, None)
            if task is not None and not task.done():
                task.cancel()
        for segment in self.store.segments(session_id):
            self._cancel_auto_publish(segment.id)
            audio = self._semantic_audio.pop(segment.id, None)
            self._semantic_audio_start_seconds.pop(segment.id, None)
            if audio is not None:
                self._erase_audio(audio)
            for interval in self._semantic_retry_audio.pop(segment.id, []):
                self._erase_audio(interval.pcm)
        draft_audio = self._semantic_audio.pop(session_id, None)
        self._semantic_audio_start_seconds.pop(session_id, None)
        if draft_audio is not None:
            self._erase_audio(draft_audio)
        for interval in self._semantic_retry_audio.pop(session_id, []):
            self._erase_audio(interval.pcm)
        for key in [key for key in self._pending_final_audio if key[0] == session_id]:
            audio = self._pending_final_audio.pop(key)
            self._pending_final_audio_start.pop(key, None)
            self._erase_audio(audio)
        self.release_stream_audio(session_id)
        self._semantic_pending.pop(session_id, None)
        self._semantic_candidates.pop(session_id, None)
        self._semantic_best_token_boundary.pop(session_id, None)
        self._semantic_wait_degraded.discard(session_id)
        self._pause_profiles.pop(session_id, None)
        self._pause_candidates.pop(session_id, None)
        self._stable_token_ledgers.pop(session_id, None)
        self._edge_tail_pending.discard(session_id)
        self._acoustic_handoff_pending.discard(session_id)
        self._latest_speech_started.pop(session_id, None)
        self._latest_speech_ended.pop(session_id, None)
        self._sessions_with_audio_gap.discard(session_id)
        self._audio_coverage.pop(session_id, None)
        for key in [key for key in self._last_partial_event_at if key[0] == session_id]:
            self._last_partial_event_at.pop(key, None)
        segment_ids = {segment.id for segment in self.store.segments(session_id)}
        for task, segment_id in list(self._background_reference_segments.items()):
            if segment_id in segment_ids and not task.done():
                task.cancel()
        if not self._publication_locks[session_id].locked():
            self._publication_locks.pop(session_id, None)
        if not self._semantic_locks[session_id].locked():
            self._semantic_locks.pop(session_id, None)
        if not self._bundle_locks[session_id].locked():
            self._bundle_locks.pop(session_id, None)
        for segment_id in segment_ids:
            if not self._segment_locks[segment_id].locked():
                self._segment_locks.pop(segment_id, None)
            if not self._processing_locks[segment_id].locked():
                self._processing_locks.pop(segment_id, None)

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
                    draft = self.store.live_draft(session_id)
                    if draft is None or draft.id != pending_id:
                        return
                    confirmed = score_boundary(
                        draft.finalized_text,
                        pause_seconds=pause,
                        typical_pause=typical_pause_seconds(
                            self._pause_profiles[session_id]
                        ),
                        boundary_reason=(
                            "emergency" if candidate.kind == "emergency" else None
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

    async def acoustic_handoff_state(
        self,
        session_id: UUID,
        pending: bool,
    ) -> None:
        """Gate semantic commit while the standby decoder owns new audio."""

        if pending:
            self._acoustic_handoff_pending.add(session_id)
            self._cancel_semantic_settle(session_id)
        else:
            self._acoustic_handoff_pending.discard(session_id)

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

    @staticmethod
    def _final_display_text(
        segment: LiveSegment,
        hypothesis: EngineHypothesis,
    ) -> tuple[str, bool]:
        """Return only words safe to expose at an acoustic handoff."""

        active_edge = bool(
            hypothesis.boundary_reason in {"forced", "emergency"}
            and (hypothesis.boundary_pause_seconds or 0.0) < 0.35
        )
        words = segment.arabic_text.split()
        if not active_edge or not words:
            return segment.arabic_text, False
        return " ".join(words[:-1]), True

    def _finalize_semantic_locked(
        self,
        session_id: UUID,
        segment_id: UUID,
        decision: SemanticBoundaryDecision | None = None,
    ) -> LiveSegment:
        self._cancel_semantic_settle(session_id)
        self._cancel_semantic_hard_deadline(session_id)
        self._semantic_pending.pop(session_id, None)
        self._edge_tail_pending.discard(session_id)
        self._semantic_candidates.pop(session_id, None)
        self._semantic_best_token_boundary.pop(session_id, None)
        current = self.store.segment(segment_id)
        if current.stage != "assembling":
            return current
        decision = decision or score_boundary(current.arabic_text)
        semantic_wait_ms = max(
            0,
            int(
                (datetime.now(timezone.utc) - current.created_at).total_seconds() * 1000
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
                    {"semantic_boundary_pause": int(decision.pause_seconds * 1000)}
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
        quran_tail_limit = min(8, max(2, int(total_tokens * 0.40)))
        if suffix_tokens > quran_tail_limit:
            # Even a canonical ayah boundary should not make most of a stable
            # live passage jump backwards. Keep the combined text and let the
            # next near-tail boundary close it naturally.
            return None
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
                "carried_after_quran": ayah_reference,
                "display_stable_text": continuation.arabic_text,
                "edge_tail_pending": False,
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
            prefix_audio = bytearray(
                retained_audio[: min(len(retained_audio), cut + bridge)]
            )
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
                "soft" if reconciliation.reason.startswith("long_unit_") else "natural"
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
                "display_stable_text": continuation.arabic_text,
                "edge_tail_pending": False,
            },
            segment_id=continuation.id,
            revision=continuation.revision,
        )
        return completed, continuation

    def _reconciliation_keeps_completed_body(
        self,
        reconciliation: TokenBoundaryReconciliation,
        total_tokens: int,
        *,
        safeguard: bool = False,
        acoustic_seam: int | None = None,
    ) -> bool:
        """Allow ownership repair only when a small tail moves forward.

        The token scorer searches a wide window because the correct seam can
        precede an acoustic final. That search must not become permission to
        erase most of the stable text the reviewer has already read. Short or
        balanced utterances simply remain together when no near-tail boundary
        exists; later context can supply a safer split.
        """

        if total_tokens <= 0:
            return False
        left_count = reconciliation.split_index
        right_count = total_tokens - left_count
        if left_count < self.semantic_reassignment_min_left_tokens:
            return False
        if (
            acoustic_seam is not None
            and reconciliation.split_index == acoustic_seam
            and starts_new_discourse(reconciliation.right_text)
        ):
            # This is not backward reassignment: the previous acoustic body is
            # kept intact and a newly decoded explicit discourse opening stays
            # live. It is safe as long as the new side is not most of the text.
            return 0 < right_count <= left_count
        tail_limit = self.semantic_reassignment_max_tail_tokens + (
            2 if safeguard else 0
        )
        # Even for short units, moving two fifths of what was visible is not a
        # tail repair. This also prevents three-word review tabs.
        proportional_limit = max(2, int(total_tokens * 0.40))
        return 0 < right_count <= min(tail_limit, proportional_limit)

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
                        if (
                            session_id in self._acoustic_handoff_pending
                            or acoustic_continuation_active
                            or acoustic_final_not_attached
                        ):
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
                                if session_id not in self._semantic_wait_degraded:
                                    self._semantic_wait_degraded.add(session_id)
                                    self.broker.publish(
                                        session_id,
                                        "semantic.waiting",
                                        {
                                            "component": "semantic_assembly",
                                            "reason": "incomplete_semantic_unit_waiting_for_continuation",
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
                        if self.acoustic_checkpoint_request is not None:
                            try:
                                await self.acoustic_checkpoint_request(session_id)
                            except Exception:
                                pass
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
        if session_id in self._edge_tail_pending:
            # The overlapping manager, not a timer, must resolve a word-piece
            # cut at an active acoustic handoff.
            return
        if session_id in self._acoustic_handoff_pending:
            # The standby stream has accepted audio but has not exposed its
            # first non-overlap stable token. Waiting here is required for
            # lossless token ownership, not a heuristic semantic delay.
            return
        segment = self.store.segment(segment_id)
        latest_start = self._latest_speech_started.get(session_id)
        if latest_start is not None and latest_start >= segment.end_seconds - 0.05:
            # A later acoustic phrase has already begun. Its final transcript
            # must be considered before the earlier candidate can be closed;
            # otherwise a quick ASR final can publish behind active speech.
            return
        if decision.incomplete or decision.continuation_likely:
            # A timer is never sufficient evidence for an incomplete Arabic
            # construction. Right-hand stable tokens or the bounded semantic
            # safeguard must resolve it.
            return
        tail_posterior = segment.stage_timings_ms.get("asr_tail_token_posterior_milli")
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
                if (
                    self._semantic_settle_tasks.get(session_id)
                    is asyncio.current_task()
                ):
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
        draft = self.store.live_draft(session_id)
        if draft is not None:
            async with self._semantic_locks[session_id]:
                current = self.store.live_draft(session_id)
                if current is None:
                    return None
                if (
                    expected_segment_id is not None
                    and expected_segment_id != session_id
                ):
                    return None
                # Capture close should normally have supplied an acoustic
                # final. Preserve any remaining stable active hypothesis as a
                # held caption instead of silently deleting it.
                display_text = self._draft_display_text(current)
                if current.active_utterances and display_text:
                    current = self.store.save_live_draft(
                        current.model_copy(
                            update={
                                "finalized_text": display_text,
                                "active_utterances": {},
                                "active_revisions": {},
                                "checkpoint_verification": "timed_out" if current.checkpoint_count else None,
                            }
                        ),
                        expected_revision=current.revision,
                    )
                if not current.finalized_text:
                    self.store.delete_live_draft(session_id)
                    return None
                chosen = decision or score_boundary(
                    current.finalized_text,
                    boundary_reason="close",
                    completed_sacred_text=references.has_complete_quran_ending(
                        current.finalized_text
                    ),
                )
                hold_incomplete = bool(chosen.incomplete or chosen.continuation_likely)
                result = self._commit_draft_locked(
                    session_id,
                    split_index=len(current.finalized_text.split()),
                    decision=chosen,
                    hold_incomplete=hold_incomplete,
                )
                if result is None:
                    return None
                segment = result[0]
            if segment.stage != "review_required":
                task = asyncio.create_task(self.enrich(segment.id))
                self._track_enrichment(task, session_id, segment.id)
            return segment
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
            for segment in self.store.segments(session_id, published=False)
            if segment.stage == "assembling"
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
        if self.store.session(segment.session_id).output_paused:
            return segment
        if self.store.session(segment.session_id).status in {"ending", "ended"}:
            raise RuntimeError("This session is ending or has ended")
        if segment.ready_generation != segment.processing_generation:
            raise RuntimeError("This caption changed and is not ready to publish")
        self._cancel_auto_publish(segment.id)
        updated = self.store.update_segment(
            segment.id,
            expected_processing_generation=segment.processing_generation,
            require_mutable_session=True,
            published=True,
            stage="published",
            bundle_status="published",
            # An unsure transcript stays marked for the audience until a
            # moderator confirms or corrects it.
            review_reasons=[
                reason
                for reason in segment.review_reasons
                if is_error_evidence(reason)
                and segment.verification_provider != "moderator"
            ],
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
        for locale, text in updated.translations.items():
            self.outputs.offer(updated, locale, text, status=self._output_status(updated), manual=True,
                               translation_runs=updated.translation_runs.get(locale))
        return updated

    async def discard_segment(
        self,
        segment_id: UUID,
        expected_revision: int,
    ) -> None:
        initial = self.store.segment(segment_id)
        async with self._publication_locks[initial.session_id]:
            segment = self.store.segment(segment_id)
            if segment.revision != expected_revision:
                raise RevisionConflict(
                    f"Expected revision {expected_revision}, "
                    f"found {segment.revision}"
                )
            self._cancel_auto_publish(segment_id)
            removed = self.store.delete_segment(
                segment_id,
                expected_revision=expected_revision,
            )
        # The row is gone before cancellation, so even a provider request that
        # ignores task cancellation has nowhere to commit a late result.
        tasks = [
            task
            for task in self._enrichment_tasks
            if self._task_segments.get(task) == segment_id
        ]
        reference_tasks = [
            task
            for task, mapped_segment in self._background_reference_segments.items()
            if mapped_segment == segment_id
        ]
        for task in [*tasks, *reference_tasks]:
            task.cancel()
        if tasks or reference_tasks:
            await asyncio.gather(*tasks, *reference_tasks, return_exceptions=True)
        audio = self._semantic_audio.pop(segment_id, None)
        if audio is not None:
            self._erase_audio(audio)
        for interval in self._semantic_retry_audio.pop(segment_id, []):
            self._erase_audio(interval.pcm)
        async with self._semantic_locks[segment.session_id]:
            if self._semantic_pending.get(segment.session_id) == segment_id:
                self._semantic_pending.pop(segment.session_id, None)
                self._semantic_candidates.pop(segment.session_id, None)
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
        self.outputs.flush(removed.session_id)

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
                    require_mutable_session=True,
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
            if segment.stage not in {"final", "translating", "auto_pending", "queued"}:
                return segment
            self._cancel_auto_publish(segment.id)
            updated = self.store.update_segment(
                segment.id,
                require_mutable_session=True,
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

        Focusing an editable field acquires this pause before the first
        mutation. A successful revision removes the marker and starts a fresh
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
            if "moderator_editing" in segment.review_reasons:
                return segment
            if segment.source_status != "ready":
                return segment
            self._cancel_auto_publish(segment.id)
            updated = self.store.update_segment(
                segment.id,
                require_mutable_session=True,
                processing_generation=segment.processing_generation + 1,
                ready_generation=(segment.processing_generation + 1 if segment.ready_generation == segment.processing_generation else None),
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
            reprocess = segment.ready_generation != segment.processing_generation
            automatic = bool(
                session.review_policy == "fast_safe_auto" and complete and not reasons and not reprocess
            )
            deadline = (
                datetime.now(timezone.utc)
                + timedelta(seconds=session.auto_publish_delay_seconds)
                if automatic and session.auto_publish_delay_seconds > 0
                else None
            )
            updated = self.store.update_segment(
                segment.id,
                require_mutable_session=True,
                stage=(
                    "final" if reprocess else "auto_pending"
                    if automatic and deadline is not None
                    else "queued"
                    if automatic
                    else "review_required"
                ),
                bundle_status="preparing" if reprocess else "review_window" if automatic else "held",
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
            if reprocess:
                task = asyncio.create_task(self.enrich(updated.id))
                self._track_enrichment(task, updated.session_id, updated.id)
            elif deadline is not None:
                self._schedule_auto_publish(updated.id, deadline)
            elif automatic:
                await self._flush_publication_queue_locked(updated.session_id)
            return self.store.segment(updated.id)

    def _token_boundaries_enabled(self, session: LiveSession) -> bool:
        """Whether captions commit at sentence boundaries in the live token stream.

        Early delivery always does. Verified (Cohere) delivery does too unless
        each acoustic checkpoint is verified instead: then captions follow
        checkpoints, which on real sermons made them ~22 s long and put them on
        screen ~11 s after their last word. With token boundaries every short
        caption is verified as a whole before it is translated and published.
        """

        if self.checkpoint_verification_enabled and session.asr_engine == "adaptive":
            return False
        return session.caption_delivery == "early" or session.asr_engine == "adaptive"

    def _review_hold_remaining(self, segment: LiveSegment) -> float | None:
        """Seconds a held caption may still block later ones; None = it blocks.

        Only a caption waiting for a human can be skipped. Captions still being
        prepared resolve on their own, and an active moderator edit keeps its
        place so the corrected text is not overtaken mid-edit.
        """

        if (
            self.review_hold_max_seconds <= 0
            or segment.stage != "review_required"
            or "moderator_editing" in segment.review_reasons
        ):
            return None
        if self._attention_active(segment.id):
            return None
        held_since = segment.source_ready_at or segment.created_at
        elapsed = (datetime.now(timezone.utc) - held_since).total_seconds()
        elapsed -= self._attention_paused_seconds.get(segment.id, 0.0)
        return max(0.0, self.review_hold_max_seconds - elapsed)

    def _schedule_review_hold_wakeup(self, session_id: UUID, delay: float) -> None:
        existing = self._review_hold_wakeups.get(session_id)
        if existing is not None and not existing.done():
            existing.cancel()

        async def wake() -> None:
            await asyncio.sleep(delay + 0.05)
            try:
                await self._flush_publication_queue(session_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Best-effort nudge: the session may have ended or been
                # deleted meanwhile, and any later caption event flushes too.
                return

        self._review_hold_wakeups[session_id] = asyncio.create_task(wake())

    async def _flush_publication_queue_locked(
        self, session_id: UUID
    ) -> list[LiveSegment]:
        published: list[LiveSegment] = []
        if self.store.session(session_id).output_paused:
            return published
        while True:
            target: LiveSegment | None = None
            for segment in self.store.segments(session_id, published=False):
                if segment.stage == "queued":
                    target = segment
                    break
                remaining = self._review_hold_remaining(segment)
                if remaining is None:
                    break
                if remaining > 0:
                    self._schedule_review_hold_wakeup(session_id, remaining)
                    break
                if segment.id not in self._review_hold_skipped[session_id]:
                    self._review_hold_skipped[session_id].add(segment.id)
                    # Moderator-only: the caption is off the live feed but
                    # can still be corrected and published late, or discarded.
                    self.broker.publish(
                        session_id,
                        "segment.review_skipped",
                        {
                            "segment_id": str(segment.id),
                            "held_seconds": self.review_hold_max_seconds,
                        },
                        segment_id=segment.id,
                        revision=segment.revision,
                    )
            if target is None:
                break
            published.append(await self._publish_ready_segment(target))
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
                token_duration = max(0.04, token.end_seconds - token.start_seconds)
                token_midpoint = (token.start_seconds + token.end_seconds) / 2
                revised_index = next(
                    (
                        index
                        for index, existing in enumerate(ledger)
                        if abs(
                            (existing.start_seconds + existing.end_seconds) / 2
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
                                    existing.end_seconds - existing.start_seconds,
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
                    if not existing.stable or (
                        token.stable and token_posterior >= existing_posterior + 0.05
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
        left_boundary = max(before, key=lambda item: item[0])[1] + 1 if before else None
        right_boundary = min(after, key=lambda item: item[0])[1] if after else None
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
        # Word-timestamp pauses. In a real mosque, reverberation, the PA and
        # the congregation keep the signal energy up, so the VAD reports no
        # silence at all; a 2-minute khutbah stretch then had no break the
        # caption rules could accept. A gap between two decoded words is
        # pause evidence that does not depend on the room.
        gaps = []
        weak: set[int] = set()
        # Only where the VAD measured no pause at all in this draft: where it
        # does, word gaps shifted otherwise good breaks (dev on-air WER rose
        # 4.9% -> 5.5%).
        use_word_gaps = not pauses
        for index in range(1, len(timeline)):
            gap = timeline[index].start_seconds - timeline[index - 1].end_seconds
            gaps.append(round(gap, 2))
            if not use_word_gaps or gap < TOKEN_PAUSE_MIN_SECONDS:
                continue
            caption_index = self._caption_boundary_for_timeline_index(index, mapping)
            if caption_index is None or caption_index <= 0 or caption_index >= len(words):
                continue
            if caption_index not in pauses:
                pauses[caption_index] = gap
                boundary_times[caption_index] = timeline[index - 1].end_seconds
                weak.add(caption_index)
        self._weak_pause_indices[session_id] = weak
        debug_path = os.getenv("CAPTION_BOUNDARY_DEBUG")
        if debug_path:
            with open(debug_path + ".gaps", "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"gaps": gaps, "tokens": [
                    [t.text, round(t.start_seconds, 2), round(t.end_seconds, 2)] for t in timeline[-12:]
                ]}, ensure_ascii=False) + "\n")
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
        # New words come every 0.56 s, give or take. A limit close to that
        # dropped updates at random, and a caption waited for the next one.
        if now - self._last_partial_event_at.get(key, 0.0) < 0.25:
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
            # A later stable decode is the evidence that resolves the withheld
            # active-edge word-piece from the previous manager.
            self._edge_tail_pending.discard(session_id)
        completed: LiveSegment | None = None
        async with self._semantic_locks[session_id]:
            draft = self._save_partial_draft_locked(session_id, hypothesis)
            if draft is not None and self._draft_display_text(draft):
                ranked, boundary_times = self._rank_draft_boundaries(
                    session_id,
                    draft,
                    hypothesis,
                )
                if ranked:
                    candidate = ranked[0]
                    # Verification owns the same absolute PCM interval even
                    # when a stable prefix commits before its acoustic final.
                    if self._token_boundaries_enabled(self.store.session(session_id)):
                        capture_key = (session_id, hypothesis.capture_generation)
                        start_sample = max(self._continuous_audio_start_sample.get(capture_key, 0), self._continuous_audio_consumed_samples.get(capture_key, 0))
                        captured = self._consume_continuous_audio(session_id, hypothesis.capture_generation, through_sample=round(hypothesis.end_seconds * 16_000))
                        if captured:
                            self._semantic_audio_start_seconds.setdefault(session_id, start_sample / 16_000)
                            self._semantic_audio.setdefault(session_id, bytearray()).extend(captured)
                            self._erase_audio(captured)
                    scored = score_boundary(candidate.left_text)
                    decision = SemanticBoundaryDecision(
                        score=candidate.score,
                        reason=candidate.reason,
                        kind=(
                            "soft"
                            if candidate.reason.startswith("long_unit_")
                            else "natural"
                        ),
                        incomplete=scored.incomplete,
                        token_count=candidate.split_index,
                        continuation_likely=False,
                    )
                    committed = self._commit_draft_locked(
                        session_id,
                        split_index=candidate.split_index,
                        decision=decision,
                        boundary_seconds=boundary_times.get(candidate.split_index),
                    )
                    if committed is not None:
                        completed = committed[0]
                        draft = committed[1]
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
                "stream_generation": hypothesis.capture_generation,
                "stream_revision": hypothesis.stream_revision,
                "processed_through_sample": round(hypothesis.end_seconds * 16_000),
                "stable_tokens": [
                    token.model_dump(mode="json") for token in hypothesis.stable_tokens
                ],
                "draft_revision": draft.revision if draft else 0,
                "token_cursor": draft.token_cursor if draft else 0,
                "live_draft": self._draft_payload(draft),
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
                typical_pause=typical_pause_seconds(self._pause_profiles[session_id]),
            )
            if (
                reconciliation is not None
                and reconciliation.confirmed
                and reconciliation.split_index <= len(current_words)
            ):
                split_index = reconciliation.split_index
                if split_index < len(current_words):
                    if not self._reconciliation_keeps_completed_body(
                        reconciliation,
                        len(current_words),
                    ):
                        return None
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
            completed_quran = references.has_complete_quran_ending(current.arabic_text)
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
            return await self._semantic_final_commit_only(session_id, hypothesis, text)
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
        display_stable_text, edge_tail_pending = self._final_display_text(
            segment,
            hypothesis,
        )
        self.broker.publish(
            session_id,
            "asr.final",
            {
                "segment": segment.model_dump(mode="json"),
                "utterance_id": hypothesis.utterance_id,
                "display_stable_text": display_stable_text,
                "edge_tail_pending": edge_tail_pending,
                "stream_generation": hypothesis.capture_generation,
                "stream_revision": hypothesis.stream_revision,
                "processed_through_sample": round(hypothesis.end_seconds * 16_000),
            },
            segment_id=segment.id,
            revision=segment.revision,
        )
        task = asyncio.create_task(self.enrich(segment.id))
        self._track_enrichment(task, session_id, segment.id)
        return segment

    def _schedule_draft_settle(
        self,
        session_id: UUID,
        draft_revision: int,
        decision: SemanticBoundaryDecision,
    ) -> None:
        self._cancel_semantic_settle(session_id)
        if (
            session_id in self._edge_tail_pending
            or session_id in self._acoustic_handoff_pending
            or decision.incomplete
            or decision.continuation_likely
        ):
            return
        draft = self.store.live_draft(session_id)
        if draft is None or draft.active_utterances:
            return
        explicit = bool(
            "terminal_punctuation" in decision.reason
            or references.has_complete_quran_ending(draft.finalized_text)
        )
        if len(draft.finalized_text.split()) < 12 and not explicit:
            return
        typical = decision.typical_pause_seconds or typical_pause_seconds(
            self._pause_profiles[session_id]
        )
        observed = decision.pause_seconds or 0.0
        required = max(0.70, min(1.50, typical * 1.50))
        if not explicit and observed < required and decision.score < 0.86:
            return
        delay = (
            self.semantic_explicit_grace_seconds
            if explicit
            else max(
                0.25,
                required - observed,
            )
        )

        async def settle() -> None:
            completed: LiveSegment | None = None
            try:
                await asyncio.sleep(delay)
                async with self._semantic_locks[session_id]:
                    current = self.store.live_draft(session_id)
                    if (
                        current is None
                        or current.revision != draft_revision
                        or current.active_utterances
                        or session_id in self._acoustic_handoff_pending
                    ):
                        return
                    current_decision = score_boundary(
                        current.finalized_text,
                        pause_seconds=max(observed, required),
                        typical_pause=typical,
                        completed_sacred_text=references.has_complete_quran_ending(
                            current.finalized_text
                        ),
                    )
                    if current_decision.incomplete or current_decision.score < 0.82:
                        return
                    result = self._commit_draft_locked(
                        session_id,
                        split_index=len(current.finalized_text.split()),
                        decision=current_decision,
                    )
                    if result is not None:
                        completed = result[0]
                if completed is not None:
                    task = asyncio.create_task(self.enrich(completed.id))
                    self._track_enrichment(task, session_id, completed.id)
            except asyncio.CancelledError:
                return
            finally:
                if (
                    self._semantic_settle_tasks.get(session_id)
                    is asyncio.current_task()
                ):
                    self._semantic_settle_tasks.pop(session_id, None)

        self._semantic_settle_tasks[session_id] = asyncio.create_task(settle())

    def _ensure_draft_progress_watchdog(
        self,
        session_id: UUID,
        draft_id: UUID,
    ) -> None:
        existing = self._semantic_hard_deadline_tasks.get(session_id)
        if existing is not None and not existing.done():
            return

        async def inspect_progress() -> None:
            rearm = True
            try:
                await asyncio.sleep(self.semantic_hard_deadline_seconds)
                current = self.store.live_draft(session_id)
                # Revisions advance whenever another acoustic checkpoint is
                # appended. The watchdog belongs to the live-draft identity,
                # not one frozen revision; tying it to the latter made steady
                # speech cancel its own only liveness safeguard forever.
                if current is None or current.id != draft_id:
                    return
                latest_start = self._latest_speech_started.get(session_id)
                latest_end = self._latest_speech_ended.get(session_id)
                speech_active = bool(
                    latest_start is not None
                    and (latest_end is None or latest_end < latest_start)
                )
                if speech_active or session_id in self._acoustic_handoff_pending:
                    if self.acoustic_checkpoint_request is not None:
                        try:
                            await self.acoustic_checkpoint_request(session_id)
                        except Exception:
                            pass
                    # The checkpoint may arrive after this task exits. Rearm
                    # below while the same draft still owns the live speech.
                    return
                completed_quran = references.has_complete_quran_ending(
                    current.finalized_text
                )
                decision = score_boundary(
                    current.finalized_text,
                    completed_sacred_text=completed_quran,
                    continuing_sacred_text=(
                        not completed_quran
                        and references.has_likely_quran_continuation(
                            current.finalized_text
                        )
                    ),
                )
                if (
                    decision.incomplete
                    or decision.continuation_likely
                    or current.active_utterances
                ):
                    if session_id not in self._semantic_wait_degraded:
                        self._semantic_wait_degraded.add(session_id)
                        self.broker.publish(
                            session_id,
                            "semantic.waiting",
                            {
                                "component": "semantic_assembly",
                                "reason": "incomplete_semantic_unit_waiting_for_continuation",
                            },
                        )
                    rearm = False
                    return
                completed: LiveSegment | None = None
                async with self._semantic_locks[session_id]:
                    refreshed = self.store.live_draft(session_id)
                    if refreshed is None or refreshed.id != draft_id:
                        return
                    result = self._commit_draft_locked(
                        session_id,
                        split_index=len(refreshed.finalized_text.split()),
                        decision=SemanticBoundaryDecision(
                            score=max(0.72, decision.score),
                            reason=f"{decision.reason}+progress_watchdog",
                            kind="soft",
                            incomplete=False,
                            token_count=decision.token_count,
                            continuation_likely=False,
                        ),
                    )
                    if result is not None:
                        completed = result[0]
                if completed is not None:
                    task = asyncio.create_task(self.enrich(completed.id))
                    self._track_enrichment(task, session_id, completed.id)
            except asyncio.CancelledError:
                rearm = False
                return
            except KeyError:
                rearm = False
                return
            finally:
                if (
                    self._semantic_hard_deadline_tasks.get(session_id)
                    is asyncio.current_task()
                ):
                    self._semantic_hard_deadline_tasks.pop(session_id, None)
                current = self.store.live_draft(session_id)
                if rearm and current is not None and current.id == draft_id:
                    self._ensure_draft_progress_watchdog(session_id, draft_id)

        self._semantic_hard_deadline_tasks[session_id] = asyncio.create_task(
            inspect_progress()
        )

    async def _semantic_final_commit_only(
        self,
        session_id: UUID,
        hypothesis: EngineHypothesis,
        text: str,
    ) -> LiveSegment:
        """Append an acoustic checkpoint and commit only an immutable prefix."""

        self._record_stable_tokens(session_id, hypothesis.stable_tokens)
        if (
            hypothesis.boundary_reason in {"forced", "emergency"}
            and (hypothesis.boundary_pause_seconds or 0.0) < 0.35
        ):
            self._edge_tail_pending.add(session_id)
        else:
            self._edge_tail_pending.discard(session_id)
        if session_id in self._sessions_with_audio_gap:
            hypothesis.uncertainty_reasons = list(
                dict.fromkeys([*hypothesis.uncertainty_reasons, "asr_audio_gap"])
            )
            self._sessions_with_audio_gap.discard(session_id)
        hypothesis.uncertainty_reasons = [
            reason
            for reason in hypothesis.uncertainty_reasons
            if reason != "asr_forced_boundary"
        ]
        completed: LiveSegment | None = None
        async with self._semantic_locks[session_id]:
            self._cancel_semantic_settle(session_id)
            existing_draft = self.store.live_draft(session_id)
            acoustic_seam = (
                len(existing_draft.finalized_text.split())
                if existing_draft is not None
                else 0
            )
            draft = self._save_final_draft_locked(session_id, hypothesis, text)
            self._attach_semantic_audio(
                session_id,
                session_id,
                hypothesis.utterance_id,
                start_seconds=hypothesis.start_seconds,
                end_seconds=hypothesis.end_seconds,
                baseline_text=hypothesis.text,
                checkpoint_id=hypothesis.checkpoint_id,
                verification_status=hypothesis.checkpoint_verification,
            )
            if session_id in self._semantic_wait_degraded:
                self._semantic_wait_degraded.discard(session_id)
                self.broker.publish(
                    session_id,
                    "semantic.resumed",
                    {"component": "semantic_assembly"},
                )
            ranked, boundary_times = self._rank_draft_boundaries(
                session_id,
                draft,
                hypothesis,
                acoustic_seam=acoustic_seam,
                acoustic_checkpoint=True,
            )
            if ranked:
                candidate = ranked[0]
                left_decision = score_boundary(candidate.left_text)
                result = self._commit_draft_locked(
                    session_id,
                    split_index=candidate.split_index,
                    decision=SemanticBoundaryDecision(
                        score=candidate.score,
                        reason=candidate.reason,
                        kind=(
                            "soft"
                            if candidate.reason.startswith("long_unit_")
                            else "natural"
                        ),
                        incomplete=left_decision.incomplete,
                        token_count=candidate.split_index,
                        continuation_likely=False,
                    ),
                    boundary_seconds=boundary_times.get(candidate.split_index),
                )
                if result is not None:
                    completed, draft = result
            if completed is None:
                pause_profile = self._pause_profiles[session_id]
                if hypothesis.boundary_pause_seconds:
                    pause_profile.append(hypothesis.boundary_pause_seconds)
                completed_quran = references.has_complete_quran_ending(
                    draft.finalized_text
                )
                decision = score_boundary(
                    draft.finalized_text,
                    pause_seconds=hypothesis.boundary_pause_seconds,
                    typical_pause=typical_pause_seconds(pause_profile),
                    boundary_reason=hypothesis.boundary_reason,
                    completed_sacred_text=completed_quran,
                    continuing_sacred_text=(
                        not completed_quran
                        and references.has_likely_quran_continuation(
                            draft.finalized_text
                        )
                    ),
                )
                self._semantic_candidates[session_id] = decision
                if (
                    hypothesis.boundary_reason == "close"
                    and not draft.active_utterances
                    and not decision.incomplete
                ):
                    result = self._commit_draft_locked(
                        session_id,
                        split_index=len(draft.finalized_text.split()),
                        decision=decision,
                    )
                    if result is not None:
                        completed, draft = result
                else:
                    self._schedule_draft_settle(
                        session_id,
                        draft.revision,
                        decision,
                    )
                    self._ensure_draft_progress_watchdog(
                        session_id,
                        draft.id,
                    )
            projected = (
                completed if completed is not None else self._draft_projection(draft)
            )
            draft_payload = self._draft_payload(draft)
            display_text = str((draft_payload or {}).get("text", ""))
            edge_tail_pending = session_id in self._edge_tail_pending
            self.broker.publish(
                session_id,
                "asr.final",
                {
                    # Compatibility clients may still inspect `segment`, but
                    # current clients render the authoritative live draft.
                    "segment": projected.model_dump(mode="json"),
                    "semantic_pending": draft is not None,
                    "utterance_id": hypothesis.utterance_id,
                    "display_stable_text": display_text,
                    "edge_tail_pending": edge_tail_pending,
                    "stream_generation": hypothesis.capture_generation,
                    "stream_revision": hypothesis.stream_revision,
                    "processed_through_sample": round(hypothesis.end_seconds * 16_000),
                    "draft_revision": draft.revision if draft else 0,
                    "token_cursor": draft.token_cursor if draft else 0,
                    "live_draft": draft_payload,
                },
                segment_id=completed.id if completed else None,
                revision=completed.revision if completed else None,
            )
        if completed is not None:
            task = asyncio.create_task(self.enrich(completed.id))
            self._track_enrichment(task, session_id, completed.id)
        return projected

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
        if (
            hypothesis.boundary_reason in {"forced", "emergency"}
            and (hypothesis.boundary_pause_seconds or 0.0) < 0.35
        ):
            self._edge_tail_pending.add(session_id)
        else:
            self._edge_tail_pending.discard(session_id)
        if session_id in self._sessions_with_audio_gap:
            hypothesis.uncertainty_reasons = list(
                dict.fromkeys([*hypothesis.uncertainty_reasons, "asr_audio_gap"])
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
                    "semantic.resumed",
                    {"component": "semantic_assembly"},
                )

            self._attach_semantic_audio(
                session_id,
                segment.id,
                hypothesis.utterance_id,
                start_seconds=hypothesis.start_seconds,
                end_seconds=hypothesis.end_seconds,
                baseline_text=hypothesis.text,
                checkpoint_id=hypothesis.checkpoint_id,
                verification_status=hypothesis.checkpoint_verification,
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
                typical_pause=typical_pause_seconds(self._pause_profiles[session_id]),
            )
            if (
                reconciliation is not None
                and references.has_likely_quran_continuation(reconciliation.left_text)
                and not references.has_complete_quran_ending(reconciliation.left_text)
            ):
                reconciliation = None
            combined_token_count = len(boundary_tokens(segment.arabic_text))
            if (
                reconciliation is not None
                and reconciliation.confirmed
                and not self._reconciliation_keeps_completed_body(
                    reconciliation,
                    combined_token_count,
                    safeguard=(combined_token_count >= self.semantic_max_tokens),
                    acoustic_seam=acoustic_seam,
                )
            ):
                # A valid early pause may still be the wrong presentation
                # boundary. Keep the passage intact until later context
                # exposes a near-tail split instead of moving a large body of
                # text backwards into the next caption.
                reconciliation = TokenBoundaryReconciliation(
                    split_index=reconciliation.split_index,
                    left_text=reconciliation.left_text,
                    right_text=reconciliation.right_text,
                    score=reconciliation.score,
                    margin=reconciliation.margin,
                    confirmed=False,
                    reason=reconciliation.reason,
                )
            previous_best = self._semantic_best_token_boundary.get(session_id)
            if reconciliation is not None and (
                previous_best is None
                or reconciliation.score > previous_best.score + 0.08
                or (
                    reconciliation.split_index > previous_best.split_index
                    and reconciliation.score >= previous_best.score - 0.12
                )
            ):
                # A growing unit needs the newest *safe* pause, not the
                # numerically strongest pause from the beginning of the
                # paragraph.  Retaining the old maximum created five-word
                # captions once the 48-token guard fired and carried almost
                # the whole useful body forward.
                self._semantic_best_token_boundary[session_id] = reconciliation
                previous_best = reconciliation
            words = segment.arabic_text.split()
            minimum_useful_left = min(
                self.semantic_natural_min_tokens,
                max(10, combined_token_count - 3),
            )
            if (
                reconciliation is not None
                and reconciliation.confirmed
                and combined_token_count >= self.semantic_soft_tokens
                and reconciliation.split_index < minimum_useful_left
                and "terminal_punctuation" not in reconciliation.reason
                and "completed_quran" not in reconciliation.reason
            ):
                # Do not turn a late-discovered early pause into a tiny tab.
                # Keep listening for a useful later clause boundary instead.
                reconciliation = TokenBoundaryReconciliation(
                    split_index=reconciliation.split_index,
                    left_text=reconciliation.left_text,
                    right_text=reconciliation.right_text,
                    score=reconciliation.score,
                    margin=reconciliation.margin,
                    confirmed=False,
                    reason=reconciliation.reason,
                )

            if combined_token_count >= self.semantic_soft_tokens:
                at_safeguard = combined_token_count >= self.semantic_max_tokens
                candidates: list[TokenBoundaryReconciliation] = []
                for candidate in (reconciliation, previous_best):
                    if candidate is None or any(
                        item.split_index == candidate.split_index for item in candidates
                    ):
                        continue
                    if not (
                        minimum_useful_left <= candidate.split_index <= len(words) - 3
                    ):
                        continue
                    left_text = " ".join(words[: candidate.split_index]).strip()
                    if looks_incomplete(left_text):
                        continue
                    if not self._reconciliation_keeps_completed_body(
                        candidate,
                        combined_token_count,
                        safeguard=at_safeguard,
                        acoustic_seam=acoustic_seam,
                    ):
                        # Earlier pauses remain useful evidence but cannot
                        # visibly pull a large portion out of the caption.
                        # Wait for a later boundary close to the live tail.
                        continue
                    required_score = 0.56 if at_safeguard else 0.64
                    if candidate.score < required_score:
                        continue
                    candidates.append(candidate)

                if candidates:
                    # Recency is the primary preference once syntax has made
                    # a candidate safe. This keeps the completed body on the
                    # left and moves the smallest coherent tail to Live.
                    chosen = max(
                        candidates,
                        key=lambda item: (item.split_index, item.score),
                    )
                    reconciliation = TokenBoundaryReconciliation(
                        split_index=chosen.split_index,
                        left_text=" ".join(words[: chosen.split_index]).strip(),
                        right_text=" ".join(words[chosen.split_index :]).strip(),
                        score=chosen.score,
                        margin=chosen.margin,
                        confirmed=True,
                        reason=(
                            "long_unit_tail_safeguard:"
                            if at_safeguard
                            else "long_unit_tail_break:"
                        )
                        + chosen.reason,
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
                display_stable_text, edge_tail_pending = self._final_display_text(
                    segment,
                    hypothesis,
                )
                self.broker.publish(
                    session_id,
                    "asr.final",
                    {
                        "segment": segment.model_dump(mode="json"),
                        "semantic_pending": True,
                        "utterance_id": hypothesis.utterance_id,
                        "display_stable_text": display_stable_text,
                        "edge_tail_pending": edge_tail_pending,
                        "stream_generation": hypothesis.capture_generation,
                        "stream_revision": hypothesis.stream_revision,
                        "processed_through_sample": round(
                            hypothesis.end_seconds * 16_000
                        ),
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
                    session_id not in self._edge_tail_pending
                    and (
                        hypothesis.boundary_reason == "close"
                        or decision.kind == "emergency"
                        or (
                            decision.kind == "soft"
                            and decision.score >= 0.55
                            and decision.token_count >= self.semantic_soft_tokens
                        )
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

    @staticmethod
    def _aggregate_sacred_support(
        text: str,
        candidates: list[LiveReference] | None,
    ) -> float:
        """Score unique transcript coverage supported by strong local sources.

        Multiple corpus rows frequently describe the same span. Counting their
        confidences independently made one short verse outweigh an additional
        complete verse in the alternate ASR result. This greedily counts each
        character span once and normalizes by transcript length.
        """

        source_token_count = max(1, len(normalize_arabic(text).split()))
        eligible: list[tuple[float, int, int, int]] = []
        for item in candidates or []:
            start = item.start_char
            end = item.end_char
            if (
                start is None
                or end is None
                or start < 0
                or end <= start
                or end > len(text)
            ):
                continue
            token_count = len(normalize_arabic(text[start:end]).split())
            minimum_tokens = 4 if item.kind == "quran" else 8
            strong = bool(
                item.accepted
                or item.display_verified
                or (item.status == "verified" and item.confidence >= 0.96)
            )
            if not strong or token_count < minimum_tokens:
                continue
            eligible.append((item.confidence, token_count, start, end))
        eligible.sort(key=lambda value: (value[1], value[0]), reverse=True)
        claimed: list[tuple[int, int]] = []
        supported = 0.0
        for confidence, token_count, start, end in eligible:
            if any(
                start < current_end and end > current_start
                for current_start, current_end in claimed
            ):
                continue
            claimed.append((start, end))
            supported += token_count * confidence
        return min(1.0, supported / source_token_count)

    async def _reselect_verified_checkpoint(
        self,
        segment: LiveSegment,
        *,
        processing_generation: int,
        sacred_near_match: bool,
        sacred_references: list[LiveReference] | None,
    ) -> tuple[LiveSegment, bool]:
        """Reconsider cached checkpoint candidates after source matching.

        Acoustic verification happens before Quran/Hadith lookup so capture is
        never blocked on corpus work. Once the semantic unit has its reference
        evidence, score both retained candidates again without decoding audio.
        """

        engine = self.store.session(segment.session_id).asr_engine
        finalizer_name = "speechmatics" if engine == "speechmatics" else "cohere"
        finalizer = next(
            (
                candidate
                for candidate in segment.asr_candidates
                if finalizer_name in candidate.provider.lower()
            ),
            None,
        )
        nemo = next(
            (
                candidate
                for candidate in segment.asr_candidates
                if "nemotron" in candidate.provider.lower()
            ),
            None,
        )
        if finalizer is None or nemo is None:
            self._publish_verification(segment, similarity=None, changed=False)
            return segment, False

        selected_normalized = normalize_arabic(segment.arabic_text)

        async def sacred_score(candidate: AsrCandidate) -> float:
            if normalize_arabic(candidate.text) == selected_normalized:
                return self._aggregate_sacred_support(
                    candidate.text,
                    sacred_references,
                )
            try:
                detected = await asyncio.wait_for(
                    run_in_threadpool(
                        self._detect_references_bounded,
                        candidate.text,
                        segment.confidence if segment.confidence is not None else 0.8,
                        self.reference_live_budget_seconds * 0.9,
                        segment.stage_timings_ms.get(
                            "asr_unexplained_stable_gap_ms", 0
                        )
                        >= 800,
                        segment.stage_timings_ms.get(
                            "asr_unexplained_gap_after_token"
                        ),
                    ),
                    timeout=self.reference_live_budget_seconds,
                )
                resolved = self._resolve_live_references(
                    candidate.text,
                    [
                        self._to_live_reference(candidate.text, item)
                        for item in detected
                        if item.kind in {"quran", "hadith"}
                    ],
                )
                return self._aggregate_sacred_support(candidate.text, resolved)
            except Exception:
                return 0.0

        nemo_sacred_score, finalizer_sacred_score = await asyncio.gather(
            sacred_score(nemo),
            sacred_score(finalizer),
        )
        baseline = segment.model_copy(
            update={
                "arabic_text": nemo.text,
                "asr_provider": nemo.provider,
            }
        )
        risk = self.asr_selector.verification_decision(
            baseline,
            sacred_near_match=sacred_near_match,
            force=True,
        )
        selection = self.asr_selector.choose_candidate(
            baseline,
            finalizer.text,
            risk_score=max(0.50, risk.risk_score),
            nemo_sacred_score=nemo_sacred_score,
            cohere_sacred_score=finalizer_sacred_score,
        )
        chosen = finalizer if selection.use_cohere else nemo
        changed = normalize_arabic(chosen.text) != selected_normalized
        disagreement = selection.hold
        # An obvious correction means Cohere's missing words were only a stutter.
        keep_incomplete = not selection.reason.endswith("+obvious_correction")
        current = self.store.segment(segment.id)
        updated = self.store.update_segment(
            segment.id,
            expected_processing_generation=processing_generation,
            arabic_text=chosen.text,
            asr_provider=chosen.provider,
            asr_candidates=[
                candidate.model_copy(
                    update={"selected": candidate.provider == chosen.provider}
                )
                for candidate in segment.asr_candidates
            ],
            asr_uncertainty_reasons=(
                list(
                    dict.fromkeys(
                        [
                            *[
                                reason
                                for reason in segment.asr_uncertainty_reasons
                                if reason
                                in {
                                    "asr_audio_gap",
                                    "audio_gap",
                                    "asr_sanitizer_removed_content",
                                    *(["asr_verification_incomplete"] if keep_incomplete else []),
                                }
                            ],
                            *(
                                ["asr_engine_disagreement"]
                                if disagreement
                                else []
                            ),
                        ]
                    )
                )
            ),
            review_reasons=list(
                dict.fromkeys(
                    [
                        *[
                            reason
                            for reason in current.review_reasons
                            if not reason.startswith("asr_")
                            or reason
                            in {
                                "asr_audio_gap",
                                "asr_sanitizer_removed_content",
                                *(["asr_verification_incomplete"] if keep_incomplete else []),
                            }
                        ],
                        *(
                            ["asr_engine_disagreement"]
                            if disagreement
                            else []
                        ),
                    ]
                )
            ),
            verification_status=(
                "review_required"
                if disagreement
                else "replaced"
                if selection.use_cohere
                and normalize_arabic(finalizer.text) != normalize_arabic(nemo.text)
                else "confirmed"
            ),
            verification_provider=chosen.provider,
            asr_latency_ms=chosen.latency_ms or segment.asr_latency_ms,
            stage_timings_ms={
                **segment.stage_timings_ms,
                "asr_candidate_advantage_milli": round(
                    selection.advantage * 1000
                ),
                "asr_nemotron_sacred_support_milli": round(
                    nemo_sacred_score * 1000
                ),
                "asr_finalizer_sacred_support_milli": round(
                    finalizer_sacred_score * 1000
                ),
            },
        )
        self._publish_verification(
            updated,
            similarity=selection.similarity,
            changed=changed,
        )
        return updated, changed

    async def _retry_timed_out_checkpoint_intervals(
        self,
        segment: LiveSegment,
        intervals: list[_RetryAudioInterval],
        *,
        processing_generation: int,
    ) -> tuple[LiveSegment, bool]:
        """Retry only retained checkpoint intervals, once and in order."""

        session = self.store.session(segment.session_id)
        working_text = segment.arabic_text
        changed = False
        failed = False
        held = False
        queue_wait_ms = 0
        decode_ms = 0
        retried_windows = 0
        try:
            status = (
                await self.adaptive_finalizer.status()
                if self.adaptive_finalizer is not None
                else {"available": False}
            )
            if not status.get("available") and self.adaptive_finalizer is not None:
                try:
                    await self.adaptive_finalizer.warm_for_session(
                        str(segment.session_id)
                    )
                except Exception:
                    pass
            for interval in sorted(
                intervals,
                key=lambda item: (item.start_seconds, item.end_seconds),
            ):
                self.broker.publish(
                    segment.session_id,
                    "asr.checkpoint_verifying",
                    {
                        "checkpoint_id": interval.checkpoint_id,
                        "start_seconds": interval.start_seconds,
                        "end_seconds": interval.end_seconds,
                        "attempt": 2,
                    },
                    segment_id=segment.id,
                    revision=segment.revision,
                )
                checkpoint_status = "review_required"
                evidence: dict[str, Any] = {}
                replacement_unowned = False
                try:
                    cohere = await self._adaptive_transcribe(
                        bytes(interval.pcm),
                        session.source_locale,
                        interval.baseline_text,
                    )
                    queue_wait_ms += cohere.verification_queue_wait_ms or 0
                    decode_ms += cohere.verification_decode_ms or 0
                    retried_windows += cohere.verification_retried_windows
                    cohere_text = sanitize_asr_transcript(cohere.text)
                    if not cohere_text or is_non_speech_transcript(cohere_text):
                        raise IncompleteVerification(
                            "Timed-out checkpoint remained empty",
                            {"audio_complete": False},
                        )
                    baseline = LiveSegment(
                        session_id=segment.session_id,
                        arabic_text=interval.baseline_text,
                        asr_provider=segment.asr_provider,
                        start_seconds=interval.start_seconds,
                        end_seconds=interval.end_seconds,
                    )
                    decision = self.asr_selector.choose_candidate(
                        baseline,
                        cohere_text,
                        risk_score=0.6,
                    )
                    if decision.hold:
                        held = True
                    elif decision.use_cohere and (
                        normalize_arabic(cohere_text)
                        != normalize_arabic(interval.baseline_text)
                    ):
                        position = working_text.find(interval.baseline_text)
                        if position < 0 or not interval.baseline_text:
                            held = True
                            replacement_unowned = True
                        else:
                            working_text = (
                                working_text[:position]
                                + cohere_text
                                + working_text[
                                    position + len(interval.baseline_text) :
                                ]
                            )
                            changed = True
                    checkpoint_status = (
                        "review_required"
                        if decision.hold or replacement_unowned
                        else "replaced"
                        if decision.use_cohere
                        and normalize_arabic(cohere_text)
                        != normalize_arabic(interval.baseline_text)
                        else "confirmed"
                    )
                    evidence = {
                        "queue_wait_ms": cohere.verification_queue_wait_ms,
                        "decode_ms": cohere.verification_decode_ms,
                        "audio_complete": cohere.verification_audio_complete,
                        "decoded_windows": cohere.verification_decoded_windows,
                        "retried_windows": cohere.verification_retried_windows,
                    }
                except (Exception, asyncio.CancelledError) as exc:
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    failed = True
                    if isinstance(exc, IncompleteVerification):
                        evidence = dict(exc.evidence)
                finally:
                    self.broker.publish(
                        segment.session_id,
                        "asr.checkpoint_verified",
                        {
                            "checkpoint_id": interval.checkpoint_id,
                            "start_seconds": interval.start_seconds,
                            "end_seconds": interval.end_seconds,
                            "attempt": 2,
                            "status": checkpoint_status,
                            **evidence,
                        },
                        segment_id=segment.id,
                        revision=segment.revision,
                    )
            review_required = failed or held
            current = self.store.segment(segment.id)
            updated = self.store.update_segment(
                segment.id,
                expected_processing_generation=processing_generation,
                arabic_text=working_text,
                asr_provider=(
                    f"{segment.asr_provider} + cohere"
                    if changed and "cohere" not in segment.asr_provider.lower()
                    else segment.asr_provider
                ),
                verification_status=(
                    "review_required"
                    if review_required
                    else "replaced"
                    if changed
                    else "confirmed"
                ),
                verification_provider=(
                    "cohere" if changed else segment.asr_provider
                ),
                asr_uncertainty_reasons=(
                    list(
                        dict.fromkeys(
                            [
                                *segment.asr_uncertainty_reasons,
                                *(
                                    ["asr_verification_incomplete"]
                                    if failed
                                    else []
                                ),
                                *(
                                    ["asr_engine_disagreement"]
                                    if held
                                    else []
                                ),
                            ]
                        )
                    )
                    if review_required
                    else []
                ),
                review_reasons=list(
                    dict.fromkeys(
                        [
                            *[
                                reason
                                for reason in current.review_reasons
                                if not reason.startswith("asr_")
                            ],
                            *(
                                ["asr_verification_incomplete"]
                                if failed
                                else []
                            ),
                            *(
                                ["asr_engine_disagreement"]
                                if held
                                else []
                            ),
                        ]
                    )
                ),
                stage_timings_ms={
                    **segment.stage_timings_ms,
                    "cohere_retry_count": len(intervals),
                    "cohere_queue_wait": queue_wait_ms,
                    "cohere_decode": decode_ms,
                    "cohere_retried_windows": retried_windows,
                },
            )
            self._publish_verification(
                updated,
                similarity=None,
                changed=changed,
            )
            return updated, changed
        finally:
            for interval in intervals:
                self._erase_audio(interval.pcm)

    async def _maybe_adaptive_refine(
        self,
        segment: LiveSegment,
        *,
        processing_generation: int | None = None,
        sacred_near_match: bool = False,
        sacred_references: list[LiveReference] | None = None,
        sacred_reference_scores: dict[tuple[str, str], float] | None = None,
    ) -> tuple[LiveSegment, bool]:
        """Verify every completed semantic unit in the Verified mode."""

        processing_generation = (
            processing_generation
            if processing_generation is not None
            else segment.processing_generation
        )
        audio = self._semantic_audio.pop(segment.id, None)
        audio_start = self._semantic_audio_start_seconds.pop(segment.id, None)
        retry_intervals = self._semantic_retry_audio.pop(segment.id, [])
        checkpoint_count = int(
            segment.stage_timings_ms.get("cohere_checkpoint_count", 0)
        )
        engine = self.store.session(segment.session_id).asr_engine
        retrying_checkpoint = bool(
            engine == "adaptive"
            and checkpoint_count
            and segment.verification_status == "timed_out"
        )
        if retrying_checkpoint and retry_intervals:
            if audio is not None:
                self._erase_audio(audio)
            return await self._retry_timed_out_checkpoint_intervals(
                segment,
                retry_intervals,
                processing_generation=processing_generation,
            )
        if retry_intervals:
            for interval in retry_intervals:
                self._erase_audio(interval.pcm)
        if checkpoint_count and not retrying_checkpoint:
            if audio is not None:
                self._erase_audio(audio)
            # Every checkpoint succeeded or produced a deliberate review hold,
            # so its candidate evidence can be reused without another decode.
            # Corpus support is available only now; make the final selection
            # here before translation or audience publication.
            return await self._reselect_verified_checkpoint(
                segment,
                processing_generation=processing_generation,
                sacred_near_match=sacred_near_match,
                sacred_references=sacred_references,
            )
        if audio is None:
            if (self.store.session(segment.session_id).asr_engine == "adaptive"
                    and segment.verification_provider != "moderator" and segment.verification_status == "pending"):
                segment = self.store.update_segment(
                    segment.id,
                    expected_processing_generation=processing_generation,
                    verification_status="timed_out",
                    verification_provider=segment.asr_provider,
                )
            return segment, False
        try:
            session = self.store.session(segment.session_id)
            if session.asr_engine != "adaptive" or self.adaptive_finalizer is None:
                if session.asr_engine != "adaptive":
                    segment = self.store.update_segment(
                        segment.id,
                        expected_processing_generation=processing_generation,
                        verification_status="confirmed",
                        verification_provider=segment.asr_provider,
                    )
                return segment, False
            # Do not compare a cropped recording to the complete caption and
            # label it verified. The overlap may extend beyond the caption,
            # but both speech endpoints must be present in submitted PCM.
            # Legacy adapters without an absolute clock remain compatible.
            if audio_start is not None:
                missing_start = max(0.0, audio_start - segment.start_seconds)
                missing_end = max(0.0, segment.end_seconds - (audio_start + len(audio) / 32_000))
                if max(missing_start, missing_end) > 0.25:
                    current = self.store.update_segment(
                        segment.id,
                        expected_processing_generation=processing_generation,
                        verification_status="review_required",
                        verification_provider=segment.asr_provider,
                        asr_uncertainty_reasons=list(dict.fromkeys([*segment.asr_uncertainty_reasons, "asr_audio_gap"])),
                        review_reasons=list(dict.fromkeys([*segment.review_reasons, "asr_audio_gap"])),
                        stage_timings_ms={
                            **segment.stage_timings_ms,
                            "verification_missing_prefix_ms": round(missing_start * 1000),
                            "verification_missing_suffix_ms": round(missing_end * 1000),
                        },
                    )
                    self._publish_verification(current, similarity=None, changed=False)
                    return current, False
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
                expected_processing_generation=processing_generation,
                stage_timings_ms={
                    **segment.stage_timings_ms,
                    "asr_risk_score_milli": round(risk.risk_score * 1000),
                },
            )
            status = await self.adaptive_finalizer.status()
            if retrying_checkpoint and not status.get("available"):
                try:
                    await self.adaptive_finalizer.warm_for_session(
                        str(segment.session_id)
                    )
                except Exception:
                    pass
                status = await self.adaptive_finalizer.status()
            if not status.get("available") and not retrying_checkpoint:
                # The verifier is down (crashed, circuit open, restarting).
                # Holding every caption would leave the audience with nothing,
                # so show Fast-quality text, tell the moderator once, and try
                # to bring Cohere back. Safety checks on the text itself
                # (negations, sacred text, translation) still apply.
                await self._verification_offline(
                    segment.session_id,
                    status.get("last_error") or ("circuit open" if status.get("circuit_open") else "not reachable"),
                )
                current = self.store.update_segment(
                    segment.id,
                    expected_processing_generation=processing_generation,
                    verification_status="timed_out",
                    verification_provider=segment.asr_provider,
                    stage_timings_ms={
                        **segment.stage_timings_ms,
                        "asr_verification_offline": 1,
                    },
                )
                self._publish_verification(current, similarity=None, changed=False)
                return current, False
            if not status.get("available"):
                current = self.store.update_segment(
                    segment.id,
                    expected_processing_generation=processing_generation,
                    verification_status=(
                        "review_required" if retrying_checkpoint else "timed_out"
                    ),
                    verification_provider=segment.asr_provider,
                    asr_uncertainty_reasons=list(
                        dict.fromkeys(
                            [
                                *segment.asr_uncertainty_reasons,
                                "asr_verification_unavailable",
                            ]
                        )
                    ),
                    review_reasons=list(
                        dict.fromkeys(
                            [
                                *segment.review_reasons,
                                "asr_verification_unavailable",
                            ]
                        )
                    ),
                )
                self._publish_verification(current, similarity=None, changed=False)
                return current, False
            started = time.perf_counter()
            if retrying_checkpoint:
                self.broker.publish(
                    segment.session_id,
                    "asr.checkpoint_verifying",
                    {
                        "checkpoint_id": f"semantic:{segment.id}",
                        "start_seconds": segment.start_seconds,
                        "end_seconds": segment.end_seconds,
                        "attempt": 2,
                    },
                    segment_id=segment.id,
                    revision=segment.revision,
                )
            try:
                # Verified mode means verification, not a two-second best
                # effort. The sidecar owns a bounded transport timeout, while
                # the pipeline lets every serial semantic-unit request finish.
                # Cancelling at two seconds previously left the shielded local
                # request running, opened its circuit, and caused every unit
                # behind it to be skipped as "timed out".
                cohere = await self._adaptive_transcribe(
                    bytes(audio),
                    session.source_locale,
                    segment.arabic_text,
                )
                self._verification_online(segment.session_id)
            except Exception:
                # An optional refinement miss is telemetry, not a pipeline
                # incident and must never replace a healthy Nemotron result.
                current = self.store.segment(segment.id)
                updated = self.store.update_segment(
                    current.id,
                    expected_processing_generation=processing_generation,
                    verification_status=(
                        "review_required" if retrying_checkpoint else "timed_out"
                    ),
                    verification_provider=current.asr_provider,
                    asr_uncertainty_reasons=list(
                        dict.fromkeys(
                            [
                                *current.asr_uncertainty_reasons,
                                "asr_verification_incomplete",
                            ]
                        )
                    ),
                    review_reasons=list(
                        dict.fromkeys(
                            [
                                *current.review_reasons,
                                "asr_verification_incomplete",
                            ]
                        )
                    ),
                    stage_timings_ms={
                        **current.stage_timings_ms,
                        "cohere_invocation": int(
                            (time.perf_counter() - started) * 1000
                        ),
                        "cohere_retry_count": int(retrying_checkpoint),
                    },
                )
                self._publish_verification(updated, similarity=None, changed=False)
                return updated, False

            nemo_tokens = normalize_arabic(segment.arabic_text).split()
            cohere_text = sanitize_asr_transcript(cohere.text)
            previous_segments = self.store.previous_segments(segment, 1)
            if previous_segments:
                cohere_text = trim_previous_verification_overlap(
                    previous_segments[0].arabic_text,
                    cohere_text,
                    segment.arabic_text,
                )
            if (segment.boundary_reason or "").startswith("completed_quran_verse:"):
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
            cohere_text = trim_unowned_edges(
                segment.arabic_text,
                cohere_text,
                previous_text=previous_segments[0].arabic_text if previous_segments else "",
            )
            cohere_tokens = normalize_arabic(cohere_text).split()
            if (
                verifier_repetition_hallucination(cohere_text)
                or not cohere_tokens
                or len(cohere_tokens) < 3
            ):
                current = self.store.segment(segment.id)
                updated = self.store.update_segment(
                    current.id,
                    expected_processing_generation=processing_generation,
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
            sacred_reference_score = self._aggregate_sacred_support(
                segment.arabic_text,
                sacred_references,
            )
            cohere_sacred_score = 0.0
            if sacred_references or sacred_reference_scores:
                try:
                    cohere_references = await asyncio.wait_for(
                        run_in_threadpool(
                            self._detect_references_bounded,
                            cohere_text,
                            cohere.confidence if cohere.confidence is not None else 0.8,
                            self.reference_live_budget_seconds * 0.9,
                            segment.stage_timings_ms.get(
                                "asr_unexplained_stable_gap_ms", 0
                            )
                            >= 800,
                            segment.stage_timings_ms.get(
                                "asr_unexplained_gap_after_token"
                            ),
                        ),
                        timeout=self.reference_live_budget_seconds,
                    )
                    cohere_live_references = self._resolve_live_references(
                        cohere_text,
                        [
                            self._to_live_reference(cohere_text, item)
                            for item in cohere_references
                            if item.kind in {"quran", "hadith"}
                        ],
                    )
                    cohere_sacred_score = self._aggregate_sacred_support(
                        cohere_text,
                        cohere_live_references,
                    )
                except Exception:
                    if not sacred_references and sacred_reference_scores:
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
                    expected_processing_generation=processing_generation,
                    asr_candidates=[],
                    asr_uncertainty_reasons=[],
                    review_reasons=[
                        reason
                        for reason in self.store.segment(segment.id).review_reasons
                        if not reason.startswith("asr_")
                    ],
                    verification_status="confirmed",
                    verification_provider=cohere.provider,
                    stage_timings_ms={
                        **segment.stage_timings_ms,
                        "cohere_invocation": int(
                            (time.perf_counter() - started) * 1000
                        ),
                        "cohere_queue_wait": cohere.verification_queue_wait_ms or 0,
                        "cohere_decode": cohere.verification_decode_ms or 0,
                        "cohere_retry_count": int(retrying_checkpoint),
                        "cohere_retried_windows": cohere.verification_retried_windows,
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
            # Differences a reviewer would fix in one click without thinking
            # (a stutter dropped, a spelling) are applied instead of holding.
            obvious, obvious_reason = obvious_correction(segment.arabic_text, cohere_text)
            auto_resolved = False
            if (
                obvious
                and (selection.hold or cohere.verification_content_doubt)
                and not sacred_near_match
                and not sacred_references
            ):
                selection = replace(selection, use_cohere=True, hold=False)
                auto_resolved = True
            elif cohere.verification_content_doubt:
                # Cohere's text lacks words the live text has. Publishing it
                # anyway (when it won the comparison) added deletions: on the
                # held-out split on-air WER went 5.0% -> 6.0% at the same
                # coverage, deletions 77 -> 120. Keep the live wording and
                # hold, as before 61107b5d.
                selection = replace(selection, use_cohere=False)
            disagreement = selection.hold
            released_by_translation = False
            if (
                disagreement
                and selection.use_cohere
                and not sacred_near_match
                and not sacred_references
                and await self._translations_agree(session, segment.arabic_text, cohere_text)
            ):
                # The engines disagree in Arabic but say the same thing to the
                # audience: holding the caption only loses coverage.
                disagreement = False
                released_by_translation = True
            # Cohere covered the audio but lacked content the live text had.
            # That is often only live stutter, so Cohere may still win; if it
            # does not, nothing verified this caption and it stays held.
            doubtful = bool(cohere.verification_content_doubt) and not auto_resolved
            held_reasons = [
                *(["asr_engine_disagreement"] if disagreement else []),
                *(["asr_verification_incomplete"] if doubtful else []),
            ]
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
                expected_processing_generation=processing_generation,
                arabic_text=(
                    cohere_text if selection.use_cohere else segment.arabic_text
                ),
                asr_provider=(
                    cohere.provider if selection.use_cohere else segment.asr_provider
                ),
                asr_candidates=candidates,
                asr_uncertainty_reasons=held_reasons,
                review_reasons=list(
                    dict.fromkeys(
                        [
                            *[
                                reason
                                for reason in self.store.segment(segment.id).review_reasons
                                if not reason.startswith("asr_")
                            ],
                            *held_reasons,
                        ]
                    )
                ),
                verification_status=(
                    "review_required"
                    if held_reasons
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
                    "cohere_invocation": int((time.perf_counter() - started) * 1000),
                    "cohere_queue_wait": cohere.verification_queue_wait_ms or 0,
                    "cohere_decode": cohere.verification_decode_ms or 0,
                    "cohere_retry_count": int(retrying_checkpoint),
                    "cohere_retried_windows": cohere.verification_retried_windows,
                    "asr_candidate_advantage_milli": round(selection.advantage * 1000),
                    "asr_disagreement_released_by_translation": int(released_by_translation),
                    "asr_hold_auto_resolved": int(auto_resolved),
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
                    "obvious_correction": obvious_reason if auto_resolved else None,
                },
            )
            self._publish_verification(
                refined,
                similarity=similarity,
                changed=selection.use_cohere,
            )
            return refined, selection.use_cohere
        finally:
            if retrying_checkpoint:
                try:
                    current = self.store.segment(segment.id)
                    self.broker.publish(
                        segment.session_id,
                        "asr.checkpoint_verified",
                        {
                            "checkpoint_id": f"semantic:{segment.id}",
                            "start_seconds": segment.start_seconds,
                            "end_seconds": segment.end_seconds,
                            "attempt": 2,
                            "status": current.verification_status,
                            "queue_wait_ms": current.stage_timings_ms.get(
                                "cohere_queue_wait"
                            ),
                            "audio_complete": (
                                current.verification_status
                                in {"confirmed", "replaced"}
                            ),
                        },
                        segment_id=segment.id,
                        revision=current.revision,
                    )
                except KeyError:
                    pass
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
            for (
                operation,
                left_start,
                left_end,
                right_start,
                right_end,
            ) in matcher.get_opcodes():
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

    @staticmethod
    def _output_status(segment: LiveSegment) -> str:
        return output_status(segment)

    @staticmethod
    def _reference_translation_sources(text: str, candidates: list[LiveReference], locales: list[TargetLocale]):
        sources = {}
        for locale in locales:
            source = text
            replacements = {}
            previous_start = len(text) + 1
            for item in sorted(candidates, key=lambda r: r.start_char or 0, reverse=True):
                start, end = item.start_char, item.end_char
                eligible = item.accepted or (item.display_verified and (item.translation_excerpt_confidence or 0) >= 0.98)
                if not eligible or start is None or end is None or end > previous_start or end <= start:
                    continue
                canonical = item.canonical_translation_replacements.get(locale)
                if not canonical and normalize_arabic(item.detected_text or "") == normalize_arabic(item.canonical_arabic_text or ""):
                    canonical = item.canonical_translations.get(locale)
                if not canonical:
                    continue
                marker = f"REFERENCESPAN{len(replacements) + 1}"
                replacements[marker] = {locale: canonical}
                source = source[:start] + marker + source[end:]
                previous_start = start
            sources[locale] = (source, replacements)
        return sources

    async def _output_locale_ready(self, source: LiveSegment, locale: TargetLocale, text: str,
                                   provider: str, elapsed: int, *, status: str) -> None:
        try:
            current = self.store.segment(source.id)
        except KeyError:
            return
        if current.processing_generation != source.processing_generation:
            return
        if "moderator_editing" in current.review_reasons:
            return
        # An early decode can finish after ASR/reference correction. It must
        # not enter the audience queue under a superseded Arabic source.
        if source_key(current.arabic_text) != source_key(source.arabic_text):
            return
        if current.source_status == "ready" and source.source_status != "ready":
            return
        if self._translation_fingerprint(
            current.arabic_text, current.references, [locale]
        ) != self._translation_fingerprint(
            source.arabic_text, source.references, [locale]
        ):
            return
        self.outputs.offer(source, locale, text, status=status,
                           translation_runs=self._translation_runs({locale: text}, source.references).get(locale))
        updated = self.store.update_segment(
            current.id, expected_processing_generation=source.processing_generation,
            translations={**current.translations, locale: text},
            translation_providers={**current.translation_providers, locale: provider},
            translation_latencies_ms={**current.translation_latencies_ms, locale: elapsed},
        )
        self.broker.publish(source.session_id, "translation.ready", {
            "segment": updated.model_dump(mode="json"), "locale": locale,
        }, segment_id=source.id, revision=updated.revision)

    async def _translate_early_snapshot(self, source: LiveSegment, session: LiveSession,
                                        candidates: list[LiveReference], previous: dict,
                                        publish: bool = True) -> TranslationBatchResult:
        snapshot = source.model_copy(update={"references": candidates, "text_runs": self._text_runs(source.arabic_text, candidates)})
        def resolve_source():
            nonlocal snapshot
            current = self.store.segment(source.id)
            if current.processing_generation != source.processing_generation or "moderator_editing" in current.review_reasons:
                raise RevisionConflict("Caption changed before translation dispatch")
            if current.source_status == "ready":
                snapshot = current
            return snapshot.arabic_text, self._reference_translation_sources(snapshot.arabic_text, snapshot.references, session.target_locales), snapshot.arabic_text
        async def ready(locale, text, provider, elapsed):
            await self._output_locale_ready(snapshot, locale, text, provider, elapsed,
                                           status=self._output_status(snapshot) if snapshot.source_status == "ready" else "provisional")
        parameters = inspect.signature(self.translations.translate_many).parameters
        options = {"usage_text": source.arabic_text}
        if "locale_sources" in parameters:
            options["locale_sources"] = self._reference_translation_sources(source.arabic_text, candidates, session.target_locales)
        if "on_locale_ready" in parameters and publish:
            options["on_locale_ready"] = ready
        if "source_resolver" in parameters:
            options["source_resolver"] = resolve_source
        result = await self.translations.translate_many(source.arabic_text, session, previous, {}, **options)
        return replace(result, source_fingerprint=self._translation_fingerprint(snapshot.arabic_text, snapshot.references, session.target_locales))

    async def _verification_offline(self, session_id: UUID, cause: str = "") -> None:
        if session_id not in self._verification_offline_sessions:
            self._verification_offline_sessions.add(session_id)
            self.broker.publish(session_id, "pipeline.degraded", {
                "reason": "asr_verification:offline",
                "component": "asr_verification",
                "message": "Cohere check is offline: showing Fast captions until it is back",
                "cause": cause,
            })
        now = time.monotonic()
        if now - self._verification_warm_attempted_at.get(session_id, 0.0) < 30:
            return
        self._verification_warm_attempted_at[session_id] = now

        async def warm() -> None:
            # Only for a session still running: warming registers the session
            # with Cohere, and an ended one would keep it loaded (or restart it
            # under the next session).
            if session_id not in self._verification_offline_sessions:
                return
            try:
                await self.adaptive_finalizer.warm_for_session(str(session_id))
            except Exception:
                return  # The next caption checks status again.

        task = asyncio.create_task(warm())
        self._background_reference_tasks.add(task)
        task.add_done_callback(self._background_reference_tasks.discard)

    def _verification_online(self, session_id: UUID) -> None:
        if session_id in self._verification_offline_sessions:
            self._verification_offline_sessions.discard(session_id)
            self.broker.publish(session_id, "pipeline.recovered", {
                "component": "asr_verification",
            })

    async def _translations_agree(self, session: LiveSession, live_text: str, verifier_text: str) -> bool:
        """Whether two Arabic readings of a caption translate to the same English.

        On 82 dev captions held for engine disagreement, those whose two
        translations agreed at chrF >= 65 translated as well as ordinary
        published captions (measured against the human transcript's
        translation); below ~60 real meaning errors appeared. Finding first
        made in a parallel session's offline translation-agreement test.
        Cloud MT only (a local Hy-MT check would hold the GPU), bounded to
        4 s; any failure keeps the caption held.
        """

        if not self._cloud_translation(session):
            return False
        router = getattr(self.translations, "cloud_router", None)
        try:
            provider = router.providers.get(self.translations._resolved_engine(session)) if router else None
        except Exception:
            provider = None
        if provider is None:
            return False

        def translate(text: str) -> str:
            return provider.translate(TranslationRequest(
                text=mark_vocatives(text), source_lang="ar", target_lang="en", privacy_mode=False,
            ))

        try:
            live, verified = await asyncio.wait_for(
                asyncio.gather(asyncio.to_thread(translate, live_text), asyncio.to_thread(translate, verifier_text)),
                timeout=4,
            )
        except Exception:
            return False
        if _english_negations(live) != _english_negations(verified):
            return False
        return _CHRF.sentence_score(verified, [live]).score >= TRANSLATION_AGREEMENT_MIN_CHRF

    def _cloud_translation(self, session: LiveSession) -> bool:
        resolve = getattr(self.translations, "_resolved_engine", None)
        try:
            return resolve is not None and resolve(session) != "local"
        except Exception:
            return False

    def _translation_fingerprint(self, text, candidates, locales):
        values = self._reference_translation_sources(text, candidates, locales)
        normalized = {locale: (source_key(value[0]), value[1]) for locale, value in values.items()}
        return hashlib.sha256(json.dumps(normalized, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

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
        initial = self.store.segment(segment_id)
        scheduled_generation = self._task_generations.get(
            asyncio.current_task(), initial.processing_generation
        )
        if initial.processing_generation != scheduled_generation:
            return initial
        session_id = initial.session_id
        if self.store.session(session_id).caption_delivery == "early":
            try:
                return await self._enrich_bundle(
                    segment_id, moderator_translations, requested_locales, announce_start,
                    approved_reference, preserve_publication,
                    expected_generation=scheduled_generation,
                )
            finally:
                task = self._early_translation_tasks.pop((segment_id, scheduled_generation), None)
                if task is not None:
                    await asyncio.gather(task, return_exceptions=True)
        async with self._bundle_locks[session_id]:
            current = self.store.segment(segment_id)
            if current.processing_generation != scheduled_generation:
                return current
            try:
                return await self._enrich_bundle(
                    segment_id,
                    moderator_translations=moderator_translations,
                    requested_locales=requested_locales,
                    announce_start=announce_start,
                    approved_reference=approved_reference,
                    preserve_publication=preserve_publication,
                    expected_generation=scheduled_generation,
                )
            finally:
                task = self._early_translation_tasks.pop((segment_id, scheduled_generation), None)
                if task is not None and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def _enrich_bundle(
        self,
        segment_id: UUID,
        moderator_translations: dict[TargetLocale, str] | None = None,
        requested_locales: list[TargetLocale] | None = None,
        announce_start: bool = True,
        approved_reference: LiveReference | None = None,
        preserve_publication: bool = False,
        expected_generation: int | None = None,
    ) -> LiveSegment:
        async with self._processing_locks[segment_id]:
            enrichment_started = time.perf_counter()
            segment = self.store.segment(segment_id)
            if expected_generation is not None and segment.processing_generation != expected_generation:
                return segment
            processing_generation = segment.processing_generation
            session = self.store.session(segment.session_id)
            if (
                processing_generation <= 1
                and moderator_translations is None
                and approved_reference is None
            ):
                # Restore misheard standard khutbah formulas before anything is
                # translated. Only ASR text on its first pass is touched; the
                # spoken ASR wording stays selectable as an alternative.
                repaired_text, formula_repairs = repair_formulas(
                    segment.arabic_text, normalize_arabic
                )
                if formula_repairs:
                    segment = self.store.update_segment(
                        segment.id,
                        expected_processing_generation=processing_generation,
                        arabic_text=repaired_text,
                        asr_candidates=[
                            *segment.asr_candidates,
                            AsrCandidate(
                                provider="asr:before-formula-repair",
                                text=segment.arabic_text,
                                selected=False,
                            ),
                        ],
                    )
            if (
                segment.bundle_status != "preparing"
                or segment.review_deadline_at is not None
            ):
                segment = self.store.update_segment(
                    segment.id,
                    expected_processing_generation=processing_generation,
                    bundle_status="preparing",
                    review_deadline_at=None,
                )
            # Context follows the actual speech order. A reviewer countdown on
            # the previous unit must not deprive the next translation of it.
            # shortcut: looks back 20 captions (~3 minutes), raise it if a
            # translation outage longer than that should keep its context.
            previous_segments = self.store.previous_segments(segment, 20)
            # Two captions of Arabic context: with ~9 s captions, one was often
            # too little for DeepL ("باب التضرع" became "the chapter on
            # supplication" instead of "the door to supplication").
            context_arabic = " ".join(
                item.arabic_text
                for item in [item for item in previous_segments if item.stage != "assembling"][-2:]
            )
            if len(context_arabic) > 400:
                context_arabic = context_arabic[-400:].split(" ", 1)[-1]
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
                    f"Previous Arabic: {context_arabic or prior.arabic_text}\n"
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
                    segment.stage_timings_ms.get("asr_unexplained_stable_gap_ms", 0)
                    >= 800,
                    segment.stage_timings_ms.get("asr_unexplained_gap_after_token"),
                )
            )
            done, _pending = await asyncio.wait(
                {reference_lookup_task},
                timeout=self.reference_live_budget_seconds,
            )
            current = self.store.segment(segment.id)
            if current.processing_generation != processing_generation:
                return current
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
                    processing_generation=processing_generation,
                    arabic_fingerprint=normalize_arabic(segment.arabic_text),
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
            early_translation_task = None
            early_snapshot_text, early_snapshot_references = segment.arabic_text, live_references
            # Verified sessions translate the live text speculatively while
            # Cohere checks it, without showing anything. When Cohere confirms
            # the words the translation is reused (fingerprint match) and the
            # caption skips a full MT round trip; otherwise it is discarded.
            speculative = (
                session.caption_delivery != "early" and session.asr_engine == "adaptive"
                # Cloud MT only: a local Hy-MT speculation would hold the GPU
                # lease the Cohere check needs.
                and self._cloud_translation(session)
            )
            if ((session.caption_delivery == "early" or speculative) and segment.source_status == "provisional"
                    and not moderator_translations and requested_locales is None):
                early_translation_task = asyncio.create_task(
                    self._translate_early_snapshot(
                        segment, session, live_references, previous, publish=not speculative,
                    )
                )
                self._early_translation_tasks[(segment.id, processing_generation)] = early_translation_task
            segment, refined = await self._maybe_adaptive_refine(
                segment,
                processing_generation=processing_generation,
                sacred_near_match=sacred_near_match,
                sacred_references=live_references,
                sacred_reference_scores={
                    (item.kind, item.reference): item.confidence
                    for item in live_references
                },
            )
            if refined:
                refreshed_reference_started = time.perf_counter()
                # The Arabic changed materially, so offsets and sacred scores
                # from the Nemotron candidate are no longer valid. Repeat only
                # the bounded candidate lookup for this exceptional path.
                try:
                    refreshed = await asyncio.wait_for(
                        run_in_threadpool(
                            self._detect_references_bounded,
                            segment.arabic_text,
                            segment.confidence
                            if segment.confidence is not None
                            else 0.8,
                            self.reference_live_budget_seconds * 0.9,
                            segment.stage_timings_ms.get(
                                "asr_unexplained_stable_gap_ms", 0
                            )
                            >= 800,
                            segment.stage_timings_ms.get(
                                "asr_unexplained_gap_after_token"
                            ),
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
                reference_latency_ms += int((time.perf_counter() - refreshed_reference_started) * 1000)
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

            if segment.source_status == "ready" and approved_reference is None:
                # Once exposed as source-ready, background/retry discovery is
                # metadata-only. It may style and cite the existing words but
                # can never silently replace them with canonical Arabic.
                corrected_arabic = segment.arabic_text
            else:
                corrected_arabic, live_references = self._apply_automatic_arabic(
                    segment.arabic_text, live_references
                )
            automatic_source_changed = corrected_arabic != segment.arabic_text
            source_became_ready = segment.source_status != "ready"
            if automatic_source_changed or source_became_ready:
                segment = self.store.update_segment(
                    segment.id,
                    expected_processing_generation=processing_generation,
                    arabic_text=corrected_arabic,
                    references=live_references,
                    text_runs=self._text_runs(corrected_arabic, live_references),
                    source_status="ready",
                    source_ready_at=datetime.now(timezone.utc),
                )
                if automatic_source_changed:
                    self.store.audit(
                        segment.session_id,
                        "reference.auto_applied",
                        "pipeline",
                        {
                            "segment_id": str(segment.id),
                            "references": [
                                item.reference
                                for item in live_references
                                if item.accepted
                            ],
                        },
                    )
                if source_became_ready:
                    # This is the single presentation commit for the source.
                    # Verification and automatic reference correction have
                    # both settled; translation may now proceed without ever
                    # clearing or independently rewriting the visible Arabic.
                    self.broker.publish(
                        segment.session_id,
                        "segment.source_ready",
                        {"segment": segment.model_dump(mode="json")},
                        segment_id=segment.id,
                        revision=segment.revision,
                    )
                elif automatic_source_changed:
                    # A source that was already ready can change only through
                    # a deliberate moderator/reference action.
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
            translation_input = translation_source
            sacred_replacements = {}
            # One reference decision, reused per language. Missing German
            # reviewed text must not block available reviewed English text.
            locale_sources = self._reference_translation_sources(
                translation_source, live_references, requested_for_engine
            )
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
                        expected_processing_generation=processing_generation,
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
                parameters = inspect.signature(translation_method).parameters
                if "locale_sources" in parameters:
                    translation_kwargs["locale_sources"] = locale_sources
                if "priority" in parameters:
                    translation_kwargs["priority"] = 1 if early_translation_task is not None and session.caption_delivery == "early" else 0
                snapshot = segment.model_copy(update={"references": live_references, "text_runs": self._text_runs(segment.arabic_text, live_references)})
                async def locale_ready(locale, text, provider, elapsed):
                    if session.caption_delivery == "early":
                        await self._output_locale_ready(snapshot, locale, text, provider, elapsed, status=self._output_status(snapshot))
                if "on_locale_ready" in parameters:
                    translation_kwargs["on_locale_ready"] = locale_ready
                if (
                    "fallback_translations"
                    in inspect.signature(translation_method).parameters
                ):
                    translation_kwargs["fallback_translations"] = retained_translations
                if (
                    "recovery_drafts"
                    in inspect.signature(translation_method).parameters
                ):
                    translation_kwargs["recovery_drafts"] = {
                        locale: segment.translation_drafts[locale]
                        for locale in requested_for_engine
                        if segment.translation_drafts.get(locale)
                    }
                if (
                    "recovery_warnings"
                    in inspect.signature(translation_method).parameters
                ):
                    translation_kwargs["recovery_warnings"] = {
                        locale: segment.translation_warnings[locale]
                        for locale in requested_for_engine
                        if segment.translation_warnings.get(locale)
                    }
                final_fingerprint = self._translation_fingerprint(segment.arabic_text, live_references, requested_for_engine)
                if (early_translation_task is not None and session.caption_delivery != "early"
                        and early_translation_task.done() is False
                        and self._translation_fingerprint(early_snapshot_text, early_snapshot_references, requested_for_engine) != final_fingerprint):
                    # Cohere changed the words: the speculative translation is
                    # stale, so free the MT slot instead of waiting for it.
                    early_translation_task.cancel()
                early_result = (await asyncio.gather(early_translation_task, return_exceptions=True))[0] if early_translation_task is not None else None
                reusable = isinstance(early_result, TranslationBatchResult) and early_result.source_fingerprint == final_fingerprint
                if early_translation_task is not None and session.caption_delivery != "early":
                    self._speculative_translation_stats["reused" if reusable else "discarded"] += 1
                if reusable:
                    translation_result = early_result
                    if isinstance(translation_result, TranslationBatchResult):
                        for locale, text in translation_result.translations.items():
                            await locale_ready(locale, text, translation_result.providers.get(locale, "local"), translation_result.latencies_ms.get(locale, 0))
                else:
                    translation_task = asyncio.create_task(translation_method(
                        translation_input, translation_session, previous, sacred_replacements, **translation_kwargs,
                    ))
                    result = await asyncio.gather(translation_task, return_exceptions=True)
                    translation_result = result[0]
                current = self.store.segment(segment.id)
                if current.processing_generation != processing_generation:
                    return current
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

            current_for_review = self.store.segment(segment.id)
            segment = segment.model_copy(update={"review_reasons": current_for_review.review_reasons})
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
                        or (
                            whole_utterance_reference.canonical_translations.get(locale)
                            if normalize_arabic(whole_utterance_reference.detected_text or "")
                            == normalize_arabic(whole_utterance_reference.canonical_arabic_text or "")
                            else None
                        )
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

            # End, or a new review delay, can arrive while the translation runs.
            session = self.store.session(session.id)
            if session.review_policy == "fast_safe_auto":
                # Nobody reviews in the default mode: a translation that failed
                # its check (even after another engine) is published, marked,
                # rather than left out.
                for locale in session.target_locales:
                    if not translations.get(locale) and translation_drafts.get(locale):
                        translations[locale] = translation_drafts[locale]
            has_all_translations = all(
                bool(translations.get(locale)) for locale in session.target_locales
            )
            session_is_ending = session.status in {"ending", "ended"}
            if session_is_ending and has_all_translations and not review_reasons:
                # Stop/End fences audience publication before the final audio
                # tail is enriched. Persist that completed tail as a held
                # caption instead of calling the publication path (which must
                # reject ending sessions) and misreporting a RuntimeError.
                review_reasons.append("session_ended_before_publication")
            ready_for_automatic_publication = (
                not preserve_publication
                and not session_is_ending
                and session.review_policy == "fast_safe_auto"
                and bool(translations)
                and not HOLD_REASONS.intersection(review_reasons)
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
                expected_processing_generation=processing_generation,
                ready_generation=processing_generation,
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
            if session.caption_delivery == "early":
                for locale, text in translations.items():
                    self.outputs.offer(updated, locale, text, status="reviewed" if translation_providers.get(locale) == "moderator" else self._output_status(updated),
                                       translation_runs=updated.translation_runs.get(locale))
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
                locale
                for locale in missing_translations
                if translation_drafts.get(locale)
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
        changes: dict[str, Any] = {
            "processing_generation": original.processing_generation + 1,
            "ready_generation": None,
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
            changes["source_status"] = "provisional"
            changes["source_ready_at"] = None
            # A normal correction supersedes the uncertain ASR wording and gets
            # a fresh automatic review window after re-enrichment.  Only the
            # reviewer's explicit Hold survives the edit.
            changes["review_reasons"] = ["moderator_hold"] if explicitly_held else []
            changes["references"] = []
            changes["text_runs"] = []
            changes["translation_runs"] = {}
            changes["asr_candidates"] = rebase_candidates(original.arabic_text, normalized_arabic or "", original.asr_candidates)
            changes["asr_uncertainty_reasons"] = []
            changes["verification_status"] = "confirmed"
            changes["verification_provider"] = "moderator"
            # Keep the last readable text while the new Arabic is translated.
            # ready_generation prevents stale wording from auto-publishing.
            changes["translation_errors"] = {}
            changes["translation_drafts"] = {}
            changes["translation_warnings"] = {}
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
                reason for reason in revised_reasons if reason != "moderator_editing"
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
                            dict.fromkeys([*revised_reasons, "moderator_hold"])
                        )
        async with self._publication_locks[original.session_id]:
            async with self._segment_locks[segment_id]:
                updated = self.store.update_segment(
                    segment_id,
                    expected_revision=expected_revision,
                    require_mutable_session=True,
                    **changes,
                )
                # A rejected revision must keep the existing publication deadline.
                self._cancel_auto_publish(segment_id)
                if not arabic_changed and original.ready_generation == original.processing_generation:
                    updated = self.store.update_segment(
                        updated.id,
                        require_mutable_session=True,
                        ready_generation=updated.processing_generation,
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
            {
                "segment": updated.model_dump(mode="json"),
                "origin": "moderator",
            },
            segment_id=updated.id,
            revision=updated.revision,
        )
        if arabic_changed or original.ready_generation != original.processing_generation:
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
        if not arabic_changed and original.ready_generation == original.processing_generation:
            for locale, text in updated.translations.items():
                self.outputs.offer(updated, locale, text, status="reviewed" if locale in changed_translations else self._output_status(updated),
                                   translation_runs=updated.translation_runs.get(locale), manual=updated.published)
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
        if session.status in {"ending", "ended"}:
            raise RuntimeError("Translations cannot be retried while the session ends")
        if (
            segment.stage in {"final", "translating"}
            or self._processing_locks[segment_id].locked()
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
            require_mutable_session=True,
            processing_generation=segment.processing_generation + 1,
            ready_generation=None,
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
            expected_revision=current.revision,
            expected_processing_generation=current.processing_generation,
            require_mutable_session=True,
            processing_generation=current.processing_generation + 1,
            ready_generation=None,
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
            pending = self.store.segments(session.id, published=False)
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
        if (
            start_char < 0
            or end_char <= start_char
            or end_char > len(segment.arabic_text)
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
                    "detected_text": segment.arabic_text[absolute_start:absolute_end],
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
                item.start_char
                if item.start_char is not None
                else len(segment.arabic_text),
                0 if item.kind == "quran" else 1,
                -item.confidence,
            ),
        )
        updated = self.store.update_segment(
            segment.id,
            expected_revision=expected_revision,
            require_mutable_session=True,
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
                require_mutable_session=True,
                processing_generation=segment.processing_generation + 1,
                ready_generation=None,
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
                require_mutable_session=True,
                processing_generation=segment.processing_generation + 1,
                ready_generation=None,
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
            require_mutable_session=True,
            processing_generation=segment.processing_generation + 1,
            ready_generation=segment.processing_generation + 1,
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

    _NEGATIONS = frozenset({"لا", "لم", "لن", "ليس", "ليست"})

    @staticmethod
    def _negation_word(word: str) -> bool:
        return word in LivePipeline._NEGATIONS or (
            word[:1] in {"و", "ف"} and word[1:] in LivePipeline._NEGATIONS
        )

    @staticmethod
    def _only_negation_differs(detected: str, canonical: str) -> bool:
        """A quoted verse that matches its source once negation words are set
        aside: the negation was misheard (لا يقوم for ليقوم, or a لا that is
        not there), so the source's wording is the fix rather than a reason
        to stop or mark the caption."""

        if not LivePipeline._negation_conflicts(detected, canonical):
            return False
        spoken = [normalize_arabic(word) for word in detected.split()]
        source = [normalize_arabic(word) for word in canonical.split()]
        negated = lambda words: any(LivePipeline._negation_word(word) for word in words)
        matcher = SequenceMatcher(None, spoken, source, autojunk=False)
        for tag, a1, a2, b1, b2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            heard, written = spoken[a1:a2], source[b1:b2]
            if negated(heard) == negated(written):
                # Not about negation: only a spelling-level variant of the
                # source's written form (وايتا / وإيتاء, القربى / القربىٰ).
                if heard and written and SequenceMatcher(None, "".join(heard), "".join(written)).ratio() >= 0.8:
                    continue
                return False
            plain = lambda words: "".join(word for word in words if not LivePipeline._negation_word(word))
            if plain(heard) == plain(written):
                continue
            if SequenceMatcher(None, "".join(heard), "".join(written)).ratio() >= 0.8:
                continue
            return False
        return True

    @staticmethod
    def _negation_conflicts(detected: str, canonical: str) -> bool:
        """Whether an otherwise matching quote flips a negation of its source."""

        def negated(words: list[str]) -> bool:
            return any(
                word in LivePipeline._NEGATIONS
                or (word[:1] in {"و", "ف"} and word[1:] in LivePipeline._NEGATIONS)
                for word in words
            )

        spoken = [normalize_arabic(word) for word in detected.split()]
        source = [normalize_arabic(word) for word in canonical.split()]
        if len(spoken) < 5 or not source:
            return False
        matcher = SequenceMatcher(None, spoken, source, autojunk=False)
        opcodes = matcher.get_opcodes()
        anchored = sum(a2 - a1 for tag, a1, a2, _b1, _b2 in opcodes if tag == "equal")
        if anchored < 5 or matcher.ratio() < 0.5:
            return False
        # Substitutions, and a negation word added or dropped on its own.
        # Inserted repeats of a phrase are not a flip.
        only_negation = lambda words: bool(words) and all(LivePipeline._negation_word(word) for word in words)
        return any(
            (tag == "replace" and negated(spoken[a1:a2]) != negated(source[b1:b2]))
            or (tag == "delete" and only_negation(spoken[a1:a2]))
            or (tag == "insert" and only_negation(source[b1:b2]))
            for tag, a1, a2, b1, b2 in opcodes
        )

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
        aligned = getattr(
            match, "canonical_gap_replacement_text", None
        ) or LivePipeline._canonical_replacement(detected, canonical)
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
            canonical_gap_recovery=bool(
                getattr(match, "canonical_gap_recovery", False)
            ),
            canonical_gap_token_count=int(
                getattr(match, "canonical_gap_token_count", 0) or 0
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
                    item.canonical_gap_recovery,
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
                        if canonical_tokens[index : index + len(replacement_tokens)]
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
                    extended_detected = text[primary.start_char : next_source.end()]
                    detected_tokens = normalize_arabic(extended_detected).split()
                    expected_tokens = normalize_arabic(extended_canonical).split()
                    if (
                        len(detected_tokens) == len(expected_tokens)
                        and detected_tokens[:-1] == expected_tokens[:-1]
                        and detected_tokens[-1] != expected_tokens[-1]
                    ):
                        excerpts = dict(primary.canonical_translation_replacements)
                        for (
                            locale,
                            translation,
                        ) in primary.canonical_translations.items():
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
                and (
                    item.canonical_gap_recovery
                    or SequenceMatcher(
                        None,
                        normalize_arabic(item.detected_text or ""),
                        normalize_arabic(item.canonical_replacement_text or ""),
                    ).ratio()
                    >= 0.96
                )
            ]
            exact_evidence = max(
                evidence_candidates,
                key=lambda item: (
                    item.confidence,
                    item.source_name.startswith("QuranLab Arabic PD"),
                    item.source_name.startswith("Open Hadith Data ODbL"),
                ),
                default=None,
            )
            cluster_verified = bool(
                primary.kind == "hadith"
                and len(group) >= 2
                and exact_evidence is not None
                and primary.confidence >= 0.94
                and len(detected.split()) >= 8
                and len(set(detected.split())) >= 6
            )
            reviewed_reference = primary.reference
            if cluster_verified and exact_evidence is not None:
                # Keep reviewed translations/provenance from the multilingual
                # cluster record, but take Arabic correction boundaries from
                # the exact numbered narration variant the speaker used.
                # Open Hadith numbers are internal snapshot sequences: within
                # the same collection the reviewed citation number wins.
                keep_reviewed_number = bool(
                    exact_evidence.source_name.startswith("Open Hadith Data ODbL")
                    and not primary.source_name.startswith("Open Hadith Data ODbL")
                    and exact_evidence.title.casefold().strip()
                    == primary.title.casefold().strip()
                )
                primary = primary.model_copy(
                    update={
                        "status": "verified",
                        "title": primary.title if keep_reviewed_number else exact_evidence.title,
                        "reference": (
                            primary.reference
                            if keep_reviewed_number
                            else exact_evidence.reference
                        ),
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
                            [reviewed_reference]
                            if reviewed_reference != primary.reference
                            else []
                        ),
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
                            primary.canonical_gap_recovery
                            and 1 <= primary.canonical_gap_token_count <= 4
                            and token_count >= 10
                            and distinct_count >= 6
                            and bool(primary.canonical_replacement_text)
                        )
                        or (
                            token_count >= 8
                            and distinct_count >= 6
                            and similarity >= 0.96
                            and bool(primary.canonical_translation_replacements)
                        )
                        or (
                            cluster_verified
                            and token_count >= 8
                            and distinct_count >= 6
                            and similarity >= 0.96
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
            if (
                not automatic
                and offset_exact
                and primary.status == "verified"
                and primary.confidence >= 0.90
                and bool(primary.canonical_replacement_text)
                and not primary.source_name.startswith("bundled_experimental")
                and LivePipeline._only_negation_differs(
                    primary.detected_text or "", primary.canonical_replacement_text or ""
                )
            ):
                # Misheard negation in a known quotation: show its source wording.
                automatic = display_verified = True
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
                0 if item.canonical_gap_recovery else 1,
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
        output = LivePipeline._drop_short_quran_quotations(output)
        return sorted(
            output,
            key=lambda item: (
                item.start_char if item.start_char is not None else len(text),
                0 if item.kind == "quran" else 1,
                -item.confidence,
            ),
        )[:12]

    @staticmethod
    def _drop_short_quran_quotations(items: list[LiveReference]) -> list[LiveReference]:
        """Cite the Quran only for a considerable quotation.

        Consecutive ayat of one surah form one quotation ("قطوفها دانية" is
        two words but continues into 69:24); a quotation needs at least
        ``MIN_QURAN_REFERENCE_TOKENS`` distinct words in all.
        """

        def ayah(item: LiveReference) -> tuple[int, int] | None:
            match = re.fullmatch(r"(\d+):(\d+)", item.reference or "")
            return (int(match.group(1)), int(match.group(2))) if match else None

        cited = sorted(
            (
                index
                for index, item in enumerate(items)
                if item.kind == "quran"
                and (item.accepted or item.display_verified)
                and ayah(item) is not None
            ),
            key=lambda index: ayah(items[index]),
        )
        runs: list[list[int]] = []
        for index in cited:
            surah, number = ayah(items[index])
            if runs:
                last_surah, last_number = ayah(items[runs[-1][-1]])
                if surah == last_surah and number - last_number in {0, 1}:
                    runs[-1].append(index)
                    continue
            runs.append([index])
        output = list(items)
        for run in runs:
            words = {
                word
                for index in run
                for word in normalize_arabic(items[index].detected_text or "").split()
            }
            if len(words) >= MIN_QURAN_REFERENCE_TOKENS:
                continue
            for index in run:
                output[index] = output[index].model_copy(
                    update={"accepted": False, "display_verified": False, "decision": "rejected"}
                )
        return output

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
            reason for reason in segment.review_reasons if reason in {"moderator_hold", "moderator_editing"}
        ]
        reasons.extend(segment.asr_uncertainty_reasons)
        if session.review_policy == "review_all":
            reasons.append("review_all")
        if segment.confidence is not None and segment.confidence < 0.65:
            reasons.append("low_asr_confidence")
        if any(
            not match.accepted  # an accepted quote already shows its source wording
            and LivePipeline._negation_conflicts(match.detected_text or "", match.canonical_replacement_text or "")
            for match in matches
        ):
            # A quoted hadith/ayah whose negation differs from the source
            # (ليقوم heard as لا يقوم) inverts its meaning for the audience.
            reasons.append("negation_differs_from_source")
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
    max_buffer_bytes = 120 * bytes_per_second

    @dataclass
    class Packet:
        seq: int
        pcm: bytearray
        start_sample: int
        gap_before_samples: int = 0
        dropped: bool = False

    @dataclass(frozen=True)
    class RecoveryWakeup:
        replay_through: int | None

    def __init__(
        self,
        session: LiveSession,
        pipeline: LivePipeline,
        broker: LiveEventBroker,
        factory: SpeechProviderFactory,
        *,
        capture_generation: int = 1,
        timeline_origin_seconds: float = 0.0,
    ) -> None:
        self.session = session
        self.pipeline = pipeline
        self.broker = broker
        self.factory = factory
        self.capture_generation = capture_generation
        self.connection_generation = 0
        self.timeline_origin_seconds = max(0.0, timeline_origin_seconds)
        self._engine_time_offset = self.timeline_origin_seconds
        self._timeline_cursor_sample = round(self.timeline_origin_seconds * 16_000)
        self._pending_gap_samples = 0
        self._nominal_packet_samples = 1_600
        self.coverage = self.pipeline.audio_coverage_ledger(
            self.session.id,
            origin_sample=self._timeline_cursor_sample,
        )
        self.engine = None
        self.ring: deque[LiveAudioStream.Packet] = deque()
        self._ring_bytes = 0
        self._queued_bytes = 0
        queue_seconds = max(
            120,
            int(os.getenv("AUDIO_INGEST_QUEUE_SECONDS", "90")),
        )
        self._queue: asyncio.Queue[
            LiveAudioStream.Packet | LiveAudioStream.RecoveryWakeup | None
        ] = asyncio.Queue(
            maxsize=queue_seconds * 10
        )
        self._worker: asyncio.Task | None = None
        self._processing_seq: int | None = None
        self._accepting = True
        self._retired = False
        self.last_seq: int | None = None
        self._reorder: dict[int, tuple[bytearray, int | None]] = {}
        self._packet_lock = asyncio.Lock()
        self._gap_task: asyncio.Task | None = None
        self.reorder_window_packets = 20
        self.reorder_wait_seconds = 0.25
        self._degraded_reasons: set[str] = set()
        self._overflow_reported = False
        self._last_capture_progress_at = 0.0
        self._accepted_bytes = 0
        self._committed_bytes = 0
        self._dropped_bytes = 0
        self._committed_seq: int | None = None
        self._recovery_requested = False
        self._recovery_wakeup_pending = False
        self._recovery_attempts = 0
        self._last_engine_restart_at = 0.0
        self._recovery_using_backup = False
        # The WhisperKit backup is not installed everywhere (never on the PC);
        # after it fails once, keep recovering Nemotron instead of looping on it.
        self._backup_unavailable = False
        self._sidecar_restart_task: asyncio.Task | None = None
        self._primary_probe_task: asyncio.Task | None = None
        # Liveness of the decoder, watched by ``_watch_engine``.
        self._engine_activity_at = time.monotonic()
        self._last_packet_at = 0.0
        self._speech_open = False
        self._handoff_open = False
        self._last_stall_recovery_at = 0.0
        self._engine_watchdog: asyncio.Task | None = None
        self._primary_retry_after = 0.0
        self._prefer_primary_once = False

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
            "capture_generation": self.capture_generation,
            "timeline_end_seconds": self.timeline_end_seconds,
            **self.coverage.summary().as_dict(),
        }

    @property
    def timeline_end_seconds(self) -> float:
        return self._timeline_cursor_sample / 16_000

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
            on_handoff_state=self._handoff_state,
            on_capture_progress=self._capture_progress,
            on_audio_gap_interval=self._audio_gap_interval,
        )
        self.engine = await self.factory.create(self.session, callbacks)
        self._worker = asyncio.create_task(self._run())
        self._engine_watchdog = asyncio.create_task(self._watch_engine())
        if self._recovery_requested:
            self._wake_recovery_worker()

    def _engine_alive(self) -> None:
        self._engine_activity_at = time.monotonic()

    async def _watch_engine(self) -> None:
        """Restart a decoder that is mid-sentence but has gone silent."""
        while True:
            await asyncio.sleep(2.0)
            if self._retired or not self._accepting or self.engine is None or self._recovery_requested:
                continue
            now = time.monotonic()
            if not (self._speech_open or self._handoff_open):
                continue  # a real pause: the decoder has nothing to report
            if now - self._last_packet_at > 3.0 or now - self._engine_activity_at < ENGINE_STALL_SECONDS:
                continue
            repeated = now - self._last_stall_recovery_at < 90.0
            self._last_stall_recovery_at = now
            self._engine_activity_at = now
            self._speech_open = self._handoff_open = False
            self._recovery_attempts = max(2, self._recovery_attempts)
            await self._degraded("speech_engine:stalled")
            if repeated:
                # A fresh stream stalled again: the sidecar itself is wedged.
                self._recovery_attempts = max(3, self._recovery_attempts)
                self._restart_wedged_sidecar_if_needed()
        # Starting a new stream is an authoritative readiness boundary. Emit
        # recovery even after an edge-process restart so replayed transient
        # failures cannot remain visible after the local engine is healthy.
        await self._recovered("local_asr", force=True)
        if getattr(self.engine, "final_client", None) is not None:
            await self._recovered(
                getattr(self.engine, "finalizer_component", "cohere_finalizer"),
                force=True,
            )

    async def push(
        self,
        seq: int,
        pcm: bytes,
        *,
        packet_start_sample: int | None = None,
    ) -> int:
        """Accept a sequenced packet and return the cumulative accepted seq."""
        if not self._accepting:
            raise RuntimeError("Capture has been replaced or stopped")
        self._last_packet_at = time.monotonic()
        async with self._packet_lock:
            if self.last_seq is not None and seq <= self.last_seq:
                # Reconnect replay can contain packets already accepted after
                # the browser's last ACK. They are acknowledgable duplicates,
                # not gaps and must never reach ASR twice.
                return self.last_seq
            expected = seq if self.last_seq is None else self.last_seq + 1
            if seq > expected:
                self._reorder.setdefault(
                    seq,
                    (bytearray(pcm), packet_start_sample),
                )
                if seq - expected > self.reorder_window_packets:
                    self._commit_real_gap_locked(expected)
                elif self._gap_task is None or self._gap_task.done():
                    self._gap_task = asyncio.create_task(
                        self._resolve_reorder_gap(expected)
                    )
                return self.last_seq if self.last_seq is not None else -1
            self._accept_packet_locked(
                seq,
                pcm,
                packet_start_sample=packet_start_sample,
            )
            self._drain_reorder_locked()
            return self.last_seq if self.last_seq is not None else -1

    def _accept_packet_locked(
        self,
        seq: int,
        pcm: bytes | bytearray,
        *,
        packet_start_sample: int | None = None,
    ) -> None:
        self.last_seq = seq
        packet_samples = len(pcm) // 2
        self._nominal_packet_samples = max(1, packet_samples)
        sequential_start = self._timeline_cursor_sample
        pending_gap_samples = self._pending_gap_samples
        minimum_start = sequential_start + pending_gap_samples
        claimed_start = packet_start_sample
        if claimed_start is not None:
            # A versioned browser timestamp is a session-audio sample offset.
            # Ignore a stale or implausibly distant value rather than allowing
            # a reconnect to move the server clock backwards or exhaust RAM.
            if (
                claimed_start < sequential_start - self._nominal_packet_samples
                or claimed_start > sequential_start + 30 * 16_000
            ):
                claimed_start = None
        actual_start = max(
            minimum_start,
            claimed_start if claimed_start is not None else minimum_start,
        )
        gap_before_samples = max(0, actual_start - sequential_start)
        if gap_before_samples:
            self.coverage.gap(sequential_start, actual_start)
            self.pipeline.mark_audio_gap(self.session.id)
            # A sequence gap is already reported by `_commit_real_gap_locked`.
            # A capture-clock discontinuity can occur while sequence numbers
            # remain contiguous, however, and must never be silent.
            timestamp_gap_samples = max(0, actual_start - minimum_start)
            if timestamp_gap_samples:
                event = self.broker.publish(
                    self.session.id,
                    "audio.gap",
                    {
                        "reason": "capture_clock_discontinuity",
                        "start_seconds": minimum_start / 16_000,
                        "end_seconds": actual_start / 16_000,
                        "missing_samples": timestamp_gap_samples,
                    },
                    audience_visible=True,
                )
                asyncio.create_task(
                    self.pipeline.relay.publish(event.model_dump(mode="json"))
                )
        packet = self.Packet(
            seq=seq,
            pcm=bytearray(pcm),
            start_sample=actual_start,
            gap_before_samples=gap_before_samples,
        )
        self._pending_gap_samples = 0
        self._timeline_cursor_sample = actual_start + packet_samples
        self._accepted_bytes += len(packet.pcm)
        self.coverage.accept(packet.start_sample, self._timeline_cursor_sample)
        retained_pcm = (
            bytes(gap_before_samples * 2) + bytes(packet.pcm)
            if gap_before_samples
            else bytes(packet.pcm)
        )
        self.pipeline.retain_stream_audio(
            self.session.id,
            self.capture_generation,
            retained_pcm,
            origin_seconds=(packet.start_sample - gap_before_samples) / 16_000,
        )
        capture = getattr(self.pipeline, "voice_capture", None)
        if capture is not None:
            capture.feed(self.session.id, bytes(packet.pcm))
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
                self.coverage.gap(
                    dropped_packet.start_sample,
                    dropped_packet.start_sample + dropped_bytes // 2,
                )
                self._report_overflow(
                    dropped_bytes,
                    start_sample=dropped_packet.start_sample,
                    end_sample=dropped_packet.start_sample + dropped_bytes // 2,
                )
            self._erase(dropped_packet.pcm)
        try:
            self._queue.put_nowait(packet)
        except asyncio.QueueFull:
            packet.dropped = True
            self._queued_bytes = max(0, self._queued_bytes - len(packet.pcm))
            if self.ring and self.ring[-1] is packet:
                self.ring.pop()
            self._ring_bytes = max(0, self._ring_bytes - len(packet.pcm))
            self.coverage.gap(
                packet.start_sample,
                packet.start_sample + len(packet.pcm) // 2,
            )
            self._erase(packet.pcm)
            self._report_overflow(
                len(pcm),
                start_sample=packet.start_sample,
                end_sample=packet.start_sample + len(pcm) // 2,
            )

    def _drain_reorder_locked(self) -> None:
        while self.last_seq is not None and self.last_seq + 1 in self._reorder:
            seq = self.last_seq + 1
            pcm, packet_start_sample = self._reorder.pop(seq)
            self._accept_packet_locked(
                seq,
                pcm,
                packet_start_sample=packet_start_sample,
            )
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
        missing_packets = max(0, received - expected)
        missing_samples = missing_packets * self._nominal_packet_samples
        gap_start_sample = self._timeline_cursor_sample
        gap_end_sample = gap_start_sample + missing_samples
        self._pending_gap_samples = max(
            self._pending_gap_samples,
            missing_samples,
        )
        event = self.broker.publish(
            self.session.id,
            "audio.gap",
            {
                "reason": "capture_sequence_gap",
                "expected_seq": expected,
                "received_seq": received,
                "start_seconds": gap_start_sample / 16_000,
                "end_seconds": gap_end_sample / 16_000,
                "missing_samples": missing_samples,
            },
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
        if self._primary_probe_task is not None:
            self._primary_probe_task.cancel()
            await asyncio.gather(self._primary_probe_task, return_exceptions=True)
            self._primary_probe_task = None
        if self._engine_watchdog is not None:
            self._engine_watchdog.cancel()
            self._engine_watchdog = None
        # Pause may arrive while final browser packets are waiting behind one
        # missing sequence. Account that exact gap and enqueue every retained
        # tail packet before draining; erasing the reorder map here used to cut
        # the final word even though the browser had delivered its PCM.
        async with self._packet_lock:
            while self._reorder:
                expected = (
                    self.last_seq + 1
                    if self.last_seq is not None
                    else min(self._reorder)
                )
                if expected in self._reorder:
                    self._drain_reorder_locked()
                else:
                    self._commit_real_gap_locked(expected)
        if drain and self._worker is not None:
            # A reconnect can deliver a locally buffered burst immediately
            # before Pause. Give the streaming decoder time proportional to
            # that owned queue instead of cancelling everything after a fixed
            # eight seconds and silently cutting the recovered audio.
            drain_timeout = max(
                8.0,
                min(180.0, self.buffered_seconds * 1.4 + 8.0),
            )
            try:
                await asyncio.wait_for(self._queue.join(), timeout=drain_timeout)
            except TimeoutError:
                await self._degraded("speech_engine:drain_timeout")
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
            self._worker = None
        if self.engine is not None:
            await self.engine.close()
            self.engine = None
        # A VAD endpoint leaves idle packets in the replay ring. Only
        # submitted digital silence is safe to account without a decode.
        for packet in reversed(self.ring):
            if (self._committed_seq is None or packet.seq > self._committed_seq
                    or packet.dropped or not packet.pcm or any(packet.pcm)):
                break
            self.coverage.finalize(packet.start_sample, packet.start_sample + len(packet.pcm) // 2)
        for start_sample, end_sample in self.coverage.unresolved_ranges():
            await self._record_audio_gap_interval(
                "session_close_unowned_interval",
                (end_sample - start_sample) * 2,
                start_sample / 16_000,
                end_sample / 16_000,
            )
        self._clear_ring()
        self.pipeline.release_stream_audio(
            self.session.id,
            self.capture_generation,
        )

    def retire(self) -> None:
        """Fence a taken-over stream's live callbacks while its final drains."""

        self._retired = True
        self._accepting = False

    async def request_acoustic_checkpoint(self) -> None:
        if self._retired or self.engine is None:
            return
        checkpoint = getattr(self.engine, "request_checkpoint", None)
        if checkpoint is not None:
            await checkpoint()

    def request_recovery(self) -> None:
        # The worker owns engine replacement. Never race a concurrent push or
        # throw away browser packets by replacing the engine from an API task.
        self._recovery_requested = True
        self._recovery_attempts = max(2, self._recovery_attempts)
        self._wake_recovery_worker()

    def _wake_recovery_worker(self) -> None:
        """Wake an idle stream worker without waiting for the next word."""

        if (
            self._recovery_wakeup_pending
            or not self._accepting
            or self._worker is None
            or self._worker.done()
            or not self._queue.empty()
        ):
            return
        try:
            # Snapshot the replay boundary. Audio accepted after this marker
            # remains behind it in the queue and must be pushed only once.
            self._queue.put_nowait(self.RecoveryWakeup(self.last_seq))
            self._recovery_wakeup_pending = True
        except asyncio.QueueFull:
            # A real audio packet will observe `_recovery_requested`.
            pass

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            if isinstance(item, self.RecoveryWakeup):
                self._recovery_wakeup_pending = False
                try:
                    if self._recovery_requested or self.engine is None:
                        recovered = await self._restart_and_replay(
                            replay_through=item.replay_through,
                            exact_replay_boundary=True,
                        )
                        if not recovered:
                            await asyncio.sleep(
                                min(3.0, 0.5 * self._recovery_attempts)
                            )
                finally:
                    self._queue.task_done()
                continue
            packet = item
            try:
                if packet.dropped:
                    continue
                self._processing_seq = packet.seq
                self._queued_bytes = max(0, self._queued_bytes - len(packet.pcm))
                if self._recovery_requested or self.engine is None:
                    if not await self._restart_and_replay():
                        await asyncio.sleep(min(3.0, 0.5 * self._recovery_attempts))
                    continue  # replay already includes this retained packet
                engine_pcm = (
                    bytes(packet.gap_before_samples * 2) + bytes(packet.pcm)
                    if packet.gap_before_samples
                    else bytes(packet.pcm)
                )
                await asyncio.wait_for(
                    self.engine.push(engine_pcm, packet.seq),
                    timeout=ENGINE_PUSH_TIMEOUT_SECONDS,
                )
                self.coverage.submit(
                    packet.start_sample,
                    packet.start_sample + len(packet.pcm) // 2,
                )
                self._record_committed(packet.seq, len(packet.pcm))
                self._schedule_primary_probe_if_needed()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._degraded(f"speech_engine:{type(exc).__name__}")
                self._restart_wedged_sidecar_if_needed()
                if not await self._restart_and_replay():
                    await asyncio.sleep(min(3.0, 0.5 * self._recovery_attempts))
            finally:
                self._processing_seq = None
                self._queue.task_done()

    async def _restart_and_replay(
        self,
        *,
        replay_through: int | None = None,
        exact_replay_boundary: bool = False,
    ) -> bool:
        if replay_through is None and not exact_replay_boundary:
            replay_through = (
                self._processing_seq
                if self._processing_seq is not None
                else self.last_seq
            )
        # Consume the request that led here before constructing the new
        # engine. If its own startup reports a fatal condition, that callback
        # sets a fresh request which must survive this recovery attempt.
        self._recovery_requested = False
        self._recovery_attempts += 1
        previous = self.engine
        self.engine = None
        if previous is not None:
            try:
                abort = getattr(previous, "abort_for_replay", previous.close)
                # A wedged engine may never finish closing; replace it anyway.
                await asyncio.wait_for(abort(), timeout=5.0)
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
                on_handoff_state=self._handoff_state,
                on_capture_progress=self._capture_progress,
                on_audio_gap_interval=self._audio_gap_interval,
            )
            # Repeated Nemotron recovery failures must not strand a live
            # venue. The installed local recovery adapter can carry capture
            # while Cohere continues verifying the audio checkpoints.
            primary_retry = self._prefer_primary_once
            self._prefer_primary_once = False
            use_backup = (
                False
                if primary_retry or self._backup_unavailable
                else self._recovery_using_backup or self._recovery_attempts >= 3
            )
            # A Cohere-assisted backup keeps its Cohere finalizer; only the
            # live decoder moves from Nemotron to WhisperKit.
            cohere_whisperkit_backup = bool(
                use_backup and self.session.asr_engine == "cohere_arabic"
            )
            recovery_session = (
                self.session.model_copy(update={"asr_engine": "whisperkit"})
                if use_backup and not cohere_whisperkit_backup
                else self.session
            )
            replacement = await self.factory.create(
                recovery_session,
                callbacks,
                **({"prefer_whisperkit": True} if cohere_whisperkit_backup else {}),
            )
            self.engine = replacement
            retained = [
                (
                    packet.seq,
                    bytes(packet.pcm),
                    packet.start_sample,
                    packet.gap_before_samples,
                )
                for packet in self.ring
                if not packet.dropped
                and packet.pcm
                and replay_through is not None
                and packet.seq <= replay_through
            ]
            if retained:
                self._engine_time_offset = (
                    retained[0][2] - retained[0][3]
                ) / 16_000
                # A cancelled checkpoint may already have consumed the
                # continuous verification copy. Rebuild that copy from the
                # same retained packet interval, with its absolute origin.
                self.pipeline.release_stream_audio(self.session.id, self.capture_generation)
                for key in list(self.pipeline._pending_final_audio):
                    if key[0] == self.session.id:
                        self.pipeline.release_final_audio(*key)
                for accepted in self.ring:
                    if accepted.dropped or not accepted.pcm:
                        continue
                    replay_audio = (
                        bytes(accepted.gap_before_samples * 2)
                        + bytes(accepted.pcm)
                        if accepted.gap_before_samples
                        else bytes(accepted.pcm)
                    )
                    self.pipeline.retain_stream_audio(
                        self.session.id,
                        self.capture_generation,
                        replay_audio,
                        origin_seconds=(
                            accepted.start_sample - accepted.gap_before_samples
                        )
                        / 16_000,
                    )
                draft = self.pipeline.store.live_draft(self.session.id)
                if draft is not None:
                    # Keep completed words; live hypotheses from the aborted
                    # decoder are replaced by replay, not appended alongside it.
                    self.pipeline.store.save_live_draft(draft.model_copy(update={
                        "active_utterances": {}, "active_revisions": {}, "committed_prefixes": {},
                    }), expected_revision=draft.revision)
            else:
                self._engine_time_offset = self.timeline_end_seconds
            for seq, pcm, start_sample, gap_before_samples in retained:
                replay_pcm = (
                    bytes(gap_before_samples * 2) + pcm
                    if gap_before_samples
                    else pcm
                )
                await replacement.push(replay_pcm, seq)
                self.coverage.submit(
                    start_sample,
                    start_sample + len(pcm) // 2,
                )
                self._record_committed(seq, len(pcm))
            await self._recovered("speech_engine")
            await self._recovered("local_asr", force=True)
            await self._recovered("local_asr_stream", force=True)
            if use_backup:
                self._recovery_using_backup = True
                self._primary_retry_after = time.monotonic() + 45.0
                self.broker.publish(self.session.id, "pipeline.recovered", {
                    "component": "speech_engine", "message": "Local backup transcription active",
                }, audience_visible=True)
            else:
                returned_from_backup = self._recovery_using_backup
                self._recovery_using_backup = False
                if returned_from_backup:
                    self.broker.publish(
                        self.session.id,
                        "pipeline.recovered",
                        {
                            "component": "speech_engine",
                            "message": "Fast transcription restored",
                        },
                        audience_visible=True,
                    )
            # Starting a replacement is not evidence that it can process
            # speech. Keep the consecutive failure count until the decoder
            # has made sustained progress, or the same broken primary loops
            # forever without ever reaching its backup.
            self._last_engine_restart_at = time.monotonic()
            return True
        except Exception as exc:
            self.engine = None
            if use_backup:
                self._backup_unavailable = True
                self._recovery_using_backup = False
            await self._degraded(f"speech_engine:restart:{type(exc).__name__}")
            self._restart_wedged_sidecar_if_needed()
            return False

    def _restart_wedged_sidecar_if_needed(self) -> None:
        """Restart the Nemotron process after repeated failed recoveries.

        Recovering the stream cannot help when the sidecar itself is wedged
        (both decoders stuck): every new stream times out. The restart runs in
        the background; audio keeps being retained (120 s ring) and replayed
        once the sidecar answers again.
        """
        client = getattr(self.factory, "nemotron_client", None)
        if (
            self._recovery_attempts < 3
            or self._retired
            or client is None
            or not hasattr(client, "restart_sidecar")
            or (self._sidecar_restart_task is not None and not self._sidecar_restart_task.done())
        ):
            return

        async def restart() -> None:
            await self._degraded("speech_engine:restarting_nemotron")
            if await client.restart_sidecar():
                self._recovery_attempts = 0
                self._recovery_requested = True
                self._wake_recovery_worker()

        self._sidecar_restart_task = asyncio.create_task(restart())

    def _schedule_primary_probe_if_needed(self) -> None:
        """Probe Nemotron after a stable backup interval without blocking audio."""

        if (
            not self._recovery_using_backup
            or self._retired
            or time.monotonic() < self._primary_retry_after
            or (
                self._primary_probe_task is not None
                and not self._primary_probe_task.done()
            )
        ):
            return

        async def probe() -> None:
            try:
                status = await self.factory.nemotron_client.status()
                if (
                    status.get("available")
                    and not self._retired
                    and self._recovery_using_backup
                ):
                    # The worker performs the actual cutover at the next packet,
                    # preserving the same replay and generation fences as every
                    # other engine replacement.
                    self._prefer_primary_once = True
                    self._recovery_requested = True
                else:
                    self._primary_retry_after = time.monotonic() + 45.0
            except Exception:
                self._primary_retry_after = time.monotonic() + 45.0
            finally:
                self._primary_probe_task = None

        self._primary_probe_task = asyncio.create_task(probe())

    def _record_committed(self, seq: int, byte_count: int) -> None:
        """Account each accepted packet once, including successful replay."""
        if self._committed_seq is not None and seq <= self._committed_seq:
            return
        self._committed_bytes += byte_count
        self._committed_seq = seq

    def _report_overflow(
        self,
        dropped_bytes: int,
        *,
        start_sample: int,
        end_sample: int,
    ) -> None:
        self._dropped_bytes += max(0, dropped_bytes)
        self.pipeline.mark_audio_gap(self.session.id)
        self._overflow_reported = True
        event = self.broker.publish(
            self.session.id,
            "audio.gap",
            {
                "reason": "edge_buffer_overflow",
                "dropped_bytes": dropped_bytes,
                "start_seconds": start_sample / 16_000,
                "end_seconds": end_sample / 16_000,
                "missing_samples": max(0, end_sample - start_sample),
            },
            audience_visible=True,
        )
        asyncio.create_task(self.pipeline.relay.publish(event.model_dump(mode="json")))

    @staticmethod
    def _erase(value: bytearray) -> None:
        value[:] = bytes(len(value))
        value.clear()

    def _clear_ring(self, through_seq: int | None = None) -> None:
        while self.ring and (through_seq is None or self.ring[0].seq <= through_seq):
            packet = self.ring.popleft()
            self._ring_bytes -= len(packet.pcm)
            self._erase(packet.pcm)
        self._ring_bytes = max(0, self._ring_bytes)

    async def _hypothesis(self, hypothesis: EngineHypothesis) -> None:
        self._engine_alive()
        if self._retired and not hypothesis.final:
            return
        # Provider clients already reject known silence/noise annotations, but
        # keep this delivery-boundary guard so no future adapter can publish a
        # model control token as spoken Arabic.
        hypothesis = self._map_hypothesis_timeline(hypothesis)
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
            self.pipeline.release_final_audio(
                self.session.id,
                hypothesis.utterance_id,
            )
            return
        if hypothesis.final:
            interval_start = max(
                self.coverage.origin_sample,
                round(hypothesis.start_seconds * 16_000),
            )
            interval_end = min(
                self.coverage.timeline_end_sample,
                round(hypothesis.end_seconds * 16_000),
            )
            accepted_coverage = self.coverage.coverage_ratio(
                interval_start,
                interval_end,
            )
            existing_coverage = hypothesis.audio_coverage_ratio
            hypothesis.audio_coverage_ratio = (
                min(existing_coverage, accepted_coverage)
                if existing_coverage is not None
                else accepted_coverage
            )
            if accepted_coverage < 0.98:
                hypothesis.uncertainty_reasons = list(
                    dict.fromkeys(
                        [*hypothesis.uncertainty_reasons, "asr_audio_gap"]
                    )
                )
            hypothesis = await self.pipeline.verify_acoustic_checkpoint(self.session.id, hypothesis)
            if hypothesis.checkpoint_verification not in {None, "timed_out"}:
                # Verified checkpoint text now owns this interval. Keep audio
                # only for timed-out checkpoints, which get one semantic retry.
                self.pipeline.release_final_audio(
                    self.session.id,
                    hypothesis.utterance_id,
                )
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
        await self.pipeline.retain_final_audio(
            self.session.id,
            self._map_hypothesis_timeline(hypothesis),
            pcm,
        )

    def _map_hypothesis_timeline(
        self,
        hypothesis: EngineHypothesis,
    ) -> EngineHypothesis:
        if hypothesis.capture_generation == self.capture_generation:
            return hypothesis
        offset = self._engine_time_offset
        return hypothesis.model_copy(
            update={
                "capture_generation": self.capture_generation,
                "start_seconds": max(0.0, hypothesis.start_seconds + offset),
                "end_seconds": max(0.0, hypothesis.end_seconds + offset),
                "stable_tokens": [
                    token.model_copy(
                        update={
                            "start_seconds": max(0.0, token.start_seconds + offset),
                            "end_seconds": max(0.0, token.end_seconds + offset),
                        }
                    )
                    for token in hypothesis.stable_tokens
                ],
            }
        )

    async def _speech_started(self, started_at: float) -> None:
        self._speech_open = True
        self._engine_alive()
        if self._retired:
            return
        await self.pipeline.speech_started(
            self.session.id,
            started_at + self._engine_time_offset,
        )

    async def _speech_ended(
        self,
        ended_at: float,
        reason: str,
    ) -> None:
        self._speech_open = False
        self._engine_alive()
        if self._retired:
            return
        await self.pipeline.speech_ended(
            self.session.id,
            ended_at + self._engine_time_offset,
            reason,
        )

    async def _pause_candidate(
        self,
        start_seconds: float,
        end_seconds: float,
    ) -> None:
        if self._retired:
            return
        await self.pipeline.pause_candidate(
            self.session.id,
            start_seconds + self._engine_time_offset,
            end_seconds + self._engine_time_offset,
        )

    async def _handoff_state(self, pending: bool) -> None:
        self._handoff_open = pending
        self._engine_alive()
        if self._retired:
            return
        await self.pipeline.acoustic_handoff_state(self.session.id, pending)

    async def _capture_progress(
        self,
        audio_milliseconds: int,
        handoff_pending: bool,
    ) -> None:
        self._handoff_open = handoff_pending
        self._engine_alive()
        if self._retired:
            return
        now = time.monotonic()
        if now - self._last_capture_progress_at < 0.75:
            return
        self._last_capture_progress_at = now
        if (
            self._recovery_attempts
            and self._last_engine_restart_at
            and now - self._last_engine_restart_at >= 15.0
            and audio_milliseconds >= 2_000
        ):
            self._recovery_attempts = 0
        self.broker.publish(
            self.session.id,
            "asr.progress",
            {
                "audio_milliseconds": audio_milliseconds,
                "status": (
                    "resolving_boundary" if handoff_pending else "receiving_audio"
                ),
                "coverage": self.coverage.summary().as_dict(),
            },
        )

    async def _audio_finalized(self, through_seq: int | None) -> None:
        self._engine_alive()
        for packet in self.ring:
            if through_seq is not None and packet.seq > through_seq:
                break
            self.coverage.finalize(
                packet.start_sample,
                packet.start_sample + len(packet.pcm) // 2,
            )
        self._clear_ring(through_seq)
        self._overflow_reported = False

    async def _audio_gap(self, reason: str, dropped_bytes: int) -> None:
        if self._retired:
            return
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

    async def _audio_gap_interval(
        self,
        reason: str,
        dropped_bytes: int,
        start_seconds: float,
        end_seconds: float,
    ) -> None:
        if self._retired:
            return
        # Provider clocks restart at zero whenever the decoder is replaced.
        # Map them onto the capture timeline just like hypotheses, speech
        # boundaries, and pause candidates. Without this offset, an overflow
        # after reconnect could account an old interval while leaving the real
        # resumed samples unowned.
        timeline_start = max(0.0, start_seconds + self._engine_time_offset)
        timeline_end = max(timeline_start, end_seconds + self._engine_time_offset)
        await self._record_audio_gap_interval(
            reason,
            dropped_bytes,
            timeline_start,
            timeline_end,
        )

    async def _record_audio_gap_interval(
        self,
        reason: str,
        dropped_bytes: int,
        timeline_start: float,
        timeline_end: float,
    ) -> None:
        """Record an interval whose timestamps are already session-absolute."""

        self.pipeline.mark_audio_gap(self.session.id)
        start_sample = round(timeline_start * 16_000)
        end_sample = max(start_sample, round(timeline_end * 16_000))
        self.coverage.gap(start_sample, end_sample)
        event = self.broker.publish(
            self.session.id,
            "audio.gap",
            {
                "reason": reason,
                "dropped_bytes": dropped_bytes,
                "start_seconds": timeline_start,
                "end_seconds": timeline_end,
                "missing_samples": end_sample - start_sample,
            },
            audience_visible=True,
        )
        asyncio.create_task(
            self.pipeline.relay.publish(event.model_dump(mode="json"))
        )

    async def _degraded(self, reason: str) -> None:
        if self._retired:
            return
        # Errors raised inside the provider's ordered final worker do not
        # escape ``engine.push``. Treat failures that invalidate stream
        # ownership as recovery requests so the next already-buffered packet
        # replaces the decoder and replays retained PCM automatically.
        fatal_asr_failure = (
            reason.startswith("asr_final:")
            or reason.startswith("asr_final_queue:drain_timeout")
            or (
                reason.startswith("local_asr_stream:")
                and reason != "local_asr_stream:stalled_recovering"
            )
            or reason.startswith("local_asr_empty_final:")
            or reason.startswith("local_asr_overlap_only_final:unresolved")
            or reason.startswith("speech_engine:")
        )
        if fatal_asr_failure:
            if reason.startswith("local_asr_stream:WhisperKitLagging"):
                # WhisperKit is only the Cohere-assisted backup decoder. If it
                # falls behind, restarting it only repeats the backlog; go
                # straight back to the primary (Nemotron when available)
                # while Cohere remains the finalizer.
                self._prefer_primary_once = True
            self._recovery_requested = True
            self._wake_recovery_worker()
        public_reason = (
            "local_asr_stream:falling_behind"
            if reason.startswith("local_asr_stream:WhisperKitLagging")
            else reason
        )
        if public_reason not in self._degraded_reasons:
            self._degraded_reasons.add(public_reason)
            event = self.broker.publish(
                self.session.id,
                "pipeline.degraded",
                {
                    "reason": public_reason,
                    "message": (
                        "Fast local decoder is catching up; retained audio is being replayed"
                        if public_reason == "local_asr_stream:falling_behind"
                        else public_reason
                    ),
                    "component": public_reason.split(":", 1)[0],
                    "active_reasons": sorted(self._degraded_reasons),
                },
                audience_visible=True,
            )
            asyncio.create_task(
                self.pipeline.relay.publish(event.model_dump(mode="json"))
            )

    async def _recovered(self, component: str, *, force: bool = False) -> None:
        if self._retired:
            return
        resolved = {
            reason
            for reason in self._degraded_reasons
            if reason == component or reason.startswith(f"{component}:")
        }
        if resolved:
            self._degraded_reasons.difference_update(resolved)
        if component == "speech_engine":
            # A replaced decoder resolves the internal failure names which
            # caused replacement as well as the public umbrella component.
            recovered_prefixes = (
                "asr_final:",
                "asr_final_queue:",
                "local_asr_stream:",
                "local_asr_empty_final:",
                "local_asr_overlap_only_final:",
            )
            recovered_internal = {
                reason
                for reason in self._degraded_reasons
                if reason.startswith(recovered_prefixes)
            }
            resolved.update(recovered_internal)
            self._degraded_reasons.difference_update(recovered_internal)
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
    connection_generation: int
    expiry_task: asyncio.Task | None = None


class LiveRuntime:
    def __init__(self) -> None:
        self.store = LiveStore()
        self.broker = LiveEventBroker(self.store)
        self.nemotron_asr = LocalNemotronClient()
        self.local_asr = LocalWhisperKitClient()
        self.cohere_asr = CohereArabicClient()
        self.speechmatics_asr = SpeechmaticsBatchClient()
        self.tts = LocalTtsClient()
        self.speech = SpeechOutputs(self, self.tts)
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
            speechmatics_client=self.speechmatics_asr,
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
        self.pipeline.acoustic_checkpoint_request = self.request_acoustic_checkpoint
        # Learn the speaker's voice from the live audio (consent set in setup).
        self.voice_capture = VoiceCapture(self.speech.use_live_voice)
        self.pipeline.voice_capture = self.voice_capture
        self._active_audio: dict[UUID, ActiveAudioLease] = {}
        self._audio_lock = asyncio.Lock()
        self._capture_generation = 0
        self._connection_generation = 0
        self._session_audio_seconds: dict[UUID, float] = {}
        self._ending_sessions: set[UUID] = set()
        self._model_warm_tasks: dict[UUID, asyncio.Task[bool]] = {}
        self._model_warm_states: dict[UUID, str] = {}
        self._closing_audio_tasks: dict[UUID, set[asyncio.Task[None]]] = {}

    def _schedule_audio_close(
        self,
        session_id: UUID,
        stream: LiveAudioStream,
        *,
        drain: bool = True,
    ) -> asyncio.Task[None]:
        """Finalize a detached capture without keeping Pause blocked."""

        task = asyncio.create_task(stream.close(drain=drain))
        tasks = self._closing_audio_tasks.setdefault(session_id, set())
        tasks.add(task)

        def finished(completed: asyncio.Task[None]) -> None:
            active = self._closing_audio_tasks.get(session_id)
            if active is not None:
                active.discard(completed)
                if not active:
                    self._closing_audio_tasks.pop(session_id, None)
            # Retrieve background failures. Provider callbacks already report
            # actionable degradation without leaking task warnings.
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(finished)
        return task

    async def _wait_for_audio_closes(self, session_id: UUID) -> None:
        while tasks := tuple(self._closing_audio_tasks.get(session_id, ())):
            await asyncio.gather(*tasks, return_exceptions=True)

    async def request_acoustic_checkpoint(self, session_id: UUID) -> None:
        async with self._audio_lock:
            lease = self._active_audio.get(session_id)
            stream = lease.stream if lease is not None else None
        if stream is not None:
            await stream.request_acoustic_checkpoint()

    async def recover_capture(self, session_id: UUID) -> None:
        async with self._audio_lock:
            if self.store.session(session_id).status != "live" or session_id in self._ending_sessions:
                raise RuntimeError("Start capture before recovering transcription")
            lease = self._active_audio.get(session_id)
            if lease is None:
                raise RuntimeError("No capture is connected; press Go live to reconnect")
            lease.stream.request_recovery()
        self.broker.publish(session_id, "pipeline.degraded", {
            "component": "speech_engine", "reason": "speech_engine:recovering",
        }, audience_visible=True)

    async def reconcile_pipeline_state(self) -> None:
        """Close stale transient ASR incidents after an edge restart."""
        ending_sessions = [
            session for session in self.store.sessions() if session.status == "ending"
        ]
        for session in ending_sessions:
            self._ending_sessions.add(session.id)
            await self.pipeline.drain(session.id, timeout=0.1)
            await self.release_session_models(session)
            await self.finish_ending(session.id)
        active_sessions = [
            session
            for session in self.store.sessions()
            if session.status not in {"ending", "ended"}
        ]
        if not active_sessions:
            return
        nemotron_status, local_status, cohere_status = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
        )
        for session in active_sessions:
            self.speech.reconcile(session)
            last_activity = self.store.last_activity(session.id) or session.started_at
            stale = bool(
                last_activity is not None
                and datetime.now(timezone.utc) - last_activity
                > timedelta(hours=STALE_SESSION_HOURS)
            )
            if session.status == "live" and not stale and session.asr_engine in {
                "adaptive",
                "whisperkit",
                "cohere_arabic",
            }:
                # A restarted API no longer owns the previous session lease.
                # Re-establish live leases in the background. Preflight rooms
                # are warmed only when their preflight endpoint is used; old
                # drafts must not load multi-gigabyte models during startup.
                await self.prepare_session(session)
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
                if session.asr_engine in {"adaptive", "nemotron", "cohere_arabic"}
                else local_status["available"]
            )
            if primary_ready or (
                session.asr_engine in {"adaptive", "cohere_arabic"}
                and local_status["available"]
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
        # Spoken translation warms its own sidecar; captions never wait for it.
        self.speech.reconcile(session)
        if session.asr_engine in {"adaptive", "whisperkit", "cohere_arabic"}:
            whisper_status = await self.local_asr.status()
            cohere_status = await self.cohere_asr.status()
            # Cohere-assisted sessions decode live with Nemotron; WhisperKit is
            # needed only when Nemotron is down.
            cohere_needs_whisper = (
                session.asr_engine == "cohere_arabic"
                and not (await self.nemotron_asr.status()).get("available")
            )
            if (
                (session.asr_engine == "whisperkit" or cohere_needs_whisper)
                and not whisper_status.get("configured")
            ) or (
                session.asr_engine in {"adaptive", "cohere_arabic"}
                and not cohere_status.get("configured")
            ):
                self._model_warm_states[session.id] = "unavailable"
                return
            existing = self._model_warm_tasks.get(session.id)
            if existing is None or existing.done():
                async def warm_until_ready() -> bool:
                    delay = 1.0
                    self._model_warm_states[session.id] = "warming"
                    while True:
                        try:
                            current = self.store.session(session.id)
                        except KeyError:
                            return False
                        if current.status == "ended":
                            return False
                        try:
                            whisper_ready = (
                                await self.local_asr.ensure_recovery_running()
                                if session.asr_engine == "whisperkit" or (
                                    session.asr_engine == "cohere_arabic"
                                    and not (await self.nemotron_asr.status()).get("available")
                                )
                                else True
                            )
                            cohere_ready = (
                                await self.cohere_asr.warm_for_session(str(session.id))
                                if session.asr_engine in {"adaptive", "cohere_arabic"}
                                else True
                            )
                            if whisper_ready and cohere_ready:
                                self._model_warm_states[session.id] = "ready"
                                return True
                        except Exception:
                            pass
                        self._model_warm_states[session.id] = "retrying"
                        await asyncio.sleep(delay)
                        delay = min(15.0, delay * 2.0)

                self._model_warm_tasks[session.id] = asyncio.create_task(
                    warm_until_ready()
                )

    async def session_models_ready(self, session: LiveSession) -> bool:
        nemotron, whisperkit, cohere, speechmatics, translation_ready = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
            self.speechmatics_asr.status(),
            self.translations.engine_ready(
                session.translation_engine,
                session.mode,
            ),
        )
        primary_ready = (
            bool(nemotron.get("available") or whisperkit.get("available"))
            if session.asr_engine in {"adaptive", "cohere_arabic"}
            else bool(nemotron.get("available"))
            if session.asr_engine in {"nemotron", "speechmatics"}
            else bool(whisperkit.get("available"))
        )
        specialist_ready = (
            cohere.get("available")
            if session.asr_engine in {"adaptive", "cohere_arabic"}
            else speechmatics.get("available")
            if session.asr_engine == "speechmatics"
            else True
        )
        if not primary_ready or not specialist_ready or not translation_ready:
            return False
        if session.asr_engine not in {"adaptive", "whisperkit", "cohere_arabic"}:
            return True
        warm_task = self._model_warm_tasks.get(session.id)
        warm_succeeded = False
        if warm_task is not None and warm_task.done() and not warm_task.cancelled():
            try:
                warm_succeeded = bool(warm_task.result())
            except Exception:
                warm_succeeded = False
        if warm_task is None or warm_task.cancelled() or (
            warm_task.done() and not warm_succeeded
        ):
            await self.prepare_session(session)
            warm_task = self._model_warm_tasks.get(session.id)
        if warm_task is not None and not warm_task.done():
            return False
        if warm_task is not None:
            try:
                if not warm_task.result():
                    return False
            except Exception:
                return False
        if session.asr_engine == "whisperkit":
            return bool((await self.local_asr.status()).get("available"))
        return bool((await self.cohere_asr.status()).get("available"))

    async def session_preflight(self, session: LiveSession) -> dict[str, Any]:
        ready = await self.session_models_ready(session)
        nemotron, whisperkit, cohere, speechmatics, translation_engines = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
            self.speechmatics_asr.status(),
            self.translations.engine_statuses(),
        )
        translation = translation_engines.get(session.translation_engine, {})
        primary = (
            nemotron
            if session.asr_engine in {"adaptive", "nemotron", "speechmatics"}
            else whisperkit
        )
        specialist = (
            cohere
            if session.asr_engine in {"adaptive", "cohere_arabic"}
            else speechmatics
            if session.asr_engine == "speechmatics"
            else {"available": True}
        )
        if ready:
            state = "ready"
        elif self._model_warm_states.get(session.id) == "retrying":
            state = "retrying"
        elif self._model_warm_states.get(session.id) == "warming":
            state = "warming"
        elif not primary.get("available") or not translation.get("available"):
            state = "degraded"
        else:
            state = "warming"
        return {
            "ready": ready,
            "state": state,
            "services": {
                "transcription": (
                    "ready"
                    if primary.get("available")
                    else "warming"
                    if self._model_warm_states.get(session.id) == "warming"
                    else "degraded"
                ),
                "specialist": (
                    "ready"
                    if specialist.get("available")
                    else self._model_warm_states.get(session.id, "warming")
                ),
                "translation": (
                    "ready"
                    if translation.get("available")
                    else "degraded"
                ),
                # Informational: speech never blocks going live.
                "speech": (
                    "off"
                    if not session.spoken_locales
                    else "ready"
                    if (await self.tts.status()).get("available")
                    else "warming"
                ),
            },
        }

    async def release_session_models(self, session: LiveSession) -> None:
        warm_task = self._model_warm_tasks.pop(session.id, None)
        self._model_warm_states.pop(session.id, None)
        if warm_task is not None and not warm_task.done():
            warm_task.cancel()
            await asyncio.gather(warm_task, return_exceptions=True)
        if session.asr_engine in {"adaptive", "cohere_arabic"}:
            await self.cohere_asr.release_session(str(session.id))
        # Speak what was already published, then close the audio streams.
        await self.speech.finish(session.id)
        if not any(
            active.status != "ended"
            and active.id != session.id
            and active.asr_engine in {"whisperkit", "cohere_arabic", "adaptive"}
            for active in self.store.sessions()
        ):
            await self.local_asr.stop_recovery()

    async def shutdown(self) -> None:
        for session in self.store.sessions():
            await self.stop_session_audio(session.id)
            self.pipeline.clear_session_transient(session.id)
        await self.cohere_asr.stop()
        await self.speech.stop_all()
        await self.tts.stop()
        await self.local_asr.stop_recovery()

    async def begin_ending(self, session_id: UUID) -> LiveSession:
        """Fence new work before any capture/model teardown begins."""

        async with self._audio_lock:
            session = self.store.session(session_id)
            if session.status == "ended":
                return session
            if session.status == "ending":
                raise RuntimeError("This session is already ending")
            self._ending_sessions.add(session_id)
            self.pipeline.outputs.close_session(session_id)
            for segment in self.store.segments(session_id):
                self.pipeline._cancel_auto_publish(segment.id)
            return self.store.set_session_status(session_id, "ending")

    async def finish_ending(self, session_id: UUID) -> LiveSession:
        session = self.store.set_session_status(session_id, "ended")
        self.pipeline.clear_session_transient(session_id)
        self._session_audio_seconds.pop(session_id, None)
        self._ending_sessions.discard(session_id)
        return session

    async def delete_ended_session(self, session_id: UUID) -> None:
        """Delete only after every runtime owner has released the session."""

        await self._wait_for_audio_closes(session_id)
        async with self._audio_lock:
            session = self.store.session(session_id)
            if session.status != "ended":
                raise RuntimeError("End the session before deleting it")
            if session_id in self._active_audio:
                raise RuntimeError("Audio capture is still active")
            await self.speech.stop(session_id)
            active_model_tasks = [
                task
                for task in self.pipeline._enrichment_tasks
                if self.pipeline._task_sessions.get(task) == session_id
                and not task.done()
            ]
            if active_model_tasks:
                raise RuntimeError("Session processing is still shutting down")
            segment_ids = {segment.id for segment in self.store.segments(session_id)}
            reference_tasks = [
                task
                for task, segment_id in self.pipeline._background_reference_segments.items()
                if segment_id in segment_ids and not task.done()
            ]
            for task in reference_tasks:
                task.cancel()
            if reference_tasks:
                await asyncio.gather(*reference_tasks, return_exceptions=True)
            self.pipeline.clear_session_transient(session_id)
            self.store.delete_session(session_id)

    async def select_engines(self, body: LiveSessionCreate) -> tuple[str, str]:
        nemotron_asr, local_asr, cohere_asr, speechmatics_asr = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
            self.speechmatics_asr.status(),
        )
        if body.asr_engine == "nemotron" and nemotron_asr["available"]:
            selected_asr = f"nemotron:{self.nemotron_asr.model}"
        elif (
            body.asr_engine == "adaptive"
            and nemotron_asr["available"]
            and cohere_asr.get("configured")
        ):
            selected_asr = f"nemotron:{self.nemotron_asr.model}:adaptive"
        elif (
            body.asr_engine == "adaptive"
            and local_asr["available"]
            and cohere_asr.get("configured")
        ):
            selected_asr = f"whisperkit-recovery:{self.local_asr.model}"
        elif body.asr_engine == "whisperkit" and (
            local_asr["available"] or local_asr.get("configured")
        ):
            selected_asr = f"whisperkit:{self.local_asr.model}"
        elif (
            body.asr_engine == "cohere_arabic"
            and nemotron_asr["available"]
            and cohere_asr.get("configured")
        ):
            selected_asr = (
                f"nemotron:{self.nemotron_asr.model}"
                f" + cohere-final:{self.cohere_asr.model}"
            )
        elif (
            body.asr_engine == "cohere_arabic"
            and (local_asr["available"] or local_asr.get("configured"))
            and cohere_asr.get("configured")
        ):
            selected_asr = (
                f"whisperkit:{self.local_asr.model}"
                f" + cohere-final:{self.cohere_asr.model}"
            )
        elif body.asr_engine == "speechmatics" and (
            body.mode == "cloud_allowed"
            and nemotron_asr["available"]
            and speechmatics_asr["available"]
        ):
            selected_asr = (
                f"nemotron:{self.nemotron_asr.model}"
                f" + speechmatics-final:{self.speechmatics_asr.model}"
            )
        else:
            selected_asr = "unavailable"
        return (
            selected_asr,
            (
                self.translations.provider_name
                if body.translation_engine == "local"
                else body.translation_engine
            )
            if await self.translations.engine_ready(body.translation_engine, body.mode)
            else "unavailable",
        )

    async def selection_failures(self, body: LiveSessionCreate) -> list[str]:
        nemotron, whisperkit, cohere, speechmatics, translations = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
            self.speechmatics_asr.status(),
            self.translations.engine_statuses(),
        )
        failures: list[str] = []
        if body.asr_engine in {"nemotron", "speechmatics"} and not nemotron.get("available"):
            failures.append("Nemotron streaming ASR is not running")
        if body.asr_engine == "adaptive" and not (
            nemotron.get("available") or whisperkit.get("configured")
        ):
            failures.append("Neither Nemotron nor WhisperKit ASR is configured")
        if (
            body.asr_engine == "whisperkit"
            or (body.asr_engine == "cohere_arabic" and not nemotron.get("available"))
        ) and not whisperkit.get("configured"):
            failures.append(
                whisperkit.get("reason") or "WhisperKit ASR is not configured"
            )
        if body.asr_engine in {"adaptive", "cohere_arabic"} and not cohere.get("configured"):
            failures.append(
                cohere.get("reason")
                or "Cohere Arabic is not installed or has not passed its device check"
            )
        if body.asr_engine == "speechmatics":
            if body.mode != "cloud_allowed":
                failures.append("Speechmatics requires Cloud APIs to be allowed")
            if not speechmatics.get("available"):
                failures.append(
                    speechmatics.get("reason")
                    or "Speechmatics is not configured"
                )
        translation = translations.get(body.translation_engine, {})
        if body.translation_engine not in {"local", "auto"} and body.mode != "cloud_allowed":
            failures.append(
                f"{body.translation_engine} translation requires Cloud APIs to be allowed"
            )
        if not translation.get("available"):
            failures.append(
                translation.get("reason")
                or f"{body.translation_engine} translation is unavailable"
            )
        return list(dict.fromkeys(failures))

    async def readiness(self) -> dict[str, Any]:
        nemotron_asr, local_asr, cohere_asr, speechmatics_asr, local_translation, translation_engines, tts = await asyncio.gather(
            self.nemotron_asr.status(),
            self.local_asr.status(),
            self.cohere_asr.status(),
            self.speechmatics_asr.status(),
            self.translations.local_status(),
            self.translations.engine_statuses(),
            self.tts.status(),
        )
        speaking_sessions = [
            session for session in self.store.sessions()
            if session.status not in {"ending", "ended"} and session.spoken_locales
        ]
        # Memory the voice engine still needs if a session wants speech and
        # it is not loaded yet: 1.3 GB on the Mac (6-bit Qwen3-TTS 0.6B,
        # measured on the M1 Pro), ~1.5 GB of GPU memory on the PC.
        tts_pending = bool(speaking_sessions) and not tts.get("server_available")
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
            cohere_asr.get("configured")
            and cohere_asr.get("adaptive_sessions", 0) > 0
            and not cohere_asr.get("available")
        ):
            warnings.append("Accuracy specialist is retrying")
        if not translation_engines.get("auto", {}).get("available") and not (
            local_translation["available"] and local_translation["license_accepted"]
        ):
            warnings.append("No translation engine is available")
        memory = await run_in_threadpool(memory_status)
        if memory is not None and "gpu_free_gb" in memory:
            # CUDA machine: the models sit in GPU memory. Cohere needs ~2.7 GB
            # with 8-bit weights if it is not loaded yet; spoken translation
            # ~1.9 GB (bf16, its text embedding in RAM).
            gpu_needed = 0.5 if cohere_asr.get("server_available") else 2.7
            gpu_needed += 1.9 if tts_pending else 0.0
            if memory["gpu_free_gb"] < gpu_needed:
                warnings.append(
                    f"Only {memory['gpu_free_gb']:.1f} GB of graphics memory is free: close games "
                    "and other GPU apps before the khutbah, or the accuracy check cannot load"
                )
            if memory["available_gb"] < 2.0:
                warnings.append(
                    f"Only {memory['available_gb']:.1f} GB of memory is free: close other apps "
                    "before the khutbah, or speech recognition may stall"
                )
        elif memory is not None:
            # Room for the Cohere check (8-bit on a Mac, peak 2.5 GB) and the
            # speech model (peak 2.3 GB) if they are not loaded yet.
            needed = 1.5 if cohere_asr.get("server_available") else 4.0
            needed += 2.3 if tts_pending else 0.0
            if memory["available_gb"] < needed:
                warnings.append(
                    f"Only {memory['available_gb']:.1f} GB of memory is free: close other apps "
                    "before the khutbah, or speech recognition may stall"
                )
            elif memory["swap_used_gb"] >= 2.0:
                warnings.append(
                    f"This computer has {memory['swap_used_gb']:.1f} GB swapped out: close other apps "
                    "or restart it before the khutbah, or speech recognition may stall"
                )
        usage_method = getattr(self.translations, "deepl_usage", None)
        deepl_usage = await usage_method() if usage_method is not None else None
        if deepl_usage and deepl_usage["character_limit"]:
            remaining = deepl_usage["character_limit"] - deepl_usage["character_count"]
            translation_engines.setdefault("deepl", {})["usage"] = deepl_usage
            if remaining < DEEPL_LOW_QUOTA_CHARACTERS:
                sermons = max(0, remaining // DEEPL_CHARACTERS_PER_SERMON)
                fallback = (
                    "The local translator takes over when it runs out."
                    if local_translation.get("available") and local_translation.get("license_accepted")
                    else "The local translation fallback is unavailable."
                )
                warnings.append(
                    f"DeepL has {remaining:,} characters left this month (about {sermons} "
                    f"sermons). {fallback}"
                )
        if speaking_sessions and not tts.get("available"):
            warnings.append(
                "Spoken translation is not ready; captions continue without speech"
                if tts.get("configured")
                else "Spoken translation is on but the voice engine is not installed; captions continue without speech"
            )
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
            "asr_engines": {
                "nemotron": nemotron_asr,
                "whisperkit": local_asr,
                "cohere_arabic": cohere_asr,
                "adaptive": {
                    "available": bool(
                        nemotron_asr.get("available")
                        and (cohere_asr.get("available") or cohere_asr.get("configured"))
                    ),
                    "configured": bool(cohere_asr.get("configured")),
                    "provider": "nemotron+cohere",
                    "model": "Verified (Nemotron + Cohere Arabic)",
                    "reason": None
                    if cohere_asr.get("configured")
                    else "Cohere Arabic is not installed or has not passed its device check",
                },
                "speechmatics": speechmatics_asr,
            },
            "local_translation": local_translation,
            "translation_engines": translation_engines,
            "references": reference_status,
            "relay": relay_status,
            "tts": tts,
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
            if session.id in self._ending_sessions or session.status in {
                "ending",
                "ended",
            }:
                raise RuntimeError("This session is ending or has ended")
            current = self._active_audio.get(session.id)
            if current and current.capture_id == capture_id:
                if current.expiry_task is not None:
                    current.expiry_task.cancel()
                    current.expiry_task = None
                self._connection_generation += 1
                current.connection_generation = self._connection_generation
                current.stream.connection_generation = current.connection_generation
                return current.stream
            if current and not takeover:
                raise CaptureConflict(current.owner_label)
            if current:
                previous = current
            self._capture_generation += 1
            origin = max(
                self._session_audio_seconds.get(session.id, 0.0),
                session.audio_sample_cursor / 16_000,
                current.stream.timeline_end_seconds if current is not None else 0.0,
                max(
                    (
                        segment.end_seconds
                        for segment in self.store.segments(session.id)
                    ),
                    default=0.0,
                ),
            )
            stream = LiveAudioStream(
                session,
                self.pipeline,
                self.broker,
                self.speech_factory,
                capture_generation=self._capture_generation,
                timeline_origin_seconds=origin,
            )
            await stream.start()
            if previous is not None:
                previous.stream.retire()
            self._connection_generation += 1
            stream.connection_generation = self._connection_generation
            lease = ActiveAudioLease(
                capture_id=capture_id,
                owner_label=owner_label[:80],
                stream=stream,
                generation=self._capture_generation,
                connection_generation=self._connection_generation,
            )
            self._active_audio[session.id] = lease
        if previous is not None:
            self._session_audio_seconds[session.id] = max(
                self._session_audio_seconds.get(session.id, 0.0),
                previous.stream.timeline_end_seconds,
            )
            self.store.set_audio_sample_cursor(
                session.id,
                round(self._session_audio_seconds[session.id] * 16_000),
            )
            self._schedule_audio_close(
                session.id,
                previous.stream,
                drain=False,
            )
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
        connection_generation: int | None = None,
    ) -> bool:
        current = self._active_audio.get(session_id)
        return bool(
            current
            and current.capture_id == capture_id
            and current.stream is stream
            and (
                connection_generation is None
                or current.connection_generation == connection_generation
            )
        )

    async def close_audio(
        self,
        session_id: UUID,
        capture_id: str,
        *,
        stopped: bool,
        connection_generation: int | None = None,
    ) -> None:
        async with self._audio_lock:
            current = self._active_audio.get(session_id)
            if (
                current is None
                or current.capture_id != capture_id
                or (
                    connection_generation is not None
                    and current.connection_generation != connection_generation
                )
            ):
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
                        current.connection_generation,
                    )
                )
                return
            self._session_audio_seconds[session_id] = max(
                self._session_audio_seconds.get(session_id, 0.0),
                current.stream.timeline_end_seconds,
            )
            self.store.set_audio_sample_cursor(
                session_id,
                round(self._session_audio_seconds[session_id] * 16_000),
            )
        # Ownership and the session clock are committed above. Decoder
        # finalization can continue in memory while the operator UI becomes
        # responsive and, if needed, opens the next capture generation.
        self._schedule_audio_close(session_id, current.stream)

    async def stop_session_audio(self, session_id: UUID) -> None:
        self.voice_capture.forget(session_id)
        async with self._audio_lock:
            current = self._active_audio.pop(session_id, None)
            if current and current.expiry_task is not None:
                current.expiry_task.cancel()
            if current is not None:
                self._session_audio_seconds[session_id] = max(
                    self._session_audio_seconds.get(session_id, 0.0),
                    current.stream.timeline_end_seconds,
                )
                self.store.set_audio_sample_cursor(
                    session_id,
                    round(self._session_audio_seconds[session_id] * 16_000),
                )
        if current is not None:
            self._schedule_audio_close(session_id, current.stream)
        # Ending a room, unlike pausing capture, is a durability boundary.
        # Wait for both the current stream and earlier paused generations.
        await self._wait_for_audio_closes(session_id)

    async def _expire_audio(
        self,
        session_id: UUID,
        capture_id: str,
        generation: int,
        connection_generation: int,
    ) -> None:
        await asyncio.sleep(6)
        stream: LiveAudioStream | None = None
        async with self._audio_lock:
            current = self._active_audio.get(session_id)
            if (
                current
                and current.capture_id == capture_id
                and current.generation == generation
                and current.connection_generation == connection_generation
            ):
                self._active_audio.pop(session_id, None)
                stream = current.stream
                self._session_audio_seconds[session_id] = max(
                    self._session_audio_seconds.get(session_id, 0.0),
                    stream.timeline_end_seconds,
                )
                self.store.set_audio_sample_cursor(
                    session_id,
                    round(self._session_audio_seconds[session_id] * 16_000),
                )
        if stream is not None:
            task = self._schedule_audio_close(session_id, stream)
            await asyncio.gather(task, return_exceptions=True)


# Imported by the API router. Tests can replace its components independently.
live_runtime = LiveRuntime()
