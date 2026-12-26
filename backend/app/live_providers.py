from __future__ import annotations

from .inference_scheduler import InferenceBusy, inference_scheduler

import asyncio
import base64
import difflib
import io
import inspect
import json
import os
import html
import re
import sys
import time
import unicodedata
import wave
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from websockets.asyncio.client import connect as websocket_connect

try:  # Present with onnxruntime; RMS falls back to pure Python without it.
    import numpy as _numpy
except ImportError:  # pragma: no cover - optional acceleration
    _numpy = None

from .asr_selection import AsrSelectionPolicy
from .live_models import (
    AsrCandidate,
    EngineHypothesis,
    LiveSegment,
    LiveSession,
    StableAsrToken,
    TargetLocale,
    TranslationWarning,
)
from .semantic_boundaries import (
    normalize_boundary_arabic,
    score_boundary,
    typical_pause_seconds,
)
from .translation.base import TranslationRequest
from .translation.router import TranslationRouter


TARGET_LANGUAGE_NAMES: dict[TargetLocale, str] = {
    "en": "English",
    "de": "German",
}
TranslationReadyCallback = Callable[
    [TargetLocale, str, str, int],
    Awaitable[None],
]


CLOUD_TRANSLATION_RETRY_SECONDS = 60.0


# The Cohere sidecar runs on MLX on a Mac and on CUDA elsewhere (WSL2 PC).
COHERE_PROVIDER = "cohere-arabic-mlx" if sys.platform == "darwin" else "cohere-arabic-cuda"


@dataclass(frozen=True)

class TranslationBatchResult:
    translations: dict[TargetLocale, str]
    providers: dict[TargetLocale, str]
    latencies_ms: dict[TargetLocale, int]
    errors: dict[TargetLocale, str]
    drafts: dict[TargetLocale, str] = field(default_factory=dict)
    warnings: dict[TargetLocale, list[TranslationWarning]] = field(default_factory=dict)
    queue_wait_ms: int = 0
    decode_ms: int = 0
    source_fingerprint: str = ""


@dataclass(frozen=True)
class _DirectTranslationResult:
    locale: TargetLocale
    restored: str
    elapsed_ms: int
    provider: str
    raw: str
    warnings: list[TranslationWarning] = field(default_factory=list)


class NoSpeechDetected(RuntimeError):
    """The ASR endpoint accepted audio but found no transcribable speech."""


class WhisperKitLagging(RuntimeError):
    """WhisperKit cannot keep up with real-time Cohere-assisted capture."""


class ProtectedReferenceAltered(RuntimeError):
    """A translator changed or omitted a protected sacred-text marker."""


def is_non_speech_transcript(text: str) -> bool:
    """Recognize explicit local-model annotations that are not spoken words."""
    cleaned = re.sub(
        r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]",
        "",
        text,
    ).strip()
    compact = re.sub(r"\s+", "", cleaned)
    return bool(
        not compact
        or compact.startswith("@@@@")
        or re.fullmatch(r"\*{2,}.+\*{2,}", compact)
    )


_ASR_GENERATED_CITATION = re.compile(
    r"[\[\(（]\s*[\u0600-\u06ff][\u0600-\u06ff\sـًٌٍَُِّْٰٕٔ]*" r"\s*[:：]\s*[\d٠-٩]+\s*[\]\)）]"
)


_ARABIC_MARKS = re.compile("[\u0640\u064B-\u065F\u0670\u06D6-\u06ED]")
_ALEF_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def _word_key(word: str) -> str:
    return _ARABIC_MARKS.sub("", word).translate(_ALEF_FORMS)


def _collapse_decoder_stutters(words: list[str]) -> list[str]:
    """Drop a word the decoder emitted twice in a row.

    Nemotron sometimes repeats a word at a stream seam, often once plain and
    once vocalized ("وظهيرا وَظَهِيرًا", "عن عن"). Only single-word repeats
    that differ in spelling or are short function words are collapsed;
    repeated phrases ("كلا والله كلا والله") are deliberate emphasis.
    """

    kept: list[str] = []
    for word in words:
        if kept:
            previous = kept[-1]
            key = _word_key(word)
            if key and key == _word_key(previous) and (word != previous or len(key) <= 3):
                continue
        kept.append(word)
    return kept


_DETACHED_CONJUNCTION = re.compile(r"(?<!\S)([وف])\s+(?=[\u0621-\u064A])")


# Khutbahs address the congregation mid-sentence ("الأبوان عباد الله هما ..."
# = "Parents, O servants of Allah, are ..."). Without the vocative particle
# DeepL read it as part of the sentence: "Parents, as servants of God" /
# "die Eltern, die Gott dienen". Only the translator input is changed.
_VOCATIVE_PHRASES = ("عباد الله", "معاشر المسلمين", "معاشر المؤمنين", "إخوة الإيمان", "إخوة الإسلام")
_NOT_VOCATIVE_BEFORE = {
    "من", "في", "على", "إلى", "الى", "عن", "مع", "بين", "عند", "لدى", "من", "كل", "بعض", "أكثر",
    "إن", "ان", "أن", "إنّ", "أنّ", "لكن", "ولكن", "كان", "وإن", "فإن", "يا", "أيها", "حال",
}


def mark_vocatives(text: str) -> str:
    words = text.split()
    out: list[str] = []
    index = 0
    while index < len(words):
        match = next(
            (
                phrase for phrase in _VOCATIVE_PHRASES
                if " ".join(words[index:index + len(phrase.split())]).rstrip("،,.:؛") == phrase
            ),
            None,
        )
        if match is None:
            out.append(words[index])
            index += 1
            continue
        size = len(match.split())
        previous = out[-1].rstrip("،,") if out else ""
        following = words[index + size] if index + size < len(words) else ""
        governed = previous in _NOT_VOCATIVE_BEFORE
        # "عباد الله الصالحين": an adjective follows, so it is a noun phrase.
        described = following.startswith("ال") and following.endswith(("ين", "ون"))
        if index == 0 or governed or described:
            out.extend(words[index:index + size])
        else:
            if out and not out[-1].endswith(("،", ",")):
                out[-1] += "،"
            out.extend(["يا", *match.split()])
            out[-1] += "،"
        index += size
    return " ".join(out)


# In the testimony of faith the negated noun means إله, not the name الله.
# German capitalizes both uses, e.g. "keinen Gott gibt außer Allah".
_GOD_EN = re.compile(r"(?<!\b(?i:no)\s)\bGod\b")
_GOD_DE = re.compile(r"(?<!\b(?i:kein)\s)(?<!\b(?i:keinen)\s)\bGott(es)?\b")


def apply_house_terms(translation: str, source: str, locale: str) -> str:
    """Render "الله" as "Allah", as the project terminology lists require.

    DeepL alternated between "God" and "Allah" within one sermon. Only when
    the Arabic names Allah is "God"/"Gott" replaced; "Gottesbewusstsein"
    (taqwa) and lowercase "gods" are untouched.
    """

    if "الله" not in source.replace("ٱ", "ا") and "لله" not in source:
        return translation
    if locale == "en":
        return _GOD_EN.sub("Allah", translation)
    if locale == "de":
        return _GOD_DE.sub(lambda m: "Allahs" if m.group(1) else "Allah", translation)
    return translation


# DeepL has no word for du'a and wrote "Gebet"/"prayer": "لأن الصلاة دعاء"
# (prayer is du'a) came out as "prayer is prayer". Terms the audience knows by
# name are sent inside a tag DeepL leaves untranslated, then written as the
# term. Attached prefixes (بال، و، لل) stay outside the tag so DeepL still
# translates them; with them inside it lost the rest of the sentence. Forms
# with a pronoun suffix (دعاءنا) are left to DeepL.
KEPT_TERMS: dict[str, dict[str, str]] = {"دعاء": {"en": "du'a", "de": "Du'a"}}
KEPT_TERM_TAG = "k"
_KEPT_TERM = re.compile(
    r"(?<![\u0621-\u064A])((?:[وف]?[بكل]?ال|[وف]?لل|[وفبكل])?)("
    + "|".join(map(re.escape, KEPT_TERMS))
    + r")([\u064B-\u0652]*)(?![\u0621-\u064A])"
)
_ARABIC_MARKS = re.compile(r"[\u064B-\u0652]")
_KEPT_TERM_MARK = re.compile(rf"<{KEPT_TERM_TAG}>(.*?)</{KEPT_TERM_TAG}>", re.S)


def protect_kept_terms(text: str) -> str | None:
    """XML for DeepL with each kept term tagged, or None if there is none."""

    if not _KEPT_TERM.search(text):
        return None
    escaped = html.escape(text, quote=False)
    return _KEPT_TERM.sub(
        lambda match: f"{match.group(1)}<{KEPT_TERM_TAG}>{match.group(2)}{match.group(3)}</{KEPT_TERM_TAG}>",
        escaped,
    )


_REFERENCE_MARKER = re.compile(r"REFERENCE\s*SPAN\s*(\d+)", re.IGNORECASE)


def restore_reference_markers(
    translation: str,
    replacements: dict[str, dict[str, str]],
    locale: str,
) -> str | None:
    """Put reviewed Quran/hadith translations back in place of their markers.

    None when the translator dropped, duplicated or mangled a marker: the
    caption must then be translated without markers, never published with one
    (seen live: "… dem Herrn der Welten“ REFERENCESPAN1).").
    """

    found: list[str] = []

    def put(match: re.Match) -> str:
        marker = f"REFERENCESPAN{match.group(1)}"
        value = (replacements.get(marker) or {}).get(locale)
        if value is None:
            return match.group(0)
        found.append(marker)
        return value

    restored = _REFERENCE_MARKER.sub(put, translation)
    if sorted(found) != sorted(replacements) or _REFERENCE_MARKER.search(restored):
        return None
    return restored


def restore_kept_terms(translation: str, locale: str) -> str:
    return _KEPT_TERM_MARK.sub(
        lambda match: KEPT_TERMS.get(
            _ARABIC_MARKS.sub("", match.group(1)).strip(), {}
        ).get(locale, match.group(1)),
        translation,
    )


def reattach_conjunctions(text: str) -> str:
    """Join a standalone و/ف to the next word ("و هو" -> "وهو").

    Cohere often detaches these clitics; Arabic never writes them alone, so
    the detached form both reads badly and counts as a wrong word.
    """

    return _DETACHED_CONJUNCTION.sub(r"\1", text)


def sanitize_asr_transcript(text: str) -> str:
    """Remove generated formatting that cannot have come from live audio."""

    cleaned = _ASR_GENERATED_CITATION.sub(" ", text)
    cleaned = cleaned.replace("﴿", " ").replace("﴾", " ")
    cleaned = reattach_conjunctions(cleaned)
    return " ".join(_collapse_decoder_stutters(cleaned.split()))


def local_sidecar_url(value: str, *, name: str) -> str:
    """Accept only loopback HTTP endpoints for live inference sidecars."""
    normalized = value.strip().rstrip("/")
    parsed = urlsplit(normalized)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "::1",
        "localhost",
    }:
        raise ValueError(
            f"{name} must use a loopback URL (127.0.0.1, ::1, or localhost)"
        )
    return normalized


def pcm_to_wav(pcm: bytes, sample_rate: int = 16_000) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return output.getvalue()


@dataclass
class _StreamingUtterance:
    future: asyncio.Future[EngineHypothesis]
    started: asyncio.Future[None]
    discarded: asyncio.Future[None]
    on_partial: Callable[[str, EngineHypothesis, str], Awaitable[None]]
    on_progress: Callable[[str, int, int | None], Awaitable[None]] | None
    started_at: float
    last_revision: int = 0
    last_partial_text: str = ""
    last_stable_text: str = ""
    last_partial_sent_at: float = 0.0
    delivered_revision: int = 0
    callback_tail: asyncio.Task[None] | None = None
    progress_tail: asyncio.Task[None] | None = None


class WhisperKitPCMStream:
    """One persistent local PCM connection shared by a live capture session.

    Audio remains in RAM and is decoded by the already-loaded Swift process.
    Multiple utterance ids may overlap briefly so an accurate final cannot stop
    the next speaker turn from being captured.
    """

    def __init__(
        self,
        socket,
        provider: str,
        *,
        require_start_ack: bool = False,
    ) -> None:
        self.socket = socket
        self.provider = provider
        self.require_start_ack = require_start_ack
        self._utterances: dict[str, _StreamingUtterance] = {}
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._reader = asyncio.create_task(self._read())

    @classmethod
    async def open(
        cls,
        url: str,
        provider: str,
        *,
        require_start_ack: bool = False,
    ) -> "WhisperKitPCMStream":
        socket = await asyncio.wait_for(
            websocket_connect(
                url,
                open_timeout=2,
                close_timeout=1,
                max_size=2 * 1024 * 1024,
                ping_interval=10,
                ping_timeout=4,
            ),
            timeout=3,
        )
        ready = json.loads(await asyncio.wait_for(socket.recv(), timeout=3))
        if ready.get("type") != "ready":
            await socket.close()
            raise RuntimeError("WhisperKit PCM stream did not become ready")
        return cls(
            socket,
            provider,
            require_start_ack=require_start_ack,
        )

    async def start_utterance(
        self,
        *,
        locale: str,
        prompt: str | None,
        on_partial: Callable[[str, EngineHypothesis, str], Awaitable[None]],
        on_progress: (Callable[[str, int, int | None], Awaitable[None]] | None) = None,
        started_at: float,
    ) -> str:
        if self._closed:
            raise RuntimeError("WhisperKit PCM stream is closed")
        utterance_id = str(uuid4())
        future = asyncio.get_running_loop().create_future()
        started = asyncio.get_running_loop().create_future()
        discarded = asyncio.get_running_loop().create_future()
        self._utterances[utterance_id] = _StreamingUtterance(
            future=future,
            started=started,
            discarded=discarded,
            on_partial=on_partial,
            on_progress=on_progress,
            started_at=started_at,
        )
        await self._send(
            {
                "type": "start",
                "utterance_id": utterance_id,
                "language": locale.split("-", 1)[0],
                "prompt": (prompt or "")[:800],
            }
        )
        if self.require_start_ack:
            try:
                await asyncio.wait_for(asyncio.shield(started), timeout=2.0)
            except Exception:
                # A native checkout can still be pending when the local wait
                # expires. Explicitly cancel it before forgetting the id; if
                # this send fails, closing the stream is the only safe way to
                # reclaim every manager owned by the connection.
                try:
                    await self._send({"type": "discard", "utterance_id": utterance_id})
                    await asyncio.wait_for(asyncio.shield(discarded), timeout=0.75)
                except Exception:
                    await self.close()
                self._utterances.pop(utterance_id, None)
                if not future.done():
                    future.cancel()
                raise RuntimeError("Nemotron stream did not start in time")
        return utterance_id

    async def append(self, utterance_id: str, pcm: bytes) -> None:
        if not pcm or utterance_id not in self._utterances:
            return
        await self._send(
            {
                "type": "audio",
                "utterance_id": utterance_id,
                "pcm": base64.b64encode(pcm).decode("ascii"),
            }
        )

    async def finalize(
        self,
        utterance_id: str,
        *,
        timeout: float,
    ) -> EngineHypothesis:
        utterance = self._utterances.get(utterance_id)
        if utterance is None:
            raise RuntimeError("WhisperKit streaming utterance was not found")
        await self._send({"type": "commit", "utterance_id": utterance_id})
        try:
            result = await asyncio.wait_for(asyncio.shield(utterance.future), timeout)
            # The reader must not let a previously scheduled partial mutate
            # the live reducer after its final. Preserve ordering without
            # blocking the WebSocket reader itself.
            if utterance.callback_tail is not None:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(utterance.callback_tail), timeout=1.0
                    )
                except (TimeoutError, asyncio.CancelledError):
                    utterance.callback_tail.cancel()
            return result
        finally:
            if utterance.future.done():
                self._utterances.pop(utterance_id, None)

    async def discard(self, utterance_id: str | None) -> None:
        if not utterance_id:
            return
        utterance = self._utterances.pop(utterance_id, None)
        if utterance and not utterance.future.done():
            utterance.future.cancel()
        if utterance and not utterance.started.done():
            utterance.started.cancel()
        if utterance and not utterance.discarded.done():
            utterance.discarded.cancel()
        if utterance and utterance.callback_tail is not None:
            utterance.callback_tail.cancel()
        if utterance and utterance.progress_tail is not None:
            utterance.progress_tail.cancel()
        if not self._closed:
            await self._send({"type": "discard", "utterance_id": utterance_id})

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for utterance in self._utterances.values():
            if not utterance.future.done():
                utterance.future.cancel()
            if not utterance.started.done():
                utterance.started.cancel()
            if not utterance.discarded.done():
                utterance.discarded.cancel()
            if utterance.callback_tail is not None:
                utterance.callback_tail.cancel()
            if utterance.progress_tail is not None:
                utterance.progress_tail.cancel()
        self._utterances.clear()
        await self.socket.close()
        self._reader.cancel()
        await asyncio.gather(self._reader, return_exceptions=True)

    async def _send(self, payload: dict) -> None:
        async with self._send_lock:
            await self.socket.send(json.dumps(payload, separators=(",", ":")))

    @staticmethod
    def _dispatch_partial(
        utterance: _StreamingUtterance,
        utterance_id: str,
        revision: int,
        hypothesis: EngineHypothesis,
        stable_text: str,
    ) -> None:
        """Deliver partials serially even when their callbacks await locks."""

        previous = utterance.callback_tail

        async def deliver() -> None:
            if previous is not None:
                await asyncio.gather(previous, return_exceptions=True)
            if revision <= utterance.delivered_revision:
                return
            utterance.delivered_revision = revision
            hypothesis.stream_revision = revision
            await utterance.on_partial(utterance_id, hypothesis, stable_text)

        task = asyncio.create_task(deliver())
        utterance.callback_tail = task

        def consume(completed: asyncio.Task[None]) -> None:
            if completed.cancelled():
                return
            try:
                completed.exception()
            except (Exception, asyncio.CancelledError):
                return

        task.add_done_callback(consume)

    @staticmethod
    def _dispatch_progress(
        utterance: _StreamingUtterance,
        utterance_id: str,
        audio_ms: int,
        decode_ms: int | None,
    ) -> None:
        previous = utterance.progress_tail

        async def deliver() -> None:
            if previous is not None:
                await asyncio.gather(previous, return_exceptions=True)
            if utterance.on_progress is not None:
                await utterance.on_progress(utterance_id, audio_ms, decode_ms)

        task = asyncio.create_task(deliver())
        utterance.progress_tail = task

        def consume(completed: asyncio.Task[None]) -> None:
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(consume)

    @staticmethod
    def _agreed_word_prefix(previous: str, current: str) -> str:
        """Return words confirmed by two consecutive decoder snapshots.

        The native stability frontier is intentionally conservative.  During
        a manager handoff its replayed first word can remain revisable even
        while every later word is being decoded correctly, which previously
        left Python and the moderator with no stable progress for up to the
        90-second emergency buffer.  Repeating raw hypotheses are independent
        evidence that their common word prefix is stable, so recover that
        prefix at the transport boundary as well.
        """

        previous_words = " ".join(previous.split()).split()
        current_words = " ".join(current.split()).split()
        confirmed: list[str] = []
        for old, new in zip(previous_words, current_words, strict=False):
            if normalize_boundary_arabic(old) != normalize_boundary_arabic(new):
                break
            confirmed.append(new)
        return " ".join(confirmed)

    @staticmethod
    def _monotonic_stable(previous: str, candidate: str) -> str:
        previous = " ".join(previous.split()).strip()
        candidate = " ".join(candidate.split()).strip()
        if not previous:
            return candidate
        if not candidate:
            return previous
        previous_words = previous.split()
        candidate_words = candidate.split()
        normalized_previous = [
            normalize_boundary_arabic(word) for word in previous_words
        ]
        normalized_candidate = [
            normalize_boundary_arabic(word) for word in candidate_words
        ]
        if normalized_candidate[: len(normalized_previous)] == normalized_previous:
            return candidate
        return previous

    @staticmethod
    def _prefer_confirmed_stable(native: str, inferred: str) -> str:
        native_words = " ".join(native.split()).split()
        inferred_words = " ".join(inferred.split()).split()
        if len(inferred_words) <= len(native_words):
            return " ".join(native_words)
        inferred_prefix = [
            normalize_boundary_arabic(word)
            for word in inferred_words[: len(native_words)]
        ]
        normalized_native = [normalize_boundary_arabic(word) for word in native_words]
        return inferred if inferred_prefix == normalized_native else native

    @staticmethod
    def _stable_tokens(payload: dict, started_at: float) -> list[StableAsrToken]:
        tokens: list[StableAsrToken] = []
        for item in payload.get("stable_tokens") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            try:
                start = started_at + max(0.0, float(item.get("start_seconds") or 0))
                end = started_at + max(
                    float(item.get("end_seconds") or 0),
                    float(item.get("start_seconds") or 0),
                )
                posterior = item.get("posterior")
                if posterior is not None:
                    posterior = float(posterior)
                    if not 0 <= posterior <= 1:
                        posterior = None
            except (TypeError, ValueError):
                continue
            tokens.append(
                StableAsrToken(
                    text=text,
                    start_seconds=start,
                    end_seconds=end,
                    stable=bool(item.get("stable", True)),
                    posterior=posterior,
                )
            )
        return tokens

    async def _read(self) -> None:
        try:
            async for message in self.socket:
                if not isinstance(message, str):
                    continue
                payload = json.loads(message)
                utterance_id = str(payload.get("utterance_id") or "")
                utterance = self._utterances.get(utterance_id)
                if utterance is None:
                    continue
                message_type = payload.get("type")
                if message_type == "stream.started":
                    if not utterance.started.done():
                        utterance.started.set_result(None)
                elif message_type == "stream.discarded":
                    if not utterance.discarded.done():
                        utterance.discarded.set_result(None)
                elif message_type == "chunk.progress":
                    audio_ms = max(0, int(payload.get("audio_ms") or 0))
                    decode_ms = (
                        int(payload["chunk_inference_ms"])
                        if payload.get("chunk_inference_ms") is not None
                        else None
                    )
                    if utterance.on_progress is not None:
                        self._dispatch_progress(
                            utterance,
                            utterance_id,
                            audio_ms,
                            decode_ms,
                        )
                elif message_type == "partial":
                    if not self.require_start_ack and payload.get("decode_ms") is not None:
                        # WhisperKit has no chunk.progress event. A completed
                        # snapshot acknowledges PCM even when its text is
                        # unchanged or acoustically silent.
                        self._dispatch_progress(
                            utterance,
                            utterance_id,
                            max(0, int(payload.get("audio_ms") or 0)),
                            int(payload["decode_ms"]),
                        )
                    revision = int(payload.get("revision") or 0)
                    text = sanitize_asr_transcript(str(payload.get("text") or ""))
                    if revision < utterance.last_revision or is_non_speech_transcript(
                        text
                    ):
                        continue
                    stable_text = sanitize_asr_transcript(
                        str(payload.get("stable_text") or "")
                    )
                    inferred_stable = self._agreed_word_prefix(
                        utterance.last_partial_text,
                        text,
                    )
                    # The native frontier may have advanced once and then
                    # remained pinned behind a revised overlap token.  A
                    # longer two-snapshot agreement that preserves that
                    # prefix is strictly more informative.
                    stable_text = self._prefer_confirmed_stable(
                        stable_text,
                        inferred_stable,
                    )
                    stable_text = self._monotonic_stable(
                        utterance.last_stable_text,
                        stable_text or inferred_stable,
                    )
                    if (
                        text == utterance.last_partial_text
                        and stable_text == utterance.last_stable_text
                    ):
                        continue
                    now = time.monotonic()
                    # Decoder progress arrives token by token. A bounded update
                    # cadence keeps browser rendering and event persistence from
                    # competing with capture, while the completed decode is
                    # always forwarded immediately.
                    if (
                        payload.get("decode_ms") is None
                        and now - utterance.last_partial_sent_at < 0.12
                    ):
                        continue
                    utterance.last_revision = revision
                    utterance.last_partial_text = text
                    utterance.last_stable_text = stable_text
                    utterance.last_partial_sent_at = now
                    hypothesis = EngineHypothesis(
                        text=text,
                        final=False,
                        provider=self.provider,
                        stable_text=stable_text,
                        utterance_id=utterance_id,
                        confidence=None,
                        start_seconds=utterance.started_at,
                        end_seconds=(
                            utterance.started_at
                            + int(payload.get("audio_ms") or 0) / 1000
                        ),
                        asr_latency_ms=(
                            int(payload["decode_ms"])
                            if payload.get("decode_ms") is not None
                            else None
                        ),
                        first_token_ms=(
                            int(payload["first_token_ms"])
                            if payload.get("first_token_ms") is not None
                            else None
                        ),
                        first_stable_token_ms=(
                            int(payload["first_stable_token_ms"])
                            if payload.get("first_stable_token_ms") is not None
                            else None
                        ),
                        chunk_inference_ms=(
                            int(payload["chunk_inference_ms"])
                            if payload.get("chunk_inference_ms") is not None
                            else None
                        ),
                        token_posterior_mean=payload.get("token_posterior_mean"),
                        token_posterior_p20=payload.get("token_posterior_p20"),
                        token_posterior_min=payload.get("token_posterior_min"),
                        audio_coverage_ratio=payload.get("audio_coverage_ratio"),
                        transcript_revision_rate=payload.get(
                            "transcript_revision_rate"
                        ),
                        stable_tokens=self._stable_tokens(
                            payload, utterance.started_at
                        ),
                    )
                    self._dispatch_partial(
                        utterance,
                        utterance_id,
                        revision,
                        hypothesis,
                        stable_text,
                    )
                elif message_type == "final":
                    text = sanitize_asr_transcript(str(payload.get("text") or ""))
                    if is_non_speech_transcript(text):
                        error: BaseException = NoSpeechDetected(
                            "WhisperKit returned an empty transcript"
                        )
                        if not utterance.future.done():
                            utterance.future.set_exception(error)
                        continue
                    if not utterance.future.done():
                        utterance.future.set_result(
                            EngineHypothesis(
                                text=text,
                                final=True,
                                provider=self.provider,
                                utterance_id=utterance_id,
                                confidence=None,
                                start_seconds=utterance.started_at,
                                asr_latency_ms=(
                                    int(payload["decode_ms"])
                                    if payload.get("decode_ms") is not None
                                    else None
                                ),
                                first_token_ms=payload.get("first_token_ms"),
                                first_stable_token_ms=payload.get(
                                    "first_stable_token_ms"
                                ),
                                chunk_inference_ms=payload.get("chunk_inference_ms"),
                                endpoint_to_final_ms=payload.get(
                                    "endpoint_to_final_ms"
                                ),
                                token_posterior_mean=payload.get(
                                    "token_posterior_mean"
                                ),
                                token_posterior_p20=payload.get("token_posterior_p20"),
                                token_posterior_min=payload.get("token_posterior_min"),
                                audio_coverage_ratio=payload.get(
                                    "audio_coverage_ratio"
                                ),
                                transcript_revision_rate=payload.get(
                                    "transcript_revision_rate"
                                ),
                                stable_tokens=self._stable_tokens(
                                    payload, utterance.started_at
                                ),
                            )
                        )
                elif message_type == "error" and not utterance.future.done():
                    if not utterance.started.done():
                        utterance.started.set_exception(
                            RuntimeError(
                                str(payload.get("detail") or "Streaming ASR failed")
                            )
                        )
                    utterance.future.set_exception(
                        RuntimeError(
                            str(payload.get("detail") or "WhisperKit streaming failed")
                        )
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            for utterance in self._utterances.values():
                if not utterance.started.done():
                    utterance.started.set_exception(exc)
                if not utterance.future.done():
                    utterance.future.set_exception(exc)


class CpuWhisperClient:
    """Local 16 kHz utterances. No audio files, model downloads or cloud ASR."""

    model = "faster-whisper-small-int8"
    # Each decode processes a full Whisper window. Keep CPU time for finals.
    final_only = True

    def __init__(self, path: str) -> None:
        from faster_whisper import WhisperModel

        self.decoder = WhisperModel(
            path, device="cpu", compute_type="int8", cpu_threads=6, local_files_only=True,
        )

    async def transcribe(
        self, pcm: bytes, locale: str, prompt: str | None = None, *, start_seconds: float = 0.0,
    ) -> EngineHypothesis:
        if not pcm or len(pcm) % 2:
            raise NoSpeechDetected("Expected complete PCM16 samples")

        def decode():
            samples = _numpy.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
            chunks, _ = self.decoder.transcribe(
                samples, language=locale.split("-", 1)[0], beam_size=3, temperature=0,
                without_timestamps=True, word_timestamps=True, condition_on_previous_text=False,
            )
            text, tokens = [], []
            duration = len(samples) / 16_000
            for chunk in chunks:
                text.append(chunk.text.strip())
                for word in chunk.words or ():
                    if not word.word.strip() or not 0 <= word.start < word.end or word.start >= duration:
                        continue
                    tokens.append(StableAsrToken(
                        text=word.word.strip(),
                        start_seconds=start_seconds + word.start,
                        end_seconds=start_seconds + min(word.end, duration),
                    ))
            return " ".join(text).strip(), tokens

        started = time.monotonic()
        text, tokens = await asyncio.to_thread(decode)
        if not text or is_non_speech_transcript(text):
            raise NoSpeechDetected("Whisper returned no speech")
        return EngineHypothesis(
            text=text, final=True, provider=f"whisper-cpu:{self.model}", stable_tokens=tokens,
            asr_latency_ms=round((time.monotonic() - started) * 1000),
        )


class LocalWhisperKitClient:
    """Uses Argmax's local OpenAI-compatible server without writing audio to disk."""

    def __init__(self) -> None:
        self.base_url = local_sidecar_url(
            os.getenv("WHISPERKIT_URL", "http://127.0.0.1:50060"),
            name="WHISPERKIT_URL",
        )
        self.model = os.getenv("WHISPERKIT_MODEL", "large-v3-v20240930_626MB")
        self.timeout = float(os.getenv("WHISPERKIT_TIMEOUT_SECONDS", "20"))
        self._request_lock = asyncio.Lock()
        self._inflight: asyncio.Task[EngineHypothesis] | None = None
        self._circuit_open_until = 0.0
        self.circuit_cooldown_seconds = max(
            3.0,
            float(os.getenv("WHISPERKIT_CIRCUIT_SECONDS", "8")),
        )
        self._restart_lock = asyncio.Lock()
        self._streaming_available = False
        self._consecutive_timeouts = 0
        self._process: asyncio.subprocess.Process | None = None
        self._lifecycle_lock = asyncio.Lock()
        self.root = Path(__file__).resolve().parents[2]

    @property
    def streaming_available(self) -> bool:
        return self._streaming_available

    @property
    def stream_url(self) -> str:
        configured = os.getenv("WHISPERKIT_STREAM_URL", "").strip()
        if configured:
            parsed = urlsplit(configured)
            if parsed.scheme not in {"ws", "wss"} or parsed.hostname not in {
                "127.0.0.1",
                "::1",
                "localhost",
            }:
                raise ValueError(
                    "WHISPERKIT_STREAM_URL must use a loopback WebSocket URL"
                )
            return configured
        parsed = urlsplit(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/v1/audio/stream"

    async def status(self) -> dict:
        circuit_open = time.monotonic() < self._circuit_open_until
        request_busy = self._inflight is not None and not self._inflight.done()
        if circuit_open:
            available = False
            self._streaming_available = False
        else:
            payload: dict = {}
            try:
                async with httpx.AsyncClient(timeout=0.5) as client:
                    response = await client.get(f"{self.base_url}/health")
                    available = response.status_code < 500
                    if available:
                        try:
                            payload = response.json()
                        except (TypeError, ValueError):
                            payload = {}
            except Exception:
                try:
                    async with httpx.AsyncClient(timeout=0.5) as client:
                        response = await client.get(f"{self.base_url}/v1/models")
                        available = response.status_code < 500
                except Exception:
                    available = False
            self._streaming_available = bool(
                available
                and str(payload.get("streaming_pcm", "")).lower()
                in {"1", "true", "yes"}
            )
        binary = (
            self.root
            / "native"
            / "whisperkit-edge"
            / ".build"
            / "release"
            / "iltp-whisperkit-edge"
        )
        configured_model = os.getenv("WHISPERKIT_MODEL_PATH", "").strip()
        model_path = (
            Path(configured_model).expanduser()
            if configured_model
            else self.root
            / "models"
            / "huggingface"
            / "models"
            / "argmaxinc"
            / "whisperkit-coreml"
            / f"openai_whisper-{self.model}"
        )
        configured = bool(
            available
            or (
                binary.is_file()
                and os.access(binary, os.X_OK)
                and model_path.is_dir()
            )
        )
        reason = None
        if not configured:
            if not binary.is_file() or not os.access(binary, os.X_OK):
                reason = "WhisperKit runtime is not built"
            elif not model_path.is_dir():
                reason = "WhisperKit model is not installed"
        return {
            "available": available,
            "configured": configured,
            "provider": "whisperkit",
            "model": self.model,
            "url": self.base_url,
            "reason": reason,
            "circuit_open": circuit_open,
            "request_busy": request_busy,
            "streaming_pcm": self._streaming_available,
        }

    async def open_pcm_stream(self) -> WhisperKitPCMStream:
        if not self._streaming_available:
            raise RuntimeError("WhisperKit PCM streaming is unavailable")
        return await WhisperKitPCMStream.open(
            self.stream_url,
            f"whisperkit-stream:{self.model}",
        )

    async def ensure_recovery_running(self) -> bool:
        status = await self.status()
        if status.get("available"):
            return True
        launcher = self.root / "scripts" / "start_whisperkit_server.sh"
        if not launcher.exists():
            return False
        async with self._lifecycle_lock:
            if self._process is None or self._process.returncode is not None:
                try:
                    self._process = await asyncio.create_subprocess_exec(
                        str(launcher),
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                except OSError:
                    self._process = None
                    return False
        deadline = asyncio.get_running_loop().time() + max(
            5.0,
            float(os.getenv("WHISPERKIT_WARMUP_TIMEOUT_SECONDS", "45")),
        )
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.5)
            if (await self.status()).get("available"):
                return True
            if self._process is not None and self._process.returncode is not None:
                return False
        return False

    async def stop_recovery(self) -> None:
        async with self._lifecycle_lock:
            process = self._process
            self._process = None
            if process is None or process.returncode is not None:
                return
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=4)
            except TimeoutError:
                process.kill()
                await process.wait()

    async def transcribe(
        self,
        pcm: bytes,
        locale: str = "ar-SA",
        prompt: str | None = None,
    ) -> EngineHypothesis:
        # Cancelling the HTTP caller does not necessarily cancel Core ML work
        # already accepted by the Swift sidecar. Keep that detached request as
        # the one authoritative in-flight decode and wait for it to finish
        # before submitting another, otherwise stale partials can flood the
        # sidecar and starve finals.
        if time.monotonic() < self._circuit_open_until:
            raise RuntimeError("WhisperKit recovery is in progress")
        async with self._request_lock:
            previous = self._inflight
            if previous is not None and not previous.done():
                try:
                    await asyncio.shield(previous)
                except (Exception, asyncio.CancelledError):
                    if asyncio.current_task() is not None and (
                        asyncio.current_task().cancelling()
                    ):
                        raise
            if time.monotonic() < self._circuit_open_until:
                raise RuntimeError("WhisperKit recovery is in progress")
            task = asyncio.create_task(self._transcribe_once(pcm, locale, prompt))
            task.add_done_callback(self._request_finished)
            self._inflight = task
            try:
                return await asyncio.shield(task)
            finally:
                if task.done() and self._inflight is task:
                    self._inflight = None

    async def _transcribe_once(
        self,
        pcm: bytes,
        locale: str,
        prompt: str | None,
    ) -> EngineHypothesis:
        started = time.perf_counter()
        stream = await WhisperKitPCMStream.open(
            self.stream_url,
            f"whisperkit:{self.model}",
        )
        utterance_id: str | None = None

        async def ignore_partial(
            _utterance_id: str,
            _hypothesis: EngineHypothesis,
            _stable_text: str,
        ) -> None:
            return None

        try:
            utterance_id = await stream.start_utterance(
                locale=locale,
                prompt=prompt,
                on_partial=ignore_partial,
                started_at=0.0,
            )
            for offset in range(0, len(pcm), 32_000):
                await stream.append(utterance_id, pcm[offset : offset + 32_000])
            result = await stream.finalize(utterance_id, timeout=self.timeout)
            result.asr_latency_ms = int((time.perf_counter() - started) * 1000)
            return result
        finally:
            if utterance_id is not None:
                await stream.discard(utterance_id)
            await stream.close()

    def _request_finished(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        try:
            error = task.exception()
        except (Exception, asyncio.CancelledError):
            error = RuntimeError("WhisperKit request failed")
        if error is None:
            self._circuit_open_until = 0.0
            self._consecutive_timeouts = 0
            return
        if isinstance(error, NoSpeechDetected):
            self._circuit_open_until = 0.0
            self._consecutive_timeouts = 0
            return
        self._open_circuit()
        if isinstance(error, httpx.TimeoutException):
            self._consecutive_timeouts += 1
        else:
            self._consecutive_timeouts = 0
        restart_threshold = max(
            2,
            int(os.getenv("WHISPERKIT_RESTART_TIMEOUT_THRESHOLD", "2")),
        )
        if (
            isinstance(error, httpx.TimeoutException)
            and self._consecutive_timeouts >= restart_threshold
            and (
                os.getenv("WHISPERKIT_AUTO_RESTART", "true").lower()
                not in {"0", "false", "no"}
            )
        ):
            try:
                asyncio.get_running_loop().create_task(self._restart_if_unhealthy())
            except RuntimeError:
                pass

    def _open_circuit(self) -> None:
        self._circuit_open_until = max(
            self._circuit_open_until,
            time.monotonic() + self.circuit_cooldown_seconds,
        )

    async def _restart_sidecar(self) -> None:
        """Replace an unhealthy recovery process without keeping it resident."""
        if os.uname().sysname != "Darwin":
            return
        async with self._restart_lock:
            if self._process is not None:
                await self.stop_recovery()
                await self.ensure_recovery_running()
                return
            # Compatibility for an older installation which still has the
            # recovery adapter registered with launchd.
            try:
                process = await asyncio.create_subprocess_exec(
                    "launchctl",
                    "kickstart",
                    "-k",
                    f"gui/{os.getuid()}/com.iltp.whisperkit",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(process.wait(), timeout=4)
            except (OSError, TimeoutError):
                return

    async def _restart_if_unhealthy(self) -> None:
        """Restart only after repeated timeouts and a failed direct health check."""

        try:
            async with httpx.AsyncClient(timeout=0.8) as client:
                response = await client.get(f"{self.base_url}/health")
            if response.status_code < 500:
                self._circuit_open_until = 0.0
                self._consecutive_timeouts = 0
                return
        except Exception:
            pass
        await self._restart_sidecar()
        self._consecutive_timeouts = 0


class LocalNemotronClient:
    """Nemotron streaming adapter: the FluidAudio sidecar on Apple silicon or
    scripts/nemotron_cuda_server.py on an NVIDIA GPU (same protocol)."""

    def __init__(self) -> None:
        self.base_url = local_sidecar_url(
            os.getenv("NEMOTRON_URL", "http://127.0.0.1:50062"),
            name="NEMOTRON_URL",
        )
        self.model = os.getenv(
            "NEMOTRON_MODEL",
            "nvidia/nemotron-3.5-asr-streaming-0.6b:multilingual-560ms",
        )
        self._streaming_available = False

    @property
    def streaming_available(self) -> bool:
        return self._streaming_available

    @property
    def stream_url(self) -> str:
        configured = os.getenv("NEMOTRON_STREAM_URL", "").strip()
        if configured:
            parsed = urlsplit(configured)
            if parsed.scheme not in {"ws", "wss"} or parsed.hostname not in {
                "127.0.0.1",
                "::1",
                "localhost",
            }:
                raise ValueError(
                    "NEMOTRON_STREAM_URL must use a loopback WebSocket URL"
                )
            return configured
        parsed = urlsplit(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/v1/audio/stream"

    async def status(self) -> dict:
        payload: dict = {}
        try:
            async with httpx.AsyncClient(timeout=0.7) as client:
                response = await client.get(f"{self.base_url}/health")
            available = response.status_code < 500
            if available:
                payload = response.json()
        except Exception:
            available = False
        self._streaming_available = bool(
            available
            and str(payload.get("streaming_pcm", "")).lower() in {"1", "true", "yes"}
        )
        return {
            "available": available and self._streaming_available,
            "provider": "nemotron",
            "model": self.model,
            "url": self.base_url,
            "streaming_pcm": self._streaming_available,
            "chunk_ms": payload.get("chunk_ms", 560),
            "language": payload.get("language", "ar-AR"),
            "model_resident": bool(payload.get("model_resident", available)),
            "manager_pool_size": int(payload.get("manager_pool_size") or 1),
        }

    # One sidecar restart per minute at most, shared by every live stream.
    SIDECAR_RESTART_INTERVAL_SECONDS = 60.0
    _last_sidecar_restart_at = 0.0
    _sidecar_restart_lock: asyncio.Lock | None = None

    async def restart_sidecar(self, *, ready_timeout: float = 120.0) -> bool:
        """Restart a wedged sidecar and wait until it is healthy again.

        A decoder stuck inside Core ML (seen under heavy memory pressure)
        never returns its manager, so every new stream times out at start.
        The process stays alive, so launchd never restarts it, and captions
        stopped for the rest of the session. Restarting the process frees
        both decoders; the live stream then replays its retained audio.
        """
        if LocalNemotronClient._sidecar_restart_lock is None:
            LocalNemotronClient._sidecar_restart_lock = asyncio.Lock()
        async with LocalNemotronClient._sidecar_restart_lock:
            now = time.monotonic()
            if now - LocalNemotronClient._last_sidecar_restart_at < self.SIDECAR_RESTART_INTERVAL_SECONDS:
                return False
            LocalNemotronClient._last_sidecar_restart_at = now
            root = Path(__file__).resolve().parents[2]
            try:
                if sys.platform == "darwin":
                    process = await asyncio.create_subprocess_exec(
                        "launchctl", "kickstart", "-k", f"gui/{os.getuid()}/com.iltp.nemotron",
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(process.wait(), timeout=10)
                else:
                    # The PC (WSL2) runs it from scripts/windows/start_stack.sh.
                    killer = await asyncio.create_subprocess_exec(
                        "pkill", "-f", "scripts.nemotron_cuda_server",
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(killer.wait(), timeout=10)
                    await asyncio.sleep(1.0)
                    log_path = root / "data" / "logs" / "nemotron.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(log_path, "ab") as log:
                        await asyncio.create_subprocess_exec(
                            str(root / "scripts" / "start_nemotron_server.sh"),
                            stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True,
                        )
            except (OSError, TimeoutError):
                return False
            deadline = time.monotonic() + ready_timeout
            await asyncio.sleep(2.0)  # let the old process exit first
            while time.monotonic() < deadline:
                if (await self.status()).get("available"):
                    return True
                await asyncio.sleep(1.0)
            return False

    async def open_pcm_stream(self) -> WhisperKitPCMStream:
        if not self._streaming_available:
            raise RuntimeError("Nemotron PCM streaming is unavailable")
        return await WhisperKitPCMStream.open(
            self.stream_url,
            f"nemotron-stream:{self.model}",
            require_start_ack=True,
        )

    async def transcribe(
        self,
        pcm: bytes,
        locale: str = "ar-SA",
        prompt: str | None = None,
    ) -> EngineHypothesis:
        # Nemotron is deliberately stream-only: submitting a whole utterance
        # here would recreate the redundant batch re-decode being removed.
        raise RuntimeError("Nemotron requires its incremental PCM stream")


class IncompleteVerification(RuntimeError):
    """A usable specialist rejected one result, rather than going offline."""

    def __init__(self, message: str, evidence: dict | None = None) -> None:
        super().__init__(message)
        self.evidence = evidence or {}


class CohereArabicClient:
    """Optional local MLX Cohere Arabic ASR sidecar."""

    def __init__(self) -> None:
        self.base_url = local_sidecar_url(
            os.getenv("COHERE_ASR_URL", "http://127.0.0.1:50061"),
            name="COHERE_ASR_URL",
        )
        self.model = os.getenv(
            "COHERE_ASR_MODEL", "CohereLabs/cohere-transcribe-arabic-07-2026"
        )
        root = Path(__file__).resolve().parents[2]
        self.device_check_path = Path(
            os.getenv(
                "COHERE_DEVICE_CHECK_PATH",
                root / "data" / "device-checks" / "cohere-asr.json",
            )
        )
        self._request_lock = asyncio.Lock()
        self._inflight: asyncio.Task[EngineHypothesis] | None = None
        self._realtime_factors: deque[float] = deque(maxlen=32)
        self._circuit_open_until = 0.0
        self.last_error: str | None = None
        self.last_probe_error: str | None = None
        self.circuit_cooldown_seconds = max(
            5.0,
            float(os.getenv("COHERE_ASR_CIRCUIT_SECONDS", "30")),
        )
        self._process: asyncio.subprocess.Process | None = None
        self._adaptive_sessions: set[str] = set()
        self._idle_unload_task: asyncio.Task | None = None
        self._recovery_task: asyncio.Task | None = None
        self._lifecycle_lock = asyncio.Lock()
        self.root = Path(__file__).resolve().parents[2]

    def _device_check(self) -> dict:
        try:
            payload = json.loads(self.device_check_path.read_text(encoding="utf-8"))
            valid = (
                payload.get("model") == self.model
                and float(payload["realtime_factor"]) <= 0.7
                and float(payload["live_stack_memory_gb"]) <= 12
                and bool(payload.get("passed"))
            )
            return {**payload, "valid": valid}
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return {"valid": False}

    async def status(self) -> dict:
        install_marker = self.root / "data" / "installs" / "cohere-asr.json"
        configured = bool(
            self.base_url
            and install_marker.exists()
            and self._device_check().get("valid")
        )
        if not self.base_url:
            return {
                "available": False,
                "server_available": False,
                "configured": False,
                "model": self.model,
                "device_check": self._device_check(),
                "provider": COHERE_PROVIDER,
                "url": None,
            }
        circuit_open = time.monotonic() < self._circuit_open_until
        request_busy = self._inflight is not None and not self._inflight.done()
        if request_busy:
            available = True  # An accepted verification is queued, not unavailable.
        elif circuit_open:
            available = False
        else:
            try:
                async with httpx.AsyncClient(timeout=0.5) as client:
                    response = await client.get(f"{self.base_url}/v1/models")
                available = response.status_code < 500
            except httpx.TimeoutException:
                # The sidecar decodes on its event loop, so it cannot answer a
                # health probe while busy with another request. A slow answer
                # means busy, not down; a refused connection means down.
                # Treating busy as down sent healthy captions to the fallback
                # 1-3 times per sermon.
                available = True
            except Exception as exc:
                available = False
                self.last_probe_error = f"{type(exc).__name__}: {' '.join(str(exc).split())[:120]}"
        device_check = self._device_check()
        return {
            "available": available and device_check["valid"],
            "server_available": available,
            # The specialist is intentionally stopped outside a Verified
            # session. Report installation separately so a healthy on-demand
            # setup is not presented to the operator as "not configured".
            "configured": configured,
            "model": self.model,
            "device_check": device_check,
            "provider": COHERE_PROVIDER,
            "url": self.base_url,
            "circuit_open": circuit_open,
            "request_busy": request_busy,
            "last_error": self.last_error if circuit_open else self.last_probe_error,
            "adaptive_sessions": len(self._adaptive_sessions),
        }

    async def warm_for_session(self, session_id: str) -> bool:
        """Start and warm the optional specialist only for adaptive sessions."""
        self._adaptive_sessions.add(session_id)
        if self._idle_unload_task is not None:
            self._idle_unload_task.cancel()
            self._idle_unload_task = None
        if not self._device_check().get("valid"):
            return False
        install_marker = self.root / "data" / "installs" / "cohere-asr.json"
        launcher = self.root / "scripts" / "start_cohere_asr_server.sh"
        if not install_marker.exists() or not launcher.exists():
            return False
        current = await self.status()
        if current.get("server_available"):
            return True
        async with self._lifecycle_lock:
            if self._process is None or self._process.returncode is not None:
                # Keep the sidecar's own output: a crash or watchdog exit
                # mid-khutbah is otherwise impossible to diagnose.
                log_path = self.root / "data" / "logs" / "cohere-asr.log"
                try:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = open(log_path, "ab")
                except OSError:
                    log = None
                try:
                    self._process = await asyncio.create_subprocess_exec(
                        str(launcher),
                        stdout=log or asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.STDOUT if log else asyncio.subprocess.DEVNULL,
                    )
                except OSError:
                    self._process = None
                    return False
                finally:
                    if log is not None:
                        log.close()
        deadline = asyncio.get_running_loop().time() + max(
            5.0,
            float(os.getenv("COHERE_WARMUP_TIMEOUT_SECONDS", "45")),
        )
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.5)
            status = await self.status()
            if status.get("server_available"):
                return True
            if self._process is not None and self._process.returncode is not None:
                return False
        return False

    async def release_session(self, session_id: str) -> None:
        self._adaptive_sessions.discard(session_id)
        if self._adaptive_sessions:
            return
        if self._idle_unload_task is not None:
            self._idle_unload_task.cancel()
            self._idle_unload_task = None
        await self.stop()

    async def _stop_after_idle(self) -> None:
        try:
            await asyncio.sleep(
                max(1.0, float(os.getenv("COHERE_IDLE_UNLOAD_SECONDS", "300")))
            )
            if not self._adaptive_sessions:
                await self.stop()
        except asyncio.CancelledError:
            return

    async def stop(self) -> None:
        recovery = self._recovery_task
        self._recovery_task = None
        if recovery is not None and recovery is not asyncio.current_task():
            recovery.cancel()
            await asyncio.gather(recovery, return_exceptions=True)
        async with self._lifecycle_lock:
            process = self._process
            self._process = None
            if process is None or process.returncode is not None:
                return
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=4)
            except TimeoutError:
                process.kill()
                await process.wait()

    def _decode_budget(self, audio_seconds: float) -> float:
        observed = sorted(self._realtime_factors)
        p95 = (
            observed[min(len(observed) - 1, int(len(observed) * 0.95))]
            if observed
            else float(self._device_check().get("realtime_factor", 0) or 0)
        )
        factor = max(0.35, p95 * 3.0)
        return min(45.0, max(8.0, 5.0 + audio_seconds * factor))

    async def transcribe(
        self,
        pcm: bytes,
        locale: str = "ar-SA",
        prompt: str | None = None,
        *,
        baseline_text: str = "",
    ) -> EngineHypothesis:
        if not self.base_url:
            raise RuntimeError("Cohere Arabic sidecar is not configured")
        if time.monotonic() < self._circuit_open_until:
            raise RuntimeError("Cohere finalizer circuit is open")
        queued_at = time.perf_counter()
        async with inference_scheduler.verification.lease(), self._request_lock:
            queue_wait_ms = int((time.perf_counter() - queued_at) * 1000)
            if self._inflight is not None and not self._inflight.done():
                # A cancelled caller may leave accepted inference finishing.
                # Wait for it; do not turn normal queueing into a circuit failure.
                await asyncio.gather(asyncio.shield(self._inflight), return_exceptions=True)
            try:
                transcription = self._transcribe_once(
                    pcm,
                    locale,
                    baseline_text=baseline_text,
                )
            except TypeError as exc:
                # Preserve compatibility with injected/legacy adapters that
                # implement the original two-argument private hook.
                if "baseline_text" not in str(exc):
                    raise
                transcription = self._transcribe_once(pcm, locale)
            task = asyncio.create_task(transcription)
            task.add_done_callback(self._request_finished)
            self._inflight = task
            try:
                result = await asyncio.shield(task)
                return result.model_copy(
                    update={"verification_queue_wait_ms": queue_wait_ms}
                )
            except IncompleteVerification as exc:
                exc.evidence.setdefault("queue_wait_ms", queue_wait_ms)
                raise
            except asyncio.CancelledError:
                raise
            finally:
                if task.done() and self._inflight is task:
                    self._inflight = None

    async def _transcribe_once(
        self,
        pcm: bytes,
        locale: str,
        *,
        baseline_text: str = "",
    ) -> EngineHypothesis:
        started = time.perf_counter()
        audio_seconds = len(pcm) / 32_000
        decode_budget = self._decode_budget(audio_seconds)
        wav_bytes = pcm_to_wav(pcm)
        try:
            # This is an emergency local-sidecar transport guard, not a normal
            # semantic-unit deadline. Verified mode awaits every request; the
            # generous ceiling only prevents a crashed socket from blocking a
            # complete session forever.
            request_timeout = decode_budget + 3.0
            async with httpx.AsyncClient(timeout=request_timeout) as client:
                response = await client.post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    data={
                        "model": self.model,
                        "language": locale.split("-", 1)[0],
                        "response_format": "json",
                        "baseline_text": baseline_text,
                        "deadline_seconds": f"{decode_budget:.3f}",
                    },
                    files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
                )
                response.raise_for_status()
                payload = response.json()
        finally:
            wav_bytes = b""
        evidence = {
            "audio_complete": bool(payload.get("audio_complete", True)),
            "decoded_windows": int(payload.get("decoded_windows", 0) or 0),
            "retried_windows": int(payload.get("retried_windows", 0) or 0),
            "decode_ms": round(
                float(payload.get("elapsed_seconds", 0) or 0) * 1000
            ),
            "text": str(payload.get("text") or "").strip(),
        }
        if payload.get("truncated"):
            raise IncompleteVerification(
                "Verification output was truncated; live wording is retained",
                evidence,
            )
        if payload.get("audio_complete") is False:
            raise IncompleteVerification(
                "Verification did not cover the complete audio interval; live wording is retained",
                evidence,
            )
        text = reattach_conjunctions(str(payload.get("text") or "").strip())
        if is_non_speech_transcript(text):
            raise NoSpeechDetected("Cohere Arabic returned no speech")
        realtime_factor = float(payload.get("realtime_factor", 0) or 0)
        if realtime_factor > 0:
            self._realtime_factors.append(realtime_factor)
        return EngineHypothesis(
            text=text,
            final=True,
            provider=f"cohere:{self.model}",
            confidence=None,
            asr_latency_ms=int((time.perf_counter() - started) * 1000),
            verification_audio_complete=evidence["audio_complete"],
            verification_content_doubt=bool(
                payload.get("content_doubt")
                or payload.get("baseline_omission")
                or payload.get("critical_content_loss")
            ),
            verification_decoded_windows=evidence["decoded_windows"],
            verification_retried_windows=evidence["retried_windows"],
            verification_decode_ms=round(
                float(payload.get("elapsed_seconds", 0) or 0) * 1000
            ),
        )

    def _open_circuit(self) -> None:
        self._circuit_open_until = max(
            self._circuit_open_until,
            time.monotonic() + self.circuit_cooldown_seconds,
        )

    def _schedule_recovery(self) -> None:
        if (
            not self._adaptive_sessions
            or (self._recovery_task is not None and not self._recovery_task.done())
        ):
            return

        async def recover() -> None:
            delay = 1.0
            try:
                while self._adaptive_sessions:
                    await asyncio.sleep(delay)
                    for session_id in tuple(self._adaptive_sessions):
                        try:
                            if await self.warm_for_session(session_id):
                                self._circuit_open_until = 0.0
                                return
                        except Exception:
                            continue
                    delay = min(15.0, delay * 2.0)
            finally:
                self._recovery_task = None

        self._recovery_task = asyncio.create_task(recover())

    def _request_finished(self, task: asyncio.Task) -> None:
        if task.cancelled():
            self._open_circuit()
            return
        try:
            error = task.exception()
        except (Exception, asyncio.CancelledError):
            error = RuntimeError("Cohere finalizer request failed")
        if error is None:
            self._circuit_open_until = 0.0
        elif isinstance(error, (NoSpeechDetected, IncompleteVerification)):
            self._circuit_open_until = 0.0
        else:
            self.last_error = f"{type(error).__name__}: {' '.join(str(error).split())[:120]}"
            self._open_circuit()
            self._schedule_recovery()


class LocalTtsClient:
    """Local Qwen3-TTS sidecar that speaks published translations.

    Started on demand for sessions with spoken translation and stopped a few
    minutes after the last one ends, so its memory comes back after the
    khutbah. Speech is optional: when the sidecar fails, the circuit opens,
    speech pauses and captions continue.
    """

    sample_rate = 24_000

    @staticmethod
    def max_languages() -> int:
        """Languages this machine can speak at once without falling behind.

        On the M1 Pro (MLX), German fell 21 -> 29 s behind the captions in the
        first live test with English and German together next to Nemotron and
        Cohere, so a Mac speaks one language. A CUDA PC may speak both.
        """
        configured = os.getenv("TTS_MAX_LANGUAGES", "").strip()
        if configured.isdigit():
            return max(1, min(2, int(configured)))
        return 1 if sys.platform == "darwin" else 2

    def __init__(self) -> None:
        self.base_url = local_sidecar_url(
            os.getenv("TTS_URL", "http://127.0.0.1:50063"),
            name="TTS_URL",
        )
        self.root = Path(__file__).resolve().parents[2]
        self.install_marker = self.root / "data" / "installs" / "tts.json"
        self.launcher = self.root / "scripts" / "start_tts_server.sh"
        self.circuit_cooldown_seconds = max(
            2.0, float(os.getenv("TTS_CIRCUIT_SECONDS", "15"))
        )
        self._circuit_open_until = 0.0
        self.last_error: str | None = None
        self._health: dict = {}
        self._process: asyncio.subprocess.Process | None = None
        self._sessions: set[str] = set()
        self._idle_unload_task: asyncio.Task | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._active_requests = 0

    def configured(self) -> bool:
        return self.install_marker.exists() and self.launcher.exists()

    async def status(self) -> dict:
        circuit_open = time.monotonic() < self._circuit_open_until
        server_available = False
        ready = False
        try:
            async with httpx.AsyncClient(timeout=0.5) as client:
                response = await client.get(f"{self.base_url}/health")
            if response.status_code < 500:
                server_available = True
                self._health = response.json()
                ready = bool(self._health.get("ready"))
        except httpx.TimeoutException:
            # A sidecar busy synthesizing may answer health late: busy, not down.
            server_available = self._active_requests > 0
            ready = server_available and bool(self._health.get("ready"))
        except Exception:
            pass
        return {
            "available": ready and not circuit_open,
            "server_available": server_available,
            "configured": self.configured(),
            "provider": self._health.get("provider", "qwen3-tts"),
            "model": self._health.get("model"),
            "sample_rate": int(self._health.get("sample_rate", self.sample_rate)),
            "url": self.base_url,
            "circuit_open": circuit_open,
            "last_error": self.last_error,
            "speech_sessions": len(self._sessions),
            "max_languages": self.max_languages(),
        }

    async def warm_for_session(self, session_id: str) -> bool:
        """Start the sidecar for a session with spoken translation."""
        self._sessions.add(session_id)
        if self._idle_unload_task is not None:
            self._idle_unload_task.cancel()
            self._idle_unload_task = None
        if (await self.status()).get("available"):
            return True
        if not self.configured():
            return False
        async with self._lifecycle_lock:
            if self._process is None or self._process.returncode is not None:
                log_path = self.root / "data" / "logs" / "tts.log"
                try:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = open(log_path, "ab")
                except OSError:
                    log = None
                try:
                    self._process = await asyncio.create_subprocess_exec(
                        str(self.launcher),
                        stdout=log or asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.STDOUT if log else asyncio.subprocess.DEVNULL,
                    )
                except OSError:
                    self._process = None
                    return False
                finally:
                    if log is not None:
                        log.close()
        deadline = asyncio.get_running_loop().time() + max(
            5.0, float(os.getenv("TTS_WARMUP_TIMEOUT_SECONDS", "90"))
        )
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.5)
            status = await self.status()
            if status.get("server_available") and self._health.get("ready"):
                self._circuit_open_until = 0.0
                return True
            if self._process is not None and self._process.returncode is not None:
                return False
        return False

    async def release_session(self, session_id: str) -> None:
        self._sessions.discard(session_id)
        if self._sessions or self._idle_unload_task is not None:
            return
        self._idle_unload_task = asyncio.create_task(self._stop_after_idle())

    async def _stop_after_idle(self) -> None:
        try:
            await asyncio.sleep(max(1.0, float(os.getenv("TTS_IDLE_UNLOAD_SECONDS", "300"))))
            if not self._sessions:
                await self.stop()
        except asyncio.CancelledError:
            return
        finally:
            if self._idle_unload_task is asyncio.current_task():
                self._idle_unload_task = None

    async def stop(self) -> None:
        idle = self._idle_unload_task
        if idle is not None and idle is not asyncio.current_task():
            idle.cancel()
            self._idle_unload_task = None
        async with self._lifecycle_lock:
            process = self._process
            self._process = None
            if process is None or process.returncode is not None:
                return
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=4)
            except TimeoutError:
                process.kill()
                await process.wait()

    async def register_voice(self, voice_id: str, wav: bytes) -> None:
        """Give the sidecar a consented reference sample; it caches the embedding."""
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/v1/voices",
                data={"voice_id": voice_id},
                files={"file": ("reference.wav", wav, "audio/wav")},
            )
            response.raise_for_status()

    async def forget_voice(self, voice_id: str) -> None:
        """Drop a deleted profile from a running sidecar; nothing to do if it is stopped."""
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                await client.delete(f"{self.base_url}/v1/voices/{voice_id}")
        except httpx.HTTPError:
            pass

    async def speak(
        self,
        text: str,
        language: str,
        voice_id: str | None = None,
        speed: float = 1.0,
    ):
        """Yield raw PCM16 mono 24 kHz chunks as the sidecar synthesizes them."""
        if time.monotonic() < self._circuit_open_until:
            raise RuntimeError("Spoken translation circuit is open")
        self._active_requests += 1
        try:
            timeout = httpx.Timeout(10.0, read=max(10.0, len(text) / 5))
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/v1/speech",
                    json={"text": text, "language": language, "voice_id": voice_id, "speed": speed},
                ) as response:
                    response.raise_for_status()
                    carry = b""
                    async for chunk in response.aiter_bytes():
                        data = carry + chunk
                        whole = len(data) - len(data) % 2
                        carry = data[whole:]
                        if whole:
                            yield data[:whole]
            self._circuit_open_until = 0.0
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {' '.join(str(exc).split())[:120]}"
            self._circuit_open_until = time.monotonic() + self.circuit_cooldown_seconds
            raise
        finally:
            self._active_requests -= 1

    def retry_after_seconds(self) -> float:
        return max(0.5, self._circuit_open_until - time.monotonic())


class SpeechmaticsBatchClient:
    """Use the proven v1 Speechmatics adapter as a v2 cloud finalizer."""

    def __init__(self) -> None:
        from .asr import speechmatics

        self.service = speechmatics
        self.model = os.getenv("SPEECHMATICS_MODEL", "enhanced")

    async def status(self) -> dict:
        status = self.service.status()
        return {
            **status,
            "provider": "speechmatics",
            "server_available": status.get("available", False),
        }

    async def transcribe(
        self,
        pcm: bytes,
        locale: str = "ar-SA",
        prompt: str | None = None,
    ) -> EngineHypothesis:
        del prompt
        if not pcm:
            raise NoSpeechDetected("Speechmatics received no audio")
        started = time.perf_counter()
        result = await asyncio.to_thread(
            self.service.transcribe,
            pcm_to_wav(pcm),
            locale.split("-", 1)[0],
        )
        text = str(result.get("text") or "").strip()
        if not text:
            raise NoSpeechDetected("Speechmatics returned no speech")
        return EngineHypothesis(
            text=text,
            final=True,
            provider=f"speechmatics:{self.model}",
            confidence=result.get("confidence"),
            asr_latency_ms=int((time.perf_counter() - started) * 1000),
        )

def _previous_arabic(previous_context: str | None) -> str:
    """Return the previous caption's Arabic from the pipeline context block."""

    for line in (previous_context or "").splitlines():
        if line.startswith("Previous Arabic:"):
            return line.removeprefix("Previous Arabic:").strip()
    return ""


class TranslationProviderSet:
    def __init__(self) -> None:
        self.cloud_router = TranslationRouter()
        self.local_url = local_sidecar_url(
            os.getenv(
                "HY_MT_URL",
                os.getenv(
                    "HUNYUAN_TRANSLATION_URL",
                    "http://127.0.0.1:8081",
                ),
            ),
            name="HY_MT_URL",
        )
        self.local_model = os.getenv("HY_MT_MODEL", "tencent/Hy-MT2-1.8B-GGUF")
        model = self.local_model.casefold()
        size = "7b" if "7b" in model else "1.8b"
        self.provider_name = f"hy-mt2-{size}-q4" if "mt2" in model else f"hy-mt1.5-{size}-q4"
        self.local_total_timeout_seconds = max(
            3.0,
            float(os.getenv("HY_MT_TOTAL_TIMEOUT_SECONDS", "12")),
        )
        self.local_attempt_timeout_seconds = max(
            2.0,
            min(
                self.local_total_timeout_seconds,
                float(os.getenv("HY_MT_ATTEMPT_TIMEOUT_SECONDS", "7")),
            ),
        )
        self.local_max_attempts = max(
            1,
            min(3, int(os.getenv("HY_MT_MAX_ATTEMPTS", "2"))),
        )
        self.suggestion_timeout_seconds = max(
            2.0,
            float(os.getenv("HY_MT_SUGGESTION_TIMEOUT_SECONDS", "6")),
        )
        # One semantic bundle owns both llama.cpp slots at a time. This keeps
        # older captions ahead of newer ones while allowing English and German
        # for that caption to decode concurrently on their dedicated slots.
        self._translation_batch_lock = asyncio.Lock()
        self._libre_status_cache: tuple[float, bool] | None = None
        # "auto" falls back to local Hy-MT when the cloud translator fails
        # (quota, outage) and skips the cloud until this monotonic time.
        # Per cloud provider: skip it until then after it failed outright.
        self._cloud_retry_at: dict[str, float] = {}
        self._deepl_usage_cache: tuple[float, dict | None] | None = None
        root = Path(__file__).resolve().parents[2]
        configured_acceptance_path = Path(
            os.getenv(
                "HY_MT_LICENSE_ACCEPTANCE_PATH",
                root / "data" / "licenses" / "hy-mt2.accepted.json",
            )
        )
        # The venue services normally start from the repository root, while
        # CI and packaged launchers may use another working directory. Treat a
        # configured relative path as repository-relative so license state
        # cannot disappear merely because the process cwd changed.
        self.hy_mt_acceptance_path = (
            configured_acceptance_path
            if configured_acceptance_path.is_absolute()
            else root / configured_acceptance_path
        )
        self.hy_mt_legacy_acceptance_path = (
            root / "data" / "licenses" / "hy-mt1.5.accepted.json"
        )
        self.terminology = {
            locale: self._load_terminology(locale) for locale in TARGET_LANGUAGE_NAMES
        }

    async def local_status(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=0.5) as client:
                response = await client.get(f"{self.local_url}/v1/models")
            available = response.status_code < 500
        except Exception:
            available = False
        return {
            "available": available,
            "provider": "hy-mt2"
            if "mt2" in self.local_model.casefold()
            else "hy-mt-1.5",
            "model": self.local_model,
            "license_accepted": (self._license_accepted()),
            "license_acceptance_path": str(self.hy_mt_acceptance_path),
        }

    async def engine_statuses(self) -> dict[str, dict]:
        """Return fast, side-effect-free availability for every UI choice."""
        local = await self.local_status()
        configured = {
            "deepl": bool(os.getenv("DEEPL_API_KEY")),
            "microsoft": bool(
                os.getenv("MICROSOFT_TRANSLATOR_KEY")
                and os.getenv("MICROSOFT_TRANSLATOR_REGION")
            ),
            "google": bool(os.getenv("GOOGLE_TRANSLATE_API_KEY")),
            "libretranslate": bool(os.getenv("LIBRETRANSLATE_URL")),
            "smartcat": bool(
                os.getenv("SMARTCAT_ACCOUNT_ID")
                and os.getenv("SMARTCAT_API_KEY")
                and os.getenv("SMARTCAT_PROFILE_ID")
            ),
        }
        reasons = {
            "deepl": "DEEPL_API_KEY is not configured",
            "microsoft": "Microsoft Translator key and region are not configured",
            "google": "GOOGLE_TRANSLATE_API_KEY is not configured",
            "libretranslate": "LIBRETRANSLATE_URL is not configured",
            "smartcat": "Smartcat account, API key, and profile are not configured",
        }
        available = dict(configured)
        if configured["libretranslate"]:
            cached = self._libre_status_cache
            if cached is not None and time.monotonic() - cached[0] < 15:
                available["libretranslate"] = cached[1]
            else:
                reachable = False
                try:
                    base_url = os.environ["LIBRETRANSLATE_URL"].strip().rstrip("/")
                    async with httpx.AsyncClient(timeout=0.5) as client:
                        response = await client.get(f"{base_url}/languages")
                    languages = response.json() if response.status_code < 500 else []
                    reachable = isinstance(languages, list) and any(
                        isinstance(item, dict)
                        and item.get("code") == "ar"
                        and "en" in item.get("targets", [])
                        for item in languages
                    )
                except Exception:
                    reachable = False
                self._libre_status_cache = (time.monotonic(), reachable)
                available["libretranslate"] = reachable
            if not available["libretranslate"]:
                reasons["libretranslate"] = (
                    "The configured LibreTranslate endpoint is not reachable"
                )
        engines = {
            "local": {
                **local,
                "configured": local.get("license_accepted", False),
                "reason": None
                if local.get("available") and local.get("license_accepted")
                else "Hy-MT2 is unavailable or its license has not been accepted",
            }
        }
        for name, is_configured in configured.items():
            engines[name] = {
                "available": available[name],
                "configured": is_configured,
                "provider": name,
                "model": name,
                "reason": None if available[name] else reasons[name],
            }
        # Only what automatic translation really tries: Smartcat is never in its
        # order, and the local model refuses to run before its license is accepted.
        engines["auto"] = {
            "available": self._local_ready(local) or any(
                available[name] for name in TranslationRouter.CLOUD_ORDER if name != "local"
            ),
            "configured": True,
            "provider": "automatic",
            "model": "Best available provider",
            "reason": None,
        }
        return engines

    @staticmethod
    def _local_ready(local: dict) -> bool:
        return bool(local.get("available") and local.get("license_accepted"))

    async def deepl_usage(self) -> dict | None:
        """DeepL quota, cached for 10 minutes; None when unknown."""

        if not os.getenv("DEEPL_API_KEY"):
            return None
        cached = self._deepl_usage_cache
        if cached is not None and time.monotonic() - cached[0] < 600:
            return cached[1]
        provider = self.cloud_router.providers.get("deepl")
        try:
            usage = await asyncio.wait_for(asyncio.to_thread(provider.usage), timeout=3)
        except Exception:
            usage = None
        self._deepl_usage_cache = (time.monotonic(), usage)
        return usage

    async def engine_ready(self, engine: str, mode: str) -> bool:
        statuses = await self.engine_statuses()
        if engine not in {"local", "auto"} and mode != "cloud_allowed":
            return False
        if engine == "local" or (engine == "auto" and mode == "local_only"):
            return self._local_ready(statuses["local"])
        return bool(statuses.get(engine, {}).get("available"))

    def _resolved_engine(self, session: LiveSession) -> str:
        requested = session.translation_engine
        if requested == "auto":
            if session.mode == "local_only":
                return "local"
            request = TranslationRequest(
                text="availability probe",
                source_lang="ar",
                target_lang=session.target_locale,
                privacy_mode=False,
            )
            return self.cloud_router.select_provider(request, "auto")
        if requested != "local" and session.mode != "cloud_allowed":
            raise RuntimeError(
                f"{requested} translation requires Cloud APIs to be allowed"
            )
        return requested

    def _license_accepted(self) -> bool:
        explicitly_accepted = (
            os.getenv("HY_MT_LICENSE_ACCEPTED", "false").lower() == "true"
        )
        if "mt2" in self.local_model.casefold():
            return self.hy_mt_acceptance_path.exists() or explicitly_accepted
        return bool(
            self.hy_mt_acceptance_path.exists()
            or self.hy_mt_legacy_acceptance_path.exists()
            or explicitly_accepted
        )

    async def translate(
        self,
        text: str,
        session: LiveSession,
        previous_context: str | None = None,
        sacred_replacements: dict[str, dict[str, str]] | None = None,
        usage_text: str | None = None,
    ) -> tuple[str, str]:
        """Compatibility adapter for older single-target callers."""
        locale = session.target_locale
        result = await self.translate_many(
            text,
            session,
            {locale: previous_context} if previous_context else None,
            sacred_replacements,
            usage_text,
        )
        if locale not in result.translations:
            raise RuntimeError(
                result.errors.get(locale, f"{locale} translation unavailable")
            )
        return result.translations[locale], result.providers[locale]

    async def translate_many(
        self,
        text: str,
        session: LiveSession,
        previous_context: dict[TargetLocale, str] | None = None,
        sacred_replacements: dict[str, dict[str, str]] | None = None,
        usage_text: str | None = None,
        on_locale_ready: TranslationReadyCallback | None = None,
        fallback_translations: dict[TargetLocale, str] | None = None,
        recovery_drafts: dict[TargetLocale, str] | None = None,
        recovery_warnings: dict[TargetLocale, list[TranslationWarning]] | None = None,
        priority: int = 0,
        locale_sources: dict[TargetLocale, tuple[str, dict[str, dict[str, str]]]] | None = None,
        source_resolver: Callable | None = None,
    ) -> TranslationBatchResult:
        options = dict(
            previous_context=previous_context, sacred_replacements=sacred_replacements,
            usage_text=usage_text, on_locale_ready=on_locale_ready,
            fallback_translations=fallback_translations, recovery_drafts=recovery_drafts,
            recovery_warnings=recovery_warnings, priority=priority,
            locale_sources=locale_sources, source_resolver=source_resolver,
        )
        if session.translation_engine != "auto":
            return await self._translate_many_once(text, session, **options)
        # Automatic: every cloud provider with a key in order (DeepL, then
        # Microsoft, then Google), then the local model. Only locales that
        # failed outright move on; validation warnings are a quality
        # judgement, not an outage. A provider that failed (quota used up,
        # network down) is skipped for a while instead of failing every caption.
        try:
            first = self._resolved_engine(session)
        except Exception:
            first = "local"
        chain = [first] if first == "local" else [
            name
            for name in TranslationRouter.CLOUD_ORDER
            if name != "local" and self.cloud_router.providers[name].available()
        ]
        if first != "local" and self._license_accepted():
            chain.append("local")
        now = time.monotonic()
        usable = [name for name in chain if self._cloud_retry_at.get(name, 0.0) <= now] or chain[-1:]
        result: TranslationBatchResult | None = None
        pending = list(session.target_locales)
        for index, engine in enumerate(usable):
            attempt = session.model_copy(update={
                "translation_engine": engine, "target_locales": pending, "target_locale": pending[0],
            })
            outcome = await self._translate_many_once(text, attempt, **options)
            failed = [locale for locale in outcome.errors if locale not in outcome.warnings]
            warned = [locale for locale in pending if locale in outcome.warnings]
            if failed and engine != "local":
                self._cloud_retry_at[engine] = time.monotonic() + CLOUD_TRANSLATION_RETRY_SECONDS
            if result is None:
                result = outcome
            else:
                # A clean translation replaces an earlier draft; an earlier
                # draft is kept over a later failure or a later draft.
                drafts, warnings, errors = dict(result.drafts), dict(result.warnings), dict(result.errors)
                for locale in pending:
                    if locale in outcome.translations:
                        drafts.pop(locale, None)
                        warnings.pop(locale, None)
                        errors.pop(locale, None)
                    elif locale in result.warnings:
                        continue
                    elif locale in outcome.warnings:
                        drafts[locale] = outcome.drafts.get(locale, "")
                        warnings[locale] = outcome.warnings[locale]
                        errors[locale] = outcome.errors.get(locale, "")
                    elif locale in outcome.errors:
                        errors[locale] = outcome.errors[locale]
                result = replace(
                    result,
                    translations={**result.translations, **outcome.translations},
                    providers={**result.providers, **outcome.providers},
                    latencies_ms={**result.latencies_ms, **outcome.latencies_ms},
                    errors=errors,
                    drafts=drafts,
                    warnings=warnings,
                )
            # A draft that failed its check (a name, number or negation lost)
            # gets another cloud engine; the weaker local model only covers
            # outright failures.
            following = usable[index + 1] if index + 1 < len(usable) else None
            pending = failed + (warned if following not in {None, "local"} else [])
            if not pending:
                break
        return result

    async def _translate_many_once(
        self,
        text: str,
        session: LiveSession,
        previous_context: dict[TargetLocale, str] | None = None,
        sacred_replacements: dict[str, dict[str, str]] | None = None,
        usage_text: str | None = None,
        on_locale_ready: TranslationReadyCallback | None = None,
        fallback_translations: dict[TargetLocale, str] | None = None,
        recovery_drafts: dict[TargetLocale, str] | None = None,
        recovery_warnings: dict[TargetLocale, list[TranslationWarning]] | None = None,
        priority: int = 0,
        locale_sources: dict[TargetLocale, tuple[str, dict[str, dict[str, str]]]] | None = None,
        source_resolver: Callable | None = None,
    ) -> TranslationBatchResult:
        targets = list(dict.fromkeys(session.target_locales))
        if not targets:
            return TranslationBatchResult({}, {}, {}, {})
        selected_engine = self._resolved_engine(session)
        license_accepted = self._license_accepted()
        if selected_engine == "local" and not license_accepted:
            return TranslationBatchResult(
                translations={},
                providers={},
                latencies_ms={},
                errors={locale: "no_free_engine" for locale in targets},
            )

        request_started = time.perf_counter()
        # Priority 0 is reserved for verified-source ASR. Initial translation,
        # corrections, and suggestions occupy priorities 1-3 respectively.
        gate = (
            inference_scheduler.translation
            if selected_engine == "local"
            else inference_scheduler.cloud_translation
        )
        async with gate.lease(priority + 1):
            if source_resolver is not None:
                text, locale_sources, usage_text = source_resolver()
            queue_wait_ms = int((time.perf_counter() - request_started) * 1000)
            batch_started = time.perf_counter()
            deadline = (
                asyncio.get_running_loop().time() + self.local_total_timeout_seconds
            )
            translations: dict[TargetLocale, str] = {}
            raw_translations: dict[TargetLocale, str] = {}
            # A retry normally requests only the missing locale. Preserve the
            # already approved English caption as a German recovery source so
            # the exceptional EN->DE path remains available on that retry.
            fallback_english = (fallback_translations or {}).get("en")
            if fallback_english:
                pivot_source = self._prepare_german_pivot_source(
                    fallback_english,
                    sacred_replacements,
                )
                if pivot_source:
                    raw_translations["en"] = pivot_source
            providers: dict[TargetLocale, str] = {}
            latencies: dict[TargetLocale, int] = {}
            errors: dict[TargetLocale, str] = {}
            drafts: dict[TargetLocale, str] = {}
            warnings: dict[TargetLocale, list[TranslationWarning]] = {}
            direct_errors: dict[TargetLocale, BaseException] = {}

            async def report_ready(
                locale: TargetLocale,
                translated: str,
                provider: str,
                assembled: bool = False,
            ) -> _DirectTranslationResult:
                try:
                    restored = translated if assembled else self._restore_sacred(
                        translated, sacred_replacements, locale
                    )
                except ProtectedReferenceAltered:
                    # HY-MT occasionally translates, separates, or omits an
                    # opaque marker—especially when two Quran spans are
                    # adjacent. Repeating the same temperature-zero request
                    # cannot recover. Assemble reviewed sacred translations
                    # deterministically and translate only the intervening
                    # ordinary speech instead.
                    restored = await self._translate_protected_fragments(
                        text,
                        sacred_replacements,
                        locale,
                        deadline,
                    )
                    provider = f"{provider}:protected-fragments"
                if _REFERENCE_MARKER.search(restored) or "QURANSPAN" in restored.upper():
                    # Never publish a marker; a failed locale falls back to
                    # the local model, which assembles reviewed excerpts.
                    raise RuntimeError("The translation kept a reference marker")
                validation_source = (locale_sources or {}).get(locale, (usage_text or text, {}))[0]
                validation_source = re.sub(r"REFERENCESPAN\d+", "", validation_source)
                validation_warnings = self._validate_critical_anchors(
                    validation_source,
                    restored,
                    locale,
                )
                elapsed = int((time.perf_counter() - batch_started) * 1000)
                if on_locale_ready is not None and not validation_warnings:
                    try:
                        await on_locale_ready(locale, restored, provider, elapsed)
                    except Exception:
                        pass
                return _DirectTranslationResult(
                    locale=locale,
                    restored=restored,
                    elapsed_ms=elapsed,
                    provider=provider,
                    raw=translated,
                    warnings=validation_warnings,
                )

            async def translate_direct(
                locale: TargetLocale,
            ) -> _DirectTranslationResult:
                locale_text, locale_protected = (locale_sources or {}).get(locale, (text, {}))
                if selected_engine != "local":
                    provider = self.cloud_router.providers.get(selected_engine)
                    if provider is None or not provider.available():
                        raise RuntimeError(
                            f"{selected_engine} translation is not configured or reachable"
                        )
                    # The previous spoken sentence disambiguates short or
                    # elliptical captions. On a blind 30-caption sermon review
                    # it cut DeepL's major meaning errors from 6 to 3 (EN).
                    previous_arabic = _previous_arabic((previous_context or {}).get(locale))

                    def cloud_translate(source_text: str) -> str:
                        request_text = mark_vocatives(source_text)
                        metadata = {"context": previous_arabic} if previous_arabic else {}
                        protected = protect_kept_terms(request_text) if selected_engine == "deepl" else None
                        if protected is not None:
                            request_text = protected
                            metadata["ignore_tag"] = KEPT_TERM_TAG
                        result = provider.translate(
                            TranslationRequest(
                                text=request_text,
                                source_lang=session.source_locale.split("-", 1)[0],
                                target_lang=locale,
                                privacy_mode=False,
                                metadata=metadata or None,
                            )
                        )
                        return restore_kept_terms(result, locale) if protected is not None else result

                    translated = await asyncio.to_thread(cloud_translate, locale_text)
                    if locale_protected:
                        # Reviewed Quran/hadith translations replace their
                        # markers; a lost marker means translating it plainly.
                        restored_references = restore_reference_markers(
                            translated, locale_protected, locale
                        )
                        if restored_references is None:
                            translated = await asyncio.to_thread(
                                cloud_translate, usage_text or text
                            )
                        else:
                            translated = restored_references
                    translated = apply_house_terms(translated, locale_text, locale)
                    return await report_ready(locale, translated, selected_engine)
                if locale_protected:
                    # Reviewed excerpts are inserted by code, never reproduced
                    # by the model. Other locales may have no reviewed excerpt.
                    translated = await self._translate_protected_fragments(
                        locale_text, locale_protected, locale, deadline,
                        previous_context=(previous_context or {}).get(locale),
                        full_source=usage_text or text,
                    )
                    return await report_ready(locale, translated, f"{self.provider_name}:reviewed-excerpts", assembled=True)
                last_error: BaseException | None = None
                repair_draft = (recovery_drafts or {}).get(locale)
                repair_warnings = list((recovery_warnings or {}).get(locale, []))
                best_reviewable: _DirectTranslationResult | None = None
                for attempt in range(self.local_max_attempts):
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0.1:
                        break
                    attempt_timeout = min(self.local_attempt_timeout_seconds, remaining)
                    try:
                        local_translate_kwargs = {"timeout_seconds": attempt_timeout}
                        local_parameters = inspect.signature(
                            self._local_translate
                        ).parameters
                        if "recovery" in local_parameters:
                            local_translate_kwargs["recovery"] = attempt > 0
                        if "recovery_candidate" in local_parameters:
                            local_translate_kwargs["recovery_candidate"] = repair_draft
                        if "recovery_warnings" in local_parameters:
                            local_translate_kwargs[
                                "recovery_warnings"
                            ] = repair_warnings
                        translated = await asyncio.wait_for(
                            self._local_translate(
                                locale_text,
                                locale,
                                (previous_context or {}).get(locale),
                                **local_translate_kwargs,
                            ),
                            timeout=attempt_timeout + 0.15,
                        )
                        result = await report_ready(
                            locale, translated, self.provider_name
                        )
                        if not result.warnings:
                            return result
                        best_reviewable = result
                        repair_draft = result.restored
                        repair_warnings = result.warnings
                        if attempt + 1 < self.local_max_attempts:
                            await asyncio.sleep(0.12)
                            continue
                        return result
                    except Exception as exc:
                        last_error = exc
                        if (
                            attempt + 1 < self.local_max_attempts
                            and self._retryable_local_error(exc)
                        ):
                            await asyncio.sleep(0.12)
                            continue
                        break
                if best_reviewable is not None:
                    # A later repair can time out after the first pass already
                    # produced readable text. Never throw that useful draft
                    # away and force the moderator to translate from scratch.
                    return best_reviewable
                if last_error is not None:
                    raise last_error
                raise TimeoutError("Local translation deadline exceeded")

            # llama.cpp exposes dedicated slot 0 for English and slot 1 for
            # German. Starting both together removes the systematic German
            # head-of-line delay while the outer lock preserves bundle order.
            direct_results = await asyncio.gather(
                *(translate_direct(locale) for locale in targets),
                return_exceptions=True,
            )
            for locale, result in zip(targets, direct_results, strict=True):
                if isinstance(result, BaseException):
                    direct_errors[locale] = result
                    continue
                raw_translations[result.locale] = result.raw
                if result.warnings:
                    drafts[result.locale] = result.restored
                    warnings[result.locale] = result.warnings
                    direct_errors[result.locale] = RuntimeError(
                        "; ".join(warning.message for warning in result.warnings)
                    )
                    continue
                translations[result.locale] = result.restored
                providers[result.locale] = result.provider
                latencies[result.locale] = result.elapsed_ms

            # A pivot is an exceptional recovery path only. It runs after both
            # direct attempts so a healthy German decode is never delayed by
            # English and the English result can be reused without another call.
            german_error = direct_errors.get("de")
            approved_english = (
                translations.get("en")
                or (fallback_translations or {}).get("en")
            )
            german_pivot_source = (
                self._prepare_german_pivot_source(
                    approved_english,
                    sacred_replacements,
                )
                if approved_english
                else None
            )
            if (
                "de" in targets
                and german_error is not None
                and self._german_fallback_error(german_error)
                and german_pivot_source
            ):
                try:
                    # Direct Arabic->German attempts may have consumed the
                    # bundle deadline. Recovery is a different request and
                    # receives one fresh, bounded attempt rather than failing
                    # before it is sent.
                    recovery_timeout = self.local_attempt_timeout_seconds
                    translated = await asyncio.wait_for(
                        self._local_translate_german_from_english(
                            german_pivot_source,
                            timeout_seconds=recovery_timeout,
                        ),
                        timeout=recovery_timeout + 0.15,
                    )
                    recovered = await report_ready(
                        "de",
                        translated,
                        f"{self.provider_name}:en-de-fallback",
                    )
                    raw_translations["de"] = recovered.raw
                    if recovered.warnings:
                        drafts["de"] = recovered.restored
                        warnings["de"] = recovered.warnings
                    else:
                        translations["de"] = recovered.restored
                        providers["de"] = recovered.provider
                        latencies["de"] = recovered.elapsed_ms
                        drafts.pop("de", None)
                        warnings.pop("de", None)
                        direct_errors.pop("de", None)
                except Exception as exc:
                    direct_errors["de"] = exc

            for locale, error in direct_errors.items():
                errors[locale] = self._translation_error("local", error)
            return TranslationBatchResult(
                translations=translations,
                providers=providers,
                latencies_ms=latencies,
                errors=errors,
                drafts=drafts,
                warnings=warnings,
                queue_wait_ms=queue_wait_ms,
                decode_ms=int((time.perf_counter() - batch_started) * 1000),
            )

    async def _local_translate(
        self,
        text: str,
        target_locale: TargetLocale,
        previous_context: str | None,
        timeout_seconds: float | None = None,
        recovery: bool = False,
        recovery_candidate: str | None = None,
        recovery_warnings: list[TranslationWarning] | None = None,
    ) -> str:
        target_language = TARGET_LANGUAGE_NAMES[target_locale]
        if "mt2" in self.local_model.casefold():
            prompt_parts: list[str] = []
            if previous_context and "Previous Arabic:" in previous_context:
                prompt_parts.extend(
                    ["[Background Information]", previous_context.strip()]
                )
            prompt_parts.append(
                f"Please accurately translate the following text into {target_language}."
            )
            relevant_terms = [
                (arabic, translated)
                for arabic, translated in self.terminology.get(
                    target_locale, {}
                ).items()
                if arabic and arabic in text
            ][:8]
            if relevant_terms:
                prompt_parts.append(
                    "[Terminology Reference]\n"
                    + "\n".join(
                        f"{arabic} = {translated}"
                        for arabic, translated in relevant_terms
                    )
                )
            if "QURANSPAN" in text or "REFERENCESPAN" in text:
                prompt_parts.append(
                    "You must retain every QURANSPAN and REFERENCESPAN delimiter "
                    "exactly. Do not omit, escape, translate, split, or move it."
                )
            prompt_parts.extend(["[Source Text]", text])
            if recovery or recovery_candidate:
                warning_lines = [
                    f"- {warning.message}" for warning in (recovery_warnings or [])
                ]
                prompt_parts.insert(
                    -2,
                    "Repair the candidate translation below. Return only the "
                    "complete corrected translation. Preserve every meaning-bearing "
                    "word, name, negation, and grammatical role.\n"
                    + (
                        "[Validation Concerns]\n" + "\n".join(warning_lines) + "\n"
                        if warning_lines
                        else ""
                    )
                    + (
                        f"[Candidate Translation]\n{recovery_candidate}\n"
                        if recovery_candidate
                        else ""
                    ),
                )
            prompt = "\n".join(prompt_parts)
        else:
            prompt = (
                f"Translate the following segment into {target_language}, "
                f"without additional explanation.\n\n{text}"
            )
            if "QURANSPAN" in text or "REFERENCESPAN" in text:
                prompt = (
                    "Copy every QURANSPAN and REFERENCESPAN token exactly. " + prompt
                )
        messages = [{"role": "user", "content": prompt}]
        word_count = len(re.findall(r"\S+", text))
        expansion = 7 if target_locale == "de" else 6
        hy_mt2 = "mt2" in self.local_model.casefold()
        body = {
            "model": self.local_model,
            "messages": messages,
            "temperature": 0,
            "top_p": 1.0,
            "top_k": 20 if hy_mt2 else 40,
            "repeat_penalty": 1.05,
            # The former 192-token ceiling was lower than HY-MT's documented
            # generation allowance and made a deterministic Retry repeat the
            # same finish_reason=length failure. This remains bounded for the
            # two llama.cpp slots, while allowing German's normal expansion.
            "max_tokens": min(512, max(48, word_count * expansion + 24)),
            "cache_prompt": True,
            "id_slot": 0 if target_locale == "en" else 1,
            "stop": ["</s>", "<|eot_id|>", "<|im_end|>", "<|endoftext|>"],
        }
        async with httpx.AsyncClient(
            timeout=timeout_seconds or self.local_attempt_timeout_seconds
        ) as client:
            response = await client.post(
                f"{self.local_url}/v1/chat/completions", json=body
            )
            response.raise_for_status()
            payload = response.json()
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("Local translation output was truncated")
        translated = self._clean_local_translation_output(
            str(choice["message"]["content"])
        )
        if not translated:
            raise RuntimeError("Local translation output was empty")
        if re.search(r"\bCURRENT\s+ARABIC\b", translated, flags=re.IGNORECASE):
            raise RuntimeError("Local translation repeated prompt text")
        letters = re.findall(r"[^\W\d_]", translated, flags=re.UNICODE)
        arabic_letters = re.findall(r"[\u0600-\u06ff]", translated)
        if arabic_letters and (
            len(arabic_letters) >= 6
            or len(arabic_letters) / max(1, len(letters)) >= 0.12
        ):
            raise RuntimeError("Local translation repeated Arabic source text")
        return translated

    async def _local_translate_german_from_english(
        self,
        text: str,
        timeout_seconds: float | None = None,
    ) -> str:
        prompt = (
            "Translate CURRENT ENGLISH into German. Return only the German "
            "translation, with no preface, source text, or explanation. This is "
            "an Islamic lecture caption. Preserve every meaning-bearing word, "
            "especially negation, grammatical roles, names, and honorifics. "
            "Do not summarize or complete missing quotations."
        )
        if "QURANSPAN" in text or "REFERENCESPAN" in text:
            prompt += (
                "\nCopy every QURANSPAN or REFERENCESPAN token exactly and "
                "translate only the surrounding words."
            )
        prompt += f"\n\nCURRENT ENGLISH:\n{text}"
        body = {
            "model": self.local_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "repeat_penalty": 1.05,
            "max_tokens": min(192, max(48, len(text.split()) * 4 + 24)),
            "cache_prompt": True,
            "id_slot": 1,
            "stop": ["</s>", "<|eot_id|>", "<|im_end|>"],
        }
        async with httpx.AsyncClient(
            timeout=timeout_seconds or self.local_attempt_timeout_seconds
        ) as client:
            response = await client.post(
                f"{self.local_url}/v1/chat/completions",
                json=body,
            )
            response.raise_for_status()
            payload = response.json()
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("Local German fallback output was truncated")
        translated = self._clean_local_translation_output(
            str(choice["message"]["content"])
        )
        if not translated:
            raise RuntimeError("Local German fallback output was empty")
        if translated.casefold() == text.strip().casefold():
            raise RuntimeError("Local German fallback repeated English source text")
        if re.search(r"\bCURRENT\s+ENGLISH\b", translated, re.IGNORECASE):
            raise RuntimeError("Local German fallback repeated prompt text")
        letters = re.findall(r"[^\W\d_]", translated, flags=re.UNICODE)
        arabic_letters = re.findall(r"[\u0600-\u06ff]", translated)
        if arabic_letters and (
            len(arabic_letters) >= 6
            or len(arabic_letters) / max(1, len(letters)) >= 0.12
        ):
            raise RuntimeError("Local German fallback repeated Arabic source text")
        return translated

    @staticmethod
    def _invalid_local_output_error(error: BaseException) -> bool:
        return isinstance(error, RuntimeError) and bool(
            re.search(
                r"\b(?:repeated|truncated|empty|invalid|missing critical)\b",
                str(error),
                flags=re.IGNORECASE,
            )
        )

    @classmethod
    def _german_fallback_error(cls, error: BaseException) -> bool:
        """Return whether an English-to-German recovery is meaningful."""

        return cls._invalid_local_output_error(error) or cls._retryable_local_error(
            error
        )

    @staticmethod
    def _prepare_german_pivot_source(
        english: str,
        sacred_replacements: dict[str, dict[str, str]] | None,
    ) -> str | None:
        """Re-mask reviewed English spans before an EN->DE retry.

        Stored English is already restored for display. Replacing exact
        reviewed excerpts with their opaque markers lets the German fallback
        restore the corresponding reviewed German text deterministically.
        """

        pivot = english.strip()
        protected = sacred_replacements or {}
        for marker, translations in protected.items():
            canonical = (translations.get("en") or "").strip()
            if not canonical or canonical not in pivot:
                return None
            pivot = pivot.replace(canonical, marker)
        if protected and any(marker not in pivot for marker in protected):
            return None
        return pivot or None

    @staticmethod
    def _retryable_local_error(error: BaseException) -> bool:
        if isinstance(
            error, (asyncio.TimeoutError, TimeoutError, httpx.TransportError)
        ):
            return True
        if isinstance(error, httpx.HTTPStatusError):
            status = error.response.status_code
            return status in {408, 409, 425, 429} or status >= 500
        if isinstance(error, RuntimeError):
            return bool(
                re.search(
                    r"\b(?:temporary|busy|overloaded|unavailable|server failure|"
                    r"repeated|truncated|empty|invalid|missing critical|"
                    r"protected reference)\b",
                    str(error),
                    flags=re.IGNORECASE,
                )
            )
        return False

    @staticmethod
    def _validate_critical_anchors(
        source: str,
        translation: str,
        locale: TargetLocale,
    ) -> list[TranslationWarning]:
        """Return reviewable warnings without discarding a usable translation.

        Bare Arabic forms are deliberately not treated as roles without local
        context.  In particular ``أم`` may be the conjunction "or" or the
        first half of a kunya such as ``أم سيف``.
        """

        token_spans: list[tuple[str, int, int, str]] = []
        for match in re.finditer(r"[\u0600-\u06ff]+", source):
            normalized = normalize_boundary_arabic(match.group())
            if normalized:
                token_spans.append(
                    (normalized, match.start(), match.end(), match.group())
                )
        source_tokens = [item[0] for item in token_spans]
        lowered = translation.casefold()
        warnings: list[TranslationWarning] = []

        def warning(
            code: str,
            message: str,
            token_index: int | None = None,
            source_text: str | None = None,
        ) -> TranslationWarning:
            start = end = None
            excerpt = source_text
            if token_index is not None and token_index < len(token_spans):
                _, start, end, excerpt = token_spans[token_index]
            return TranslationWarning(
                code=code,
                message=message,
                source_text=excerpt,
                start_char=start,
                end_char=end,
            )

        names: dict[str, dict[TargetLocale, tuple[str, ...]]] = {
            "اسحاق": {"en": ("isaac", "ishaq"), "de": ("isaak", "ishaq")},
            "اسماعيل": {
                "en": ("ishmael", "ismail"),
                "de": ("ismael", "ismail"),
            },
            "يعقوب": {"en": ("jacob", "yaqub"), "de": ("jakob", "yaqub")},
            "عيسى": {"en": ("jesus", "isa"), "de": ("jesus", "isa")},
            "مريم": {"en": ("mary", "mariam"), "de": ("maria", "mariam")},
            "محمد": {
                "en": ("muhammad", "mohammed"),
                "de": ("muhammad", "mohammed"),
            },
        }
        for name, variants in names.items():
            if name not in source_tokens or any(
                variant in lowered for variant in variants[locale]
            ):
                continue
            index = source_tokens.index(name)
            warnings.append(
                warning(
                    "missing_name",
                    f"Translation may omit the name {token_spans[index][3]}",
                    index,
                )
            )

        def normalized_digits(value: str) -> list[str]:
            # Opaque protected-span identifiers are transport markers, not
            # numbers spoken by the lecturer. Their ordinals must never make
            # an otherwise valid deterministic sacred-text assembly fail.
            value = re.sub(r"REFERENCESPAN\d+", "", value)
            groups = re.findall(r"[0-9٠-٩]+", value)
            return [
                "".join(str(unicodedata.digit(character)) for character in group)
                for group in groups
            ]

        source_digits = normalized_digits(source)
        translated_digits = normalized_digits(translation)
        if source_digits and source_digits != translated_digits:
            warnings.append(
                warning(
                    "missing_number",
                    "Translation may omit or change a spoken number",
                    source_text=", ".join(source_digits),
                )
            )

        anchor_variants: dict[str, dict[TargetLocale, tuple[str, ...]]] = {
            "ابن": {"en": ("son", "ibn", "bin"), "de": ("sohn", "ibn", "bin")},
            "بنت": {"en": ("daughter", "bint"), "de": ("tochter", "bint")},
            "اخ": {"en": ("brother",), "de": ("bruder",)},
            "اخت": {"en": ("sister",), "de": ("schwester",)},
            "اب": {"en": ("father",), "de": ("vater",)},
            # "إمام من أئمة المسلمين" is "a leading figure", not only "an imam".
            "امام": {"en": ("imam", "leader", "leading"), "de": ("imam", "anführer", "führend")},
            "نبي": {"en": ("prophet",), "de": ("prophet",)},
            "رسول": {"en": ("messenger", "apostle"), "de": ("gesandt", "bote")},
            "ملائكه": {"en": ("angel",), "de": ("engel",)},
        }
        for index, anchor in enumerate(source_tokens):
            variants = anchor_variants.get(anchor)
            if variants is None or any(
                variant in lowered for variant in variants[locale]
            ):
                continue
            warnings.append(
                warning(
                    "missing_role",
                    f"Translation may omit the role {token_spans[index][3]}",
                    index,
                )
            )

        # Only constructions that unambiguously express motherhood are role
        # anchors. A bare ``أم`` before an arbitrary name is a kunya, while a
        # clause-initial ``أم`` is normally the conjunction "or".
        mother_objects = {
            "الطفل",
            "الولد",
            "البنت",
            "الاطفال",
            "المومنين",
            "المومنات",
        }
        mother_indices = [
            index
            for index, token in enumerate(source_tokens)
            if token == "ام"
            and index + 1 < len(source_tokens)
            and source_tokens[index + 1] in mother_objects
        ]
        mother_indices.extend(
            index
            for index, token in enumerate(source_tokens)
            if token.startswith("ام") and token in {"امه", "امها", "امهم", "امهن"}
        )
        mother_variants = {
            "en": ("mother",),
            "de": ("mutter",),
        }
        if mother_indices and not any(
            variant in lowered for variant in mother_variants[locale]
        ):
            index = mother_indices[0]
            warnings.append(
                warning(
                    "missing_role",
                    f"Translation may omit the role {token_spans[index][3]}",
                    index,
                )
            )

        unambiguous_negations = set(source_tokens) & {
            "لا",
            "ليس",
            "لن",
            "لم",
            "دون",
            "غير",
        }
        # Whole words, so punctuation ("„Keiner") and inflection ("nichts")
        # count. The substring check flagged "None of you truly believes" and
        # "Keiner von euch" as a missing negation and held correct captions.
        negation_words = {
            "en": {"not", "no", "never", "without", "except", "other", "none", "nobody",
                   "nothing", "neither", "nor", "nowhere", "cannot", "unless", "lest"},
            "de": {"nicht", "nichts", "nie", "niemals", "niemand", "nirgends", "weder",
                   "ohne", "außer", "ausser"},
        }
        negation_prefixes = {"en": (), "de": ("kein", "ander")}
        translated_words = re.findall(r"[^\W\d_]+(?:['’]t)?", lowered)
        has_negation = any(
            word in negation_words[locale]
            or word.startswith(negation_prefixes[locale])
            or word.endswith(("n't", "n’t"))
            or word.startswith("other")
            for word in translated_words
        )
        if unambiguous_negations and not has_negation:
            first = next(
                index
                for index, token in enumerate(source_tokens)
                if token in unambiguous_negations
            )
            warnings.append(
                warning(
                    "missing_negation",
                    "Translation may omit or reverse a negation",
                    first,
                )
            )
        return warnings

    @staticmethod
    def _clean_local_translation_output(output: str) -> str:
        """Remove a harmless leading response label without accepting prompt echoes."""
        cleaned = output.strip()
        leading_label = re.compile(
            (
                r"^\s*(?:CURRENT\s+(?:ARABIC|ENGLISH)|ARABIC|"
                r"(?:ENGLISH|GERMAN)(?:\s+TRANSLATION)?|TRANSLATION)"
                r"\s*:\s*"
            ),
            flags=re.IGNORECASE,
        )
        cleaned = leading_label.sub("", cleaned, count=1).strip()
        # The model sometimes echoes the prompt's section headers, translated
        # into the target language ("[Referenz zu Terminologie] Allah = Allah
        # [Quelltext] ..."). A standalone bracketed line never belongs in a
        # caption: keep only what follows the last one, and reject output
        # that still carries glossary "term = translation" lines.
        lines = cleaned.splitlines()
        headers = [
            index for index, line in enumerate(lines)
            if re.fullmatch(r"\s*\[[^\]\n]{2,80}\]\s*", line)
        ]
        if headers:
            cleaned = "\n".join(lines[headers[-1] + 1:]).strip()
        if re.search(r"^[^\n=]{1,80}\s=\s[^\n]+$", cleaned, flags=re.MULTILINE) and (
            headers or cleaned.count("\n") >= 1
        ):
            return ""
        return cleaned

    @staticmethod
    def _translation_error(provider: str, error: BaseException) -> str:
        detail = " ".join(str(error).split())
        if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
            detail = "translation timed out"
        elif not detail:
            detail = type(error).__name__
        return f"{provider}: {detail[:240]}"

    async def suggest_translation_replacements(
        self,
        *,
        arabic_text: str,
        translation: str,
        selected_text: str,
        selected_start: int,
        selected_end: int,
        previous_context: str | None,
        target_locale: TargetLocale,
    ) -> list[str]:
        """Generate phrase alternatives that fit the surrounding translation."""
        local_status = await self.local_status()
        if not (local_status["available"] and local_status["license_accepted"]):
            return []
        target_language = TARGET_LANGUAGE_NAMES[target_locale]
        before = translation[:selected_start].strip()
        after = translation[selected_end:].strip()
        prompt = (
            "Suggest 3 to 5 faithful replacement phrases for SELECTED TEXT in "
            f"this {target_language} Islamic lecture translation. Each replacement "
            "must fit grammatically between BEFORE and AFTER and preserve the Arabic "
            "meaning, negation, grammatical roles, names, and honorifics. Return only "
            "a JSON array of replacement strings, not the complete sentence."
        )
        if previous_context:
            prompt += f"\nPrevious approved context (do not repeat): {previous_context}"
        prompt += (
            f"\nArabic source:\n{arabic_text}"
            f"\nCurrent {target_language} translation:\n{translation}"
            f"\nBEFORE:\n{before[-180:]}"
            f"\nSELECTED TEXT:\n{selected_text}"
            f"\nAFTER:\n{after[:180]}"
        )
        body = {
            "model": self.local_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.55,
            "max_tokens": 160,
        }
        try:
            async with inference_scheduler.translation.lease(priority=3), httpx.AsyncClient(
                timeout=self.suggestion_timeout_seconds
            ) as client:
                response = await client.post(
                    f"{self.local_url}/v1/chat/completions", json=body
                )
                response.raise_for_status()
                payload = response.json()
            raw_output = str(payload["choices"][0]["message"]["content"]).strip()
        except (httpx.HTTPError, KeyError, TypeError, InferenceBusy):
            return []
        replacements = self._parse_phrase_replacements(
            raw_output,
            selected_text,
        )
        if replacements:
            return replacements
        alternative = " ".join(raw_output.split())
        if (
            not alternative
            or alternative.casefold() == translation.casefold()
            or len(alternative) > 500
            or not re.search(r"[^\W\d_]", alternative, re.UNICODE)
        ):
            return []
        return self._aligned_replacement(
            translation,
            alternative,
            selected_text,
            selected_start,
            selected_end,
        )

    @staticmethod
    def _parse_phrase_replacements(
        raw_output: str,
        selected_text: str,
    ) -> list[str]:
        cleaned = raw_output.strip()
        if not cleaned:
            return []
        values: list[str] = []
        array_match = re.search(r"\[[\s\S]*\]", cleaned)
        if array_match:
            try:
                decoded = json.loads(array_match.group())
                if isinstance(decoded, list):
                    values = [
                        str(value).strip()
                        for value in decoded
                        if isinstance(value, str)
                    ]
            except json.JSONDecodeError:
                pass
        if not values and "\n" in cleaned:
            values = [
                re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip(" \t\"'`")
                for line in cleaned.splitlines()
                if line.strip()
            ]
        selected_words = max(1, len(selected_text.split()))
        replacements: list[str] = []
        seen: set[str] = set()
        for value in values:
            normalized = " ".join(value.split()).strip(" \t\"'`")
            key = normalized.casefold()
            arabic_letters = re.findall(r"[\u0600-\u06ff]", normalized)
            letters = re.findall(r"[^\W\d_]", normalized, flags=re.UNICODE)
            if (
                not normalized
                or key == selected_text.casefold().strip()
                or key in seen
                or len(normalized) > 180
                or len(normalized.split()) > min(14, selected_words + 6)
                or "selected text" in key
                or "current translation" in key
                or (
                    arabic_letters
                    and len(arabic_letters) / max(1, len(letters)) >= 0.12
                )
            ):
                continue
            seen.add(key)
            replacements.append(normalized)
            if len(replacements) == 5:
                break
        return replacements

    @staticmethod
    def _aligned_replacement(
        current: str,
        alternative: str,
        selected_text: str,
        selected_start: int,
        selected_end: int,
    ) -> list[str]:
        word_re = re.compile(r"[^\W\d_]+(?:[’'\-][^\W\d_]+)*", re.UNICODE)
        current_matches = list(word_re.finditer(current))
        alternative_matches = list(word_re.finditer(alternative))
        selected_indices = [
            index
            for index, match in enumerate(current_matches)
            if match.start() >= selected_start and match.end() <= selected_end
        ]
        if (
            not selected_indices
            or current_matches[selected_indices[0]].start() != selected_start
            or current_matches[selected_indices[-1]].end() != selected_end
        ):
            return []
        selected_word_start = selected_indices[0]
        selected_word_end = selected_indices[-1] + 1
        current_words = [match.group() for match in current_matches]
        alternative_words = [match.group() for match in alternative_matches]
        matcher = difflib.SequenceMatcher(
            None,
            [word.casefold() for word in current_words],
            [word.casefold() for word in alternative_words],
            autojunk=False,
        )
        opcodes = matcher.get_opcodes()
        changed = any(
            tag != "equal"
            and current_start < selected_word_end
            and current_end > selected_word_start
            for tag, current_start, current_end, _alt_start, _alt_end in opcodes
        )
        if not changed:
            return []

        def alternative_boundary(current_boundary: int, end: bool) -> int | None:
            for tag, current_start, current_end, alt_start, alt_end in opcodes:
                if current_start <= current_boundary < current_end or (
                    end and current_start < current_boundary <= current_end
                ):
                    if tag == "equal":
                        return alt_start + current_boundary - current_start
                    return alt_end if end else alt_start
            if current_boundary == len(current_words):
                return len(alternative_words)
            return None

        alt_start = alternative_boundary(selected_word_start, False)
        alt_end = alternative_boundary(selected_word_end, True)
        if alt_start is None or alt_end is None or alt_end <= alt_start:
            return []
        replacement = " ".join(alternative_words[alt_start:alt_end]).strip()
        if (
            not replacement
            or replacement.casefold() == selected_text.casefold().strip()
            or len(replacement) > 180
            or len(replacement.split()) > 14
            or len(replacement.split())
            > (
                2
                if len(selected_text.split()) == 1
                else max(3, len(selected_text.split()) + 4)
            )
        ):
            return []
        return [replacement]

    @staticmethod
    def _restore_sacred(
        translated: str,
        replacements: dict[str, dict[str, str]] | None,
        target_locale: TargetLocale,
    ) -> str:
        for placeholder, canonical_by_locale in (replacements or {}).items():
            if placeholder not in translated:
                raise ProtectedReferenceAltered(
                    "Translation engine altered a protected reference span"
                )
            canonical = canonical_by_locale.get(target_locale)
            if not canonical:
                raise RuntimeError(
                    f"No reviewed reference translation is available for {target_locale}"
                )
            translated = translated.replace(placeholder, canonical)
        return translated

    async def _translate_protected_fragments(
        self,
        source_text: str,
        replacements: dict[str, dict[str, str]] | None,
        target_locale: TargetLocale,
        deadline: float,
        previous_context: str | None = None,
        full_source: str | None = None,
    ) -> str:
        """Translate speech around markers and insert reviewed text exactly."""

        protected = replacements or {}
        if not protected:
            raise ProtectedReferenceAltered(
                "Translation engine altered a protected reference span"
            )
        marker_pattern = re.compile(
            "("
            + "|".join(
                re.escape(marker) for marker in sorted(protected, key=len, reverse=True)
            )
            + ")"
        )
        parts = marker_pattern.split(source_text)
        markers_in_source = [part for part in parts if part in protected]
        if set(markers_in_source) != set(protected):
            raise ProtectedReferenceAltered(
                "Translation source lost a protected reference span"
            )

        assembled: list[str] = []
        for part in parts:
            if not part:
                continue
            if part in protected:
                canonical = protected[part].get(target_locale)
                if not canonical:
                    raise RuntimeError(
                        "No reviewed reference translation is available for "
                        f"{target_locale}"
                    )
                assembled.append(canonical.strip())
                continue
            ordinary = part.strip()
            if not ordinary:
                continue
            if not re.search(r"[\u0621-\u064aA-Za-z]", ordinary):
                assembled.append(ordinary)
                continue
            translated_fragment = ""
            warnings: list[TranslationWarning] = []
            last_error: Exception | None = None
            parameters = inspect.signature(self._local_translate).parameters
            for attempt in range(min(2, self.local_max_attempts)):
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0.1:
                    last_error = TimeoutError("Local translation deadline exceeded")
                    break
                options = {"timeout_seconds": min(self.local_attempt_timeout_seconds, remaining)}
                repair = {"recovery": attempt > 0, "recovery_candidate": translated_fragment or None,
                          "recovery_warnings": warnings}
                options.update({key: value for key, value in repair.items() if key in parameters})
                try:
                    candidate = await asyncio.wait_for(
                        self._local_translate(
                            ordinary, target_locale,
                            (f"Previous Arabic: {full_source}\nBackground for this excerpt only; translate only the Source Text.\n{previous_context or ''}" if full_source else previous_context),
                            **options,
                        ), timeout=options["timeout_seconds"] + 0.15,
                    )
                    translated_fragment = candidate
                    warnings = self._validate_critical_anchors(ordinary, candidate, target_locale)
                    if not warnings:
                        break
                except (RuntimeError, ValueError, TimeoutError, httpx.HTTPError) as exc:
                    last_error = exc
            if not translated_fragment:
                raise last_error or RuntimeError("Local translation output was empty")
            # A readable warning candidate is retained for the normal draft
            # validator; never make the reviewer retype it after failed repair.
            assembled.append(translated_fragment.strip())

        restored = " ".join(part for part in assembled if part).strip()
        restored = re.sub(r"\s+([,.;:!?…])", r"\1", restored)
        if not restored:
            raise RuntimeError("Local translation output was empty")
        if any(marker in restored for marker in protected):
            raise ProtectedReferenceAltered(
                "Translation engine altered a protected reference span"
            )
        return restored

    @staticmethod
    def _load_terminology(target_locale: TargetLocale) -> dict[str, str]:
        root = Path(__file__).resolve().parents[2]
        path = root / "datasets" / "terminology" / f"islamic-{target_locale}.v1.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            translation_key = "english" if target_locale == "en" else target_locale
            return {
                str(item["arabic"]): str(item[translation_key])
                for item in payload.get("terms", [])
            }
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            return {}


@dataclass
class SpeechSessionCallbacks:
    on_hypothesis: Callable[[EngineHypothesis], Awaitable[None]]
    on_degraded: Callable[[str], Awaitable[None]]
    on_recovered: Callable[[str], Awaitable[None]]
    on_audio_finalized: Callable[[int | None], Awaitable[None]] | None = None
    on_audio_gap: Callable[[str, int], Awaitable[None]] | None = None
    on_speech_started: Callable[[float], Awaitable[None]] | None = None
    on_speech_ended: Callable[[float, str], Awaitable[None]] | None = None
    on_pause_candidate: Callable[[float, float], Awaitable[None]] | None = None
    on_final_audio: Callable[[EngineHypothesis, bytes], Awaitable[None]] | None = None
    on_handoff_state: Callable[[bool], Awaitable[None]] | None = None
    on_capture_progress: Callable[[int, bool], Awaitable[None]] | None = None
    on_audio_gap_interval: (
        Callable[[str, int, float, float], Awaitable[None]] | None
    ) = None


class SileroVad:
    """Small ONNX Silero VAD with an energy fallback when weights are absent."""

    chunk_samples = 512
    # Silero's 16 kHz ONNX wrapper prepends the preceding 64 samples to
    # each new 512-sample frame. Recurrent state alone is insufficient.
    context_samples = 64
    _shared_path: Path | None = None
    _shared_session = None
    _shared_np = None

    def __init__(self) -> None:
        root = Path(__file__).resolve().parents[2]
        self.path = Path(
            os.getenv(
                "SILERO_VAD_MODEL",
                root / "models" / "silero-vad" / "silero_vad.onnx",
            )
        )
        self.threshold = float(os.getenv("SILERO_VAD_THRESHOLD", "0.28"))
        self.available = False
        self._pending = bytearray()
        self._context = bytes(self.context_samples * 2)
        self._state = None
        self._np = None
        self._session = None
        if not self.path.exists():
            return
        try:
            if self.__class__._shared_path != self.path:
                import numpy as np
                import onnxruntime as ort

                self.__class__._shared_np = np
                # The model is tiny (one call per 32 ms of audio, ~0.3 ms).
                # ONNX Runtime's default pool of spinning threads, one per
                # core, burned ~3 cores while it ran; one thread without
                # spinning used a tenth of that for the same detection.
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                self.__class__._shared_session = ort.InferenceSession(
                    str(self.path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                self.__class__._shared_path = self.path
            self._np = self.__class__._shared_np
            self._session = self.__class__._shared_session
            self._state = self._np.zeros((2, 1, 128), dtype=self._np.float32)
            self.available = True
        except Exception:
            self.available = False

    def is_speech(self, pcm: bytes) -> bool | None:
        if not self.available or self._session is None or self._np is None:
            return None
        self._pending.extend(pcm)
        highest = 0.0
        chunk_bytes = self.chunk_samples * 2
        while len(self._pending) >= chunk_bytes:
            raw = self._context + bytes(self._pending[:chunk_bytes])
            self._context = raw[-self.context_samples * 2:]
            del self._pending[:chunk_bytes]
            audio = (
                self._np.frombuffer(raw, dtype=self._np.int16).astype(self._np.float32)
                / 32768.0
            )
            try:
                output, self._state = self._session.run(
                    None,
                    {
                        "input": audio.reshape(1, -1),
                        "state": self._state,
                        "sr": self._np.array(16_000, dtype=self._np.int64),
                    },
                )
            except Exception:
                self.available = False
                self._pending.clear()
                return None
            highest = max(highest, float(output.reshape(-1)[0]))
        return highest >= self.threshold

    def reset(self) -> None:
        self._pending.clear()
        self._context = bytes(self.context_samples * 2)
        if self.available and self._np is not None:
            self._state = self._np.zeros((2, 1, 128), dtype=self._np.float32)


class AdaptiveLocalSpeechSession:
    """Rolling in-memory transcription with one adaptive VAD and no audio files.

    The selected native streaming client owns the low-latency live view and
    acoustic checkpoints. Verified sessions pass every completed checkpoint
    to Cohere in ``LivePipeline`` before semantic ownership is committed;
    stored legacy ``cohere_arabic`` sessions retain the older in-session race.
    """

    bytes_per_second = 16_000 * 2

    def _logical_id(self, utterance_id: str | None) -> str | None:
        if utterance_id is None:
            return None
        return self._logical_utterances.get(utterance_id, utterance_id)

    @classmethod
    def _pcm_bytes(cls, seconds: float) -> int:
        """Convert seconds to a PCM16 byte count on a whole-sample boundary.

        Every buffer slice must start and end between two int16 samples. An
        odd offset shifts all later samples by one byte: the decoder then hears
        loud noise for the rest of the stream and emits no words at all.
        """
        return max(0, int(seconds * cls.bytes_per_second)) & ~1

    @staticmethod
    def _sample_floor(byte_offset: int) -> int:
        return max(0, byte_offset) & ~1

    def _voiced_handoff_tail(self, utterance: bytes | bytearray, silence: float) -> bytes:
        """Return the overlap before trailing silence that seeds the next stream."""

        voice_overlap_bytes = self._pcm_bytes(self.boundary_overlap_seconds)
        trailing_silence_bytes = min(len(utterance), self._pcm_bytes(silence))
        voice_end = len(utterance) - trailing_silence_bytes
        return bytes(utterance[self._sample_floor(voice_end - voice_overlap_bytes):])

    @dataclass
    class FinalJob:
        pcm: bytearray
        start: float
        end: float
        deduplicate_overlap: bool
        end_seq: int | None
        boundary_reason: str
        boundary_pause_seconds: float | None = None
        stream_utterance_id: str | None = None
        utterance_id: str | None = None
        fallback_text: str = ""
        stream_sent_bytes: int | None = None

    def __init__(
        self,
        session: LiveSession,
        client,
        callbacks: SpeechSessionCallbacks,
        final_client=None,
        recovery_client=None,
        secondary_recovery_client=None,
        semantic_completion_probe: Callable[[str], bool] | None = None,
        semantic_continuation_probe: Callable[[str], bool] | None = None,
    ) -> None:
        self.session = session
        self.client = client
        self.final_client = final_client
        self.finalizer_component = (
            "speechmatics_finalizer"
            if session.asr_engine == "speechmatics"
            else "cohere_finalizer"
        )
        self.recovery_client = recovery_client
        self._recovery_confirmed_silence = False
        self.secondary_recovery_client = secondary_recovery_client
        self.callbacks = callbacks
        self.asr_selector = AsrSelectionPolicy()
        self.semantic_completion_probe = semantic_completion_probe
        self.semantic_continuation_probe = semantic_continuation_probe
        self.buffer = bytearray()
        self.pre_roll = bytearray()
        self.speech_started_at: float | None = None
        # Audio timestamps—not packet arrival timestamps—remain correct when
        # browser reconnects or an ASR call causes queued packets to arrive in
        # a burst.
        self.last_voice_at: float | None = None
        self.last_partial_at = 0.0
        # Start low enough for a built-in laptop microphone. The floor adapts
        # upward during genuine room noise, while Silero remains the primary
        # detector for normal speech.
        self.noise_floor = 100.0
        self.vad = SileroVad()
        self._last_silero_voice_at: float | None = None
        self.energy_bridge_seconds = min(
            0.45,
            max(0.15, float(os.getenv("VAD_ENERGY_BRIDGE_SECONDS", "0.28"))),
        )
        self._inference_lock = asyncio.Lock()
        self._pcm_stream: WhisperKitPCMStream | None = None
        self._stream_utterance_id: str | None = None
        self._active_utterance_id: str | None = None
        self._stream_sent_bytes = 0
        self._stream_stable_text = ""
        self._stream_partial_text = ""
        self._stream_stable_tokens: list[StableAsrToken] = []
        self._stream_progress_at = 0.0
        self._stream_processed_bytes = 0
        self._stream_replay_start_bytes = 0
        self._stream_progress_event = asyncio.Event()
        self._stream_recovery_prefixes: dict[str, str] = {}
        # An internal stream replacement continues the same spoken utterance.
        # The pipeline tracks committed (already captioned) words per
        # utterance id, so every replacement reports its predecessor's logical
        # id with monotonically continued revisions. A fresh id made the
        # pipeline caption the recovered prefix a second time.
        self._logical_utterances: dict[str, str] = {}
        self._revision_bases: dict[str, int] = {}
        self._logical_revisions: dict[str, int] = {}
        self._stream_recovering = False
        self._last_decoder_text_at = 0.0
        # Counts finals handed to the pipeline so the ordered worker can tell
        # whether a failed job already delivered text before it raised.
        self._final_deliveries = 0
        # A completed acoustic stream hands its voiced tail directly to the
        # second resident manager. Waiting for VAD to reopen after the pause
        # can miss the continuation entirely when the first quiet word is a
        # Silero false-negative.
        self._handoff_awaiting_voice = False
        self._handoff_prefix = ""
        # The handoff clock starts when the standby manager takes ownership,
        # not at the last VAD-positive packet in the preceding stream.  More
        # importantly, a pending handoff is never discarded merely because a
        # delayed decoder has not emitted stable text yet: every accepted PCM
        # byte remains owned by this stream until a final/replay consumes it.
        self._handoff_started_at: float | None = None
        self._handoff_seed_bytes = 0
        self._handoff_post_signal_seen = False
        self._handoff_no_text_recoveries = 0
        self.handoff_finalize_seconds = max(
            1.8,
            float(os.getenv("ASR_HANDOFF_FINALIZE_SECONDS", "2.4")),
        )
        self._forced_boundary_eligible_at: float | None = None
        self._checkpoint_requested = False
        self._frontier_recovery_attempted = False
        self._stream_mode = False
        self._partial_task: asyncio.Task | None = None
        self._final_queue: asyncio.Queue[
            AdaptiveLocalSpeechSession.FinalJob | None
        ] = asyncio.Queue(maxsize=max(1, int(os.getenv("ASR_FINAL_QUEUE_SIZE", "4"))))
        self._final_worker_task: asyncio.Task | None = None
        self._final_queued_bytes = 0
        self._closed = False
        self._last_seq: int | None = None
        self._elapsed_seconds = 0.0
        self._current_has_overlap = False
        self._pre_roll_overlap_bytes = 0
        self._last_final_text = ""
        self._last_voice_ended_at: float | None = None
        self._pause_candidate_started_at: float | None = None
        self._pause_profile: deque[float] = deque(maxlen=24)
        self.pre_roll_seconds = max(
            0.3, float(os.getenv("VAD_PRE_ROLL_SECONDS", "0.6"))
        )
        self.early_endpoint_silence_seconds = max(
            1.0,
            float(os.getenv("VAD_EARLY_ENDPOINT_SILENCE_SECONDS", "1.5")),
        )
        self.pause_sensitive_target_seconds = max(
            4.0,
            float(os.getenv("VAD_PAUSE_SENSITIVE_TARGET_SECONDS", "8")),
        )
        self.target_endpoint_silence_seconds = max(
            0.6,
            float(os.getenv("VAD_TARGET_ENDPOINT_SILENCE_SECONDS", "0.8")),
        )
        self.forced_boundary_seconds = max(
            self.pause_sensitive_target_seconds + 1.0,
            float(os.getenv("VAD_FORCED_BOUNDARY_SECONDS", "20")),
        )
        self.hard_boundary_seconds = max(
            self.forced_boundary_seconds + 1.0,
            float(os.getenv("VAD_HARD_BOUNDARY_SECONDS", "30")),
        )
        self.stream_stall_seconds = max(
            12.0 if isinstance(client, LocalWhisperKitClient) else 1.5,
            float(os.getenv("VAD_STREAM_STALL_SECONDS", "2.5")),
        )
        self.semantic_soft_tokens = max(
            24, int(os.getenv("SEMANTIC_SOFT_TOKENS", "32"))
        )
        self.semantic_max_tokens = max(
            self.semantic_soft_tokens + 12,
            int(os.getenv("SEMANTIC_MAX_TOKENS", "52")),
        )
        self.emergency_buffer_seconds = max(
            30.0,
            float(os.getenv("SEMANTIC_AUDIO_CAPACITY_SECONDS", "90")),
        )
        self._final_queue_max_bytes = int(
            max(
                self.emergency_buffer_seconds * 2,
                float(os.getenv("ASR_FINAL_QUEUE_MAX_SECONDS", "180")),
            )
            * self.bytes_per_second
        )
        self.boundary_overlap_seconds = min(
            1.5,
            max(
                0.65,
                float(os.getenv("VAD_BOUNDARY_OVERLAP_SECONDS", "1.2")),
            ),
        )
        self.final_deadline_seconds = max(
            4.0, float(os.getenv("ASR_FINAL_DEADLINE_SECONDS", "12"))
        )
        self.final_comparison_grace_seconds = max(
            0.2,
            float(
                os.getenv(
                    "ASR_FINAL_COMPARISON_GRACE_SECONDS",
                    "3.0"
                    if session.asr_engine == "adaptive"
                    else "8.0"
                    if session.asr_engine == "speechmatics"
                    else "1.4",
                )
            ),
        )

    async def start(self) -> None:
        """Open one native PCM stream for the lifetime of this capture."""

        if not getattr(self.client, "streaming_available", False):
            return
        try:
            self._pcm_stream = await self.client.open_pcm_stream()
            self._stream_mode = True
        except Exception as exc:
            self._pcm_stream = None
            self._stream_mode = False
            await self.callbacks.on_degraded(f"local_asr_stream:{type(exc).__name__}")

    @property
    def buffered_seconds(self) -> float:
        return len(self.buffer) / self.bytes_per_second

    def _typical_pause(self) -> float:
        return typical_pause_seconds(
            self._pause_profile,
            default=self.target_endpoint_silence_seconds,
        )

    def _semantic_continuation_expected(self, text: str) -> bool:
        """Return whether a short acoustic breath is inside sacred speech.

        A decoder can expose the beginning of its newest word as stable just
        before a pause (``... جاعل الملائ`` in the venue trace).  The complete
        string may then be too corrupted for the Quran continuation index,
        while the same text without that unfinished final token is a strong
        match.  Probe both forms before handing the stream to another manager.
        This only postpones the cheap eight-second handoff; the twelve-second
        safeguard and emergency capacity remain intact.
        """

        probe = self.semantic_continuation_probe
        cleaned = " ".join(text.split()).strip()
        if probe is None or not cleaned:
            return False
        try:
            if probe(cleaned):
                return True
            words = cleaned.split()
            return bool(len(words) >= 5 and probe(" ".join(words[:-1])))
        except Exception:
            # Reference hints must never interrupt audio capture.
            return False

    @staticmethod
    def _unstable_tail_settle_seconds(typical_pause: float) -> float:
        """Wait for one decoder frame, not a fixed 1.1-second long pause.

        Nemotron's newest word may remain revisable at the beginning of a
        genuine breath. One 560 ms frame plus a small margin is sufficient to
        avoid committing in the middle of that word. Requiring 1.1 seconds
        made every short pause unusable for fast speakers.
        """

        return max(0.62, min(0.82, typical_pause + 0.12))

    def _prompt(self) -> str | None:
        # Whisper prompt tokens are decoded as plausible preceding speech.
        # Names, terminology and even earlier transcript text therefore leak
        # into silence/quiet speech. Keep them exclusively in the reviewer and
        # comparison layers; live decoding must remain audio-only.
        return None

    async def _stream_partial(
        self,
        utterance_id: str,
        hypothesis: EngineHypothesis,
        stable_text: str,
    ) -> None:
        if self._closed or utterance_id != self._stream_utterance_id:
            return
        if hypothesis.provider.startswith("whisperkit-stream:"):
            # WhisperKit emits token partials while a snapshot is decoding,
            # but no chunk.progress heartbeat. Wake the bounded writer
            # without claiming those samples as processed.
            self._stream_progress_at = time.monotonic()
            self._stream_progress_event.set()
        prefix = self._stream_recovery_prefixes.get(utterance_id, "")
        if prefix:
            hypothesis.text = self._join_recovered_text(prefix, hypothesis.text)
            stable_text = self._join_recovered_text(prefix, stable_text)
        if self._handoff_prefix:
            raw_stable = stable_text
            hypothesis.text = self._trim_known_handoff_overlap(
                self._handoff_prefix,
                hypothesis.text,
            )
            stable_text = self._trim_known_handoff_overlap(
                self._handoff_prefix,
                stable_text,
            )
            removed_stable_words = max(
                0,
                len(raw_stable.split()) - len(stable_text.split()),
            )
            if removed_stable_words and hypothesis.stable_tokens:
                hypothesis.stable_tokens = hypothesis.stable_tokens[
                    min(removed_stable_words, len(hypothesis.stable_tokens)) :
                ]
            if not hypothesis.text and not stable_text:
                # The new manager has decoded only the deliberately replayed
                # boundary tail. It is not new live speech.
                return
            if stable_text.strip():
                self._handoff_awaiting_voice = False
                self._handoff_started_at = None
                self._handoff_seed_bytes = 0
                self._handoff_post_signal_seen = False
                self._handoff_no_text_recoveries = 0
                if self.callbacks.on_handoff_state is not None:
                    await self.callbacks.on_handoff_state(False)
        hypothesis.stable_text = stable_text
        logical_id = self._logical_id(utterance_id)
        hypothesis.utterance_id = logical_id
        hypothesis.stream_revision += self._revision_bases.get(utterance_id, 0)
        self._logical_revisions[logical_id] = max(
            self._logical_revisions.get(logical_id, 0), hypothesis.stream_revision
        )
        if hypothesis.text != self._stream_partial_text or stable_text != self._stream_stable_text:
            self._last_decoder_text_at = self._elapsed_seconds
        self._stream_partial_text = hypothesis.text
        self._stream_stable_text = stable_text
        self._stream_stable_tokens = list(hypothesis.stable_tokens)
        # Decoder progress is direct evidence that the speaker is still
        # producing useful audio, even when Silero misses a quiet syllable.
        # The former endpoint used only VAD's last positive frame. In the
        # venue trace that timestamp stopped six seconds before Nemotron did,
        # so the stream was committed in words such as الله and ضلالة. Keep
        # the fixed pause clock anchored to the latest decoded speech too.
        progress_at = min(self._elapsed_seconds, hypothesis.end_seconds)
        if progress_at > 0:
            self.last_voice_at = max(self.last_voice_at or 0.0, progress_at)
        await self.callbacks.on_hypothesis(hypothesis)

    @classmethod
    def _trim_known_handoff_overlap(cls, previous: str, current: str) -> str:
        """Remove audio that is known to have been replayed at a handoff.

        Unlike general transcript deduplication, a one-word match is safe here:
        the second stream was explicitly seeded with the first stream's voiced
        tail. A genuinely repeated next word remains as the following token.
        """

        previous_words = previous.strip().split()
        current_words = current.strip().split()
        if not previous_words or not current_words:
            return " ".join(current_words)
        previous_tokens = cls._normalized_tokens(previous)
        current_tokens = cls._normalized_tokens(current)
        maximum = min(10, len(previous_tokens), len(current_tokens))
        for size in range(maximum, 0, -1):
            if previous_tokens[-size:] == current_tokens[:size]:
                return " ".join(current_words[size:]).strip()
        return " ".join(current_words).strip()

    async def _stream_progress(
        self,
        utterance_id: str,
        audio_milliseconds: int,
        _decode_milliseconds: int | None,
    ) -> None:
        if self._closed or utterance_id != self._stream_utterance_id:
            return
        self._stream_progress_at = time.monotonic()
        previous_processed = self._stream_processed_bytes
        processed = max(
            previous_processed,
            self._stream_replay_start_bytes
            + int(audio_milliseconds * self.bytes_per_second / 1000),
        )
        self._stream_processed_bytes = processed
        # Inspect the audio Nemotron actually consumed, in short frames. This
        # catches quiet continuation syllables missed by Silero without
        # extending the pause clock for a steady noise floor.
        if self.speech_started_at is not None and processed > previous_processed:
            through = min(len(self.buffer), processed)
            frame_bytes = self._pcm_bytes(0.1)
            signal_floor = max(55.0, self.noise_floor * 1.22)
            last_signal_end = 0
            for start in range(previous_processed, through, frame_bytes):
                end = min(through, start + frame_bytes)
                if self._rms(bytes(self.buffer[start:end])) > signal_floor:
                    last_signal_end = end
            if last_signal_end:
                signal_at = self.speech_started_at + last_signal_end / self.bytes_per_second
                self.last_voice_at = max(
                    self.last_voice_at or 0.0,
                    min(self._elapsed_seconds, signal_at),
                )
        self._stream_progress_event.set()
        if self._stream_recovering:
            self._stream_recovering = False
            await self.callbacks.on_recovered("local_asr_stream")
            await self.callbacks.on_recovered("local_asr")
        if self.callbacks.on_capture_progress is not None:
            await self.callbacks.on_capture_progress(
                audio_milliseconds,
                self._handoff_awaiting_voice,
            )

    @classmethod
    def _join_recovered_text(cls, prefix: str, suffix: str) -> str:
        prefix = " ".join(prefix.split()).strip()
        suffix = " ".join(suffix.split()).strip()
        if not prefix:
            return suffix
        if not suffix:
            return prefix
        trimmed = cls._trim_text_overlap(prefix, suffix)
        return " ".join(part for part in (prefix, trimmed) if part).strip()

    async def _recover_stalled_stream(
        self,
        *,
        replay_from_start: bool = False,
        replay_start_bytes: int | None = None,
        report_degraded: bool = True,
    ) -> None:
        """Replace a decoder stream without dropping accepted capture audio.

        ``report_degraded=False`` is for planned, lossless re-seeding (the
        30-second frontier rotation). It is routine during long continuous
        speech and must not surface as a degraded pipeline to the moderator.
        """

        if self._stream_recovering:
            # The replacement stream has itself failed to acknowledge replay.
            # Escalate to LiveAudioStream so it can replace the entire client
            # connection and then switch to WhisperKit if Nemotron stalls
            # again. Returning silently here leaves the ingest worker blocked
            # forever while its bounded queue eventually drops live audio.
            raise RuntimeError("Replacement ASR stream did not resume")
        if (
            self._pcm_stream is None
            or self._stream_utterance_id is None
            or self.speech_started_at is None
        ):
            return
        self._stream_recovering = True
        previous_id = self._stream_utterance_id
        prefix = self._stream_stable_text
        processed = min(len(self.buffer), self._stream_processed_bytes)
        replay_overlap = self._pcm_bytes(self.boundary_overlap_seconds)
        # A decoder that has emitted no text has not established ownership of
        # any linguistic content, even if it acknowledged every audio frame.
        # Replaying only from its processed offset silently discarded the
        # beginning of a textless handoff. Preserve the whole owned buffer.
        replay_start = self._sample_floor(
            max(0, min(processed, replay_start_bytes))
            if replay_start_bytes is not None
            else 0
            if replay_from_start or not (prefix or self._stream_partial_text)
            else max(0, processed - replay_overlap)
        )
        try:
            if report_degraded:
                await self.callbacks.on_degraded("local_asr_stream:stalled_recovering")
            await self._pcm_stream.discard(previous_id)
            self._stream_recovery_prefixes.pop(previous_id, None)
            replacement_id = await self._pcm_stream.start_utterance(
                locale=self.session.source_locale,
                prompt=None,
                on_partial=self._stream_partial,
                on_progress=self._stream_progress,
                started_at=(
                    self.speech_started_at + replay_start / self.bytes_per_second
                ),
            )
            self._stream_utterance_id = replacement_id
            self._active_utterance_id = replacement_id
            logical_id = self._logical_id(previous_id)
            self._logical_utterances[replacement_id] = logical_id
            self._revision_bases[replacement_id] = self._logical_revisions.get(logical_id, 0)
            self._stream_recovery_prefixes[replacement_id] = prefix
            # Replay through the same bounded in-flight window as ordinary
            # capture. Sending an entire 20-90 second retained buffer in one
            # WebSocket command overwhelms a replacement manager and prevents
            # it from producing text, which then starts an endless replacement
            # loop while the outer capture ring fills up.
            maximum_unacknowledged = self._pcm_bytes(3 * 0.56)
            replay_through = min(
                len(self.buffer), replay_start + maximum_unacknowledged
            )
            self._stream_sent_bytes = replay_through
            self._stream_processed_bytes = replay_start
            self._stream_replay_start_bytes = replay_start
            self._stream_stable_tokens = []
            self._stream_progress_at = time.monotonic()
            if replay_from_start:
                self._handoff_started_at = self._elapsed_seconds
                self._handoff_seed_bytes = len(self.buffer)
            replay = bytes(self.buffer[replay_start:replay_through])
            if replay:
                await self._pcm_stream.append(replacement_id, replay)
        except Exception:
            self._stream_recovering = False
            raise

    async def _push_stream_buffer(self) -> None:
        if not self._stream_mode or self._pcm_stream is None:
            return
        if self.speech_started_at is None:
            return
        if self._stream_utterance_id is None:
            self._stream_utterance_id = await self._pcm_stream.start_utterance(
                locale=self.session.source_locale,
                prompt=self._prompt(),
                on_partial=self._stream_partial,
                on_progress=self._stream_progress,
                started_at=self.speech_started_at,
            )
            self._active_utterance_id = self._stream_utterance_id
            self._stream_sent_bytes = 0
            self._stream_stable_text = ""
            self._stream_partial_text = ""
            self._stream_stable_tokens = []
            self._stream_progress_at = time.monotonic()
            self._stream_processed_bytes = 0
            self._stream_replay_start_bytes = 0
        if len(self.buffer) <= self._stream_sent_bytes:
            return
        maximum_unacknowledged = self._pcm_bytes(3 * 0.56)
        unprocessed = max(0, self._stream_sent_bytes - self._stream_processed_bytes)
        if unprocessed >= maximum_unacknowledged:
            if isinstance(self.client, LocalWhisperKitClient):
                # WhisperKit can spend several seconds decoding one snapshot.
                # Keep accepting PCM into the owned buffer rather than
                # blocking the ingest worker for every 100 ms packet. Its
                # completed partial frees this in-flight window later.
                if (
                    self._stream_progress_at > 0
                    and time.monotonic() - self._stream_progress_at
                    >= self.stream_stall_seconds
                ):
                    await self._recover_stalled_stream()
                elif (
                    self.session.asr_engine == "cohere_arabic"
                    and len(self.buffer) - self._stream_processed_bytes
                    >= self._pcm_bytes(4.0)
                ):
                    raise WhisperKitLagging(
                        "WhisperKit is falling behind live audio; switching to Nemotron"
                    )
                return
            self._stream_progress_event.clear()
            try:
                await asyncio.wait_for(
                    self._stream_progress_event.wait(),
                    timeout=self.stream_stall_seconds,
                )
            except TimeoutError:
                await self._recover_stalled_stream()
                return
            unprocessed = max(0, self._stream_sent_bytes - self._stream_processed_bytes)
        allowance = max(0, maximum_unacknowledged - unprocessed)
        if allowance <= 0:
            return
        send_through = self._sample_floor(
            min(len(self.buffer), self._stream_sent_bytes + allowance)
        )
        pending = bytes(self.buffer[self._stream_sent_bytes : send_through])
        self._stream_sent_bytes = send_through
        await self._pcm_stream.append(self._stream_utterance_id, pending)
        unprocessed = max(0, self._stream_sent_bytes - self._stream_processed_bytes)
        if (
            unprocessed >= self._pcm_bytes(1.12)
            and self._stream_progress_at > 0
            and time.monotonic() - self._stream_progress_at >= self.stream_stall_seconds
        ):
            await self._recover_stalled_stream()

    async def push(self, pcm: bytes, seq: int | None = None) -> None:
        if self._closed:
            return
        self._last_seq = seq
        self._ensure_final_worker()
        now = time.monotonic()
        packet_seconds = len(pcm) / self.bytes_per_second
        self._elapsed_seconds += packet_seconds
        rms = self._rms(pcm)
        silero_signal = self.vad.is_speech(pcm)
        silero_voiced = silero_signal is True
        if silero_voiced:
            self._last_silero_voice_at = self._elapsed_seconds
        elif silero_signal is False and self.speech_started_at is None:
            # Let a moderate, steady room/line-input floor converge quickly.
            # Never learn the noise floor from an active utterance. Doing that
            # made quiet speech become its own "noise" after a few packets and
            # prevented the next words from reopening capture.
            self.noise_floor = self.noise_floor * 0.88 + rms * 0.12
        # Silero can return a false negative for quiet, short, or distant
        # speech. Do not let that suppress a clearly elevated microphone
        # signal entirely; use adaptive energy as a secondary detector.
        energy_multiplier = 1.55 if self.speech_started_at is not None else 1.75
        energy_high = rms > max(90.0, self.noise_floor * energy_multiplier)
        if silero_signal is None:
            # True fallback mode when Silero weights/runtime are unavailable.
            energy_voiced = energy_high
        else:
            # With Silero available, energy bridges only a short false-negative
            # around a detected word. Before Silero's first positive it can
            # bootstrap quiet speech, but the adapting floor prevents a steady
            # room hum from becoming an endless utterance.
            recent_silero = bool(
                self._last_silero_voice_at is not None
                and self._elapsed_seconds - self._last_silero_voice_at
                <= self.energy_bridge_seconds
            )
            bootstrap_energy = bool(
                self._last_silero_voice_at is None
                and (
                    self.speech_started_at is None
                    or self._elapsed_seconds - self.speech_started_at <= 1.2
                )
            )
            recent_decoder = bool(
                self._last_decoder_text_at > 0
                and self._elapsed_seconds - self._last_decoder_text_at <= 2.0
            )
            energy_voiced = bool(energy_high and (recent_silero or bootstrap_energy or recent_decoder))
        voiced = silero_voiced or energy_voiced
        if self._handoff_awaiting_voice and (voiced or rms > 2.0):
            # A VAD-negative packet is not proof of silence.  Once the standby
            # owns any non-trivial PCM after its overlap seed, that audio must
            # remain recoverable until a transcript claims it.  Only true
            # digital silence may use the cheap empty-handoff discard path.
            self._handoff_post_signal_seen = True
        if not voiced and silero_signal is not False:
            self.noise_floor = self.noise_floor * 0.96 + rms * 0.04

        packet_started_at = max(0.0, self._elapsed_seconds - packet_seconds)
        if voiced:
            if (
                self.speech_started_at is not None
                and self._pause_candidate_started_at is not None
                and packet_started_at > self._pause_candidate_started_at
            ):
                # Learn the speaker's normal breath cadence even when a short
                # hesitation is intentionally kept inside the same native
                # stream. Without these samples, fast speakers remain stuck at
                # the conservative cold-start threshold indefinitely.
                self._pause_profile.append(
                    packet_started_at - self._pause_candidate_started_at
                )
                if self.callbacks.on_pause_candidate is not None:
                    await self.callbacks.on_pause_candidate(
                        self._pause_candidate_started_at,
                        packet_started_at,
                    )
                self._pause_candidate_started_at = None
            if self.speech_started_at is None:
                if (
                    self._last_voice_ended_at is not None
                    and packet_started_at > self._last_voice_ended_at
                ):
                    self._pause_profile.append(
                        packet_started_at - self._last_voice_ended_at
                    )
                self.speech_started_at = max(
                    0.0,
                    self._elapsed_seconds
                    - packet_seconds
                    - len(self.pre_roll) / self.bytes_per_second,
                )
                self.buffer.clear()
                self._current_has_overlap = self._pre_roll_overlap_bytes > 0
                if not self._current_has_overlap:
                    self._handoff_prefix = ""
                    self._handoff_awaiting_voice = False
                self._active_utterance_id = str(uuid4())
                self._forced_boundary_eligible_at = None
                self._frontier_recovery_attempted = False
                self.buffer.extend(self.pre_roll)
                self.pre_roll.clear()
                self._pre_roll_overlap_bytes = 0
                if self.callbacks.on_speech_started is not None:
                    # Semantic cadence uses the detected physical onset, not
                    # the ASR buffer start which intentionally includes
                    # overlap/pre-roll from before this utterance.
                    await self.callbacks.on_speech_started(packet_started_at)
            self.last_voice_at = self._elapsed_seconds
            self.buffer.extend(pcm)
        elif self.speech_started_at is not None:
            if (
                self._pause_candidate_started_at is None
                and self.last_voice_at is not None
            ):
                self._pause_candidate_started_at = self.last_voice_at
            self.buffer.extend(pcm)
        else:
            self.pre_roll.extend(pcm)
            max_pre_roll_seconds = self.pre_roll_seconds + (
                self.boundary_overlap_seconds
                if self._pre_roll_overlap_bytes > 0
                else 0.0
            )
            max_pre_roll = self._pcm_bytes(max_pre_roll_seconds)
            if len(self.pre_roll) > max_pre_roll:
                removed = self._sample_floor(len(self.pre_roll) - max_pre_roll)
                del self.pre_roll[:removed]
                self._pre_roll_overlap_bytes = max(
                    0,
                    self._pre_roll_overlap_bytes - removed,
                )

        if self.speech_started_at is not None and self._stream_mode:
            try:
                await self._push_stream_buffer()
            except Exception as exc:
                await self.callbacks.on_degraded(
                    f"local_asr_stream:{type(exc).__name__}"
                )
                if self._pcm_stream is not None:
                    await self._pcm_stream.close()
                self._pcm_stream = None
                self._stream_mode = False

        if (
            not self._stream_mode
            and not getattr(self.client, "final_only", False)
            and self.speech_started_at is not None
            and self.buffered_seconds >= 0.8
            and now - self.last_partial_at >= 0.9
            and (self._partial_task is None or self._partial_task.done())
            and self._final_queue.empty()
        ):
            self.last_partial_at = now
            partial_window_bytes = self._pcm_bytes(
                max(
                    2.0,
                    float(os.getenv("ASR_PARTIAL_WINDOW_SECONDS", "8")),
                )
            )
            self._schedule_partial(
                bytes(self.buffer[-partial_window_bytes:]),
                self._active_utterance_id,
            )

        silence = (
            self._elapsed_seconds - self.last_voice_at
            if self.last_voice_at is not None
            else 0
        )
        # Do not discard an apparently empty standby stream here. Nemotron can
        # lag VAD by several frames, and quiet continuation words may have no
        # VAD-positive packet at all. The previous implementation measured the
        # watchdog from the *old* stream's last voiced packet and erased the
        # new stream (including already accepted continuation audio) before its
        # first stable token arrived. A silent standby is cheap and bounded by
        # the emergency audio capacity; it is finalized on close or at that
        # capacity, so accepted audio always has a decoder owner.
        has_stable_text = bool(self._stream_stable_text.strip())
        boundary_text = self._stream_stable_text
        sacred_probe_text = self._stream_stable_text
        stable_normalized = normalize_boundary_arabic(self._stream_stable_text)
        partial_normalized = normalize_boundary_arabic(self._stream_partial_text)
        if (
            partial_normalized
            and stable_normalized
            and partial_normalized.startswith(stable_normalized)
        ):
            sacred_probe_text = self._stream_partial_text
        unstable_tail = self._stream_tail_is_unstable(
            self._stream_partial_text,
            self._stream_stable_text,
        )
        utterance_seconds = (
            self._elapsed_seconds - self.speech_started_at
            if self.speech_started_at is not None
            else 0.0
        )
        # Short breaths remain inside one streaming decode. Before the
        # eight-second target only a genuine long silence may close it. After
        # the target, the next stable breath is a cheap handoff opportunity.
        # Twelve seconds is the bounded safeguard for continuous speech; it
        # waits one final 560 ms frame if the decoder still owns a revisable
        # token suffix.
        cadence_pause = max(
            0.55,
            min(0.9, self._typical_pause()),
        )
        completed_sacred_text = False
        if self.semantic_completion_probe is not None and boundary_text.strip():
            try:
                completed_sacred_text = bool(
                    self.semantic_completion_probe(boundary_text)
                )
            except Exception:
                completed_sacred_text = False
        content_boundary = score_boundary(
            boundary_text,
            pause_seconds=silence,
            typical_pause=self._typical_pause(),
            completed_sacred_text=completed_sacred_text,
        )
        content_sensitive_endpoint = bool(
            utterance_seconds >= 4.0
            and utterance_seconds < self.pause_sensitive_target_seconds
            and silence >= cadence_pause
            and content_boundary.score >= 0.72
            and (content_boundary.token_count >= 10 or completed_sacred_text)
            and not content_boundary.incomplete
            and not content_boundary.continuation_likely
        )
        early_endpoint = bool(
            utterance_seconds < self.pause_sensitive_target_seconds
            and (
                silence >= self.early_endpoint_silence_seconds
                or content_sensitive_endpoint
            )
        )
        target_endpoint = bool(
            utterance_seconds >= self.pause_sensitive_target_seconds
            and silence >= self.target_endpoint_silence_seconds
        )
        endpoint_candidate = bool(
            self.speech_started_at is not None
            and (early_endpoint or target_endpoint)
            and not unstable_tail
            and (has_stable_text or not self._stream_mode)
        )
        continuing_sacred_text = bool(
            endpoint_candidate
            and self._semantic_continuation_expected(sacred_probe_text)
        )
        natural_endpoint = bool(endpoint_candidate and not continuing_sacred_text)
        if (
            utterance_seconds >= self.forced_boundary_seconds
            and self._forced_boundary_eligible_at is None
        ):
            self._forced_boundary_eligible_at = self._elapsed_seconds
        # Twenty seconds requests a rolling checkpoint. At a pause it can
        # rotate immediately. During continuous speech, wait until 30 seconds
        # and rotate only when the latest stable token is far enough behind
        # Nemotron's processed head to be immutable and still inside the 1.2s
        # replay overlap. The unfinished word then belongs to both managers,
        # so neither the flush nor the handoff can cut it away.
        forced_boundary = bool(
            self.speech_started_at is not None
            and self._forced_boundary_eligible_at is not None
            and (
                silence >= self.target_endpoint_silence_seconds
            )
            and not unstable_tail
            and (has_stable_text or not self._stream_mode)
        )
        processed_head_seconds = (
            (self.speech_started_at or 0.0)
            + min(len(self.buffer), self._stream_processed_bytes)
            / self.bytes_per_second
        )
        stable_frontier = max(
            (
                token.end_seconds
                for token in self._stream_stable_tokens
                if token.stable
                and token.end_seconds <= processed_head_seconds - 0.32
            ),
            default=0.0,
        )
        # A final-only CPU decoder has no streaming token frontier. Bound
        # continuous speech with the same overlap and deduplication as above.
        rolling_boundary = bool(
            getattr(self.client, "final_only", False)
            and len(self.buffer) >= self._pcm_bytes(self.hard_boundary_seconds)
            and voiced
        ) or bool(
            self._stream_mode
            and self.speech_started_at is not None
            and utterance_seconds >= self.hard_boundary_seconds
            and voiced
            and has_stable_text
            and stable_frontier >= (
                processed_head_seconds - self.boundary_overlap_seconds
            )
            and self._stream_sent_bytes >= len(self.buffer)
        )
        frontier_outside_overlap = bool(
            self._stream_mode
            and self.speech_started_at is not None
            and utterance_seconds >= self.hard_boundary_seconds
            and not self._stream_recovering
            and not self._frontier_recovery_attempted
            and (
                not self._stream_stable_tokens
                or stable_frontier
                < processed_head_seconds - self.boundary_overlap_seconds
            )
        )
        if frontier_outside_overlap:
            # The decoder has no recent safe ownership frontier. Seed a fresh
            # manager from the latest stable word (plus overlap), retaining all
            # later PCM. With no frontier, replay the complete interval.
            self._frontier_recovery_attempted = True
            replay_start_bytes = 0
            if stable_frontier > 0 and self.speech_started_at is not None:
                replay_start_bytes = self._sample_floor(
                    self._pcm_bytes(stable_frontier - self.speech_started_at)
                    - self._pcm_bytes(self.boundary_overlap_seconds)
                )
            await self._recover_stalled_stream(
                replay_from_start=not bool(stable_frontier),
                replay_start_bytes=replay_start_bytes,
                report_degraded=False,
            )
            return
        emergency_boundary = self.buffered_seconds >= self.emergency_buffer_seconds
        handoff_age = (
            self._elapsed_seconds - self._handoff_started_at
            if self._handoff_started_at is not None
            else 0.0
        )
        post_handoff_audio_seconds = max(
            0.0,
            (len(self.buffer) - self._handoff_seed_bytes) / self.bytes_per_second,
        )
        handoff_no_text_boundary = bool(
            self._handoff_awaiting_voice
            and self._stream_utterance_id is not None
            and not self._stream_stable_text.strip()
            and handoff_age >= self.handoff_finalize_seconds
            and post_handoff_audio_seconds >= 1.12
            and not self._stream_recovering
        )
        progress_stalled = False
        if handoff_no_text_boundary:
            if not self._handoff_post_signal_seen:
                # Only the deliberately replayed tail and subsequent silence
                # exist. The preceding final already owns the tail.
                await self._discard_empty_handoff()
                return
            # A healthy decoder can acknowledge several chunks before its
            # first Arabic word crosses the stability frontier. Restarting it
            # merely because text was not stable after 2.4 seconds discarded
            # that accumulated context and created the visible handoff hole.
            # Recover only when decoder progress itself has stopped.
            progress_stalled = bool(
                self._stream_progress_at > 0
                and time.monotonic() - self._stream_progress_at
                >= self.stream_stall_seconds
            ) and bool(
                self._stream_sent_bytes - self._stream_processed_bytes
                >= self._pcm_bytes(1.12)
            )
            if progress_stalled and self._handoff_no_text_recoveries == 0:
                self._handoff_no_text_recoveries = 1
                await self._recover_stalled_stream(replay_from_start=True)
                return
        handoff_recovery_finalize = bool(
            handoff_no_text_boundary
            and progress_stalled
            and self._handoff_post_signal_seen
            and not voiced
            and silence >= self.target_endpoint_silence_seconds
        )
        settle_seconds = min(
            self._unstable_tail_settle_seconds(self._typical_pause()),
            max(0.1, self.target_endpoint_silence_seconds),
        )
        voiced_through_bytes = max(0, int(
            ((self.last_voice_at or 0.0) - (self.speech_started_at or 0.0))
            * self.bytes_per_second
        ))
        textless_handoff_endpoint = bool(
            handoff_no_text_boundary
            # Give a healthy Arabic decoder enough cache frames to expose its
            # first stable word. The normal 2.4-second handoff window is too
            # short for quiet continuation speech; six seconds is still well
            # below the forced and emergency ownership boundaries.
            and handoff_age >= max(6.0, self.handoff_finalize_seconds * 2.5)
            and self._handoff_post_signal_seen
            and not voiced
            and silence >= self.target_endpoint_silence_seconds
            and self._stream_sent_bytes >= len(self.buffer)
            and self._stream_processed_bytes >= voiced_through_bytes
        )
        safe_native_pause = not self._stream_mode or (
            not voiced
            and not unstable_tail
            and silence >= settle_seconds
            and self._elapsed_seconds - self._last_decoder_text_at >= settle_seconds
            and self._stream_sent_bytes >= len(self.buffer)
            and (
                self._stream_processed_bytes >= voiced_through_bytes
                or (has_stable_text and self._stream_processed_bytes == 0)
            )
        )
        # Semantic caption boundaries must not recycle the acoustic decoder.
        # Only a settled speech endpoint can transfer audio ownership; a brief
        # pause inside a sentence is kept in the same Nemotron context.
        if self.speech_started_at is not None and (
            ((natural_endpoint or forced_boundary) and safe_native_pause)
            or rolling_boundary
            or emergency_boundary
            or handoff_recovery_finalize
            or textless_handoff_endpoint
        ):
            if not has_stable_text and silero_signal is False and rms > 0:
                # A false energy-only start with no decoded speech is room
                # noise. Learn that floor before returning to idle so the very
                # next packet cannot immediately open another empty stream.
                self.noise_floor = max(self.noise_floor, rms)
            utterance = bytearray(self.buffer)
            start = self.speech_started_at
            end = self._elapsed_seconds
            has_overlap = self._current_has_overlap
            stream_utterance_id = self._stream_utterance_id
            stream_sent_bytes = self._stream_sent_bytes
            utterance_id = stream_utterance_id or self._active_utterance_id
            handoff_prefix = self._stream_stable_text or self._stream_partial_text
            self._stream_utterance_id = None
            self._active_utterance_id = None
            self._stream_sent_bytes = 0
            self._stream_processed_bytes = 0
            self._stream_replay_start_bytes = 0
            self._stream_progress_at = 0.0
            self._stream_stable_text = ""
            self._stream_partial_text = ""
            self._stream_stable_tokens = []
            self._pause_candidate_started_at = None
            self._forced_boundary_eligible_at = None
            self._checkpoint_requested = False
            self._frontier_recovery_attempted = False
            overlap = b""
            handoff_pre_roll = b""
            if (emergency_boundary or rolling_boundary or forced_boundary) and voiced:
                overlap_bytes = self._pcm_bytes(self.boundary_overlap_seconds)
                overlap = utterance[-overlap_bytes:]
            elif not emergency_boundary:
                # Keep a short tail in the next stream's pre-roll. It covers
                # quiet boundary words and native-stream handoff latency; the
                # ordered final worker removes any repeated words from the next
                # transcript. Unlike an emergency overlap, this remains idle
                # until new speech is actually detected and cannot create an
                # empty duplicate utterance during silence.
                # VAD-negative audio can still contain quiet boundary words.
                # Keep a contiguous tail so the next decoder hears those words
                # and its timestamps remain aligned with the session clock.
                handoff_pre_roll = self._voiced_handoff_tail(utterance, silence)
            self.buffer[:] = bytes(len(self.buffer))
            self.buffer.clear()
            self.speech_started_at = None
            self._last_voice_ended_at = self.last_voice_at
            self.last_voice_at = None
            self._current_has_overlap = False
            self.vad.reset()
            self._last_silero_voice_at = None
            await self._cancel_partial()
            boundary_reason = (
                "emergency"
                if emergency_boundary
                else "handoff_recovery_finalize"
                if handoff_recovery_finalize
                else "forced"
                if forced_boundary or rolling_boundary
                else "silence"
            )
            if self.callbacks.on_speech_ended is not None:
                await self.callbacks.on_speech_ended(
                    self._last_voice_ended_at or end,
                    boundary_reason,
                )
            will_open_handoff = bool(
                (handoff_pre_roll or overlap)
                and self._stream_mode
                and self._pcm_stream is not None
            )
            if will_open_handoff and self.callbacks.on_handoff_state is not None:
                # Publish ownership before the old final can reach semantic
                # assembly. This closes the race where its settle timer fired
                # milliseconds before the standby manager's first partial.
                await self.callbacks.on_handoff_state(True)
            elif self._handoff_awaiting_voice:
                self._handoff_awaiting_voice = False
                self._handoff_started_at = None
                self._handoff_seed_bytes = 0
                self._handoff_post_signal_seen = False
                self._handoff_no_text_recoveries = 0
                if self.callbacks.on_handoff_state is not None:
                    await self.callbacks.on_handoff_state(False)
            await self._enqueue_final(
                utterance,
                start=start,
                end=end,
                deduplicate_overlap=has_overlap,
                end_seq=seq,
                boundary_reason=boundary_reason,
                stream_utterance_id=stream_utterance_id,
                utterance_id=utterance_id,
                boundary_pause_seconds=silence,
                fallback_text=handoff_prefix,
                stream_sent_bytes=stream_sent_bytes,
            )
            if emergency_boundary:
                await self.callbacks.on_degraded("semantic_audio_capacity")
            if overlap:
                self.buffer.extend(overlap)
                overlap_seconds = len(overlap) / self.bytes_per_second
                self.speech_started_at = max(0.0, end - overlap_seconds)
                self.last_voice_at = end
                self._current_has_overlap = True
                self._active_utterance_id = str(uuid4())
                self._frontier_recovery_attempted = False
                self._handoff_prefix = handoff_prefix
                self._handoff_awaiting_voice = True
                self._handoff_started_at = end
                self._handoff_seed_bytes = len(overlap)
                self._handoff_post_signal_seen = False
                self._handoff_no_text_recoveries = 0
                # Continuous speech already exists beyond this acoustic
                # checkpoint. Start the standby manager immediately so the
                # browser capture ring never waits for another VAD transition.
                if self._stream_mode and self._pcm_stream is not None:
                    await self._push_stream_buffer()
            elif handoff_pre_roll:
                if self._stream_mode and self._pcm_stream is not None:
                    # Do not return to an idle VAD gate between managers. Seed
                    # the standby manager immediately with the voiced tail and
                    # keep feeding it while the first manager flushes. The
                    # standby remains the owner until it emits or is finalized;
                    # lack of an early partial is never permission to erase it.
                    self.buffer.extend(handoff_pre_roll)
                    overlap_seconds = len(handoff_pre_roll) / self.bytes_per_second
                    self.speech_started_at = max(0.0, end - overlap_seconds)
                    # This stream's endpoint/stall clocks start at ownership
                    # transfer. Reusing the preceding VAD timestamp gave a new
                    # manager only a fraction of its intended grace period.
                    self.last_voice_at = end
                    self._current_has_overlap = True
                    self._active_utterance_id = str(uuid4())
                    self._frontier_recovery_attempted = False
                    self._handoff_prefix = handoff_prefix
                    self._handoff_awaiting_voice = True
                    self._handoff_started_at = end
                    self._handoff_seed_bytes = len(handoff_pre_roll)
                    self._handoff_post_signal_seen = False
                    self._handoff_no_text_recoveries = 0
                    # Start and seed the standby manager now. Waiting for the
                    # next browser packet let queued capture grow behind a
                    # manager checkout and delayed the first continuation by
                    # multiple decoder frames.
                    await self._push_stream_buffer()
                else:
                    # Legacy/file adapters have no second streaming manager;
                    # preserve their VAD-owned pre-roll behavior.
                    self.pre_roll.clear()
                    self.pre_roll.extend(handoff_pre_roll)
                    self._pre_roll_overlap_bytes = len(handoff_pre_roll)

    async def _discard_empty_handoff(self) -> None:
        stream_id = self._stream_utterance_id
        if self._pcm_stream is not None and stream_id is not None:
            await self._pcm_stream.discard(stream_id)
        self._stream_recovery_prefixes.pop(stream_id or "", None)
        self._stream_utterance_id = None
        self._active_utterance_id = None
        self._stream_sent_bytes = 0
        self._stream_processed_bytes = 0
        self._stream_replay_start_bytes = 0
        self._stream_progress_at = 0.0
        self._stream_stable_text = ""
        self._stream_partial_text = ""
        self._stream_stable_tokens = []
        self._stream_recovering = False
        self._handoff_awaiting_voice = False
        self._handoff_prefix = ""
        self._handoff_started_at = None
        self._handoff_seed_bytes = 0
        self._handoff_post_signal_seen = False
        self._handoff_no_text_recoveries = 0
        self._pause_candidate_started_at = None
        self._forced_boundary_eligible_at = None
        self._checkpoint_requested = False
        self._frontier_recovery_attempted = False
        self.speech_started_at = None
        self.last_voice_at = None
        self._current_has_overlap = False
        self._erase_audio(self.buffer)
        self.vad.reset()
        self._last_silero_voice_at = None
        if self.callbacks.on_handoff_state is not None:
            await self.callbacks.on_handoff_state(False)

    @staticmethod
    def _stream_tail_is_unstable(partial_text: str, stable_text: str) -> bool:
        partial = " ".join(partial_text.split()).strip()
        stable = " ".join(stable_text.split()).strip()
        if not partial or not stable or partial == stable:
            return False
        # Any unresolved suffix or revision means the current decoder frame
        # has not yet confirmed the last word as safe to cut after.
        return True

    async def close(self) -> None:
        self._closed = True
        await self._cancel_partial()
        replay_only_handoff = bool(
            self._handoff_awaiting_voice
            and self._handoff_seed_bytes > 0
            and len(self.buffer) <= self._handoff_seed_bytes
        )
        if self._handoff_awaiting_voice:
            # Closing is also an ownership boundary. A stream with audio after
            # its overlap seed is finalized below; a pure seed is discarded.
            self._handoff_awaiting_voice = False
            self._handoff_started_at = None
            self._handoff_seed_bytes = 0
            self._handoff_post_signal_seen = False
            self._handoff_no_text_recoveries = 0
            if self.callbacks.on_handoff_state is not None:
                await self.callbacks.on_handoff_state(False)
        if replay_only_handoff:
            # No packet arrived after the known overlap seed and therefore no
            # new audio is at risk. The preceding final already owns these
            # bytes; avoid invoking a legacy/file decoder for duplicate audio.
            self._erase_audio(self.buffer)
            self.speech_started_at = None
            self.last_voice_at = None
            self._active_utterance_id = None
            self._current_has_overlap = False
        if self.buffer and self.speech_started_at is not None:
            utterance = bytearray(self.buffer)
            stream_utterance_id = self._stream_utterance_id
            stream_sent_bytes = self._stream_sent_bytes
            utterance_id = stream_utterance_id or self._active_utterance_id
            self._stream_utterance_id = None
            self._active_utterance_id = None
            self.buffer[:] = bytes(len(self.buffer))
            self.buffer.clear()
            if self.callbacks.on_speech_ended is not None:
                await self.callbacks.on_speech_ended(
                    self.last_voice_at or self._elapsed_seconds,
                    "close",
                )
            await self._enqueue_final(
                utterance,
                start=self.speech_started_at,
                end=self._elapsed_seconds,
                deduplicate_overlap=self._current_has_overlap,
                end_seq=self._last_seq,
                boundary_reason="close",
                stream_utterance_id=stream_utterance_id,
                utterance_id=utterance_id,
                boundary_pause_seconds=None,
                fallback_text=self._stream_stable_text or self._stream_partial_text,
                stream_sent_bytes=stream_sent_bytes,
            )
        if self._final_worker_task is not None:
            drain_timed_out = False
            drain_timeout = min(
                45.0,
                max(
                    self.final_deadline_seconds + 2.0,
                    self.final_deadline_seconds * self._final_queue.qsize() + 2.0,
                ),
            )
            try:
                await asyncio.wait_for(
                    self._final_queue.join(),
                    timeout=drain_timeout,
                )
            except TimeoutError:
                drain_timed_out = True
                await self.callbacks.on_degraded("asr_final_queue:drain_timeout")
            if drain_timed_out and self._final_worker_task is not None:
                self._final_worker_task.cancel()
            await self._stop_final_worker()
        if self._pcm_stream is not None:
            await self._pcm_stream.discard(self._stream_utterance_id)
            await self._pcm_stream.close()
            self._pcm_stream = None
            self._stream_utterance_id = None
        self.vad.reset()
        self.pre_roll[:] = bytes(len(self.pre_roll))
        self.pre_roll.clear()
        self._pre_roll_overlap_bytes = 0
        self._stream_recovery_prefixes.clear()
        self._stream_progress_at = 0.0
        self._stream_processed_bytes = 0
        self._stream_replay_start_bytes = 0
        self._handoff_awaiting_voice = False
        self._handoff_prefix = ""
        self._handoff_started_at = None
        self._handoff_seed_bytes = 0
        self._handoff_post_signal_seen = False
        self._handoff_no_text_recoveries = 0

    async def abort_for_replay(self) -> None:
        """Release a failed decoder without draining it for up to 45 seconds.

        The capture owner retains the unfinalized PCM for replay. Therefore
        cancellation must not acknowledge/erase that owner's packet ring.
        """
        self._closed = True
        await self._cancel_partial()
        task = self._final_worker_task
        self._final_worker_task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        while not self._final_queue.empty():
            job = self._final_queue.get_nowait()
            if isinstance(job, self.FinalJob):
                self._erase_audio(job.pcm)
            self._final_queue.task_done()
        self._final_queued_bytes = 0
        self._erase_audio(self.buffer)
        self._erase_audio(self.pre_roll)
        if self._pcm_stream is not None:
            await self._pcm_stream.close()
            self._pcm_stream = None
        self._stream_utterance_id = None
        self._active_utterance_id = None
        self._stream_recovery_prefixes.clear()
        self.vad.reset()

    async def request_checkpoint(self) -> None:
        """Finalize at the next stable word while a standby stream takes over."""

        if self._closed or self.speech_started_at is None:
            return
        unprocessed = max(0, self._stream_sent_bytes - self._stream_processed_bytes)
        if (
            unprocessed >= self._pcm_bytes(1.12)
            and self._stream_progress_at > 0
            and time.monotonic() - self._stream_progress_at >= self.stream_stall_seconds
        ):
            await self._recover_stalled_stream()
            return
        self._forced_boundary_eligible_at = self._elapsed_seconds
        self._checkpoint_requested = True
        # Drive the endpoint state machine even if capture stopped immediately
        # after its last voiced packet. This is control padding in RAM only;
        # it is never persisted or reported as accepted venue audio.
        await self.push(b"\x00" * 3_200, self._last_seq)

    def _ensure_final_worker(self) -> None:
        if self._final_worker_task is None:
            self._final_worker_task = asyncio.create_task(self._run_final_worker())

    async def _enqueue_final(
        self,
        pcm: bytearray,
        *,
        start: float,
        end: float,
        deduplicate_overlap: bool,
        end_seq: int | None,
        boundary_reason: str = "silence",
        boundary_pause_seconds: float | None = None,
        stream_utterance_id: str | None = None,
        utterance_id: str | None = None,
        fallback_text: str = "",
        stream_sent_bytes: int | None = None,
    ) -> None:
        self._ensure_final_worker()
        job = self.FinalJob(
            pcm=pcm,
            start=start,
            end=end,
            deduplicate_overlap=deduplicate_overlap,
            end_seq=end_seq,
            boundary_reason=boundary_reason,
            boundary_pause_seconds=boundary_pause_seconds,
            stream_utterance_id=stream_utterance_id,
            utterance_id=utterance_id,
            fallback_text=fallback_text,
            stream_sent_bytes=stream_sent_bytes,
        )
        if (
            self._final_queue.full()
            or self._final_queued_bytes + len(pcm) > self._final_queue_max_bytes
        ):
            # Apply backpressure to the outer 120-second capture ring. Queue
            # pressure is recoverable; deleting a final job here created a real
            # audio hole while still acknowledging its packets to the browser.
            await self.callbacks.on_degraded("asr_final_queue:backpressure")
        await self._final_queue.put(job)
        self._final_queued_bytes += len(pcm)

    async def _run_final_worker(self) -> None:
        while True:
            job = await self._final_queue.get()
            if job is None:
                self._final_queue.task_done()
                return
            delivered = False
            deliveries_before = self._final_deliveries
            try:
                delivered = await self._transcribe(
                    bytes(job.pcm),
                    final=True,
                    start=job.start,
                    end=job.end,
                    deduplicate_overlap=job.deduplicate_overlap,
                    boundary_reason=job.boundary_reason,
                    boundary_pause_seconds=job.boundary_pause_seconds,
                    stream_utterance_id=job.stream_utterance_id,
                    utterance_id=job.utterance_id,
                    fallback_text=job.fallback_text,
                    pending_native_audio=(
                        bytes(job.pcm[job.stream_sent_bytes:])
                        if job.stream_sent_bytes is not None else b""
                    ),
                )
                if not delivered:
                    # Text may already have reached the pipeline before a
                    # follow-up callback failed; never deliver it twice.
                    delivered = (
                        self._final_deliveries != deliveries_before
                        or await self._deliver_preserved_final(job)
                    )
                if not delivered:
                    # A final job is the last owner of this immutable buffer.
                    # If an unexpected adapter/callback failure prevented text
                    # delivery, account the exact interval before the buffer is
                    # erased so a later successful job cannot acknowledge the
                    # missing range implicitly through its cumulative seq.
                    await self._emit_audio_gap(
                        "asr_final_worker_failure",
                        len(job.pcm),
                        job.start,
                        job.end,
                    )
                    delivered = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # One failed final must not terminate the ordered worker and
                # strand every later accepted interval in its queue.
                try:
                    await self.callbacks.on_degraded(
                        f"asr_final_worker:{type(exc).__name__}"
                    )
                    if self._final_deliveries != deliveries_before:
                        # Text for this interval already reached the pipeline;
                        # only a follow-up callback failed.
                        delivered = True
                    else:
                        delivered = await self._deliver_preserved_final(job)
                    if not delivered:
                        await self._emit_audio_gap(
                            "asr_final_worker_failure",
                            len(job.pcm),
                            job.start,
                            job.end,
                        )
                        delivered = True
                except Exception:
                    # Keep the capture ring unacknowledged for replay if even
                    # the gap accounting callback is unavailable.
                    pass
            finally:
                self._final_queued_bytes = max(
                    0,
                    self._final_queued_bytes - len(job.pcm),
                )
                self._erase_audio(job.pcm)
                self._final_queue.task_done()
                if delivered and self.callbacks.on_audio_finalized is not None:
                    try:
                        await self.callbacks.on_audio_finalized(job.end_seq)
                    except Exception:
                        # Accounting callbacks cannot kill the ordered worker;
                        # the outer bounded ring will retain the interval and
                        # safely age it out or replay it during recovery.
                        pass
                if not self._final_queue.full():
                    try:
                        await self.callbacks.on_recovered("asr_final_queue")
                    except Exception:
                        pass

    async def _stop_final_worker(self) -> None:
        task = self._final_worker_task
        if task is None:
            return
        if not task.done():
            try:
                self._final_queue.put_nowait(None)
            except asyncio.QueueFull:
                task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self._final_worker_task = None
        while not self._final_queue.empty():
            queued = self._final_queue.get_nowait()
            if isinstance(queued, self.FinalJob):
                dropped_bytes = len(queued.pcm)
                self._erase_audio(queued.pcm)
                await self._emit_audio_gap(
                    "asr_final_queue_shutdown",
                    dropped_bytes,
                    queued.start,
                    queued.end,
                )
                if self.callbacks.on_audio_finalized is not None:
                    await self.callbacks.on_audio_finalized(queued.end_seq)
            self._final_queue.task_done()

    @staticmethod
    def _erase_audio(pcm: bytearray) -> None:
        pcm[:] = bytes(len(pcm))
        pcm.clear()

    async def _deliver_preserved_final(self, job: "AdaptiveLocalSpeechSession.FinalJob") -> bool:
        """Publish the live hypothesis when the final decode path failed.

        The ordered live text is weaker than a final decode, but it is real
        accepted speech. Holding it for review is better than turning a fully
        transcribed interval into an audio gap.
        """

        preserved = " ".join(job.fallback_text.split()).strip()
        if not preserved:
            return False
        if job.deduplicate_overlap and self._last_final_text:
            preserved = self._trim_text_overlap(self._last_final_text, preserved)
            if not preserved:
                return False
        hypothesis = EngineHypothesis(
            text=preserved,
            stable_text=preserved,
            final=True,
            provider=f"{getattr(self.client, 'model', 'local-asr')}:preserved-live",
            checkpoint_verification="timed_out",
            uncertainty_reasons=["asr_final_recovery_required"],
            start_seconds=job.start,
            end_seconds=job.end,
            boundary_reason=job.boundary_reason,
            boundary_pause_seconds=job.boundary_pause_seconds,
            utterance_id=self._logical_id(job.utterance_id or job.stream_utterance_id),
        )
        try:
            if self.callbacks.on_final_audio is not None:
                await self.callbacks.on_final_audio(hypothesis, bytes(job.pcm))
            await self.callbacks.on_hypothesis(hypothesis)
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        self._final_deliveries += 1
        self._last_final_text = preserved
        return True

    async def _emit_audio_gap(
        self,
        reason: str,
        dropped_bytes: int,
        start_seconds: float,
        end_seconds: float,
    ) -> None:
        if self.callbacks.on_audio_gap_interval is not None:
            await self.callbacks.on_audio_gap_interval(
                reason,
                dropped_bytes,
                start_seconds,
                end_seconds,
            )
        elif self.callbacks.on_audio_gap is not None:
            await self.callbacks.on_audio_gap(reason, dropped_bytes)

    def _schedule_partial(
        self,
        pcm: bytes,
        utterance_id: str | None,
    ) -> None:
        task = asyncio.create_task(
            self._transcribe(
                pcm,
                final=False,
                utterance_id=utterance_id,
            )
        )
        self._partial_task = task

        def finished(completed: asyncio.Task) -> None:
            if self._partial_task is completed:
                self._partial_task = None

        task.add_done_callback(finished)

    async def _cancel_partial(self) -> None:
        task = self._partial_task
        if task is None or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if self._partial_task is task:
            self._partial_task = None

    async def _transcribe(
        self,
        pcm: bytes,
        *,
        final: bool,
        start: float = 0,
        end: float = 0,
        deduplicate_overlap: bool = False,
        boundary_reason: str | None = None,
        boundary_pause_seconds: float | None = None,
        stream_utterance_id: str | None = None,
        utterance_id: str | None = None,
        fallback_text: str = "",
        pending_native_audio: bytes = b"",
    ) -> bool:
        if stream_utterance_id and self._pcm_stream is not None:
            return await self._transcribe_inner(
                pcm,
                final=final,
                start=start,
                end=end,
                deduplicate_overlap=deduplicate_overlap,
                boundary_reason=boundary_reason,
                boundary_pause_seconds=boundary_pause_seconds,
                stream_utterance_id=stream_utterance_id,
                utterance_id=utterance_id or stream_utterance_id,
                fallback_text=fallback_text,
                pending_native_audio=pending_native_audio,
            )
        # Compatibility path for Docker/tests and older Argmax file servers.
        async with self._inference_lock:
            return await self._transcribe_inner(
                pcm,
                final=final,
                start=start,
                end=end,
                deduplicate_overlap=deduplicate_overlap,
                boundary_reason=boundary_reason,
                boundary_pause_seconds=boundary_pause_seconds,
                stream_utterance_id=None,
                utterance_id=utterance_id,
                fallback_text=fallback_text,
                pending_native_audio=pending_native_audio,
            )

    async def _transcribe_inner(
        self,
        pcm: bytes,
        *,
        final: bool,
        start: float,
        end: float,
        deduplicate_overlap: bool,
        boundary_reason: str | None,
        boundary_pause_seconds: float | None,
        stream_utterance_id: str | None,
        utterance_id: str | None,
        fallback_text: str = "",
        pending_native_audio: bytes = b"",
    ) -> bool:
        try:
            prompt = self._prompt()
            if (
                final
                and self.final_client is not None
                and self.session.asr_engine != "adaptive"
            ):
                try:
                    hypothesis, engine_failures = await self._hybrid_final(
                        pcm,
                        prompt,
                        stream_utterance_id=stream_utterance_id,
                        pending_native_audio=pending_native_audio,
                    )
                except Exception as exc:
                    detail = " ".join(str(exc).split())[:120]
                    reason = f"asr_final:{type(exc).__name__}"
                    if detail:
                        reason = f"{reason}:{detail}"
                    await self.callbacks.on_degraded(reason)
                    preserved = " ".join(fallback_text.split()).strip()
                    if not preserved:
                        await self._emit_audio_gap(
                            "asr_unrecoverable_final", len(pcm), start, end
                        )
                        return True
                    hypothesis = EngineHypothesis(
                        text=preserved,
                        stable_text=preserved,
                        final=True,
                        provider=(
                            f"{getattr(self.client, 'model', 'local-asr')}:"
                            "preserved-live"
                        ),
                        checkpoint_verification="timed_out",
                        uncertainty_reasons=["asr_final_recovery_required"],
                    )
                    engine_failures = [reason]
                if hypothesis is None:
                    quiet = self._rms(pcm) <= max(20.0, self.noise_floor * 0.35)
                    if quiet and not fallback_text.strip():
                        return True
                    hypothesis = await self._recover_empty_stream_final(
                        pcm,
                        prompt,
                        emit_gap=False,
                    )
                    if (
                        hypothesis is None
                        and self._recovery_confirmed_silence
                        and not fallback_text.strip()
                    ):
                        return True
                    if hypothesis is None:
                        preserved = " ".join(fallback_text.split()).strip()
                        if preserved:
                            hypothesis = EngineHypothesis(
                                text=preserved,
                                stable_text=preserved,
                                final=True,
                                provider=(
                                    f"{getattr(self.client, 'model', 'local-asr')}:"
                                    "preserved-live"
                                ),
                                checkpoint_verification="timed_out",
                                uncertainty_reasons=[
                                    "asr_final_recovery_required"
                                ],
                            )
                        else:
                            await self.callbacks.on_degraded(
                                "local_asr_empty_final:voiced_interval_unowned"
                            )
                            await self._emit_audio_gap(
                                "asr_unrecoverable_voiced_interval",
                                len(pcm),
                                start,
                                end,
                            )
                            return True
            elif stream_utterance_id and self._pcm_stream is not None:
                try:
                    hypothesis = await self._finish_native_stream(
                        stream_utterance_id, pending_native_audio
                    )
                except Exception as exc:
                    if (
                        isinstance(exc, NoSpeechDetected)
                        and not fallback_text.strip()
                        and self._voiced_seconds(pcm, self.noise_floor)
                        <= self.boundary_overlap_seconds + 0.2
                    ):
                        # When the speaker stops, the successor stream holds
                        # only the replayed handoff overlap (already in the
                        # previous caption) plus silence. "No speech" is the
                        # right answer there, not lost audio.
                        return True
                    if not isinstance(exc, NoSpeechDetected):
                        detail = " ".join(str(exc).split())[:120]
                        reason = f"local_asr_stream_final:{type(exc).__name__}"
                        if detail:
                            reason = f"{reason}:{detail}"
                        await self.callbacks.on_degraded(reason)
                    hypothesis = await self._recover_empty_stream_final(
                        pcm,
                        prompt,
                    )
                    if hypothesis is None:
                        preserved = " ".join(fallback_text.split()).strip()
                        if not preserved and self._recovery_confirmed_silence:
                            return True
                        if not preserved:
                            await self._emit_audio_gap(
                                "asr_unrecoverable_final",
                                len(pcm),
                                start,
                                end,
                            )
                            return True
                        # The ordered live hypothesis is weaker than a final
                        # decode, but it is real accepted speech. Preserve it
                        # as a held/reviewable checkpoint instead of silently
                        # erasing the entire failed interval.
                        hypothesis = EngineHypothesis(
                            text=preserved,
                            stable_text=preserved,
                            final=True,
                            provider=(
                                f"{getattr(self.client, 'model', 'local-asr')}:"
                                "preserved-live"
                            ),
                            uncertainty_reasons=["asr_final_recovery_required"],
                        )
                engine_failures = []
            elif isinstance(self.client, CpuWhisperClient):
                # The word clock is relative to this overlapping PCM window.
                hypothesis = await self.client.transcribe(
                    pcm, self.session.source_locale, start_seconds=start,
                )
                engine_failures = []
            else:
                hypothesis = await self.client.transcribe(
                    pcm,
                    self.session.source_locale,
                    prompt,
                )
                engine_failures = []
            if final and not hypothesis.text.strip():
                raise NoSpeechDetected("Final ASR returned no text")
            if final:
                recovery_prefix = self._stream_recovery_prefixes.pop(
                    stream_utterance_id or utterance_id or "",
                    "",
                )
                if recovery_prefix:
                    hypothesis.text = self._join_recovered_text(
                        recovery_prefix,
                        hypothesis.text,
                    )
                raw_text = hypothesis.text
                if deduplicate_overlap and self._last_final_text:
                    hypothesis.text = self._trim_text_overlap(
                        self._last_final_text,
                        hypothesis.text,
                    )
                    removed_words = max(
                        0,
                        len(raw_text.split()) - len(hypothesis.text.split()),
                    )
                    if removed_words and hypothesis.stable_tokens:
                        hypothesis.stable_tokens = hypothesis.stable_tokens[
                            min(removed_words, len(hypothesis.stable_tokens)) :
                        ]
                    if (
                        not hypothesis.text.strip()
                        and "asr_native_empty_final_recovered"
                        not in hypothesis.uncertainty_reasons
                        and len(pcm)
                        > self._pcm_bytes((self.boundary_overlap_seconds + 0.6))
                    ):
                        # The native final decoded only the deliberately
                        # replayed prefix even though it owned additional PCM.
                        # Decode that exact buffer with the Arabic recovery
                        # adapter before erasing it.  This is an ownership
                        # recovery, not the later semantic verification pass.
                        recovered = await self._recover_empty_stream_final(
                            pcm,
                            prompt,
                            emit_gap=False,
                        )
                        if recovered is not None:
                            recovered_raw = recovered.text
                            recovered.text = self._trim_text_overlap(
                                self._last_final_text,
                                recovered.text,
                            )
                            if recovered.text.strip():
                                hypothesis = recovered
                                raw_text = recovered_raw
                if not hypothesis.text.strip():
                    overlap_only = deduplicate_overlap and len(pcm) <= self._pcm_bytes((self.boundary_overlap_seconds + 0.6))
                    if overlap_only:
                        return True
                    if deduplicate_overlap:
                        await self.callbacks.on_degraded(
                            "local_asr_overlap_only_final:unresolved"
                        )
                    await self._emit_audio_gap(
                        "asr_unrecoverable_voiced_interval",
                        len(pcm),
                        start,
                        end,
                    )
                    return True
                self._last_final_text = raw_text
            hypothesis.final = final
            hypothesis.start_seconds = start
            hypothesis.end_seconds = end
            hypothesis.boundary_reason = boundary_reason
            hypothesis.boundary_pause_seconds = boundary_pause_seconds
            hypothesis.utterance_id = self._logical_id(
                utterance_id or stream_utterance_id or hypothesis.utterance_id
            )
            if final:
                risk_reasons = list(hypothesis.uncertainty_reasons)
                if hypothesis.token_posterior_mean is not None and (
                    hypothesis.token_posterior_mean < 0.70
                ):
                    risk_reasons.append("asr_low_token_posterior")
                if hypothesis.token_posterior_p20 is not None and (
                    hypothesis.token_posterior_p20 < 0.45
                ):
                    risk_reasons.append("asr_low_tail_posterior")
                duration = max(0.1, end - start)
                words = len(hypothesis.text.split())
                # Sparse is judged against voiced time: a long pause (the
                # sitting between the khutbahs) is not missing speech.
                voiced = max(0.5, self._voiced_seconds(pcm, self.noise_floor)) if pcm else duration
                if words / duration > 6.5 or (
                    duration >= 3 and words / voiced < 0.25
                ):
                    risk_reasons.append("asr_implausible_word_rate")
                hypothesis.uncertainty_reasons = list(dict.fromkeys(risk_reasons))
                if self.callbacks.on_final_audio is not None:
                    await self.callbacks.on_final_audio(hypothesis, pcm)
            await self.callbacks.on_hypothesis(hypothesis)
            if hypothesis.final:
                self._final_deliveries += 1
            if not any(failure.startswith("local_asr:") for failure in engine_failures):
                await self.callbacks.on_recovered("local_asr")
            if final and self.final_client is not None:
                if not any(
                    failure.startswith(f"{self.finalizer_component}:")
                    for failure in engine_failures
                ):
                    await self.callbacks.on_recovered(self.finalizer_component)
                for failure in engine_failures:
                    await self.callbacks.on_degraded(failure)
            return True
        except NoSpeechDetected:
            if not final:
                return True
            # Decoder-side "no speech" is trustworthy only when the exact
            # owned interval is acoustically quiet and there is no live text.
            # Voiced PCM must be recovered or represented by an explicit gap;
            # acknowledging it here used to erase real words at boundaries.
            quiet = self._rms(pcm) <= max(20.0, self.noise_floor * 0.35)
            preserved = " ".join(fallback_text.split()).strip()
            if quiet and not preserved:
                return True
            hypothesis = await self._recover_empty_stream_final(
                pcm,
                self._prompt(),
                emit_gap=False,
            )
            if hypothesis is None and not preserved and self._recovery_confirmed_silence:
                return True
            recovered = hypothesis is not None
            if hypothesis is None and preserved:
                hypothesis = EngineHypothesis(
                    text=preserved,
                    stable_text=preserved,
                    final=True,
                    provider=(
                        f"{getattr(self.client, 'model', 'local-asr')}:"
                        "preserved-live"
                    ),
                    checkpoint_verification="timed_out",
                    uncertainty_reasons=["asr_final_recovery_required"],
                )
            if hypothesis is None:
                await self.callbacks.on_degraded(
                    "local_asr_empty_final:voiced_interval_unowned"
                )
                await self._emit_audio_gap(
                    "asr_unrecoverable_voiced_interval",
                    len(pcm),
                    start,
                    end,
                )
                return True
            raw_text = " ".join(hypothesis.text.split()).strip()
            hypothesis.text = raw_text
            if deduplicate_overlap and self._last_final_text:
                hypothesis.text = self._trim_text_overlap(
                    self._last_final_text,
                    hypothesis.text,
                )
            if not hypothesis.text.strip():
                if len(pcm) <= self._pcm_bytes((self.boundary_overlap_seconds + 0.6)):
                    return True
                await self.callbacks.on_degraded(
                    "local_asr_overlap_only_final:unresolved"
                )
                await self._emit_audio_gap(
                    "asr_unrecoverable_voiced_interval",
                    len(pcm),
                    start,
                    end,
                )
                return True
            self._last_final_text = raw_text
            hypothesis.final = True
            hypothesis.start_seconds = start
            hypothesis.end_seconds = end
            hypothesis.boundary_reason = boundary_reason
            hypothesis.boundary_pause_seconds = boundary_pause_seconds
            hypothesis.utterance_id = self._logical_id(utterance_id)
            if self.callbacks.on_final_audio is not None:
                await self.callbacks.on_final_audio(hypothesis, pcm)
            await self.callbacks.on_hypothesis(hypothesis)
            if hypothesis.final:
                self._final_deliveries += 1
            if recovered:
                await self.callbacks.on_recovered("local_asr")
            return True
        except Exception as exc:
            detail = " ".join(str(exc).split())[:160]
            component = "asr_final" if final else "local_asr"
            reason = f"{component}:{type(exc).__name__}"
            if detail:
                reason = f"{reason}:{detail}"
            await self.callbacks.on_degraded(reason)
            return False
        finally:
            pcm = b""

    async def _recover_empty_stream_final(
        self,
        pcm: bytes,
        prompt: str | None,
        *,
        emit_gap: bool = True,
    ) -> EngineHypothesis | None:
        """Decode PCM once with the unloaded recovery adapter before erasure.

        When every engine consulted also hears no speech, the interval is
        confirmed non-speech (for example the sitting between the two
        khutbahs, with room noise and murmur): ``_recovery_confirmed_silence``
        is set so the caller neither alerts nor reports lost audio.
        """

        self._recovery_confirmed_silence = False
        clients = [
            client
            for client in (self.recovery_client, self.secondary_recovery_client)
            if client is not None
            and client is not self.client
            and client is not self.final_client
        ]
        if (
            self.session.asr_engine == "adaptive"
            and self.final_client is not None
            and self.final_client is not self.client
        ):
            # Verified mode already runs Cohere: it is the second opinion.
            clients.append(self.final_client)
        if not clients:
            await self.callbacks.on_degraded(
                "local_asr_empty_final:no_recovery_adapter"
            )
            return None
        last_error: Exception | None = None
        no_speech_votes = 0
        for client in clients:
            try:
                recovered = await asyncio.wait_for(
                    client.transcribe(
                        pcm,
                        self.session.source_locale,
                        prompt,
                    ),
                    timeout=self.final_deadline_seconds,
                )
                if not recovered.text.strip() or is_non_speech_transcript(recovered.text):
                    raise NoSpeechDetected("Recovery ASR returned no speech")
                recovered.uncertainty_reasons = list(
                    dict.fromkeys(
                        [
                            *recovered.uncertainty_reasons,
                            "asr_native_empty_final_recovered",
                        ]
                    )
                )
                await self.callbacks.on_recovered("local_asr")
                return recovered
            except NoSpeechDetected as exc:
                no_speech_votes += 1
                last_error = exc
            except IncompleteVerification as exc:
                # Cohere heard sound but decoded no words at all: for this
                # question ("is there speech here?") that is a no.
                last_error = exc
                if is_non_speech_transcript(str(exc.evidence.get("text") or "")):
                    no_speech_votes += 1
            except Exception as exc:
                last_error = exc
        if no_speech_votes == len(clients):
            self._recovery_confirmed_silence = True
            return None
        assert last_error is not None
        detail = " ".join(str(last_error).split())[:120]
        reason = f"local_asr_empty_final:{type(last_error).__name__}"
        if detail:
            reason = f"{reason}:{detail}"
        await self.callbacks.on_degraded(reason)
        return None

    async def _finish_native_stream(self, utterance_id: str, pending_audio: bytes) -> EngineHypothesis:
        # Capture and native submission have separate cursors. A boundary can
        # arrive while decoder backpressure still holds PCM in Python. Submit
        # that tail before commit; otherwise a successful final silently omits
        # audio that was accepted and then erased by the final worker.
        stream = self._pcm_stream
        if stream is None:
            raise RuntimeError("Native stream closed before finalization")
        for start in range(0, len(pending_audio), 32_000):
            await stream.append(utterance_id, pending_audio[start:start + 32_000])
        return await stream.finalize(utterance_id, timeout=self.final_deadline_seconds)

    async def _hybrid_final(
        self,
        pcm: bytes,
        prompt: str | None,
        *,
        stream_utterance_id: str | None = None,
        pending_native_audio: bytes = b"",
    ) -> tuple[EngineHypothesis | None, list[str]]:
        """Race both local engines, compare usable results, and bound the tail."""

        if stream_utterance_id and self._pcm_stream is not None:
            local_task = asyncio.create_task(
                self._finish_native_stream(stream_utterance_id, pending_native_audio)
            )
        else:
            local_task = asyncio.create_task(
                self.client.transcribe(
                    pcm,
                    self.session.source_locale,
                    prompt,
                )
            )
        finalizer_component = self.finalizer_component
        tasks = {
            "local_asr": local_task,
            finalizer_component: asyncio.create_task(
                self.final_client.transcribe(
                    pcm,
                    self.session.source_locale,
                    prompt,
                )
            ),
        }
        loop = asyncio.get_running_loop()
        verification_budget = self.final_deadline_seconds
        if self.session.asr_engine == "adaptive":
            verification_budget = max(verification_budget, min(90.0, len(pcm) / self.bytes_per_second * 0.7 + 10.0))
        deadline = loop.time() + verification_budget
        results: dict[str, EngineHypothesis | BaseException] = {}
        pending = set(tasks.values())
        try:
            done, pending = await asyncio.wait(
                pending,
                timeout=verification_budget,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                component = next(
                    name for name, candidate in tasks.items() if candidate is task
                )
                try:
                    results[component] = task.result()
                except BaseException as exc:
                    results[component] = exc

            usable_first = any(
                isinstance(result, EngineHypothesis) for result in results.values()
            )
            remaining = max(0.0, deadline - loop.time())
            followup_timeout = (
                min(self.final_comparison_grace_seconds, remaining)
                if usable_first
                and self.session.asr_engine not in {"adaptive", "speechmatics"}
                else remaining
            )
            if pending and followup_timeout > 0:
                more_done, pending = await asyncio.wait(
                    pending,
                    timeout=followup_timeout,
                )
                for task in more_done:
                    component = next(
                        name for name, candidate in tasks.items() if candidate is task
                    )
                    try:
                        results[component] = task.result()
                    except BaseException as exc:
                        results[component] = exc
        finally:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        for component, task in tasks.items():
            if component not in results:
                results[component] = TimeoutError("ASR comparison deadline exceeded")

        whisper = results["local_asr"]
        finalizer = results[finalizer_component]
        usable = {
            component: result
            for component, result in results.items()
            if isinstance(result, EngineHypothesis) and result.text.strip()
        }
        failures = [
            self._engine_failure(component, result)
            for component, result in results.items()
            if isinstance(result, BaseException)
            and not isinstance(result, (NoSpeechDetected, IncompleteVerification))
        ]

        if not usable:
            if all(
                isinstance(result, NoSpeechDetected)
                for result in (whisper, finalizer)
            ):
                return None, []
            real_failure = next(
                (
                    result
                    for result in (whisper, finalizer)
                    if isinstance(result, BaseException)
                    and not isinstance(result, NoSpeechDetected)
                    and not (
                        isinstance(result, TimeoutError)
                        and str(result) == "ASR comparison deadline exceeded"
                    )
                ),
                None,
            )
            if real_failure is not None:
                raise real_failure
            raise TimeoutError("Final ASR deadline exceeded")

        selected = usable.get(finalizer_component) or usable.get("local_asr")
        assert isinstance(selected, EngineHypothesis)
        # Missing the comparison grace is not a live-pipeline failure when the
        # configured finalizer already produced the selected result. The local
        # engine may still be serving healthy partials, and exposing its raw
        # timeout in this case incorrectly reports that transcription failed.
        if finalizer_component in usable:
            failures = [
                failure
                for failure in failures
                if not failure.startswith(
                    "local_asr:TimeoutError:ASR comparison deadline exceeded"
                )
            ]
        elif "local_asr" in usable:
            failures = [
                (
                    f"{finalizer_component}:comparison_timeout"
                    if failure.startswith(
                        f"{finalizer_component}:TimeoutError:"
                        "ASR comparison deadline exceeded"
                    )
                    else failure
                )
                for failure in failures
            ]
        uncertainty: list[str] = []
        candidate_decision = None
        if isinstance(whisper, EngineHypothesis) and isinstance(
            finalizer, EngineHypothesis
        ):
            baseline = LiveSegment(
                session_id=self.session.id,
                arabic_text=whisper.text,
                asr_provider=whisper.provider,
                start_seconds=whisper.start_seconds,
                end_seconds=max(whisper.end_seconds, 0.1),
            )
            candidate_decision = self.asr_selector.choose_candidate(
                baseline,
                finalizer.text,
                risk_score=0.6,
            )
            selected = finalizer if candidate_decision.use_cohere else whisper
            if candidate_decision.hold:
                uncertainty = self._asr_disagreement_reasons(
                    whisper.text,
                    finalizer.text,
                ) or ["asr_engine_disagreement"]
        candidates = [
            AsrCandidate(
                provider=result.provider,
                text=" ".join(result.text.split()),
                latency_ms=result.asr_latency_ms,
                selected=result is selected,
            )
            for result in (whisper, finalizer)
            if isinstance(result, EngineHypothesis) and result.text.strip()
        ]
        selected_is_finalizer = selected is finalizer
        normalized_equal = bool(
            isinstance(whisper, EngineHypothesis)
            and isinstance(finalizer, EngineHypothesis)
            and self._normalized_tokens(whisper.text)
            == self._normalized_tokens(finalizer.text)
        )
        verification_status = (
            "review_required"
            if uncertainty
            else "confirmed"
            if selected_is_finalizer and normalized_equal
            else "replaced"
            if selected_is_finalizer and isinstance(whisper, EngineHypothesis)
            else "confirmed"
            if selected_is_finalizer
            else "timed_out"
        )
        verified_tokens = selected.stable_tokens
        if selected_is_finalizer and isinstance(whisper, EngineHypothesis):
            verified_tokens = self._retime_verified_tokens(
                whisper,
                selected.text,
            )
        return (
            selected.model_copy(
                update={
                    "candidates": candidates,
                    "uncertainty_reasons": uncertainty,
                    "checkpoint_verification": verification_status,
                    "stable_tokens": verified_tokens,
                }
            ),
            failures,
        )

    @staticmethod
    def _engine_failure(
        component: str,
        result: BaseException,
    ) -> str:
        detail = " ".join(str(result).split())[:160]
        reason = f"{component}:{type(result).__name__}"
        return f"{reason}:{detail}" if detail else reason

    def _asr_disagreement_reasons(
        self,
        whisper_text: str,
        cohere_text: str,
    ) -> list[str]:
        whisper_tokens = self._normalized_tokens(whisper_text)
        cohere_tokens = self._normalized_tokens(cohere_text)
        if not whisper_tokens or not cohere_tokens:
            return ["asr_engine_disagreement"]
        reasons: list[str] = []
        agreement = difflib.SequenceMatcher(
            None, whisper_tokens, cohere_tokens, autojunk=False
        ).ratio()
        length_ratio = len(cohere_tokens) / max(1, len(whisper_tokens))
        if agreement < 0.72:
            reasons.append("asr_engine_disagreement")
        if length_ratio < 0.68 or length_ratio > 1.45:
            reasons.append("asr_possible_omission")
        protected = {
            "لا",
            "ليس",
            "لن",
            "لم",
            "ما",
            "غير",
            "الله",
            "محمد",
            "رسول",
            "النبي",
            "القران",
            "الصلاه",
            "الزكاه",
            "الصيام",
            "الحج",
        }
        for hint in self.session.phrase_hints:
            protected.update(self._normalized_tokens(hint))
        whisper_protected = set(whisper_tokens) & protected
        cohere_protected = set(cohere_tokens) & protected
        if whisper_protected != cohere_protected:
            reasons.append("asr_critical_term_disagreement")
        whisper_numbers = {
            token for token in whisper_tokens if any(char.isdigit() for char in token)
        }
        cohere_numbers = {
            token for token in cohere_tokens if any(char.isdigit() for char in token)
        }
        if whisper_numbers != cohere_numbers:
            reasons.append("asr_number_disagreement")
        return list(dict.fromkeys(reasons))

    @classmethod
    def _retime_verified_tokens(
        cls,
        live: EngineHypothesis,
        verified_text: str,
    ) -> list[StableAsrToken]:
        """Project Cohere corrections onto Nemotron's acoustic word clock.

        Cohere supplies stronger Arabic wording but no timestamps. Exact words
        keep their native timings; replacements and recovered omissions are
        distributed only inside the neighboring timestamped Nemotron span.
        This preserves a monotonic boundary clock without pretending Cohere
        produced independent timing information.
        """

        source_words = live.text.split()
        target_words = verified_text.split()
        source_tokens = live.stable_tokens
        if not source_words or not target_words or not source_tokens:
            return source_tokens
        available = min(len(source_words), len(source_tokens))
        source_words = source_words[:available]
        source_tokens = source_tokens[:available]
        source_normalized = [
            cls._normalized_tokens(word)[0]
            if cls._normalized_tokens(word)
            else ""
            for word in source_words
        ]
        target_normalized = [
            cls._normalized_tokens(word)[0]
            if cls._normalized_tokens(word)
            else ""
            for word in target_words
        ]
        matcher = difflib.SequenceMatcher(
            None,
            source_normalized,
            target_normalized,
            autojunk=False,
        )
        projected: list[StableAsrToken] = []
        for tag, source_start, source_end, target_start, target_end in matcher.get_opcodes():
            target_group = target_words[target_start:target_end]
            if not target_group:
                continue
            if tag == "equal":
                for offset, word in enumerate(target_group):
                    original = source_tokens[source_start + offset]
                    projected.append(original.model_copy(update={"text": word}))
                continue

            if source_start < source_end:
                interval_start = source_tokens[source_start].start_seconds
                interval_end = source_tokens[source_end - 1].end_seconds
            else:
                left = source_tokens[source_start - 1] if source_start > 0 else None
                right = source_tokens[source_start] if source_start < len(source_tokens) else None
                interval_start = (
                    left.end_seconds
                    if left is not None
                    else right.start_seconds
                    if right is not None
                    else live.start_seconds
                )
                interval_end = (
                    right.start_seconds
                    if right is not None
                    else min(live.end_seconds, interval_start + 0.24 * len(target_group))
                )
            interval_end = max(interval_start + 0.04 * len(target_group), interval_end)
            step = (interval_end - interval_start) / len(target_group)
            for offset, word in enumerate(target_group):
                projected.append(
                    StableAsrToken(
                        text=word,
                        start_seconds=interval_start + step * offset,
                        end_seconds=interval_start + step * (offset + 1),
                        stable=True,
                        posterior=None,
                    )
                )
        return projected or source_tokens

    @staticmethod
    def _normalized_tokens(text: str) -> list[str]:
        text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
        text = text.translate(
            str.maketrans(
                {
                    "أ": "ا",
                    "إ": "ا",
                    "آ": "ا",
                    "ى": "ي",
                    "ة": "ه",
                }
            )
        )
        return [
            token.casefold()
            for token in re.findall(r"[\w\u0600-\u06ff]+", text)
            if token
        ]

    @staticmethod
    def _trim_text_overlap(previous: str, current: str) -> str:
        def normalized(token: str) -> str:
            token = re.sub(r"[\u064b-\u065f\u0670]", "", token)
            token = token.translate(
                str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"})
            )
            return re.sub(r"[^\w\u0600-\u06ff]", "", token).casefold()

        previous_tokens = previous.split()
        current_tokens = current.split()
        previous_normalized = [normalized(token) for token in previous_tokens]
        current_normalized = [normalized(token) for token in current_tokens]
        maximum = min(10, len(previous_tokens), len(current_tokens))
        # Never delete a one-word match: it can be an intentional repeated
        # word rather than overlap. Multi-word agreement is sufficiently
        # distinctive for safe automatic trimming.
        for size in range(maximum, 1, -1):
            previous_tail = previous_normalized[-size:]
            current_head = current_normalized[:size]
            exact = previous_tail == current_head
            # A manager handoff can revise one Arabic prefix while preserving
            # the rest of an overlapped phrase (يزيد في -> تزيد في). Treat a
            # single same-length, one-character revision as overlap only when
            # the phrase has at least two words and another word agrees
            # exactly. This deliberately excludes short conjunctions such as
            # ومن/فمن which may be genuine rhetoric rather than replay.
            differences = [
                index
                for index, (left, right) in enumerate(
                    zip(previous_tail, current_head, strict=True)
                )
                if left != right
            ]
            truncated_completion = bool(
                len(differences) == 1
                and differences[0] == size - 1
                and len(previous_tail[differences[0]]) >= 4
                and abs(
                    len(previous_tail[differences[0]])
                    - len(current_head[differences[0]])
                )
                <= 2
                and current_head[differences[0]].startswith(
                    previous_tail[differences[0]]
                )
            )
            fuzzy_handoff = bool(
                len(differences) == 1
                and any(
                    left == right
                    for left, right in zip(previous_tail, current_head, strict=True)
                )
                and len(previous_tail[differences[0]]) >= 4
                and (
                    (
                        len(previous_tail[differences[0]])
                        == len(current_head[differences[0]])
                        and difflib.SequenceMatcher(
                            None,
                            previous_tail[differences[0]],
                            current_head[differences[0]],
                            autojunk=False,
                        ).ratio()
                        >= 0.75
                    )
                    or truncated_completion
                    or (
                        # A manager often commits a word-piece such as
                        # ``الملائك`` and the overlap manager completes it as
                        # ``الملائكة``. Other agreeing words make this a known
                        # replay revision rather than a genuine repetition.
                        abs(
                            len(previous_tail[differences[0]])
                            - len(current_head[differences[0]])
                        )
                        <= 2
                        and (
                            previous_tail[differences[0]].startswith(
                                current_head[differences[0]]
                            )
                            or current_head[differences[0]].startswith(
                                previous_tail[differences[0]]
                            )
                        )
                    )
                )
            )
            if (exact or fuzzy_handoff) and all(previous_tail):
                # Keep a completed final overlap word (``الملائكة`` after
                # ``الملائك``) so semantic reconciliation can replace the
                # clipped earlier token. Exact/revised complete overlaps are
                # still removed in full.
                trim_count = size - 1 if truncated_completion else size
                return " ".join(current_tokens[trim_count:]).strip()
        return current.strip()

    @staticmethod
    def _voiced_seconds(pcm: bytes, noise_floor: float) -> float:
        """Seconds of 100 ms frames clearly louder than the room."""

        frame = 3200
        threshold = max(150.0, noise_floor * 2.0)
        frames = len(pcm) // frame
        voiced = sum(
            1 for index in range(frames)
            if AdaptiveLocalSpeechSession._rms(pcm[index * frame:(index + 1) * frame]) > threshold
        )
        return voiced * 0.1

    @staticmethod
    def _rms(pcm: bytes) -> float:
        if len(pcm) < 2:
            return 0.0
        if _numpy is not None:
            # Runs for every packet and replayed frame on the event loop.
            samples = _numpy.frombuffer(pcm, dtype=_numpy.int16, count=len(pcm) // 2)
            return float(_numpy.sqrt(_numpy.mean(samples.astype(_numpy.float64) ** 2)))
        view = memoryview(pcm).cast("h")
        return (sum(sample * sample for sample in view) / len(view)) ** 0.5


class SpeechProviderFactory:
    def __init__(
        self,
        whisper_client: LocalWhisperKitClient,
        cohere_client: CohereArabicClient,
        nemotron_client: LocalNemotronClient | None = None,
        speechmatics_client: SpeechmaticsBatchClient | None = None,
        cpu_client: CpuWhisperClient | None = None,
        semantic_completion_probe: Callable[[str], bool] | None = None,
        semantic_continuation_probe: Callable[[str], bool] | None = None,
    ) -> None:
        self.nemotron_client = nemotron_client or LocalNemotronClient()
        self.whisper_client = whisper_client
        self.cpu_client = cpu_client
        self.cohere_client = cohere_client
        self.speechmatics_client = speechmatics_client or SpeechmaticsBatchClient()
        self.semantic_completion_probe = semantic_completion_probe
        self.semantic_continuation_probe = semantic_continuation_probe

    async def create(
        self,
        session: LiveSession,
        callbacks: SpeechSessionCallbacks,
        *,
        prefer_whisperkit: bool = False,
    ):
        if session.asr_engine == "whisper_cpu":
            if self.cpu_client is None:
                raise RuntimeError("Whisper CPU model is not loaded")
            return AdaptiveLocalSpeechSession(
                session, self.cpu_client, callbacks,
                semantic_completion_probe=self.semantic_completion_probe,
                semantic_continuation_probe=self.semantic_continuation_probe,
            )
        nemotron_status, whisper_status, cohere_status, speechmatics_status = await asyncio.gather(
            self.nemotron_client.status(),
            self.whisper_client.status(),
            self.cohere_client.status(),
            self.speechmatics_client.status(),
        )
        client = self.whisper_client
        # Cohere-assisted sessions use Nemotron for the immediate live view.
        # WhisperKit re-decodes the whole utterance on every snapshot and
        # cannot keep up with continuous speech, so it is only the backup.
        cohere_live_nemotron = (
            session.asr_engine == "cohere_arabic" and not prefer_whisperkit
        )
        if session.asr_engine in {"adaptive", "nemotron", "speechmatics"} or (
            cohere_live_nemotron
        ):
            if nemotron_status["available"]:
                client = self.nemotron_client
            elif session.asr_engine in {"adaptive", "cohere_arabic"}:
                if not whisper_status["available"]:
                    whisper_status[
                        "available"
                    ] = await self.whisper_client.ensure_recovery_running()
                if whisper_status["available"]:
                    await callbacks.on_degraded(
                        "nemotron:unavailable:whisperkit_recovery_active"
                    )
                else:
                    raise RuntimeError("No local streaming ASR is ready")
            else:
                raise RuntimeError("Nemotron streaming ASR is not ready")
        elif not whisper_status["available"]:
            if not await self.whisper_client.ensure_recovery_running():
                raise RuntimeError("WhisperKit recovery ASR is not ready")

        final_client = None
        # Verified sessions start Cohere at every bounded acoustic checkpoint,
        # in parallel with native finalization. The standby Nemotron manager
        # remains independent and continues accepting live speech meanwhile.
        if session.asr_engine in {"adaptive", "cohere_arabic"}:
            if cohere_status["available"]:
                final_client = self.cohere_client
            else:
                await callbacks.on_degraded("cohere_finalizer:unavailable")
        elif session.asr_engine == "speechmatics":
            if session.mode != "cloud_allowed":
                raise RuntimeError("Speechmatics requires Cloud APIs to be allowed")
            if speechmatics_status["available"]:
                final_client = self.speechmatics_client
            else:
                raise RuntimeError(
                    speechmatics_status.get("reason")
                    or "Speechmatics is not configured"
                )
        speech_session = AdaptiveLocalSpeechSession(
            session,
            client,
            callbacks,
            final_client=final_client,
            recovery_client=(
                self.cohere_client
                if (
                    client is self.nemotron_client
                    and session.asr_engine == "adaptive"
                    and cohere_status["available"]
                )
                else self.whisper_client
                if client is self.nemotron_client and whisper_status["available"]
                else None
            ),
            secondary_recovery_client=(
                self.whisper_client
                if (
                    client is self.nemotron_client
                    and session.asr_engine == "adaptive"
                    and cohere_status["available"]
                    and whisper_status["available"]
                )
                else None
            ),
            semantic_completion_probe=self.semantic_completion_probe,
            semantic_continuation_probe=self.semantic_continuation_probe,
        )
        await speech_session.start()
        return speech_session
