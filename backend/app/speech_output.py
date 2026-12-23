"""Spoken translation: published captions → local TTS → one MP3 stream per language.

A caption is spoken only once it is published to the audience, exactly as the
audience reads it (`verified`, `reviewed` or `unverified`; `provisional` waits
for its update). Speech can't be taken back, so a cue already spoken stays
spoken; a higher revision replaces a cue still waiting.

Pacing: the backlog is the audio queued but not yet played plus the estimated
length of the cues still waiting. Above 4 s each cue is time-stretched (WSOLA,
rising to at most 2x at 30 s behind) and its edge silence trimmed; above 20 s
the moderator gets a `speech.lagging` incident. A cue is synthesized only when
less than 4 s of audio is queued, so it gets the tempo of its moment. Above
45 s even 2x cannot catch up: the queued speech is skipped and the newest
caption spoken (`speech.skipped`); the moderator can also skip to live.

Every phone gets the same audio: TTS runs once per caption per language and
the broadcaster fans the MP3 frames out. Slow phones lose frames; nothing
waits for them.
"""

from __future__ import annotations

import asyncio
import bisect
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Protocol
from uuid import UUID

import lameenc
import numpy as np

from .spoken_text import spoken_text

if TYPE_CHECKING:
    from .live_models import LiveSession

SAMPLE_RATE = 24_000
BYTES_PER_SECOND = SAMPLE_RATE * 2
MP3_BITRATE_KBPS = 48
# Two MPEG-2 Layer III frames (576 samples each at 24 kHz): 48 ms per tick.
TICK_SAMPLES = 1152
TICK_SECONDS = TICK_SAMPLES / SAMPLE_RATE
LIVE_EDGE_SECONDS = 1.0
LISTENER_QUEUE_CHUNKS = 64  # about 3 s of audio per phone

# Catching up: from 4 s behind, speech speeds up gradually to at most 2x (still
# understandable) at 30 s behind. Beyond SKIP_TO_LIVE_SECONDS even 2x cannot
# catch up, so the queued speech is dropped and the newest caption is spoken.
STRETCH_BACKLOG_SECONDS = 4.0
FULL_TEMPO_BACKLOG_SECONDS = 30.0
MAX_TEMPO = 2.0
SKIP_TO_LIVE_SECONDS = 45.0
# Synthesize the next caption only when less than this much audio is queued,
# so its tempo matches the backlog when it is actually heard.
LEAD_SECONDS = 4.0
# First retry after a failed voice engine start; doubles up to a minute.
WARM_RETRY_SECONDS = 10.0
LAGGING_SECONDS = 20.0
LAG_RECOVERED_SECONDS = 10.0
CUE_GAP_SECONDS = 0.3
SPOKEN_CHARS_PER_SECOND = 14.0
END_DRAIN_SECONDS = 60.0

SPOKEN_STATUSES = {"verified", "reviewed", "unverified"}
LOCALE_NAMES = {"en": "English", "de": "German"}
# The voice's measured words per second (docs/evaluation.md, phase 0).
WORDS_PER_SECOND = {"en": 2.97, "de": 2.55}


def max_cue_seconds(text: str, locale: str) -> float:
    """Longest a cue may sound. Qwen3-TTS sometimes fails to stop: in the first
    live test one German caption generated for minutes and speech fell 100 s
    behind. The sidecar caps generation too; this keeps the stream safe if not."""
    return len(text.split()) / WORDS_PER_SECOND.get(locale, 2.5) * 1.8 + 1.5


class SpeechEngine(Protocol):
    def speak(
        self, text: str, language: str, voice_id: str | None = None, speed: float = 1.0
    ) -> AsyncIterator[bytes]: ...

    def retry_after_seconds(self) -> float: ...


# --- audio helpers ---------------------------------------------------------

def estimate_speech_seconds(text: str) -> float:
    return len(text.strip()) / SPOKEN_CHARS_PER_SECOND


def tempo_for_backlog(backlog_seconds: float) -> float:
    if backlog_seconds <= STRETCH_BACKLOG_SECONDS:
        return 1.0
    share = (backlog_seconds - STRETCH_BACKLOG_SECONDS) / (
        FULL_TEMPO_BACKLOG_SECONDS - STRETCH_BACKLOG_SECONDS
    )
    return round(min(MAX_TEMPO, 1.0 + (MAX_TEMPO - 1.0) * share), 3)


def trim_silence(pcm: bytes, threshold: int = 200, margin_seconds: float = 0.06) -> bytes:
    """Drop near-silent audio before the first and after the last sound."""
    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2")
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) > threshold)
    if loud.size == 0:
        return b""
    margin = int(margin_seconds * SAMPLE_RATE)
    start = max(0, int(loud[0]) - margin)
    end = min(samples.size, int(loud[-1]) + margin + 1)
    return samples[start:end].tobytes()


def time_stretch(pcm: bytes, tempo: float) -> bytes:
    """Speak faster without raising the pitch (WSOLA)."""
    if tempo <= 1.0 or len(pcm) < 4:
        return pcm
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter

    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768
    # WSOLA drops the last partial analysis frame; pad so no word is cut.
    padded = np.concatenate([samples, np.zeros(2048, dtype=np.float32)])
    writer = ArrayWriter(channels=1)
    wsola(channels=1, speed=tempo).run(ArrayReader(padded.reshape(1, -1)), writer)
    stretched = np.clip(writer.data[0], -1.0, 1.0)
    return (stretched * 32767).astype("<i2").tobytes()


_MP3_BITRATES = {
    3: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],  # MPEG-1
    2: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],  # MPEG-2
    0: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],  # MPEG-2.5
}
_MP3_RATES = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}


def mp3_frames(data: bytes) -> tuple[list[bytes], bytes]:
    """Split Layer III bytes into whole frames; return them and the unfinished tail."""
    frames: list[bytes] = []
    position = 0
    while position + 4 <= len(data):
        header = data[position : position + 4]
        version = (header[1] >> 3) & 3
        layer = (header[1] >> 1) & 3
        bitrate_index = header[2] >> 4
        rate_index = (header[2] >> 2) & 3
        if (
            header[0] != 0xFF
            or header[1] & 0xE0 != 0xE0
            or version == 1
            or layer != 1
            or bitrate_index in {0, 15}
            or rate_index == 3
        ):
            position += 1
            continue
        bitrate = _MP3_BITRATES[version][bitrate_index] * 1000
        rate = _MP3_RATES[version][rate_index]
        length = (144 if version == 3 else 72) * bitrate // rate + ((header[2] >> 1) & 1)
        if position + length > len(data):
            break
        frames.append(data[position : position + length])
        position += length
    return frames, data[position:]


# --- broadcasting ----------------------------------------------------------

class AudioListener:
    def __init__(self, broadcaster: AudioBroadcaster, backlog: list[bytes], maxsize: int) -> None:
        self.broadcaster = broadcaster
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=maxsize)
        self.dropped_chunks = 0
        for chunk in backlog[-maxsize:]:
            self.queue.put_nowait(chunk)

    def offer(self, chunk: bytes | None) -> None:
        if self.queue.full():
            try:
                self.queue.get_nowait()
                self.dropped_chunks += 1
                self.broadcaster.dropped_chunks += 1
            except asyncio.QueueEmpty:
                pass
        self.queue.put_nowait(chunk)

    async def chunks(self) -> AsyncIterator[bytes]:
        try:
            while True:
                chunk = await self.queue.get()
                if chunk is None:
                    return
                yield chunk
        finally:
            self.broadcaster.remove(self)


class AudioBroadcaster:
    """One live MP3 stream: queued speech, or silence frames when idle."""

    def __init__(
        self,
        *,
        live_edge_seconds: float = LIVE_EDGE_SECONDS,
        listener_queue_chunks: int = LISTENER_QUEUE_CHUNKS,
    ) -> None:
        self._encoder = lameenc.Encoder()
        self._encoder.set_bit_rate(MP3_BITRATE_KBPS)
        self._encoder.set_in_sample_rate(SAMPLE_RATE)
        self._encoder.set_channels(1)
        self._encoder.set_quality(2)
        self._pending = bytearray()
        self._mp3_tail = b""
        self._recent: deque[bytes] = deque(maxlen=max(1, round(live_edge_seconds / TICK_SECONDS)))
        self._listeners: set[AudioListener] = set()
        self.listener_queue_chunks = listener_queue_chunks
        self.dropped_chunks = 0
        self.closed = False
        self._task: asyncio.Task | None = None

    def enqueue(self, pcm: bytes) -> None:
        self._pending.extend(pcm[: len(pcm) - len(pcm) % 2])

    def clear(self) -> None:
        """Drop speech not yet played (skip ahead to live)."""
        self._pending.clear()

    def queued_seconds(self) -> float:
        return len(self._pending) / BYTES_PER_SECOND

    @property
    def listener_count(self) -> int:
        return len(self._listeners)

    def listen(self) -> AudioListener:
        if self.closed:
            raise RuntimeError("This audio stream has ended")
        listener = AudioListener(self, list(self._recent), self.listener_queue_chunks)
        self._listeners.add(listener)
        return listener

    def remove(self, listener: AudioListener) -> None:
        self._listeners.discard(listener)

    def tick(self) -> bytes:
        """Encode one tick of queued speech (or silence) and fan it out."""
        size = TICK_SAMPLES * 2
        pcm = bytes(self._pending[:size])
        del self._pending[:size]
        if len(pcm) < size:
            pcm += bytes(size - len(pcm))
        frames, self._mp3_tail = mp3_frames(self._mp3_tail + self._encoder.encode(pcm))
        chunk = b"".join(frames)
        if chunk:
            self._recent.append(chunk)
            for listener in list(self._listeners):
                listener.offer(chunk)
        return chunk

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        next_at = loop.time()
        while True:
            self.tick()
            next_at += TICK_SECONDS
            delay = next_at - loop.time()
            if delay < -1.0:
                next_at = loop.time()  # the loop stalled; resume at real time
            await asyncio.sleep(max(0.0, delay))

    async def drain(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while self._pending and time.monotonic() < deadline and self._task is not None:
            await asyncio.sleep(TICK_SECONDS)

    def close(self) -> None:
        self.closed = True
        if self._task is not None:
            self._task.cancel()
            self._task = None
        for listener in list(self._listeners):
            listener.offer(None)
        self._listeners.clear()


# --- scheduling -------------------------------------------------------------

@dataclass(order=True)
class SpeechCue:
    order: tuple[int, float]
    segment_id: str = field(compare=False)
    revision: int = field(compare=False)
    text: str = field(compare=False)
    offered_at: float = field(compare=False, default_factory=time.monotonic)


class SpeechScheduler:
    """Speaks one locale's published captions in order, keeping up without skipping."""

    retry_delay_seconds = 1.0

    def __init__(
        self,
        locale: str,
        tts: SpeechEngine,
        broadcaster: AudioBroadcaster,
        *,
        voice_id: str | None = None,
        on_incident: Callable[[str, str], None] | None = None,
        on_recovered: Callable[[], None] | None = None,
        recover: Callable[[], Any] | None = None,
        ready: asyncio.Event | None = None,
        on_cue: Callable[[str, float, float], None] | None = None,
    ) -> None:
        self.locale = locale
        # (segment id, seconds until listeners hear it, spoken seconds): lets
        # phones show the caption the voice is saying.
        self.on_cue = on_cue or (lambda _segment, _starts_in, _seconds: None)
        self.ready = ready
        self.tts = tts
        self.broadcaster = broadcaster
        self.voice_id = voice_id
        self.on_incident = on_incident or (lambda _reason, _message: None)
        self.on_recovered = on_recovered or (lambda: None)
        self.recover = recover
        self.cues: list[SpeechCue] = []
        self._spoken: dict[str, int] = {}
        # Order of the latest caption taken for speech. A caption published
        # late (a moderator approved it after later ones went out) is part of
        # the record, not the present: speaking it would be out of context.
        self._spoken_order: tuple[int, float] | None = None
        self._wake = asyncio.Event()
        self.tempo = 1.0
        # Seconds of synthesis per second of speech, measured on recent cues.
        self.realtime_factor = 0.7
        self.lagging = False
        self.failing = False
        self.speaking = False
        self.spoken_cues = 0
        self.overlong_cues = 0  # cut at their length budget (TTS failed to stop)
        self.skips = 0
        self.skipped_seconds = 0.0
        self.cue_log: deque[dict] = deque(maxlen=200)
        self._task: asyncio.Task | None = None

    # Called from the broker consumer.
    def offer(self, output: dict) -> bool:
        if output.get("locale") != self.locale or output.get("status") not in SPOKEN_STATUSES:
            return False
        text = spoken_text(str(output.get("text") or ""), self.locale)
        segment_id = str(output["segment_id"])
        revision = int(output.get("revision") or 1)
        if not text or segment_id in self._spoken:
            return False  # already spoken (or being spoken) stays spoken
        for index, cue in enumerate(self.cues):
            if cue.segment_id == segment_id:
                if revision <= cue.revision:
                    return False
                self.cues[index] = SpeechCue(cue.order, segment_id, revision, text, cue.offered_at)
                return True
        order = (int(output.get("semantic_sequence") or 0), float(output.get("start_seconds") or 0))
        if self._spoken_order is not None and order < self._spoken_order:
            return False
        bisect.insort(self.cues, SpeechCue(order, segment_id, revision, text))
        self._wake.set()
        self._check_lag()
        return True

    def discard(self, segment_ids: set[str]) -> None:
        """A moderator withdrew these captions; never speak them."""
        self.cues = [cue for cue in self.cues if cue.segment_id not in segment_ids]

    def skip_to_live(self, *, keep_newest: bool = False) -> float:
        """Drop queued speech so listeners hear the present; returns seconds skipped."""
        newest = self.cues[-1:] if keep_newest else []
        skipped = self.broadcaster.queued_seconds() + sum(
            estimate_speech_seconds(cue.text) for cue in self.cues[: len(self.cues) - len(newest)]
        )
        dropped = self.cues[: len(self.cues) - len(newest)]
        if dropped:
            self._spoken_order = max(self._spoken_order or dropped[-1].order, dropped[-1].order)
        self.cues = list(newest)
        self.broadcaster.clear()
        self.skips += 1
        self.skipped_seconds += skipped
        return skipped

    def backlog_seconds(self) -> float:
        return self.broadcaster.queued_seconds() + sum(
            estimate_speech_seconds(cue.text) for cue in self.cues
        )

    def behind_seconds(self, cue: SpeechCue | None = None) -> float:
        """How far behind the captions listeners are.

        The backlog alone missed it: a caption waiting behind a long one is
        out of the queue by the time its speed is chosen, so captions arriving
        one by one crept to 32 s behind while every cue was spoken at 1x. The
        oldest waiting caption's age plus the audio still queued ahead of it
        is how late listeners hear it.
        """

        oldest = cue or (self.cues[0] if self.cues else None)
        late = (
            time.monotonic() - oldest.offered_at + self.broadcaster.queued_seconds()
            if oldest is not None
            else 0.0
        )
        return max(self.backlog_seconds(), late)

    def idle(self) -> bool:
        return not self.cues and not self.speaking

    def _check_lag(self) -> None:
        backlog = self.behind_seconds()
        if not self.lagging and backlog > LAGGING_SECONDS:
            self.lagging = True
            self.on_incident(
                "speech.lagging",
                f"{LOCALE_NAMES.get(self.locale, self.locale)} speech is {backlog:.0f} s behind "
                "the captions; it is speaking faster to catch up",
            )
        elif self.lagging and backlog < LAG_RECOVERED_SECONDS and not self.failing:
            self.lagging = False
            self.on_recovered()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self.run())

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def run(self) -> None:
        while True:
            if not self.cues:
                self._wake.clear()
                await self._wake.wait()
                continue
            if self.ready is not None and not self.ready.is_set():
                await self.ready.wait()  # the voice is set before the first word
            # When behind, a cue is synthesized whole before it is sped up:
            # start it early enough that listeners never wait in silence.
            while self.cues and self.broadcaster.queued_seconds() > (
                max(LEAD_SECONDS, estimate_speech_seconds(self.cues[0].text) * self.realtime_factor + 1.0)
                if self.behind_seconds() > STRETCH_BACKLOG_SECONDS
                else LEAD_SECONDS
            ):
                await asyncio.sleep(0.2)
            if not self.cues:
                continue
            if self.behind_seconds() > SKIP_TO_LIVE_SECONDS:
                skipped = self.skip_to_live(keep_newest=True)
                self.on_incident(
                    "speech.skipped",
                    f"{LOCALE_NAMES.get(self.locale, self.locale)} speech skipped {skipped:.0f} s ahead to "
                    "the latest caption: even at double speed it could not catch up",
                )
            cue = self.cues.pop(0)
            self._spoken[cue.segment_id] = cue.revision
            self._spoken_order = max(self._spoken_order or cue.order, cue.order)
            self.speaking = True
            try:
                await self._speak(cue)
            finally:
                self.speaking = False
            self._check_lag()

    async def _speak(self, cue: SpeechCue) -> None:
        delay = self.retry_delay_seconds
        while True:
            backlog = self.behind_seconds(cue)
            self.tempo = tempo_for_backlog(backlog)
            started = time.monotonic()
            synthesized = 0
            first_audio: float | None = None
            budget = int(max_cue_seconds(cue.text, self.locale) * BYTES_PER_SECOND)
            try:
                stream = self.tts.speak(cue.text, self.locale, self.voice_id, 1.0)
                if self.tempo <= 1.0:
                    if self.broadcaster.queued_seconds() > 0:
                        self.broadcaster.enqueue(bytes(int(CUE_GAP_SECONDS * SAMPLE_RATE) * 2))
                    async for chunk in stream:
                        if first_audio is None:
                            first_audio = time.monotonic()
                            self.on_cue(
                                cue.segment_id,
                                self.broadcaster.queued_seconds(),
                                estimate_speech_seconds(cue.text),
                            )
                        chunk = chunk[: max(0, budget)]
                        budget -= len(chunk)
                        synthesized += len(chunk)
                        self.broadcaster.enqueue(chunk)
                        if budget <= 0:
                            self.overlong_cues += 1
                            break
                else:
                    # Already behind: synthesize the whole cue, trim its edges
                    # and stretch it while the queued audio plays.
                    pcm = bytearray()
                    async for chunk in stream:
                        pcm.extend(chunk[: max(0, budget - len(pcm))])
                        if len(pcm) >= budget:
                            self.overlong_cues += 1
                            break
                    first_audio = time.monotonic()
                    synthesized = len(pcm)
                    stretched = await asyncio.to_thread(
                        time_stretch, trim_silence(bytes(pcm)), self.tempo
                    )
                    self.on_cue(
                        cue.segment_id,
                        self.broadcaster.queued_seconds(),
                        len(stretched) / BYTES_PER_SECOND,
                    )
                    self.broadcaster.enqueue(stretched)
                # A cue cut at its budget leaves the request open; end it so
                # the sidecar stops generating.
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Speech pauses and captions continue. A cue cut off mid-way is
                # spoken again in full rather than left half said.
                if not self.failing:
                    self.failing = True
                    self.on_incident(
                        "speech.unavailable",
                        f"{LOCALE_NAMES.get(self.locale, self.locale)} speech paused: the voice "
                        f"engine is not responding ({type(exc).__name__}); captions continue",
                    )
                self._check_lag()
                await asyncio.sleep(max(delay, self.tts.retry_after_seconds()))
                delay = min(15.0, delay * 2)
                if self.recover is not None:
                    try:
                        await self.recover()
                    except Exception:
                        pass
                continue
            if synthesized:
                measured = (time.monotonic() - started) / (synthesized / BYTES_PER_SECOND)
                self.realtime_factor = min(2.0, max(0.2, 0.7 * self.realtime_factor + 0.3 * measured))
            self.spoken_cues += 1
            if self.failing:
                self.failing = False
                if not self.lagging:
                    self.on_recovered()
            self.cue_log.append({
                "segment_id": cue.segment_id,
                "revision": cue.revision,
                "queued_ms": round((started - cue.offered_at) * 1000),
                "first_audio_ms": round(((first_audio or time.monotonic()) - cue.offered_at) * 1000),
                "backlog_seconds": round(backlog, 1),
                "tempo": self.tempo,
            })
            return

    def status(self) -> dict:
        first_audio = [entry["first_audio_ms"] for entry in self.cue_log]
        return {
            "backlog_seconds": round(self.behind_seconds(), 1),
            "tempo": self.tempo,
            "lagging": self.lagging,
            "paused": self.failing,
            "queued_cues": len(self.cues),
            "spoken_cues": self.spoken_cues,
            "overlong_cues": self.overlong_cues,
            "skips": self.skips,
            "skipped_seconds": round(self.skipped_seconds, 1),
            "median_first_audio_ms": round(statistics.median(first_audio)) if first_audio else None,
            "listeners": self.broadcaster.listener_count,
            "dropped_chunks": self.broadcaster.dropped_chunks,
        }


# --- per-session wiring ---------------------------------------------------

@dataclass
class _LocaleSpeech:
    scheduler: SpeechScheduler
    broadcaster: AudioBroadcaster


@dataclass
class _SessionSpeech:
    session_id: UUID
    voice_id: str | None = None
    # The learned voice's sample, in memory only, to re-register it if the
    # sidecar restarts. Erased when speech for the session stops.
    voice_sample: bytearray = field(default_factory=bytearray)
    subscription: Any = None
    consumer: asyncio.Task | None = None
    warm: asyncio.Task | None = None
    drain: asyncio.Task | None = None
    locales: dict[str, _LocaleSpeech] = field(default_factory=dict)
    voice: str = "neutral"
    ready: asyncio.Event = field(default_factory=asyncio.Event)


class SpeechOutputs:
    """Starts, mutes and stops spoken translation per session and locale."""

    def __init__(self, runtime: Any, tts: Any) -> None:
        # The runtime is read lazily: tests swap its store and broker.
        self.runtime = runtime
        self.tts = tts
        self._sessions: dict[UUID, _SessionSpeech] = {}

    def _voice_capture(self):
        return getattr(self.runtime, "voice_capture", None)

    def active(self, session_id: UUID) -> bool:
        return session_id in self._sessions

    def reconcile(self, session: LiveSession) -> None:
        """Match running speech to the session's current spoken locales."""
        try:
            session = self.runtime.store.session(session.id)
        except KeyError:
            return
        if session.status == "ending":
            return  # finish() speaks what was published, then closes
        wanted = (
            [] if session.status == "ended"
            else [locale for locale in session.spoken_locales if locale in session.target_locales]
        )
        state = self._sessions.get(session.id)
        if state is not None and state.drain is not None:
            return  # finishing the last cues after the session ended
        if not wanted:
            if state is not None:
                self._close(state)
                self._sessions.pop(session.id, None)
                asyncio.create_task(self.tts.release_session(str(session.id)))
            return
        if state is None:
            state = _SessionSpeech(session.id)
            self._sessions[session.id] = state
            capture = self._voice_capture()
            if capture is not None and session.speech_voice == "speaker" and session.voice_consent:
                capture.start(session.id)
            state.subscription = self.runtime.broker.subscribe(session.id, "output")
            state.consumer = asyncio.create_task(self._consume(state))
            state.warm = asyncio.create_task(self._warm(state))
        for locale in wanted:
            if locale not in state.locales:
                self._start_locale(state, locale)
        for locale in [locale for locale in state.locales if locale not in wanted]:
            entry = state.locales.pop(locale)
            entry.scheduler.stop()
            entry.broadcaster.close()

    def _start_locale(self, state: _SessionSpeech, locale: str) -> None:
        broadcaster = AudioBroadcaster()
        component = f"speech_{locale}"
        session_id = state.session_id

        def incident(reason: str, message: str) -> None:
            self.runtime.broker.publish(session_id, "pipeline.degraded", {
                "component": component, "reason": reason, "message": message,
            })

        def recovered() -> None:
            self.runtime.broker.publish(session_id, "pipeline.recovered", {"component": component})

        def cue_started(segment_id: str, starts_in: float, seconds: float) -> None:
            self.runtime.broker.publish(session_id, "speech.cue", {
                "locale": locale, "segment_id": segment_id,
                "starts_in": round(starts_in, 2), "seconds": round(seconds, 2),
            }, audience_visible=True)

        scheduler = SpeechScheduler(
            locale, self.tts, broadcaster,
            voice_id=state.voice_id if state.voice == "speaker" else None,
            on_incident=incident, on_recovered=recovered,
            recover=lambda: self._recover(state),
            ready=state.ready,
            on_cue=cue_started,
        )
        state.locales[locale] = _LocaleSpeech(scheduler, broadcaster)
        broadcaster.start()
        scheduler.start()

    async def _recover(self, state: _SessionSpeech) -> None:
        """Restart a stopped sidecar; it keeps learned voices in memory only."""
        if await self.tts.warm_for_session(str(state.session_id)) and state.voice == "speaker":
            await self.tts.register_voice(state.voice_id, bytes(state.voice_sample))

    async def use_live_voice(self, session_id: UUID, wav: bytes) -> None:
        """Speak in the voice just learned from the session audio, from the next cue on."""
        state = self._sessions.get(session_id)
        if state is None:
            return
        voice_id = f"live-{session_id.hex}"
        await self.tts.register_voice(voice_id, wav)
        state.voice_sample[:] = bytes(len(state.voice_sample))
        state.voice_sample[:] = wav
        state.voice_id = voice_id
        state.voice = "speaker"
        for entry in state.locales.values():
            entry.scheduler.voice_id = voice_id

    async def _warm(self, state: _SessionSpeech) -> None:
        """Start the voice engine, and keep trying while the session wants speech.

        A failed start used to be final: speech only retried when a caption
        failed to speak, so a session that began while the engine was
        unavailable stayed silent and could not learn the speaker's voice.
        """
        session_id = str(state.session_id)
        delay = WARM_RETRY_SECONDS
        reported = False
        while True:
            try:
                ready = await self.tts.warm_for_session(session_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                ready = False
            state.ready.set()  # captions never wait on the voice engine
            if ready:
                if reported:
                    self.runtime.broker.publish(state.session_id, "pipeline.recovered", {
                        "component": "speech_engine",
                    })
                return
            if not reported:
                reported = True
                self.runtime.broker.publish(state.session_id, "pipeline.degraded", {
                    "component": "speech_engine", "reason": "speech.unavailable",
                    "message": "Spoken translation is not ready: the voice engine did not start; "
                    "retrying, captions continue",
                })
            await asyncio.sleep(delay)
            delay = min(60.0, delay * 2)
            if self._sessions.get(state.session_id) is not state:
                return

    async def _consume(self, state: _SessionSpeech) -> None:
        queue = state.subscription.queue
        while True:
            event = await queue.get()
            if event.type in {"caption.published", "caption.updated"}:
                output = event.payload.get("output") or {}
                entry = state.locales.get(output.get("locale"))
                if entry is not None:
                    entry.scheduler.offer(output)
            elif event.type == "segments.discarded":
                discarded = {str(item) for item in event.payload.get("segment_ids", [])}
                for entry in state.locales.values():
                    entry.scheduler.discard(discarded)
            elif event.type == "session.output_settings_changed":
                try:
                    self.reconcile(self.runtime.store.session(state.session_id))
                except KeyError:
                    return
                if self._sessions.get(state.session_id) is not state:
                    return  # every locale was muted

    def skip_to_live(self, session_id: UUID, locale: str) -> float | None:
        state = self._sessions.get(session_id)
        entry = state.locales.get(locale) if state is not None else None
        if entry is None:
            return None
        return entry.scheduler.skip_to_live()

    def listen(self, session: LiveSession, locale: str) -> AudioListener | None:
        self.reconcile(session)
        state = self._sessions.get(session.id)
        entry = state.locales.get(locale) if state is not None else None
        if entry is None or entry.broadcaster.closed:
            return None
        return entry.broadcaster.listen()

    def status(self, session_id: UUID) -> dict:
        state = self._sessions.get(session_id)
        if state is None:
            return {"active": False, "voice": None, "locales": {}}
        return {
            "active": True,
            "voice": state.voice,
            "locales": {locale: entry.scheduler.status() for locale, entry in state.locales.items()},
        }

    def _close(self, state: _SessionSpeech) -> None:
        capture = self._voice_capture()
        if capture is not None:
            capture.forget(state.session_id)
        if state.voice_id is not None:
            asyncio.create_task(self.tts.forget_voice(state.voice_id))
        state.voice_sample[:] = bytes(len(state.voice_sample))
        state.voice_sample.clear()
        for task in (state.consumer, state.warm, state.drain):
            if task is not None and task is not asyncio.current_task():
                task.cancel()
        if state.subscription is not None:
            self.runtime.broker.unsubscribe(state.subscription)
            state.subscription = None
        for entry in state.locales.values():
            entry.scheduler.stop()
            entry.broadcaster.close()
        state.locales.clear()

    async def finish(self, session_id: UUID, *, timeout: float = END_DRAIN_SECONDS) -> None:
        """Speak what was already published, then close the streams (in the background)."""
        state = self._sessions.get(session_id)
        if state is None or state.drain is not None:
            return

        async def drain() -> None:
            deadline = time.monotonic() + timeout
            try:
                while time.monotonic() < deadline and not all(
                    entry.scheduler.idle() for entry in state.locales.values()
                ):
                    await asyncio.sleep(0.2)
                for entry in state.locales.values():
                    await entry.broadcaster.drain(max(0.0, deadline - time.monotonic()))
            finally:
                self._close(state)
                self._sessions.pop(session_id, None)
                await self.tts.release_session(str(session_id))

        state.drain = asyncio.create_task(drain())

    async def stop(self, session_id: UUID) -> None:
        state = self._sessions.pop(session_id, None)
        if state is None:
            return
        self._close(state)
        await self.tts.release_session(str(session_id))

    async def stop_all(self) -> None:
        for session_id in list(self._sessions):
            await self.stop(session_id)
