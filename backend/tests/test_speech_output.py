import asyncio
import io
import json
import wave
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import speech_output
from app.live_auth import live_auth
from app.live_broker import LiveEventBroker
from app.live_models import LiveSessionCreate, SessionPublicationPatch
from app.live_service import live_runtime
from app.live_store import LiveStore
from app.main import app
from app.speech_output import (
    AudioBroadcaster,
    SpeechOutputs,
    SpeechScheduler,
    mp3_frames,
    FasterSpeech,
    tempo_for_backlog,
)


def tone(seconds: float) -> bytes:
    samples = np.arange(int(seconds * speech_output.SAMPLE_RATE))
    return (np.sin(samples * 2 * np.pi * 220 / speech_output.SAMPLE_RATE) * 8000).astype("<i2").tobytes()


class FakeTts:
    """The sidecar contract: PCM16 mono 24 kHz, streamed in chunks."""

    def __init__(self, failures: int = 0) -> None:
        self.calls: list[tuple[str, str, str | None]] = []
        self.failures = failures
        self.voices: list[str] = []
        self.sessions: set[str] = set()

    async def speak(self, text, language, voice_id=None, speed=1.0):
        self.calls.append((language, text, voice_id))
        if self.failures:
            self.failures -= 1
            yield tone(0.1)  # a cue cut off mid-way
            raise RuntimeError("sidecar stopped")
        pcm = tone(speech_output.estimate_speech_seconds(text))
        for start in range(0, len(pcm), 4800):
            yield pcm[start : start + 4800]
            await asyncio.sleep(0)

    def retry_after_seconds(self) -> float:
        return 0.01

    async def warm_for_session(self, session_id):
        self.sessions.add(session_id)
        return True

    async def release_session(self, session_id):
        self.sessions.discard(session_id)

    async def register_voice(self, voice_id, wav):
        self.voices.append(voice_id)

    async def forget_voice(self, voice_id):
        self.voices = [voice for voice in self.voices if voice != voice_id]

    async def status(self):
        return {"available": True, "server_available": True, "configured": True}


def output(segment: int, text: str, *, locale="en", status="verified", revision=1) -> dict:
    return {
        "segment_id": f"00000000-0000-0000-0000-{segment:012d}",
        "semantic_sequence": segment,
        "start_seconds": float(segment),
        "locale": locale,
        "status": status,
        "revision": revision,
        "text": text,
    }


async def run_until_idle(scheduler: SpeechScheduler, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not scheduler.idle():
        assert asyncio.get_running_loop().time() < deadline, "speech never caught up"
        await asyncio.sleep(0.01)


def held_scheduler(tts, **kwargs) -> tuple[SpeechScheduler, asyncio.Event]:
    """A scheduler that collects cues until released, like one still warming up."""
    ready = asyncio.Event()
    scheduler = SpeechScheduler("en", tts, AudioBroadcaster(), ready=ready, **kwargs)
    scheduler.retry_delay_seconds = 0.01
    scheduler.start()
    return scheduler, ready


def test_cues_are_spoken_in_caption_order_per_locale():
    async def scenario():
        tts = FakeTts()
        scheduler, ready = held_scheduler(tts)
        scheduler.offer(output(2, "Second thought."))
        scheduler.offer(output(1, "First thought."))
        scheduler.offer(output(3, "Zweiter Gedanke.", locale="de"))
        scheduler.offer(output(3, "Third thought."))
        ready.set()
        await run_until_idle(scheduler)
        scheduler.stop()
        return [text for _, text, _ in tts.calls]

    assert asyncio.run(scenario()) == ["First thought.", "Second thought.", "Third thought."]


def test_a_caption_published_late_is_not_spoken_out_of_context():
    # Seen live: a held caption approved minutes later was spoken after the
    # captions that followed it. It belongs to the record, not to the present.
    async def scenario():
        tts = FakeTts()
        scheduler, ready = held_scheduler(tts)
        ready.set()
        scheduler.offer(output(1, "First thought."))
        scheduler.offer(output(3, "Third thought."))
        await run_until_idle(scheduler)
        assert not scheduler.offer(output(2, "Approved late."))
        scheduler.offer(output(4, "Fourth thought."))
        await run_until_idle(scheduler)
        scheduler.stop()
        return [text for _, text, _ in tts.calls]

    assert asyncio.run(scenario()) == ["First thought.", "Third thought.", "Fourth thought."]


def test_phones_are_told_when_each_caption_will_be_heard():
    # Cards follow the voice: each cue reports how long until listeners hear
    # it (audio already queued ahead) and how long it is spoken.
    async def scenario():
        tts = FakeTts()
        announced = []
        ready = asyncio.Event()
        scheduler = SpeechScheduler(
            "en", tts, AudioBroadcaster(), ready=ready,
            on_cue=lambda segment, starts_in, seconds: announced.append((segment[-1], starts_in, seconds)),
        )
        scheduler.start()
        scheduler.offer(output(1, "First thought, said at some length."))
        scheduler.offer(output(2, "Second thought."))
        ready.set()
        await run_until_idle(scheduler)
        scheduler.stop()
        return announced

    announced = asyncio.run(scenario())
    assert [segment for segment, _, _ in announced] == ["1", "2"]
    assert announced[0][1] == 0.0  # nothing queued ahead of the first
    assert announced[1][1] > 0.0  # the first is still playing
    assert all(seconds > 0 for _, _, seconds in announced)


def test_a_caption_that_waited_is_spoken_faster_even_alone():
    # Seen live: captions arriving one by one each waited behind the previous
    # one; the backlog never counted that wait, so all were spoken at 1x and
    # listeners fell 32 s behind.
    async def scenario():
        tts = FakeTts()
        scheduler, ready = held_scheduler(tts)
        scheduler.offer(output(1, "A caption published twenty seconds ago."))
        scheduler.cues[0].offered_at -= 20.0
        assert scheduler.backlog_seconds() < 4.0  # the old measure saw no lag
        ready.set()
        await run_until_idle(scheduler)
        scheduler.stop()
        return scheduler.cue_log[-1]["tempo"]

    assert asyncio.run(scenario()) > 1.5


def test_provisional_caption_waits_for_its_verified_update():
    async def scenario():
        tts = FakeTts()
        scheduler, ready = held_scheduler(tts)
        ready.set()
        assert not scheduler.offer(output(1, "Early wording.", status="provisional"))
        await asyncio.sleep(0.05)
        assert tts.calls == []
        assert scheduler.offer(output(1, "Checked wording.", status="verified", revision=2))
        await run_until_idle(scheduler)
        scheduler.stop()
        return [text for _, text, _ in tts.calls]

    assert asyncio.run(scenario()) == ["Checked wording."]


def test_revision_replaces_an_unspoken_cue_and_spoken_speech_stays():
    async def scenario():
        tts = FakeTts()
        scheduler, ready = held_scheduler(tts)
        scheduler.offer(output(1, "Wrong name."))
        assert scheduler.offer(output(1, "Corrected name.", revision=2))
        assert not scheduler.offer(output(1, "Older wording.", revision=1))
        ready.set()
        await run_until_idle(scheduler)
        # Already said: a later correction cannot be taken back or repeated.
        assert not scheduler.offer(output(1, "Third wording.", revision=3))
        await asyncio.sleep(0.05)
        scheduler.stop()
        return [text for _, text, _ in tts.calls]

    assert asyncio.run(scenario()) == ["Corrected name."]


def test_withdrawn_caption_is_not_spoken():
    async def scenario():
        tts = FakeTts()
        scheduler, ready = held_scheduler(tts)
        scheduler.offer(output(1, "Keep this."))
        scheduler.offer(output(2, "Discarded by the moderator."))
        scheduler.discard({output(2, "")["segment_id"]})
        ready.set()
        await run_until_idle(scheduler)
        scheduler.stop()
        return [text for _, text, _ in tts.calls]

    assert asyncio.run(scenario()) == ["Keep this."]


def test_tempo_rises_with_backlog_up_to_the_cap():
    assert tempo_for_backlog(0) == 1.0
    assert tempo_for_backlog(1.0) == 1.0
    assert tempo_for_backlog(10.5) == 1.5
    assert tempo_for_backlog(20.0) == 2.0
    assert tempo_for_backlog(60.0) == 2.0  # never faster than double speed


def test_speech_is_sped_up_while_it_streams_without_cutting_its_end():
    silence = bytes(24_000)  # half a second
    faster = FasterSpeech(1.25)
    pcm = silence + tone(2.0) + silence
    parts = [faster.feed(pcm[i : i + 9_601]) for i in range(0, len(pcm), 9_601)]  # odd: chunks may split a sample
    assert any(parts[:6])  # sound comes out before the clip is complete
    stretched = b"".join([*parts, faster.finish()])
    seconds = len(stretched) / speech_output.BYTES_PER_SECOND
    assert 1.55 <= seconds <= 1.75
    tail = np.frombuffer(stretched, dtype="<i2")[-int(0.2 * 24_000) : -int(0.1 * 24_000)]
    assert np.abs(tail).max() > 2000  # the last word is still there


def test_backlog_speeds_speech_up_and_flags_lag_below_the_skip_point(monkeypatch):
    # Nobody plays the broadcaster here, so all audio stays queued: lift the
    # synthesis lead and the skip point to watch the tempo alone.
    monkeypatch.setattr(speech_output, "LEAD_SECONDS", 1e9)
    monkeypatch.setattr(speech_output, "SKIP_TO_LIVE_SECONDS", 1e9)

    async def scenario():
        tts = FakeTts()
        incidents = []
        recovered = []
        scheduler, ready = held_scheduler(
            tts,
            on_incident=lambda reason, message: incidents.append((reason, message)),
            on_recovered=lambda: recovered.append(True),
        )
        texts = [f"Caption {index}" + " is a long translated sentence." * 3 for index in range(10)]
        for index, text in enumerate(texts, 1):
            scheduler.offer(output(index, text))
        ready.set()
        # Nobody consumes the broadcaster here, so all audio stays queued.
        await run_until_idle(scheduler)
        scheduler.stop()
        tempos = [entry["tempo"] for entry in scheduler.cue_log]
        queued = scheduler.broadcaster.queued_seconds()
        unstretched = sum(speech_output.estimate_speech_seconds(text) for text in texts)
        return tts.calls, tempos, queued, unstretched, incidents, scheduler

    calls, tempos, queued, unstretched, incidents, scheduler = asyncio.run(scenario())
    assert [text for _, text, _ in calls] == [
        f"Caption {index}" + " is a long translated sentence." * 3 for index in range(10)
    ]
    assert tempos[0] > 1.0  # nine more cues were already waiting
    assert max(tempos) <= 2.0 and min(tempos) >= 1.0
    assert queued < unstretched * 0.9
    assert incidents and incidents[0][0] == "speech.lagging"
    assert "English speech is" in incidents[0][1]
    assert scheduler.status()["spoken_cues"] == 10


def test_far_behind_speech_skips_ahead_to_the_newest_caption(monkeypatch):
    monkeypatch.setattr(speech_output, "LEAD_SECONDS", 1e9)

    async def scenario():
        tts = FakeTts()
        incidents = []
        scheduler, ready = held_scheduler(
            tts, on_incident=lambda reason, message: incidents.append((reason, message)),
        )
        texts = [f"Caption {index}" + " is a long translated sentence." * 4 for index in range(12)]
        for index, text in enumerate(texts, 1):
            scheduler.offer(output(index, text))
        ready.set()
        await run_until_idle(scheduler)
        scheduler.stop()
        return tts.calls, incidents, scheduler.status()

    calls, incidents, status = asyncio.run(scenario())
    assert [text for _, text, _ in calls] == [f"Caption 11" + " is a long translated sentence." * 4]
    skipped = [message for reason, message in incidents if reason == "speech.skipped"]
    assert skipped and "skipped" in skipped[0]
    assert status["skips"] == 1 and status["skipped_seconds"] > 45


def test_moderator_can_skip_queued_speech_to_live():
    async def scenario():
        scheduler, ready = held_scheduler(FakeTts())
        scheduler.broadcaster.enqueue(bytes(speech_output.BYTES_PER_SECOND * 10))
        scheduler.offer(output(1, "A caption still waiting to be spoken."))
        skipped = scheduler.skip_to_live()
        return skipped, scheduler.broadcaster.queued_seconds(), scheduler.cues

    skipped, queued, cues = asyncio.run(scenario())
    assert skipped >= 10 and queued == 0 and cues == []


def test_voice_engine_failure_pauses_speech_then_speaks_the_whole_cue():
    async def scenario():
        tts = FakeTts(failures=2)
        incidents, recovered = [], []
        scheduler, ready = held_scheduler(
            tts,
            on_incident=lambda reason, _message: incidents.append(reason),
            on_recovered=lambda: recovered.append(True),
        )
        ready.set()
        scheduler.offer(output(1, "Do not leave this half said."))
        await run_until_idle(scheduler)
        scheduler.stop()
        return tts.calls, incidents, recovered, scheduler.spoken_cues

    calls, incidents, recovered, spoken = asyncio.run(scenario())
    assert [text for _, text, _ in calls] == ["Do not leave this half said."] * 3
    assert incidents == ["speech.unavailable"]
    assert recovered == [True]
    assert spoken == 1


def test_mp3_frames_are_valid_and_silence_keeps_the_stream_alive():
    broadcaster = AudioBroadcaster()
    broadcaster.enqueue(tone(0.5))
    data = b"".join(broadcaster.tick() for _ in range(60))  # 0.5 s speech, 2.4 s silence
    frames, tail = mp3_frames(data)
    assert tail == b""
    assert b"".join(frames) == data
    assert len(frames) >= 100  # two 24 ms frames per tick, minus the encoder delay
    for frame in frames:
        assert frame[0] == 0xFF and frame[1] & 0xE0 == 0xE0
        assert (frame[1] >> 3) & 3 == 2  # MPEG-2
        assert (frame[1] >> 1) & 3 == 1  # Layer III
        assert (frame[2] >> 2) & 3 == 1  # 24 kHz
        assert len(frame) in {144, 145}  # 48 kbps
    assert broadcaster.queued_seconds() == 0
    assert broadcaster.tick()  # still producing frames with nothing to say


def test_slow_listener_drops_frames_without_blocking_others():
    async def scenario():
        broadcaster = AudioBroadcaster(listener_queue_chunks=8)
        fast = broadcaster.listen()
        slow = broadcaster.listen()
        received = []

        async def consume():
            async for chunk in fast.chunks():
                received.append(chunk)

        consumer = asyncio.create_task(consume())
        produced = []
        for _ in range(100):
            produced.append(broadcaster.tick())
            await asyncio.sleep(0)
        broadcaster.close()
        await asyncio.wait_for(consumer, 1)
        return [chunk for chunk in produced if chunk], received, slow

    produced, received, slow = asyncio.run(scenario())
    assert received == produced
    assert slow.queue.qsize() <= 8
    assert slow.dropped_chunks >= len(produced) - 8


def test_new_listener_starts_at_the_live_edge():
    broadcaster = AudioBroadcaster(live_edge_seconds=0.5)
    produced = [broadcaster.tick() for _ in range(100)]
    listener = broadcaster.listen()
    queued = [listener.queue.get_nowait() for _ in range(listener.queue.qsize())]
    assert queued == [chunk for chunk in produced if chunk][-len(queued):]
    assert len(queued) == round(0.5 / speech_output.TICK_SECONDS)


def make_runtime(tmp_path):
    store = LiveStore(tmp_path / "speech.sqlite3")
    return SimpleNamespace(store=store, broker=LiveEventBroker(store))


def create(store, **changes):
    body = LiveSessionCreate(title="Friday Khutbah", speaker="Imam", **changes)
    return store.create_session(body, selected_asr="fake", selected_translation="fake")


def test_published_captions_reach_the_stream_and_mute_stops_it(tmp_path):
    async def scenario():
        runtime = make_runtime(tmp_path)
        tts = FakeTts()
        speech = SpeechOutputs(runtime, tts)
        session = create(runtime.store, target_locales=["en", "de"], spoken_locales=["en"])
        listener = speech.listen(session, "en")
        assert speech.listen(session, "de") is None
        chunks = []

        async def play():
            async for chunk in listener.chunks():
                chunks.append(chunk)

        player = asyncio.create_task(play())
        runtime.broker.publish(session.id, "caption.published",
                               {"output": output(1, "Peace be upon you.")}, audience_visible=True)
        runtime.broker.publish(session.id, "caption.published",
                               {"output": output(1, "Friede sei mit euch.", locale="de")}, audience_visible=True)
        for _ in range(100):
            if speech.status(session.id)["locales"]["en"]["spoken_cues"] and len(chunks) > 10:
                break
            await asyncio.sleep(0.02)
        status = speech.status(session.id)
        muted = runtime.store.set_spoken_locales(session.id, [])
        runtime.broker.publish(session.id, "session.output_settings_changed",
                               {"session": muted.model_dump(mode="json")}, audience_visible=True)
        await asyncio.wait_for(player, 1)  # the phone's stream ends
        return tts, status, chunks, speech.active(session.id)

    tts, status, chunks, active = asyncio.run(scenario())
    assert tts.calls == [("en", "Peace be upon you.", None)]
    assert status["locales"]["en"]["spoken_cues"] == 1
    assert status["voice"] == "neutral"
    assert chunks and mp3_frames(b"".join(chunks))[1] == b""
    assert not active and not tts.sessions


def wav_bytes(seconds: float, rate: int = 16_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(bytes(int(seconds * rate) * 2))
    return buffer.getvalue()


def test_learned_voice_replaces_the_neutral_voice_from_the_next_cue(tmp_path):
    async def scenario():
        runtime = make_runtime(tmp_path)
        tts = FakeTts()
        speech = SpeechOutputs(runtime, tts)
        captures = []
        runtime.voice_capture = SimpleNamespace(start=captures.append, forget=lambda session_id: None)
        session = create(runtime.store, spoken_locales=["en"], speech_voice="speaker", voice_consent=True)
        speech.reconcile(session)
        runtime.broker.publish(session.id, "caption.published",
                               {"output": output(1, "In the name of Allah.")}, audience_visible=True)
        for _ in range(100):
            if tts.calls:
                break
            await asyncio.sleep(0.02)
        await speech.use_live_voice(session.id, wav_bytes(12))
        runtime.broker.publish(session.id, "caption.published",
                               {"output": output(2, "Praise be to Allah.")}, audience_visible=True)
        for _ in range(100):
            if len(tts.calls) > 1:
                break
            await asyncio.sleep(0.02)
        result = (list(tts.calls), list(tts.voices), speech.status(session.id)["voice"], captures)
        await speech.stop(session.id)
        await asyncio.sleep(0)
        return session.id, result, tts.voices

    session_id, (calls, registered, voice, captures), after_stop = asyncio.run(scenario())
    voice_id = f"live-{session_id.hex}"
    assert captures == [session_id]
    assert calls == [("en", "In the name of Allah.", None), ("en", "Praise be to Allah.", voice_id)]
    assert registered == [voice_id] and voice == "speaker"
    assert after_stop == []  # the learned voice is forgotten with the session


def test_the_speaker_voice_is_learned_only_with_consent(tmp_path):
    async def scenario():
        runtime = make_runtime(tmp_path)
        speech = SpeechOutputs(runtime, FakeTts())
        captures = []
        runtime.voice_capture = SimpleNamespace(start=captures.append, forget=lambda session_id: None)
        for consent, voice in ((False, "speaker"), (True, "neutral")):
            session = create(runtime.store, spoken_locales=["en"], speech_voice=voice, voice_consent=consent)
            speech.reconcile(session)
            await speech.stop(session.id)
        return captures

    assert asyncio.run(scenario()) == []


@pytest.fixture
def api_runtime(tmp_path, monkeypatch):
    store = LiveStore(tmp_path / "api.sqlite3")
    monkeypatch.setattr(live_runtime, "store", store)
    monkeypatch.setattr(live_runtime, "broker", LiveEventBroker(store))
    reconciled = []
    stub = SimpleNamespace(
        reconcile=lambda session: reconciled.append(list(session.spoken_locales)),
        listen=lambda session, locale: None,
        status=lambda session_id: {"active": False, "voice": None, "locales": {}},
    )
    monkeypatch.setattr(live_runtime, "speech", stub)
    monkeypatch.setattr(live_runtime, "tts", FakeTts())
    return SimpleNamespace(store=store, speech=stub, reconciled=reconciled)


def test_audio_endpoint_uses_the_audience_token_like_the_event_stream(api_runtime, monkeypatch):
    session = create(api_runtime.store, target_locales=["en", "de"], spoken_locales=["en"])
    token = live_auth.issue_audience(session.id)
    other = live_auth.issue_audience(uuid4())
    broadcaster = AudioBroadcaster()
    for _ in range(30):
        broadcaster.tick()

    def listen(_session, locale):
        listener = broadcaster.listen()
        listener.offer(None)  # end after the live-edge frames
        return listener

    monkeypatch.setattr(api_runtime.speech, "listen", listen)
    client = TestClient(app)
    base = f"/api/v2/sessions/{session.id}"

    for bad in ("", f"?token={other}", "?token=forged"):
        assert client.get(f"{base}/audio/en.mp3{bad}").status_code == 401
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(f"{base}/events?role=audience{bad.replace('?', '&')}") as socket:
                socket.receive_json()
        assert closed.value.code == 4401

    with client.websocket_connect(f"{base}/events?role=audience&token={token}") as socket:
        assert socket.receive_json()
    response = client.get(f"{base}/audio/en.mp3?token={token}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.headers["cache-control"] == "no-store"
    frames, tail = mp3_frames(response.content)
    assert frames and tail == b""
    assert client.get(f"{base}/audio/de.mp3?token={token}").status_code == 404
    assert client.get(f"{base}/audio/ar.mp3?token={token}").status_code == 422


def test_spoken_translation_is_off_by_default_and_limited_to_caption_languages(tmp_path):
    body = LiveSessionCreate(title="Friday Khutbah", speaker="Imam")
    assert body.spoken_locales == [] and (body.speech_voice, body.voice_consent) == ("speaker", False)
    with pytest.raises(ValueError):
        LiveSessionCreate(title="Friday Khutbah", speaker="Imam", target_locales=["en"], spoken_locales=["de"])
    with pytest.raises(ValueError):
        SessionPublicationPatch()
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create(store, target_locales=["en", "de"], spoken_locales=["de", "en"], voice_consent=True)
    restored = LiveStore(tmp_path / "live.sqlite3").session(session.id)
    assert (restored.spoken_locales, restored.speech_voice, restored.voice_consent) == (["de", "en"], "speaker", True)


def test_existing_database_gains_speech_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    store = LiveStore(path)
    session = create(store)
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE live_sessions DROP COLUMN spoken_locales_json")
        db.execute("ALTER TABLE live_sessions DROP COLUMN speech_voice")
        db.execute("ALTER TABLE live_sessions DROP COLUMN voice_consent")
    migrated = LiveStore(path).session(session.id)
    assert (migrated.spoken_locales, migrated.speech_voice, migrated.voice_consent) == ([], "speaker", False)


def test_moderator_mutes_speech_mid_session_and_phones_are_told(api_runtime):
    session = create(api_runtime.store, target_locales=["en", "de"], spoken_locales=["en", "de"])
    client = TestClient(app)
    base = f"/api/v2/sessions/{session.id}"
    token = live_auth.issue_audience(session.id)

    muted = client.patch(f"{base}/publication", json={"spoken_locales": ["de"]})
    assert muted.status_code == 200
    assert muted.json()["spoken_locales"] == ["de"]
    assert muted.json()["auto_publish_delay_seconds"] == session.auto_publish_delay_seconds
    assert api_runtime.reconciled == [["de"]]
    assert client.patch(f"{base}/publication", json={"spoken_locales": ["ar"]}).status_code == 422

    with client.websocket_connect(f"{base}/events?role=audience&token={token}") as socket:
        changed = socket.receive_json()
    assert changed["type"] == "session.output_settings_changed"
    assert changed["payload"]["session"]["spoken_locales"] == ["de"]
    assert "voice_consent" not in changed["payload"]["session"]
    snapshot = client.get(f"{base}/outputs?token={token}").json()["session"]
    assert snapshot["spoken_locales"] == ["de"]
    assert client.get(f"{base}/audio/en.mp3?token={token}").status_code == 404
    assert client.get(f"{base}/speech").json()["spoken_locales"] == ["de"]


def test_ending_session_finishes_published_speech_then_closes_streams(tmp_path):
    async def scenario():
        runtime = make_runtime(tmp_path)
        tts = FakeTts()
        speech = SpeechOutputs(runtime, tts)
        session = create(runtime.store, spoken_locales=["en"])
        listener = speech.listen(session, "en")
        runtime.broker.publish(session.id, "caption.published",
                               {"output": output(1, "The last words.")}, audience_visible=True)
        await asyncio.sleep(0)
        ending = runtime.store.set_session_status(session.id, "ending")
        speech.reconcile(ending)  # must not cut the last caption off
        await speech.finish(session.id)
        chunks = [chunk async for chunk in listener.chunks()]
        return tts, chunks, speech.active(session.id)

    tts, chunks, active = asyncio.run(asyncio.wait_for(scenario(), 10))
    assert tts.calls == [("en", "The last words.", None)]
    assert len(chunks) * speech_output.TICK_SECONDS >= 1.0  # the speech was played out
    assert not active and not tts.sessions


class RestartingTts(FakeTts):
    """The real sidecar keeps cloned voices in memory: a restart forgets them."""

    async def speak(self, text, language, voice_id=None, speed=1.0):
        if voice_id is not None and voice_id not in self.voices:
            self.calls.append((language, text, voice_id))
            raise RuntimeError("404 Unknown voice")
        async for chunk in super().speak(text, language, voice_id, speed):
            yield chunk


def test_sidecar_restart_reregisters_the_learned_voice(tmp_path):
    async def scenario():
        runtime = make_runtime(tmp_path)
        tts = RestartingTts()
        speech = SpeechOutputs(runtime, tts)
        session = create(runtime.store, spoken_locales=["en"], voice_consent=True)
        speech.reconcile(session)
        state = speech._sessions[session.id]
        await asyncio.wait_for(state.ready.wait(), 1)
        await speech.use_live_voice(session.id, wav_bytes(12))
        state.locales["en"].scheduler.retry_delay_seconds = 0.01
        tts.voices.clear()  # the sidecar restarted
        runtime.broker.publish(session.id, "caption.published",
                               {"output": output(1, "Said in the imam's voice.")}, audience_visible=True)
        for _ in range(200):
            if speech.status(session.id)["locales"]["en"]["spoken_cues"]:
                break
            await asyncio.sleep(0.01)
        status = speech.status(session.id)["locales"]["en"]
        await speech.stop(session.id)
        return f"live-{session.id.hex}", tts.calls, tts.voices, status

    voice_id, calls, registered, status = asyncio.run(scenario())
    assert calls == [("en", "Said in the imam's voice.", voice_id)] * 2
    assert registered == [voice_id]
    assert status["spoken_cues"] == 1


def test_a_voice_engine_that_failed_to_start_is_retried_without_a_caption(tmp_path, monkeypatch):
    # Seen live: the voice engine was not installed when the session began
    # and speech stayed "not responding" for good, even once it could start.
    monkeypatch.setattr(speech_output, "WARM_RETRY_SECONDS", 0.01)

    class LateTts(FakeTts):
        attempts = 0

        async def warm_for_session(self, session_id):
            LateTts.attempts += 1
            if LateTts.attempts < 3:
                return False
            self.sessions.add(session_id)
            return True

    async def scenario():
        runtime = make_runtime(tmp_path)
        tts = LateTts()
        speech = SpeechOutputs(runtime, tts)
        session = create(runtime.store, target_locales=["en", "de"], spoken_locales=["en"])
        speech.reconcile(session)
        for _ in range(200):
            if tts.sessions:
                break
            await asyncio.sleep(0.01)
        events = [event.type + ":" + str(event.payload.get("component"))
                  for event in runtime.store.events_after(session.id, 0)]
        joined = set(tts.sessions)
        speech.reconcile(runtime.store.set_spoken_locales(session.id, []))
        return joined, events

    joined, events = asyncio.run(scenario())
    assert LateTts.attempts == 3 and joined
    assert "pipeline.degraded:speech_engine" in events
    assert events.index("pipeline.recovered:speech_engine") > events.index("pipeline.degraded:speech_engine")
