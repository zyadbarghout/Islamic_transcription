import asyncio
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from app.caption_outputs import output_status
from app.live_models import LiveSegment, LiveSessionCreate
from app.live_providers import CpuWhisperClient, SileroVad


def test_cpu_profile_defaults_preserve_explicit_session_choices(monkeypatch):
    monkeypatch.setenv("BAYAN_CPU_WHISPER_PATH", "fake-model")
    monkeypatch.setenv("DEEPL_API_KEY", "fake")
    body = LiveSessionCreate(title="Test", speaker="Test")
    assert (body.asr_engine, body.translation_engine, body.review_policy) == (
        "whisper_cpu", "deepl", "review_all",
    )
    private = LiveSessionCreate(title="Test", speaker="Test", mode="local_only", review_policy="fast_safe_auto")
    assert private.translation_engine == "auto" and private.review_policy == "fast_safe_auto"
    explicit = LiveSessionCreate(title="Test", speaker="Test", asr_engine="adaptive")
    assert explicit.review_policy == "fast_safe_auto" and explicit.caption_delivery == "verified"


def test_the_windows_launcher_uses_only_the_saved_settings(monkeypatch):
    pytest.importorskip("win32cred")
    from scripts.windows import local_api

    environment = {"SPEECHMATICS_API_KEY": "other", "GOOGLE_TRANSLATE_API_KEY": "other", "ADMIN_PASSWORD": "other"}
    monkeypatch.setattr(local_api, "os", SimpleNamespace(environ=environment))
    with pytest.raises(SystemExit):
        local_api.load_api_environment({"deepl": "key"})  # no studio password yet
    local_api.load_api_environment({"hash": "h", "session": "s", "deepl": "key"})
    assert environment["DEEPL_API_KEY"] == "key" and environment["ADMIN_PASSWORD_HASH"] == "h"
    assert environment["PYTHON_DOTENV_DISABLED"] == "1"
    assert not any(environment[k] for k in ("SPEECHMATICS_API_KEY", "GOOGLE_TRANSLATE_API_KEY", "ADMIN_PASSWORD"))


def test_silero_keeps_64_samples_across_packets_and_resets():
    frames = []

    def run(_, inputs):
        frames.append(inputs["input"].copy())
        return np.array([0.6]), inputs["state"]

    vad = SileroVad()
    vad.available = True
    vad._np = np
    vad._session = SimpleNamespace(run=run)
    vad.reset()
    pcm = np.arange(1024, dtype="<i2").tobytes()
    assert not vad.is_speech(pcm[:900])
    assert vad.is_speech(pcm[900:])
    assert len(frames) == 2 and frames[0].shape == (1, 576)
    assert not frames[0][0, :64].any()
    np.testing.assert_array_equal(frames[1][0, :64], frames[0][0, -64:])
    vad.reset()
    assert vad.is_speech(pcm[:1024])
    assert not frames[2][0, :64].any()


def test_cpu_whisper_uses_arabic_pcm_and_never_claims_a_second_check():
    def transcribe(samples, **options):
        np.testing.assert_array_equal(samples, [-1, 0, 0.5])
        assert options["language"] == "ar"
        assert options["word_timestamps"] and options["beam_size"] == 3
        word = SimpleNamespace(word=" الحمد", start=0, end=0.01)
        return iter([SimpleNamespace(text=" الحمد ", words=[word]), SimpleNamespace(text=" لله", words=None)]), None

    client = CpuWhisperClient.__new__(CpuWhisperClient)
    client.decoder = SimpleNamespace(transcribe=transcribe)
    pcm = np.array([-32768, 0, 16384], dtype="<i2").tobytes()
    result = asyncio.run(client.transcribe(pcm, "ar-SA", start_seconds=10.8))
    assert result.final and result.text == "الحمد لله"
    assert result.stable_tokens[0].start_seconds == 10.8
    assert result.stable_tokens[0].end_seconds == 10.8 + 3 / 16_000
    segment = LiveSegment(session_id=uuid4(), asr_provider=result.provider, arabic_text=result.text)
    assert output_status(segment) == "unverified"
    segment.verification_provider = "moderator"
    assert output_status(segment) == "reviewed"


def test_paused_cpu_export_waits_for_last_decode_and_its_translation():
    from app.live_service import LiveRuntime

    async def exercise():
        session_id = uuid4()
        runtime = LiveRuntime.__new__(LiveRuntime)
        runtime.cpu_asr = object()
        runtime._active_audio = {}
        runtime._ending_sessions = set()
        runtime._closing_audio_tasks = {}
        runtime.store = SimpleNamespace(session=lambda _: SimpleNamespace(asr_engine="whisper_cpu"))
        decoded, translated = asyncio.Event(), asyncio.Event()

        async def close(*, drain):
            assert drain
            await decoded.wait()

        async def flush(sid):
            task = asyncio.create_task(translated.wait())
            runtime.pipeline._enrichment_tasks.add(task)
            runtime.pipeline._task_sessions[task] = sid

        runtime.pipeline = SimpleNamespace(
            flush_semantic_unit=flush, _enrichment_tasks=set(), _task_sessions={},
        )
        closing = runtime._schedule_audio_close(session_id, SimpleNamespace(close=close))
        export = asyncio.create_task(runtime.wait_for_paused_export(session_id))
        await asyncio.sleep(0)
        assert not export.done()
        decoded.set()
        await closing
        assert runtime.pipeline._enrichment_tasks and not export.done()
        translated.set()
        await asyncio.wait_for(export, 1)

    asyncio.run(exercise())
