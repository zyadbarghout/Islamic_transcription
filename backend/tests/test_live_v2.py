import asyncio
import plistlib
import sqlite3
import struct
import time
from array import array
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from app.asr_selection import AsrSelectionPolicy, trim_previous_verification_overlap
from app.live_broker import LiveEventBroker
from app.live_models import (
    EngineHypothesis,
    LiveDraft,
    LiveReference,
    LiveSegment,
    LiveSessionCreate,
    StableAsrToken,
    TranslationWarning,
    SegmentSuggestionResponse,
    TextSuggestion,
)
from app.live_providers import (
    AdaptiveLocalSpeechSession,
    CohereArabicClient,
    LocalWhisperKitClient,
    NoSpeechDetected,
    SpeechProviderFactory,
    SpeechmaticsBatchClient,
    SpeechSessionCallbacks,
    TranslationBatchResult,
    TranslationProviderSet,
    WhisperKitPCMStream,
    is_non_speech_transcript,
    local_sidecar_url,
)
from app.live_service import (
    CaptureConflict,
    HOLD_REASONS,
    LiveAudioStream,
    LivePipeline,
    join_semantic_arabic,
    sanitize_asr_transcript,
    semantic_unit_looks_incomplete,
    verifier_repetition_hallucination,
    live_runtime,
    venue_lan_url,
    venue_tls_status,
)
from app.live_store import LiveStore, RevisionConflict
from app.live_suggestions import ReviewSuggestionService
from app.main import app
from app.references import LocalReferenceStore
from app.schemas import ReferenceMatch
from app.services import ReferenceService, normalize_arabic, references
from app.semantic_boundaries import (
    TokenBoundaryReconciliation,
    reconcile_token_boundary,
    right_context_confirms_boundary,
    score_boundary,
    typical_pause_seconds,
)


class FakeTranslations:
    async def translate_many(
        self,
        text,
        session,
        previous_context=None,
        sacred_replacements=None,
        usage_text=None,
        locale_sources=None,
    ):
        translations = {}
        for locale in session.target_locales:
            source, replacements = (locale_sources or {}).get(locale, (text, sacred_replacements or {}))
            translated = f"{locale.upper()}: {source}"
            for placeholder, canonical in replacements.items():
                translated = translated.replace(placeholder, canonical[locale])
            translations[locale] = translated
        return TranslationBatchResult(
            translations=translations,
            providers={locale: "fake-local" for locale in translations},
            latencies_ms={locale: 1 for locale in translations},
            errors={},
        )


class FakeRelay:
    def __init__(self):
        self.events = []

    async def publish(self, event):
        self.events.append(event)


def timed_tokens(text: str, *, start: float = 0.0, step: float = 0.35):
    return [
        StableAsrToken(
            text=word,
            start_seconds=start + index * step,
            end_seconds=start + index * step + min(0.25, step * 0.75),
            posterior=0.9,
        )
        for index, word in enumerate(text.split())
    ]


@pytest.fixture(autouse=True)
def isolated_api_runtime(tmp_path, monkeypatch):
    """Keep API tests from creating fake sessions in the operator database."""
    store = LiveStore(tmp_path / "api-runtime.sqlite3")
    broker = LiveEventBroker(store)
    monkeypatch.setattr(live_runtime, "store", store)
    monkeypatch.setattr(live_runtime, "broker", broker)
    monkeypatch.setattr(
        live_runtime,
        "pipeline",
        LivePipeline(store, broker, FakeTranslations(), FakeRelay()),
    )

    async def models_ready(_session):
        return True

    async def prepare_session(_session):
        return None

    monkeypatch.setattr(live_runtime, "session_models_ready", models_ready)
    monkeypatch.setattr(live_runtime, "prepare_session", prepare_session)
    live_runtime._active_audio.clear()
    yield
    live_runtime._active_audio.clear()


def session_body(**changes):
    # Most tests here exercise the Fast local path; production defaults are
    # checked separately in test_new_sessions_use_the_one_tested_default.
    changes.setdefault("auto_publish_delay_seconds", 0)
    changes.setdefault("asr_engine", "nemotron")
    changes.setdefault("translation_engine", "local")
    mode = changes.pop("mode", "local_only")
    return LiveSessionCreate(
        title="Friday Khutbah",
        speaker="Imam",
        mode=mode,
        **changes,
    )


def create_session(store: LiveStore, **changes):
    return store.create_session(
        session_body(**changes),
        selected_asr="fake-asr",
        selected_translation="fake-translation",
    )


def test_new_sessions_use_the_one_tested_default():
    body = LiveSessionCreate(title="Friday Khutbah", speaker="Imam")
    assert (body.asr_engine, body.caption_delivery) == ("adaptive", "verified")
    # DeepL when configured, otherwise local Hy-MT; cloud only for translation.
    assert (body.translation_engine, body.mode) == ("auto", "cloud_allowed")
    fast = LiveSessionCreate(title="Friday Khutbah", speaker="Imam", asr_engine="nemotron")
    assert fast.caption_delivery == "early"


def test_sqlite_restart_replays_text_and_enforces_revisions(tmp_path):
    path = tmp_path / "live.sqlite3"
    first = LiveStore(path)
    session = create_session(first)
    segment = first.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="السلام عليكم",
            asr_provider="test",
        )
    )
    event = first.append_event(
        session.id,
        "asr.final",
        {"segment": segment.model_dump(mode="json")},
        segment_id=segment.id,
        revision=segment.revision,
    )

    restarted = LiveStore(path)
    assert restarted.session(session.id).title == "Friday Khutbah"
    assert restarted.segment(segment.id).arabic_text == "السلام عليكم"
    assert restarted.events_after(session.id, 0)[0].seq == event.seq

    updated = restarted.update_segment(
        segment.id,
        expected_revision=1,
        translation="Peace be upon you",
    )
    assert updated.revision == 2
    with pytest.raises(RevisionConflict):
        restarted.update_segment(
            segment.id,
            expected_revision=1,
            translation="stale edit",
        )


def test_live_draft_restart_and_atomic_commits_preserve_semantic_order(tmp_path):
    path = tmp_path / "live-draft-restart.sqlite3"
    first = LiveStore(path)
    session = create_session(first)
    words = "الحمد لله رب العالمين نحمده ونستعينه ونستغفره ونتوب إليه في كل حين ما يفتح الله للناس".split()
    saved = first.save_live_draft(
        LiveDraft(
            session_id=session.id,
            finalized_text=" ".join(words),
            stable_tokens=timed_tokens(" ".join(words)),
            asr_provider="nemotron:test",
            start_seconds=0,
            end_seconds=6,
        ),
        expected_revision=0,
    )

    restarted = LiveStore(path)
    recovered = restarted.live_draft(session.id)
    assert recovered is not None
    assert recovered.id == saved.id
    assert recovered.finalized_text == " ".join(words)

    first_caption = LiveSegment(
        id=recovered.id,
        session_id=session.id,
        arabic_text=" ".join(words[:12]),
        asr_provider=recovered.asr_provider,
        start_seconds=0,
        end_seconds=4.2,
    )
    remainder = recovered.model_copy(
        update={
            "id": uuid4(),
            "token_cursor": 12,
            "finalized_text": " ".join(words[12:]),
            "stable_tokens": timed_tokens(" ".join(words[12:]), start=4.2),
            "start_seconds": 4.2,
        }
    )
    committed, remaining = restarted.commit_live_draft(
        expected_revision=recovered.revision,
        segment=first_caption,
        remainder=remainder,
    )
    assert committed.semantic_sequence == 1
    assert remaining is not None
    assert remaining.token_cursor == 12
    assert [item.id for item in restarted.segments(session.id)] == [committed.id]

    second_caption = LiveSegment(
        id=remaining.id,
        session_id=session.id,
        arabic_text=remaining.finalized_text,
        asr_provider=remaining.asr_provider,
        start_seconds=remaining.start_seconds,
        end_seconds=remaining.end_seconds,
    )
    second, no_remainder = restarted.commit_live_draft(
        expected_revision=remaining.revision,
        segment=second_caption,
        remainder=None,
    )
    assert no_remainder is None
    assert second.semantic_sequence == 2
    assert restarted.live_draft(session.id) is None
    assert [item.semantic_sequence for item in restarted.segments(session.id)] == [1, 2]


def test_segment_queries_use_speech_time_not_row_creation_time(tmp_path):
    store = LiveStore(tmp_path / "speech-order.sqlite3")
    session = create_session(store)
    later = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الكلام اللاحق",
            asr_provider="test",
            start_seconds=12.0,
            end_seconds=15.0,
        )
    )
    earlier = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الكلام السابق",
            asr_provider="test",
            start_seconds=4.0,
            end_seconds=8.0,
        )
    )

    assert [segment.id for segment in store.segments(session.id)] == [
        earlier.id,
        later.id,
    ]


def test_sqlite_keeps_reviewer_visible_revision_history(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله",
            asr_provider="test",
        )
    )
    translated = store.update_segment(
        segment.id,
        translations={"en": "Praise belongs to Allah."},
    )
    revised = store.update_segment(
        segment.id,
        expected_revision=translated.revision,
        arabic_text="الحمد لله رب العالمين",
    )

    history = store.segment_revisions(segment.id)

    assert history[0].revision == revised.revision
    assert history[0].arabic_text == "الحمد لله رب العالمين"
    assert any(item.arabic_text == "الحمد لله" for item in history)


def test_slow_subscriber_never_blocks_and_reports_drops(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store, queue_size=2)
    slow = broker.subscribe(session.id, "moderator")

    for index in range(20):
        broker.publish(session.id, "asr.partial", {"index": index})

    assert slow.queue.qsize() == 2
    assert slow.dropped_events == 18
    assert broker.metrics(session.id)["queued_events"] == 2
    assert [event.seq for event in store.events_after(session.id, 18)] == [19, 20]


def test_restart_migrates_hybrid_sessions_and_removes_cloud_usage(tmp_path):
    path = tmp_path / "live.sqlite3"
    store = LiveStore(path)
    session = create_session(store)
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE live_sessions SET mode = 'hybrid_free' WHERE id = ?",
            (str(session.id),),
        )
        db.execute(
            "CREATE TABLE live_usage ("
            "month TEXT PRIMARY KEY, speech_seconds REAL, "
            "translation_characters INTEGER)"
        )

    restarted = LiveStore(path)

    assert restarted.session(session.id).mode == "local_only"
    with sqlite3.connect(path) as db:
        usage_table = db.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name = 'live_usage'"
        ).fetchone()
    assert usage_table is None


def test_live_inference_sidecars_reject_non_loopback_urls():
    assert (
        local_sidecar_url("http://127.0.0.1:8081/", name="test")
        == "http://127.0.0.1:8081"
    )
    with pytest.raises(ValueError, match="loopback URL"):
        local_sidecar_url("https://hosted.example/v1", name="test")


def test_configured_venue_lan_url_is_normalized(monkeypatch):
    monkeypatch.setenv("VENUE_LAN_URL", "http://172.20.10.6:8000/")
    assert venue_lan_url() == "http://172.20.10.6:8000"


def test_venue_lan_url_prefers_bindable_certificate_address(tmp_path, monkeypatch):
    certificate = tmp_path / "venue-server.crt"
    certificate.write_text("certificate")
    certificate.with_name("venue-server-address.txt").write_text("192.168.1.20\n")
    monkeypatch.setenv("VENUE_TLS_CERT_PATH", str(certificate))

    class FakeLocalSocket:
        def connect(self, address):
            assert address == ("1.1.1.1", 80)

        def getsockname(self):
            return ("172.19.10.170", 50123)

        def bind(self, address):
            assert address == ("192.168.1.20", 0)

        def close(self):
            pass

    monkeypatch.setattr("app.live_service.socket.socket", lambda *args: FakeLocalSocket())
    monkeypatch.setattr(
        "app.live_service.socket.getaddrinfo",
        lambda *args: pytest.fail("venue readiness must not perform hostname DNS"),
    )

    assert venue_lan_url() == "http://192.168.1.20:8000"


def test_venue_tls_status_requires_certificate_for_current_address(
    tmp_path,
    monkeypatch,
):
    certificate = tmp_path / "venue-server.crt"
    certificate.write_text("certificate")
    certificate.with_name("venue-server-address.txt").write_text("172.20.10.6\n")
    ca = tmp_path / "venue-ca.crt"
    ca.write_text("ca")
    monkeypatch.setenv("VENUE_LAN_URL", "http://172.20.10.6:8000")
    monkeypatch.setenv("VENUE_TLS_CERT_PATH", str(certificate))
    monkeypatch.setenv("VENUE_TLS_CA_PATH", str(ca))

    status = venue_tls_status()

    assert status["tls_ready"] is True
    assert status["secure_lan_url"] == "https://172.20.10.6:8443"
    assert status["ca_profile_url"].endswith("/api/v2/network/venue-ca.mobileconfig")


def test_venue_ca_profile_is_downloadable_without_moderator_auth(
    tmp_path,
    monkeypatch,
):
    certificate = tmp_path / "venue-ca.crt"
    certificate.write_text(
        "-----BEGIN CERTIFICATE-----\n"
        "dGVzdC1jZXJ0aWZpY2F0ZQ==\n"
        "-----END CERTIFICATE-----\n"
    )
    monkeypatch.setenv("VENUE_TLS_CA_PATH", str(certificate))

    response = TestClient(app).get("/api/v2/network/venue-ca.mobileconfig")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/x-apple-aspen-config"
    )
    profile = plistlib.loads(response.content)
    assert profile["PayloadDisplayName"] == "Bayan Venue HTTPS"
    assert profile["PayloadContent"][0]["PayloadContent"] == b"test-certificate"


def test_local_translation_excludes_previous_caption_and_has_safe_output_budget(
    tmp_path,
    monkeypatch,
):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Geduld ist ein Licht."},
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, json):
            captured["body"] = json
            return FakeResponse()

    monkeypatch.setattr("app.live_providers.httpx.AsyncClient", FakeClient)
    store = LiveStore(tmp_path / "live.sqlite3")
    translations = TranslationProviderSet()
    result = asyncio.run(
        translations._local_translate(
            "إن الصبر نور",
            "de",
            "DIESER VORHERIGE SATZ DARF NICHT WIEDERHOLT WERDEN",
        )
    )

    prompt = captured["body"]["messages"][0]["content"]
    assert "DIESER VORHERIGE SATZ" not in prompt
    assert "إن الصبر نور" in prompt
    assert "CURRENT ARABIC" not in prompt
    assert 48 <= captured["body"]["max_tokens"] <= 512
    assert "<|eot_id|>" in captured["body"]["stop"]
    assert result == "Geduld ist ein Licht."


def test_local_translation_budget_allows_long_german_caption(
    tmp_path,
    monkeypatch,
):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Eine vollständige Übersetzung."},
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, json):
            captured["body"] = json
            return FakeResponse()

    monkeypatch.setattr("app.live_providers.httpx.AsyncClient", FakeClient)
    translations = TranslationProviderSet()
    source = (
        "وخير الهدى هدى محمد وشر الأمور محدثاتها وكل بدعة ضلالة "
        "وكل ضلالة في النار عباد الله أوصيكم بتقوى الله عز وجل "
        "فهي وصية الله للأولين والآخرين"
    )

    asyncio.run(translations._local_translate(source, "de", None))

    assert captured["body"]["max_tokens"] > 192
    assert captured["body"]["max_tokens"] <= 768


def test_local_translation_does_not_embed_bilingual_glossary_rows(
    tmp_path,
    monkeypatch,
):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Praise belongs to Allah."},
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, json):
            captured["body"] = json
            return FakeResponse()

    monkeypatch.setattr("app.live_providers.httpx.AsyncClient", FakeClient)
    translations = TranslationProviderSet()
    result = asyncio.run(
        translations._local_translate(
            "الحمد لله",
            "en",
            None,
        )
    )

    prompt = captured["body"]["messages"][0]["content"]
    assert "→" not in prompt
    assert "versioned venue terms" not in prompt.casefold()
    assert result == "Praise belongs to Allah."


def test_local_translation_rejects_length_truncation(tmp_path, monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "Die Geduld ist"},
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, json):
            return FakeResponse()

    monkeypatch.setattr("app.live_providers.httpx.AsyncClient", FakeClient)
    store = LiveStore(tmp_path / "live.sqlite3")
    translations = TranslationProviderSet()
    with pytest.raises(RuntimeError, match="truncated"):
        asyncio.run(
            translations._local_translate(
                "إن الصبر نور",
                "de",
                None,
            )
        )


@pytest.mark.parametrize(
    "invalid_output",
    [
        "CURRENT ARABIC: Patience is a light. إن الصبر نور",
        "إن الصبر نور والله مع الصابرين",
    ],
)
def test_local_translation_rejects_prompt_or_arabic_echo(
    tmp_path,
    monkeypatch,
    invalid_output,
):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": invalid_output},
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, json):
            return FakeResponse()

    monkeypatch.setattr("app.live_providers.httpx.AsyncClient", FakeClient)
    store = LiveStore(tmp_path / "live.sqlite3")
    translations = TranslationProviderSet()

    with pytest.raises(RuntimeError, match="repeated"):
        asyncio.run(
            translations._local_translate(
                "إن الصبر نور",
                "de",
                None,
            )
        )


def test_local_translation_has_longer_deadline_and_retries_transient_failure(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    monkeypatch.setenv("HY_MT_TOTAL_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("HY_MT_ATTEMPT_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("HY_MT_MAX_ATTEMPTS", "2")
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    translations = TranslationProviderSet()
    attempts = []

    async def flaky_translate(
        _text,
        locale,
        _previous_context,
        timeout_seconds=None,
    ):
        attempts.append((locale, timeout_seconds))
        if len(attempts) == 1:
            raise RuntimeError("temporary local server failure")
        return "Patience is a light."

    monkeypatch.setattr(translations, "_local_translate", flaky_translate)
    result = asyncio.run(translations.translate_many("إن الصبر نور", session))

    assert translations.local_total_timeout_seconds == 12
    assert translations.local_attempt_timeout_seconds == 7
    assert result.translations == {"en": "Patience is a light."}
    assert result.errors == {}
    assert len(attempts) == 2


def test_cloud_translation_engine_is_used_when_explicitly_allowed(tmp_path):
    class FakeDeepL:
        def available(self):
            return True

        def translate(self, request):
            assert request.source_lang == "ar"
            assert request.target_lang == "en"
            assert request.text == "إن الصبر نور"
            return "Patience is a light."

    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(
        store,
        mode="cloud_allowed",
        translation_engine="deepl",
        target_locales=["en"],
    )
    translations = TranslationProviderSet()
    translations.cloud_router.providers["deepl"] = FakeDeepL()

    result = asyncio.run(translations.translate_many("إن الصبر نور", session))

    assert result.translations == {"en": "Patience is a light."}
    assert result.providers == {"en": "deepl"}


def test_translation_engine_status_has_actionable_missing_key_reason(monkeypatch):
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    statuses = asyncio.run(TranslationProviderSet().engine_statuses())

    assert statuses["deepl"]["available"] is False
    assert statuses["deepl"]["reason"] == "DEEPL_API_KEY is not configured"


def test_libretranslate_status_rejects_an_unreachable_configured_endpoint(
    monkeypatch,
):
    monkeypatch.setenv("LIBRETRANSLATE_URL", "http://127.0.0.1:9")
    statuses = asyncio.run(TranslationProviderSet().engine_statuses())

    assert statuses["libretranslate"]["configured"] is True
    assert statuses["libretranslate"]["available"] is False
    assert statuses["libretranslate"]["reason"] == (
        "The configured LibreTranslate endpoint is not reachable"
    )


def test_speechmatics_live_adapter_erases_its_temporary_audio(tmp_path):
    paths = []

    class FakeSpeechmatics:
        def status(self):
            return {"available": True, "configured": True, "reason": None}

        def transcribe(self, path, language):
            paths.append(path)
            assert path.exists()
            assert language == "ar"
            return {
                "text": "الحمد لله",
                "confidence": 0.94,
            }

    client = SpeechmaticsBatchClient()
    client.service = FakeSpeechmatics()
    result = asyncio.run(client.transcribe(b"\0\0" * 1600, "ar-SA"))

    assert result.text == "الحمد لله"
    assert result.provider == "speechmatics:enhanced"
    assert paths and not paths[0].exists()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("@@@@فراغ", True),
        ("@@@@ضوضاء", True),
        ("***صوت تصفيق***", True),
        ("\u202b@@@@ فراغ\u202c", True),
        ("قال النبي صلى الله عليه وسلم", False),
    ],
)
def test_local_asr_non_speech_annotations_are_not_captions(text, expected):
    assert is_non_speech_transcript(text) is expected


def test_asr_generated_formatting_and_citation_are_not_spoken_text():
    assert (
        sanitize_asr_transcript("﴿ طُبُتُمْ وَطَابَ مَمْشَاكُمْ ﴾ [النبيّ:21]") == "طُبُتُمْ وَطَابَ مَمْشَاكُمْ"
    )


def test_verifier_decoder_loop_is_not_presented_as_an_asr_disagreement():
    assert verifier_repetition_hallucination(
        "وإن تعلموا من قبلك من قبلك من قبلك من قبلك من قبلك من قبلك"
    )
    assert not verifier_repetition_hallucination(
        "قال النبي صلى الله عليه وسلم إنما الأعمال بالنيات وإنما لكل امرئ ما نوى"
    )


def test_quiet_microphone_energy_can_override_a_silero_false_negative(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    finals = []

    class FakeSpeechClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="السلام عليكم",
                final=False,
                provider="fake-whisperkit",
            )

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            FakeSpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.vad.is_speech = lambda _pcm: False
        packet = array("h", [500] * 1_600).tobytes()
        for _ in range(5):
            await speech.push(packet)
        await speech.close()

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(run_session())
    assert len(finals) == 1
    assert finals[0].final is True
    assert finals[0].text == "السلام عليكم"


@pytest.mark.parametrize(
    "failure", ["raises", "undelivered", "delivered_then_raises", "delivered_then_undelivered"]
)
def test_failed_final_job_preserves_live_text_instead_of_a_gap(tmp_path, failure):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    finals = []
    gaps = []

    class UnusedClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            raise AssertionError("the worker must not decode in this test")

    async def _append(items, item):
        items.append(item)

    async def _noop(*_args):
        return None

    async def run_worker():
        speech = AdaptiveLocalSpeechSession(
            session,
            UnusedClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=_noop,
                on_recovered=_noop,
                on_audio_gap=lambda reason, _bytes: _append(gaps, reason),
            ),
        )

        async def failing_transcribe(_pcm, **_kwargs):
            if failure.startswith("delivered_then_"):
                await speech.callbacks.on_hypothesis(
                    EngineHypothesis(text="نص نهائي", final=True, provider="fake")
                )
                speech._final_deliveries += 1
            if failure.endswith("undelivered"):
                return False
            raise RuntimeError("final adapter failed")

        speech._transcribe = failing_transcribe
        speech._ensure_final_worker()
        await speech._final_queue.put(
            AdaptiveLocalSpeechSession.FinalJob(
                pcm=bytearray(array("h", [400] * 16_000).tobytes()),
                start=2.0,
                end=3.0,
                deduplicate_overlap=False,
                end_seq=9,
                boundary_reason="silence",
                utterance_id="utt-1",
                fallback_text="  إنما الأعمال   بالنيات ",
            )
        )
        await speech._final_queue.put(None)
        await speech._final_worker_task

    asyncio.run(run_worker())
    assert gaps == []
    assert len(finals) == 1
    if failure.startswith("delivered_then_"):
        assert finals[0].text == "نص نهائي"
    else:
        assert finals[0].text == "إنما الأعمال بالنيات"
        assert finals[0].provider.endswith(":preserved-live")
        assert finals[0].start_seconds == 2.0 and finals[0].end_seconds == 3.0
        assert finals[0].utterance_id == "utt-1"
        assert "asr_final_recovery_required" in finals[0].uncertainty_reasons


def test_energy_bridge_cannot_turn_steady_room_noise_into_endless_speech(
    tmp_path,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    finals = []
    boundaries = []

    class CapturingSpeechClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="الحمد لله نحمده ونستعينه",
                final=False,
                provider="fake-local",
            )

    voiced = array("h", [1_000] * 1_600).tobytes()
    room_noise = array("h", [300] * 1_600).tobytes()

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            CapturingSpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
                on_speech_ended=lambda _ended, reason: _append(boundaries, reason),
            ),
        )
        speech.last_partial_at = float("inf")
        speech.vad.available = True
        speech.vad.is_speech = lambda pcm: pcm == voiced
        for _ in range(3):
            await speech.push(voiced)
        for _ in range(20):
            await speech.push(room_noise)
        await speech._final_queue.join()
        assert speech.speech_started_at is None
        await speech.close()

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert boundaries == ["silence"]
    assert len(finals) == 1
    assert finals[0].text == "الحمد لله نحمده ونستعينه"


def test_vad_uses_audio_time_and_preserves_speech_start_preroll(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    transcribed_audio = []
    finals = []

    class CapturingSpeechClient:
        async def transcribe(self, pcm, _locale, _prompt):
            transcribed_audio.append(pcm)
            return EngineHypothesis(
                text="إن الصبر نور",
                final=False,
                provider="fake-whisperkit",
            )

    quiet = array("h", [0] * 1_600).tobytes()
    voiced = array("h", [500] * 1_600).tobytes()

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            CapturingSpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.last_partial_at = float("inf")
        speech.vad.is_speech = lambda pcm: pcm == voiced
        for _ in range(5):
            await speech.push(quiet)
        for _ in range(2):
            await speech.push(voiced)
        # These packets are intentionally pushed without wall-clock sleeps.
        # Endpointing must still use their 1.5 seconds of audio duration.
        # A normal sub-second breath must remain in the same stream.
        for _ in range(15):
            await speech.push(quiet)
        await speech._final_queue.join()
        assert len(finals) == 1
        await speech.close()

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(run_session())
    assert len(transcribed_audio) == 1
    assert transcribed_audio[0].startswith(quiet * 5 + voiced)
    assert finals[0].final is True


def test_natural_boundary_carries_audio_tail_into_the_next_stream(tmp_path):
    store = LiveStore(tmp_path / "boundary-handoff.sqlite3")
    session = create_session(store)
    transcribed_audio = []
    finals = []

    class CapturingSpeechClient:
        async def transcribe(self, pcm, _locale, _prompt):
            transcribed_audio.append(pcm)
            text = (
                "الكلمة الأولى"
                if len(transcribed_audio) == 1
                else "الكلمة الأولى الكلمة الثانية"
            )
            return EngineHypothesis(
                text=text,
                final=False,
                provider="fake-local",
            )

    first_voice = array("h", [700] * 1_600).tobytes()
    second_voice = array("h", [1_400] * 1_600).tobytes()
    quiet = bytes(3_200)

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            CapturingSpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.last_partial_at = float("inf")
        speech.boundary_overlap_seconds = 0.9
        speech.vad.is_speech = lambda pcm: pcm in {first_voice, second_voice}
        for _ in range(10):
            await speech.push(first_voice)
        for _ in range(15):
            await speech.push(quiet)
            if speech.speech_started_at is None:
                break
        await speech._final_queue.join()
        assert speech.speech_started_at is None

        for _ in range(3):
            await speech.push(second_voice)
        await speech.close()

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert len(transcribed_audio) == 2
    assert transcribed_audio[1].startswith(first_voice)
    assert second_voice in transcribed_audio[1]
    assert [item.text for item in finals] == [
        "الكلمة الأولى",
        "الكلمة الثانية",
    ]


def test_soft_boundary_requires_a_real_pause_instead_of_one_quiet_packet(
    tmp_path,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    transcriptions = []

    class CapturingSpeechClient:
        async def transcribe(self, pcm, _locale, _prompt):
            transcriptions.append(pcm)
            return EngineHypothesis(
                text="كلام متصل",
                final=False,
                provider="fake-whisperkit",
            )

    quiet = array("h", [0] * 1_600).tobytes()
    voiced = array("h", [500] * 1_600).tobytes()

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            CapturingSpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.last_partial_at = float("inf")
        speech.vad.is_speech = lambda pcm: pcm == voiced
        for _ in range(81):
            await speech.push(voiced)
        await speech.push(quiet)
        assert transcriptions == []
        await speech.push(voiced)
        await speech.close()

    async def _noop():
        return None

    asyncio.run(exercise())
    assert len(transcriptions) == 1


def test_final_inference_queue_does_not_block_audio_ingestion(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    inference_started = asyncio.Event()
    release_inference = asyncio.Event()
    finalized = []

    class SlowSpeechClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            inference_started.set()
            await release_inference.wait()
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="slow-local",
            )

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            SlowSpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
                on_audio_finalized=lambda seq: _append(finalized, seq),
            ),
        )
        started = asyncio.get_running_loop().time()
        await speech._enqueue_final(
            bytearray(b"\0\0" * 1_600),
            start=0,
            end=0.1,
            deduplicate_overlap=False,
            end_seq=7,
        )
        accepted_in = asyncio.get_running_loop().time() - started
        await asyncio.wait_for(inference_started.wait(), timeout=0.1)
        assert accepted_in < 0.02
        # Admission must not erase the replay copy before inference owns it.
        assert finalized == []
        release_inference.set()
        await speech.close()
        assert finalized == [7]

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())


def test_final_inference_queue_has_bounded_audio_and_reports_gap(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    inference_started = asyncio.Event()
    release_inference = asyncio.Event()
    gaps = []
    degraded = []

    class SlowSpeechClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            inference_started.set()
            await release_inference.wait()
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="slow-local",
            )

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            SlowSpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda reason: _append(degraded, reason),
                on_recovered=lambda _component: _noop(),
                on_audio_gap=lambda reason, size: _append(gaps, (reason, size)),
            ),
        )
        speech._final_queue_max_bytes = 8
        await speech._enqueue_final(
            bytearray(b"\1" * 8),
            start=0,
            end=0.1,
            deduplicate_overlap=False,
            end_seq=1,
        )
        await asyncio.wait_for(inference_started.wait(), timeout=0.1)
        overflow = bytearray(b"\2" * 8)
        await speech._enqueue_final(
            overflow,
            start=0.1,
            end=0.2,
            deduplicate_overlap=False,
            end_seq=2,
        )
        # Backpressure preserves the queued PCM instead of manufacturing an
        # audio gap while the browser-side replay ring still owns the bytes.
        assert overflow == bytearray(b"\2" * 8)
        release_inference.set()
        await speech.close()

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert degraded == ["asr_final_queue:backpressure"]
    assert gaps == []


def test_cohere_serializes_new_work_after_cancelled_inference(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        "COHERE_DEVICE_CHECK_PATH",
        str(tmp_path / "missing-device-check.json"),
    )
    client = CohereArabicClient()
    inference_started = asyncio.Event()
    release_inference = asyncio.Event()
    calls = []

    async def slow_transcribe(_pcm, _locale):
        calls.append(_pcm)
        inference_started.set()
        await release_inference.wait()
        return EngineHypothesis(
            text="الحمد لله",
            final=True,
            provider="cohere:test",
        )

    monkeypatch.setattr(client, "_transcribe_once", slow_transcribe)

    async def exercise():
        first = asyncio.create_task(client.transcribe(b"\0\0"))
        await asyncio.wait_for(inference_started.wait(), timeout=0.1)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        second = asyncio.create_task(client.transcribe(b"\1\0"))
        await asyncio.sleep(0)
        assert calls == [b"\0\0"]
        assert not second.done()
        release_inference.set()
        await asyncio.wait_for(second, timeout=1)
        assert calls == [b"\0\0", b"\1\0"]

    asyncio.run(exercise())


def test_whisperkit_client_never_submits_overlapping_sidecar_requests(
    monkeypatch,
):
    client = LocalWhisperKitClient()
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    calls = []

    async def controlled_transcribe(_pcm, _locale, _prompt):
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            first_started.set()
            await release_first.wait()
        return EngineHypothesis(
            text="الحمد لله",
            final=True,
            provider="whisperkit:test",
        )

    monkeypatch.setattr(client, "_transcribe_once", controlled_transcribe)

    async def exercise():
        abandoned_partial = asyncio.create_task(client.transcribe(b"\0\0"))
        await asyncio.wait_for(first_started.wait(), timeout=0.1)
        abandoned_partial.cancel()
        await asyncio.gather(abandoned_partial, return_exceptions=True)

        final = asyncio.create_task(client.transcribe(b"\0\0"))
        await asyncio.sleep(0)
        assert calls == [1]
        release_first.set()
        result = await asyncio.wait_for(final, timeout=0.1)
        assert result.text == "الحمد لله"

    asyncio.run(exercise())
    assert calls == [1, 2]


def test_whisperkit_batch_recovery_uses_the_native_pcm_stream(monkeypatch):
    client = LocalWhisperKitClient()

    class FakeStream:
        def __init__(self):
            self.audio = []
            self.discarded = []
            self.closed = False

        async def start_utterance(self, **options):
            assert options["locale"] == "ar-SA"
            assert options["prompt"] == "context"
            return "utterance"

        async def append(self, utterance_id, pcm):
            assert utterance_id == "utterance"
            self.audio.append(pcm)

        async def finalize(self, utterance_id, *, timeout):
            assert utterance_id == "utterance"
            assert timeout == client.timeout
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="whisperkit:test",
            )

        async def discard(self, utterance_id):
            self.discarded.append(utterance_id)

        async def close(self):
            self.closed = True

    stream = FakeStream()

    async def open_stream(*_args, **_kwargs):
        return stream

    monkeypatch.setattr(WhisperKitPCMStream, "open", open_stream)
    pcm = b"\0\0" * 20_000
    result = asyncio.run(client._transcribe_once(pcm, "ar-SA", "context"))

    assert result.text == "الحمد لله"
    assert b"".join(stream.audio) == pcm
    assert len(stream.audio) == 2
    assert stream.discarded == ["utterance"]
    assert stream.closed


def test_whisperkit_no_speech_does_not_open_recovery_circuit(monkeypatch):
    client = LocalWhisperKitClient()

    async def no_speech(_pcm, _locale, _prompt):
        raise NoSpeechDetected("silence")

    monkeypatch.setattr(client, "_transcribe_once", no_speech)

    async def exercise():
        with pytest.raises(NoSpeechDetected):
            await client.transcribe(b"\0\0")
        await asyncio.sleep(0)

    asyncio.run(exercise())
    assert client._circuit_open_until == 0


def test_whisperkit_pcm_stream_delivers_stable_partial_and_reuses_final_audio():
    class FakeSocket:
        def __init__(self):
            self.incoming = asyncio.Queue()
            self.sent = []
            self.closed = False

        async def send(self, value):
            self.sent.append(json.loads(value))

        async def close(self):
            self.closed = True
            await self.incoming.put(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            value = await self.incoming.get()
            if value is None:
                raise StopAsyncIteration
            return value

    async def exercise():
        socket = FakeSocket()
        stream = WhisperKitPCMStream(socket, "whisperkit-stream:test")
        partials = []
        progress = []

        async def partial(_utterance_id, item, stable):
            partials.append((item, stable))

        async def decoded(_utterance_id, audio_ms, decode_ms):
            progress.append((audio_ms, decode_ms))

        utterance_id = await stream.start_utterance(
            locale="ar-SA",
            prompt="القرآن",
            on_partial=partial,
            on_progress=decoded,
            started_at=1.25,
        )
        await stream.append(utterance_id, b"\0\0\1\0")
        await socket.incoming.put(
            json.dumps(
                {
                    "type": "partial",
                    "utterance_id": utterance_id,
                    "text": "الحمد لله رب",
                    "stable_text": "الحمد لله",
                    "revision": 2,
                    "decode_ms": 210,
                    "audio_ms": 900,
                }
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        await socket.incoming.put(
            json.dumps(
                {
                    "type": "partial",
                    "utterance_id": utterance_id,
                    "text": "الحمد لله رب",
                    "stable_text": "الحمد لله",
                    "revision": 2,
                    "decode_ms": 230,
                    "audio_ms": 1300,
                }
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        final_task = asyncio.create_task(stream.finalize(utterance_id, timeout=0.5))
        await asyncio.sleep(0)
        await socket.incoming.put(
            json.dumps(
                {
                    "type": "final",
                    "utterance_id": utterance_id,
                    "text": "الحمد لله رب العالمين",
                    "stable_text": "الحمد لله رب العالمين",
                    "revision": 3,
                    "decode_ms": 260,
                    "audio_ms": 1300,
                    "token_posterior_mean": 0.82,
                    "token_posterior_p20": 0.61,
                    "token_posterior_min": 0.33,
                    "audio_coverage_ratio": 0.91,
                    "transcript_revision_rate": 0.4,
                }
            )
        )
        final = await final_task
        assert partials[0][0].text == "الحمد لله رب"
        assert partials[0][0].stable_text == "الحمد لله"
        assert partials[0][0].end_seconds == pytest.approx(2.15)
        assert partials[0][1] == "الحمد لله"
        assert progress == [(900, 210), (1300, 230)]
        assert final.text == "الحمد لله رب العالمين"
        assert final.token_posterior_mean == pytest.approx(0.82)
        assert final.token_posterior_p20 == pytest.approx(0.61)
        assert final.token_posterior_min == pytest.approx(0.33)
        assert final.audio_coverage_ratio == pytest.approx(0.91)
        assert final.transcript_revision_rate == pytest.approx(0.4)
        assert [item["type"] for item in socket.sent] == [
            "start",
            "audio",
            "commit",
        ]
        assert socket.sent[1]["pcm"] == "AAABAA=="
        await stream.close()
        assert socket.closed

    import json

    asyncio.run(exercise())


def test_adaptive_session_uses_native_stream_for_partials_and_final(tmp_path):
    store = LiveStore(tmp_path / "native-stream.sqlite3")
    session = create_session(store)
    hypotheses = []

    class FakePCMStream:
        def __init__(self):
            self.partial = None
            self.appended = 0
            self.finalized = []
            self.closed = False

        async def start_utterance(self, **kwargs):
            self.progress = kwargs.get("on_progress")
            self.processed_bytes = 0
            self.partial = kwargs["on_partial"]
            return "utterance-1"

        async def append(self, _utterance_id, pcm):
            self.processed_bytes += len(pcm)
            if self.progress:
                await self.progress(_utterance_id, self.processed_bytes // 32, 1)
            self.appended += len(pcm)
            if self.appended >= 3200 and self.partial is not None:
                callback = self.partial
                self.partial = None
                await callback(
                    "utterance-1",
                    EngineHypothesis(
                        text="الحمد لله رب العالمين",
                        stable_text="الحمد لله رب العالمين",
                        final=False,
                        provider="whisperkit-stream:test",
                    ),
                    "الحمد لله رب العالمين",
                )

        async def finalize(self, utterance_id, *, timeout):
            self.finalized.append((utterance_id, timeout))
            return EngineHypothesis(
                text="الحمد لله رب العالمين",
                final=True,
                provider="whisperkit-stream:test",
                asr_latency_ms=180,
            )

        async def discard(self, _utterance_id):
            return None

        async def close(self):
            self.closed = True

    class FakeStreamingClient:
        streaming_available = True

        def __init__(self):
            self.stream = FakePCMStream()
            self.legacy_calls = 0

        async def open_pcm_stream(self):
            return self.stream

        async def transcribe(self, *_args):
            self.legacy_calls += 1
            raise AssertionError("legacy WAV transcription must not run")

    async def exercise():
        client = FakeStreamingClient()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(hypotheses, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        await speech.start()
        speech._pause_profile.extend([0.28, 0.32, 0.35])
        voice = array("h", [3000] * 1600).tobytes()
        silence = bytes(3200)
        for seq in range(10):
            await speech.push(voice, seq)
        # A very brief hesitation remains inside the native stream.
        for seq in range(10, 13):
            await speech.push(silence, seq)
        assert client.stream.finalized == []
        # Routine breaths before the eight-second target stay inside the
        # stream; even 900 ms must not finalize three spoken words.
        for seq in range(13, 19):
            await speech.push(silence, seq)
        assert client.stream.finalized == []
        # A genuine 1.5-second silence may close an early acoustic unit.
        for seq in range(19, 25):
            await speech.push(silence, seq)
        await asyncio.wait_for(speech._final_queue.join(), timeout=1)
        assert client.stream.finalized
        assert speech._handoff_awaiting_voice is True
        assert len(speech.buffer) > int(
            speech.boundary_overlap_seconds * speech.bytes_per_second
        )
        await speech.close()
        assert client.legacy_calls == 0
        assert client.stream.finalized
        assert client.stream.closed

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert [item.final for item in hypotheses] == [False, True]
    assert hypotheses[0].stable_text == "الحمد لله رب العالمين"
    assert hypotheses[1].text == "الحمد لله رب العالمين"


def test_forced_boundary_text_overlap_is_removed():
    assert (
        AdaptiveLocalSpeechSession._trim_text_overlap(
            "قال الإمام إن الصبر نور",
            "إن الصبر نور والله يحب الصابرين",
        )
        == "والله يحب الصابرين"
    )


def test_manager_handoff_removes_one_revised_word_inside_multiword_overlap():
    previous = "مثنى وثلاث ورباع يزيد في"
    current = "تزيد في الخلق ما يشاء"

    assert AdaptiveLocalSpeechSession._trim_text_overlap(previous, current) == (
        "الخلق ما يشاء"
    )
    assert join_semantic_arabic(previous, current) == (
        "مثنى وثلاث ورباع يزيد في الخلق ما يشاء"
    )


def test_pcm_stream_sends_each_audio_command_exactly_once():
    class Socket:
        def __init__(self):
            self.messages = []

        async def send(self, message):
            self.messages.append(message)

    socket = Socket()
    stream = object.__new__(WhisperKitPCMStream)
    stream.socket = socket
    stream._send_lock = asyncio.Lock()

    asyncio.run(
        stream._send(
            {
                "type": "audio",
                "utterance_id": "utterance-1",
                "pcm": "AA==",
            }
        )
    )

    assert len(socket.messages) == 1


def test_pcm_transport_recovers_stable_progress_from_repeated_raw_snapshots():
    assert (
        WhisperKitPCMStream._agreed_word_prefix(
            "قال الله سبحانه وتعالى إن",
            "قال الله سبحانه وتعالى إن الله",
        )
        == "قال الله سبحانه وتعالى إن"
    )
    assert (
        WhisperKitPCMStream._monotonic_stable(
            "قال الله سبحانه",
            "قال الله سبحانه وتعالى إن",
        )
        == "قال الله سبحانه وتعالى إن"
    )
    # A decoder revision may not make already displayed stable speech shrink.
    assert (
        WhisperKitPCMStream._monotonic_stable(
            "قال الله سبحانه وتعالى",
            "قال ربنا سبحانه",
        )
        == "قال الله سبحانه وتعالى"
    )
    assert (
        WhisperKitPCMStream._prefer_confirmed_stable(
            "قال الله",
            "قال الله سبحانه وتعالى إن",
        )
        == "قال الله سبحانه وتعالى إن"
    )


def test_one_repeated_boundary_word_is_never_silently_removed():
    assert (
        AdaptiveLocalSpeechSession._trim_text_overlap(
            "قال عبد الله",
            "الله سبحانه وتعالى رحيم",
        )
        == "الله سبحانه وتعالى رحيم"
    )
    assert (
        join_semantic_arabic(
            "قال عبد الله",
            "الله سبحانه وتعالى رحيم",
        )
        == "قال عبد الله الله سبحانه وتعالى رحيم"
    )


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("اتقوا الل", "الله حق تقاته", "اتقوا الله حق تقاته"),
        ("وأشهد أن محم", "محمدا عبده ورسوله", "وأشهد أن محمدا عبده ورسوله"),
        (
            "أحمده سبحانه وأشكره وأست",
            "وأستعينه وأستغفره",
            "أحمده سبحانه وأشكره وأستعينه وأستغفره",
        ),
    ],
)
def test_complete_overlap_word_replaces_truncated_boundary_prefix(
    left,
    right,
    expected,
):
    assert join_semantic_arabic(left, right) == expected


def test_speech_onset_callback_excludes_asr_preroll(tmp_path):
    store = LiveStore(tmp_path / "physical-onset.sqlite3")
    session = create_session(store)
    onsets: list[float] = []

    class SequenceVad:
        available = True

        def is_speech(self, pcm):
            return any(pcm)

        def reset(self):
            return None

    class Client:
        streaming_available = False

        async def transcribe(self, *_args):
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="test",
            )

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            Client(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
                on_speech_started=lambda onset: _append(onsets, onset),
            ),
        )
        speech.vad = SequenceVad()
        silence = bytes(3200)
        voice = array("h", [3000] * 1600).tobytes()
        for seq in range(6):
            await speech.push(silence, seq)
        await speech.push(voice, 6)
        assert speech.speech_started_at == pytest.approx(0.0)
        await speech.close()

    async def _append(items, value):
        items.append(value)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert onsets == [pytest.approx(0.6)]


def test_energy_fallback_cannot_keep_silero_silence_voiced_forever(tmp_path):
    store = LiveStore(tmp_path / "energy-bridge.sqlite3")
    session = create_session(store)
    finals: list[EngineHypothesis] = []

    class SilentVad:
        available = True

        def is_speech(self, _pcm):
            return False

        def reset(self):
            return None

    class Client:
        streaming_available = False

        async def transcribe(self, *_args):
            return EngineHypothesis(
                text="الحمد لله رب العالمين",
                final=True,
                provider="test",
            )

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            Client(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.vad = SilentVad()
        loud_room_signal = array("h", [3000] * 1600).tobytes()
        for seq in range(30):
            await speech.push(loud_room_signal, seq)
        await asyncio.wait_for(speech._final_queue.join(), timeout=1)
        await speech.close()

    async def _append(items, item):
        if item.final:
            items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert finals
    assert min(item.end_seconds - item.start_seconds for item in finals) < 3.0


def test_decoder_progress_keeps_quiet_speech_in_one_acoustic_stream(tmp_path):
    store = LiveStore(tmp_path / "decoder-progress.sqlite3")
    session = create_session(store)
    finals: list[EngineHypothesis] = []

    class InitialOnlyVad:
        available = True

        def __init__(self):
            self.calls = 0

        def is_speech(self, _pcm):
            self.calls += 1
            return self.calls == 1

        def reset(self):
            return None

    class Stream:
        def __init__(self):
            self.partial = None
            self.audio_seconds = 0.0
            self.emit_progress = True
            self.finalized = 0

        async def start_utterance(self, **kwargs):
            self.progress = kwargs.get("on_progress")
            self.processed_bytes = 0
            self.partial = kwargs["on_partial"]
            return "quiet-utterance"

        async def append(self, utterance_id, pcm):
            self.processed_bytes += len(pcm)
            if self.progress:
                await self.progress(utterance_id, self.processed_bytes // 32, 1)
            self.audio_seconds += len(pcm) / 32_000
            if self.emit_progress and self.partial is not None:
                word_count = max(1, round(self.audio_seconds * 2))
                text = " ".join(f"كلمة{index}" for index in range(word_count))
                await self.partial(
                    utterance_id,
                    EngineHypothesis(
                        text=text,
                        stable_text=text,
                        final=False,
                        provider="nemotron:test",
                        end_seconds=self.audio_seconds,
                    ),
                    text,
                )

        async def finalize(self, _utterance_id, *, timeout):
            self.finalized += 1
            return EngineHypothesis(
                text="الكلام الهادئ بقي متصلا حتى انتهى",
                final=True,
                provider="nemotron:test",
            )

        async def discard(self, _utterance_id):
            return None

        async def close(self):
            return None

    class Client:
        streaming_available = True

        def __init__(self):
            self.stream = Stream()

        async def open_pcm_stream(self):
            return self.stream

    async def exercise():
        client = Client()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.vad = InitialOnlyVad()
        await speech.start()
        voice = array("h", [1200] * 1600).tobytes()
        silence = bytes(3200)
        for seq in range(25):
            await speech.push(voice, seq)
        assert client.stream.finalized == 0
        assert speech.noise_floor < 200

        client.stream.emit_progress = False
        for seq in range(25, 40):
            await speech.push(silence, seq)
        await asyncio.wait_for(speech._final_queue.join(), timeout=1)
        assert client.stream.finalized == 1
        await speech.close()

    async def _append(items, item):
        if item.final:
            items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert [item.text for item in finals] == ["الكلام الهادئ بقي متصلا حتى انتهى"]


def test_complete_clause_can_checkpoint_before_eight_seconds(tmp_path):
    store = LiveStore(tmp_path / "content-checkpoint.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    finals: list[EngineHypothesis] = []
    voice = array("h", [1600] * 1600).tobytes()
    silence = bytes(3200)
    text = "إن الإيمان بالله يمنح المؤمن يقينا وصبرا عند الشدائد كلها"

    class Stream:
        def __init__(self):
            self.callbacks = {}
            self.starts = 0
            self.finalized = 0

        async def start_utterance(self, **kwargs):
            self.progress = kwargs.get("on_progress")
            self.processed_bytes = 0
            self.starts += 1
            utterance_id = f"stream-{self.starts}"
            self.callbacks[utterance_id] = kwargs["on_partial"]
            return utterance_id

        async def append(self, utterance_id, pcm):
            self.processed_bytes += len(pcm)
            if self.progress:
                await self.progress(utterance_id, self.processed_bytes // 32, 1)
            if pcm != voice:
                return
            await self.callbacks[utterance_id](
                utterance_id,
                EngineHypothesis(
                    text=text,
                    stable_text=text,
                    final=False,
                    provider="nemotron:test",
                    end_seconds=4.0,
                ),
                text,
            )

        async def finalize(self, utterance_id, *, timeout):
            self.finalized += 1
            return EngineHypothesis(
                text=text,
                final=True,
                provider="nemotron:test",
                utterance_id=utterance_id,
            )

        async def discard(self, _utterance_id):
            return None

        async def close(self):
            return None

    class Client:
        streaming_available = True

        def __init__(self):
            self.stream = Stream()

        async def open_pcm_stream(self):
            return self.stream

    async def exercise():
        client = Client()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(finals, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.vad.is_speech = lambda pcm: pcm == voice
        await speech.start()
        for seq in range(40):
            await speech.push(voice, seq)
        for seq in range(40, 50):
            await speech.push(silence, seq)
            if client.stream.finalized:
                break
        await asyncio.wait_for(speech._final_queue.join(), timeout=1)
        assert client.stream.finalized == 1
        # The content-sensitive checkpoint fired before the old universal
        # 1.5-second early silence and before the eight-second target.
        assert speech._elapsed_seconds < 5.5
        await speech.close()

    async def _append(items, item):
        if item.final:
            items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert finals and finals[0].text == text


def test_stalled_stream_is_replaced_and_unprocessed_audio_is_replayed(tmp_path):
    store = LiveStore(tmp_path / "stream-recovery.sqlite3")
    session = create_session(store, asr_engine="nemotron")

    class Stream:
        def __init__(self):
            self.starts = []
            self.appended = []
            self.discarded = []

        async def start_utterance(self, **kwargs):
            utterance_id = f"stream-{len(self.starts) + 1}"
            self.starts.append((utterance_id, kwargs))
            return utterance_id

        async def append(self, utterance_id, pcm):
            self.appended.append((utterance_id, pcm))

        async def finalize(self, utterance_id, *, timeout):
            return EngineHypothesis(
                text="استمر الكلام بعد استعادة البث",
                final=True,
                provider="nemotron:test",
                utterance_id=utterance_id,
            )

        async def discard(self, utterance_id):
            self.discarded.append(utterance_id)

        async def close(self):
            return None

    class Client:
        streaming_available = True

        def __init__(self):
            self.stream = Stream()

        async def open_pcm_stream(self):
            return self.stream

    degraded = []

    async def exercise():
        client = Client()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda reason: _append(degraded, reason),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.vad.is_speech = lambda _pcm: True
        await speech.start()
        voice = array("h", [1600] * 1600).tobytes()
        await speech.push(voice, 0)
        # Model a long retained interval at the moment a decoder stalls. A
        # replacement must not receive the whole interval in one append.
        speech.buffer.extend(voice * 100)
        speech._stream_progress_at -= speech.stream_stall_seconds + 0.1
        await speech.push(voice, 1)
        assert [item[0] for item in client.stream.starts] == [
            "stream-1",
            "stream-2",
        ]
        assert client.stream.discarded == ["stream-1"]
        replayed = b"".join(
            pcm
            for utterance_id, pcm in client.stream.appended
            if utterance_id == "stream-2"
        )
        assert len(replayed) >= int(1.12 * speech.bytes_per_second)
        assert len(replayed) <= int(3 * 0.56 * speech.bytes_per_second)
        with pytest.raises(RuntimeError, match="did not resume"):
            await speech._recover_stalled_stream()
        await speech.close()

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert degraded == ["local_asr_stream:stalled_recovering"]


def test_nemotron_handoff_keeps_receiving_when_vad_misses_next_words(tmp_path):
    store = LiveStore(tmp_path / "continuous-handoff.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    finals: list[EngineHypothesis] = []
    partials: list[str] = []
    voice = array("h", [1_600] * 1_600).tobytes()
    quiet = bytes(3_200)
    quiet_continuation = array("h", [40] * 1_600).tobytes()

    class Stream:
        def __init__(self):
            self.starts: list[str] = []
            self.appended: list[tuple[str, bytes]] = []
            self.partials = {}
            self.audio_seconds: dict[str, float] = {}

        async def start_utterance(self, **kwargs):
            utterance_id = f"stream-{len(self.starts) + 1}"
            self.starts.append(utterance_id)
            self.partials[utterance_id] = kwargs["on_partial"]
            self.audio_seconds[utterance_id] = 0.0
            return utterance_id

        async def append(self, utterance_id, pcm):
            self.appended.append((utterance_id, pcm))
            self.audio_seconds[utterance_id] += len(pcm) / 32_000
            if utterance_id == "stream-1" and pcm == quiet:
                return
            text = (
                "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ جَاعِل"
                if utterance_id == "stream-1"
                else "وَالْأَرْضِ جَاعِل الْمَلَائِكَةِ رُسُلًا"
            )
            await self.partials[utterance_id](
                utterance_id,
                EngineHypothesis(
                    text=text,
                    stable_text=text,
                    final=False,
                    provider="nemotron:test",
                    end_seconds=self.audio_seconds[utterance_id],
                ),
                text,
            )

        async def finalize(self, utterance_id, *, timeout):
            text = (
                "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ جَاعِل"
                if utterance_id == "stream-1"
                else "وَالْأَرْضِ جَاعِل الْمَلَائِكَةِ رُسُلًا"
            )
            return EngineHypothesis(
                text=text,
                final=True,
                provider="nemotron:test",
                utterance_id=utterance_id,
            )

        async def discard(self, _utterance_id):
            return None

        async def close(self):
            return None

    class Client:
        streaming_available = True

        def __init__(self):
            self.stream = Stream()

        async def open_pcm_stream(self):
            return self.stream

    async def exercise():
        client = Client()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _capture(item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )
        speech.pause_sensitive_target_seconds = 0.5
        speech.target_endpoint_silence_seconds = 0.2
        speech.vad.is_speech = lambda pcm: pcm == voice
        await speech.start()
        for seq in range(6):
            await speech.push(voice, seq)
        for seq in range(6, 9):
            await speech.push(quiet, seq)
            if speech._handoff_awaiting_voice:
                break
        await speech._final_queue.join()
        assert client.stream.starts == ["stream-1", "stream-2"]

        # Silero and the energy bridge both miss these quiet words. The
        # standby manager must nevertheless already own the continuation.
        for seq in range(9, 12):
            await speech.push(quiet_continuation, seq)
        assert client.stream.starts == ["stream-1", "stream-2"]
        assert any(
            utterance_id == "stream-2" and quiet_continuation in pcm
            for utterance_id, pcm in client.stream.appended
        )
        await speech.close()

    async def _capture(item):
        if item.final:
            finals.append(item)
        elif item.stable_text:
            partials.append(item.stable_text)

    async def _noop():
        return None

    asyncio.run(exercise())
    assert [item.text for item in finals] == [
        "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ جَاعِل",
        "الْمَلَائِكَةِ رُسُلًا",
    ]
    assert "الْمَلَائِكَةِ رُسُلًا" in partials


def test_delayed_standby_output_keeps_healthy_manager_and_audio_ownership(
    tmp_path,
):
    """Reproduce the venue loss between جاعل الملائك and لأجنحة.

    The standby decoder deliberately takes longer than the normal live window
    to expose its first non-overlap words while VAD misses all of them.
    Accepted PCM must remain owned and be replayed before a blank manager is
    discarded; semantic settlement remains gated until replacement text.
    """

    store = LiveStore(tmp_path / "delayed-standby.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    finals: list[str] = []
    partials: list[str] = []
    handoff_states: list[bool] = []
    degradeds: list[str] = []
    voice = array("h", [1_600] * 1_600).tobytes()
    silence = bytes(3_200)
    quiet_continuation = array("h", [40] * 1_600).tobytes()

    class Stream:
        def __init__(self):
            self.starts: list[str] = []
            self.callbacks = {}
            self.progress_callbacks = {}
            self.started_at: dict[str, float] = {}
            self.audio_seconds: dict[str, float] = {}
            self.discarded: list[str] = []
            self.emitted_second = False

        async def start_utterance(self, **kwargs):
            utterance_id = f"stream-{len(self.starts) + 1}"
            self.starts.append(utterance_id)
            self.callbacks[utterance_id] = kwargs["on_partial"]
            self.progress_callbacks[utterance_id] = kwargs.get("on_progress")
            self.started_at[utterance_id] = kwargs["started_at"]
            self.audio_seconds[utterance_id] = 0.0
            return utterance_id

        async def append(self, utterance_id, pcm):
            self.audio_seconds[utterance_id] += len(pcm) / 32_000
            if self.progress_callbacks[utterance_id] is not None:
                await self.progress_callbacks[utterance_id](
                    utterance_id,
                    int(self.audio_seconds[utterance_id] * 1_000),
                    1,
                )
            if utterance_id == "stream-1":
                text = "فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ جَاعِلِ الْمَلَائِك"
                if pcm != silence:
                    await self.callbacks[utterance_id](
                        utterance_id,
                        EngineHypothesis(
                            text=text,
                            stable_text=text,
                            final=False,
                            provider="nemotron:test",
                            end_seconds=(
                                self.started_at[utterance_id]
                                + self.audio_seconds[utterance_id]
                            ),
                        ),
                        text,
                    )
                return
            # Model a decoder that needs several cache frames before the quiet
            # boundary words become stable. This exceeds the deleted 2.5 s
            # discard path.
            if self.audio_seconds[utterance_id] < 4.0:
                return
            self.emitted_second = True
            text = "وَالْأَرْضِ جَاعِلِ الْمَلَائِكَةِ " "رُسُلًا أُولِي أَجْنِحَةٍ"
            await self.callbacks[utterance_id](
                utterance_id,
                EngineHypothesis(
                    text=text,
                    stable_text=text,
                    final=False,
                    provider="nemotron:test",
                    end_seconds=(
                        self.started_at[utterance_id] + self.audio_seconds[utterance_id]
                    ),
                ),
                text,
            )

        async def finalize(self, utterance_id, *, timeout):
            text = (
                "فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ جَاعِلِ الْمَلَائِك"
                if utterance_id == "stream-1"
                else ("وَالْأَرْضِ جَاعِلِ الْمَلَائِكَةِ " "رُسُلًا أُولِي أَجْنِحَةٍ")
            )
            return EngineHypothesis(
                text=text,
                final=True,
                provider="nemotron:test",
                utterance_id=utterance_id,
            )

        async def discard(self, utterance_id):
            self.discarded.append(utterance_id)

        async def close(self):
            return None

    class Client:
        streaming_available = True

        def __init__(self):
            self.stream = Stream()

        async def open_pcm_stream(self):
            return self.stream

    async def exercise():
        client = Client()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: capture(item),
                on_degraded=lambda reason: capture_degraded(reason),
                on_recovered=lambda _component: noop(),
                on_handoff_state=lambda pending: capture_handoff(pending),
            ),
        )
        speech.pause_sensitive_target_seconds = 0.5
        speech.target_endpoint_silence_seconds = 0.2
        speech.vad.is_speech = lambda pcm: pcm == voice
        await speech.start()
        for seq in range(6):
            await speech.push(voice, seq)
        for seq in range(6, 10):
            await speech.push(silence, seq)
            if speech._handoff_awaiting_voice:
                break
        await speech._final_queue.join()
        assert handoff_states == [True]

        for seq in range(10, 55):
            await speech.push(quiet_continuation, seq)
            if client.stream.emitted_second:
                break

        await speech._final_queue.join()
        # Delayed stable output belongs to the standby manager. Keep that
        # manager alive instead of discarding accepted continuation audio.
        assert "stream-2" not in client.stream.discarded
        assert any("رُسُلًا أُولِي أَجْنِحَةٍ" in text for text in partials), (
            partials,
            degradeds,
        )
        # Once stable continuation appears it is safe to release the semantic
        # gate; the same stream remains the owner until a real endpoint/close.
        assert handoff_states == [True, False]
        await speech.close()
        assert len(finals) >= 2

    async def capture(item):
        if item.final:
            finals.append(item.text)
        elif item.stable_text:
            partials.append(item.stable_text)

    async def capture_handoff(pending):
        handoff_states.append(pending)

    async def capture_degraded(reason):
        degradeds.append(reason)

    async def noop():
        return None

    asyncio.run(exercise())
    assert finals[0].endswith("جَاعِلِ الْمَلَائِك")
    assert any("الْمَلَائِكَةِ رُسُلًا أُولِي أَجْنِحَةٍ" in item for item in finals[1:])


def test_textless_handoff_replays_every_owned_sample_before_replacement(
    tmp_path,
):
    """A progressing but blank manager must not erase its first 2.8 seconds."""

    store = LiveStore(tmp_path / "textless-handoff-replay.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    partials: list[str] = []
    voice = array("h", [1_600] * 1_600).tobytes()
    silence = bytes(3_200)
    quiet_speech = array("h", [40] * 1_600).tobytes()

    class Stream:
        def __init__(self):
            self.starts: list[str] = []
            self.callbacks = {}
            self.appended: list[tuple[str, bytes]] = []
            self.discarded: list[str] = []

        async def start_utterance(self, **kwargs):
            utterance_id = f"stream-{len(self.starts) + 1}"
            self.starts.append(utterance_id)
            self.callbacks[utterance_id] = kwargs["on_partial"]
            return utterance_id

        async def append(self, utterance_id, pcm):
            self.appended.append((utterance_id, pcm))
            if utterance_id == "stream-1" and pcm != silence:
                text = "وشر الأمور محدثاتها وكل محدثة بدعة"
            elif utterance_id == "stream-3":
                text = "وكل بدعة ضلالة وكل ضلالة في النار"
            else:
                # stream-2 acknowledges/processes PCM but produces no tokens,
                # matching the recorded 3999 ms -> 2300 ms reset.
                return
            await self.callbacks[utterance_id](
                utterance_id,
                EngineHypothesis(
                    text=text,
                    stable_text=text,
                    final=False,
                    provider="nemotron:test",
                ),
                text,
            )

        async def finalize(self, utterance_id, *, timeout):
            if utterance_id == "stream-2":
                raise NoSpeechDetected("blank manager")
            text = (
                "وشر الأمور محدثاتها وكل محدثة بدعة"
                if utterance_id == "stream-1"
                else "وكل بدعة ضلالة وكل ضلالة في النار"
            )
            return EngineHypothesis(
                text=text,
                final=True,
                provider="nemotron:test",
                utterance_id=utterance_id,
            )

        async def discard(self, utterance_id):
            self.discarded.append(utterance_id)

        async def close(self):
            return None

    class Client:
        streaming_available = True

        def __init__(self):
            self.stream = Stream()

        async def open_pcm_stream(self):
            return self.stream

    async def exercise():
        client = Client()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: capture(item),
                on_degraded=lambda _reason: noop(),
                on_recovered=lambda _component: noop(),
            ),
        )
        speech.pause_sensitive_target_seconds = 0.5
        speech.target_endpoint_silence_seconds = 0.2
        speech.handoff_finalize_seconds = 0.25
        speech.stream_stall_seconds = 0.001
        speech.vad.is_speech = lambda pcm: pcm == voice
        await speech.start()
        for seq in range(6):
            await speech.push(voice, seq)
        for seq in range(6, 10):
            await speech.push(silence, seq)
            if speech._handoff_awaiting_voice:
                break
        await speech._final_queue.join()

        for seq in range(10, 35):
            await speech.push(quiet_speech, seq)
            if "stream-3" in client.stream.starts:
                break

        replayed = b"".join(
            pcm
            for utterance_id, pcm in client.stream.appended
            if utterance_id == "stream-3"
        )
        assert client.stream.starts[:3] == ["stream-1", "stream-2", "stream-3"]
        assert "stream-2" in client.stream.discarded
        owned = b"".join(pcm for stream_id, pcm in client.stream.appended if stream_id == "stream-2")
        assert replayed.startswith(owned)
        assert quiet_speech in replayed
        assert any("وكل بدعة ضلالة" in text for text in partials)
        await speech.close()

    async def capture(item):
        if not item.final and item.stable_text:
            partials.append(item.stable_text)

    async def noop():
        return None

    asyncio.run(exercise())


def test_overlap_only_native_final_recovers_unowned_pcm_before_erasure(tmp_path):
    """A final containing only replayed words cannot silently own later PCM."""

    store = LiveStore(tmp_path / "overlap-only-recovery.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    finals: list[str] = []
    gaps: list[tuple[str, int]] = []

    class Stream:
        async def finalize(self, utterance_id, *, timeout):
            return EngineHypothesis(
                text="وكل محدثة بدعة",
                final=True,
                provider="nemotron:test",
                utterance_id=utterance_id,
            )

    class Primary:
        streaming_available = True

    class Recovery:
        def __init__(self):
            self.calls = 0

        async def transcribe(self, pcm, locale, prompt):
            self.calls += 1
            return EngineHypothesis(
                text=("وكل محدثة بدعة وكل بدعة ضلالة " "وكل ضلالة في النار"),
                final=True,
                provider="cohere:test",
            )

    async def exercise():
        recovery = Recovery()
        speech = AdaptiveLocalSpeechSession(
            session,
            Primary(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: capture(item),
                on_degraded=lambda _reason: noop(),
                on_recovered=lambda _component: noop(),
                on_audio_gap=lambda reason, byte_count: capture_gap(
                    reason,
                    byte_count,
                ),
            ),
            recovery_client=recovery,
        )
        speech._pcm_stream = Stream()
        speech._last_final_text = "وشر الأمور محدثاتها وكل محدثة بدعة"
        pcm = array("h", [1_100] * (16_000 * 3)).tobytes()
        await speech._transcribe_inner(
            pcm,
            final=True,
            start=8.0,
            end=11.0,
            deduplicate_overlap=True,
            boundary_reason="silence",
            boundary_pause_seconds=0.8,
            stream_utterance_id="stream-2",
            utterance_id="stream-2",
        )
        assert recovery.calls == 1

    async def capture(item):
        if item.final:
            finals.append(item.text)

    async def capture_gap(reason, byte_count):
        gaps.append((reason, byte_count))

    async def noop():
        return None

    asyncio.run(exercise())
    assert finals == ["وكل بدعة ضلالة وكل ضلالة في النار"]
    assert gaps == []


def test_native_final_timeout_recovers_same_pcm_instead_of_dropping_it(tmp_path):
    store = LiveStore(tmp_path / "native-timeout-recovery.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    finals: list[str] = []
    degradeds: list[str] = []
    gaps: list[tuple[str, int]] = []

    class Stream:
        async def finalize(self, utterance_id, *, timeout):
            raise TimeoutError("native manager stopped responding")

    class Primary:
        streaming_available = True

    class Recovery:
        async def transcribe(self, pcm, locale, prompt):
            return EngineHypothesis(
                text="إن الله كان عليكم رقيبا",
                final=True,
                provider="cohere:test",
            )

    async def exercise():
        speech = AdaptiveLocalSpeechSession(
            session,
            Primary(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: capture(item),
                on_degraded=lambda reason: capture_degraded(reason),
                on_recovered=lambda _component: noop(),
                on_audio_gap=lambda reason, byte_count: capture_gap(
                    reason,
                    byte_count,
                ),
            ),
            recovery_client=Recovery(),
        )
        speech._pcm_stream = Stream()
        pcm = array("h", [1_000] * 32_000).tobytes()
        await speech._transcribe_inner(
            pcm,
            final=True,
            start=0.0,
            end=2.0,
            deduplicate_overlap=False,
            boundary_reason="silence",
            boundary_pause_seconds=0.8,
            stream_utterance_id="stream-timeout",
            utterance_id="stream-timeout",
        )

    async def capture(item):
        if item.final:
            finals.append(item.text)

    async def capture_degraded(reason):
        degradeds.append(reason)

    async def capture_gap(reason, byte_count):
        gaps.append((reason, byte_count))

    async def noop():
        return None

    asyncio.run(exercise())
    assert finals == ["إن الله كان عليكم رقيبا"]
    assert any(reason.startswith("local_asr_stream_final:TimeoutError") for reason in degradeds)
    assert gaps == []


def test_close_finalizes_unresolved_handoff_instead_of_erasing_it(tmp_path):
    store = LiveStore(tmp_path / "close-handoff.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    finals: list[str] = []
    voice = array("h", [1_600] * 1_600).tobytes()
    silence = bytes(3_200)

    class Stream:
        def __init__(self):
            self.starts: list[str] = []
            self.callbacks = {}
            self.discarded: list[str] = []

        async def start_utterance(self, **kwargs):
            utterance_id = f"stream-{len(self.starts) + 1}"
            self.starts.append(utterance_id)
            self.callbacks[utterance_id] = kwargs["on_partial"]
            return utterance_id

        async def append(self, utterance_id, pcm):
            if utterance_id != "stream-1" or pcm == silence:
                return
            text = "فاطر السماوات والأرض جاعل الملائك"
            await self.callbacks[utterance_id](
                utterance_id,
                EngineHypothesis(
                    text=text,
                    stable_text=text,
                    final=False,
                    provider="nemotron:test",
                ),
                text,
            )

        async def finalize(self, utterance_id, *, timeout):
            return EngineHypothesis(
                text=(
                    "فاطر السماوات والأرض جاعل الملائك"
                    if utterance_id == "stream-1"
                    else "والأرض جاعل الملائكة رسلا أولي أجنحة"
                ),
                final=True,
                provider="nemotron:test",
                utterance_id=utterance_id,
            )

        async def discard(self, utterance_id):
            self.discarded.append(utterance_id)

        async def close(self):
            return None

    class Client:
        streaming_available = True

        def __init__(self):
            self.stream = Stream()

        async def open_pcm_stream(self):
            return self.stream

    async def exercise():
        client = Client()
        speech = AdaptiveLocalSpeechSession(
            session,
            client,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: capture(item),
                on_degraded=lambda _reason: noop(),
                on_recovered=lambda _component: noop(),
            ),
        )
        speech.pause_sensitive_target_seconds = 0.5
        speech.target_endpoint_silence_seconds = 0.2
        speech.vad.is_speech = lambda pcm: pcm == voice
        await speech.start()
        for seq in range(6):
            await speech.push(voice, seq)
        for seq in range(6, 10):
            await speech.push(silence, seq)
            if speech._handoff_awaiting_voice:
                break
        await speech._final_queue.join()
        # Start stream-2 with its replay seed but deliberately emit no partial.
        await speech.push(silence, 10)
        assert speech._stream_utterance_id == "stream-2"
        await speech.close()
        assert "stream-2" not in client.stream.discarded

    async def capture(item):
        if item.final:
            finals.append(item.text)

    async def noop():
        return None

    asyncio.run(exercise())
    assert finals == [
        "فاطر السماوات والأرض جاعل الملائك",
        "الملائكة رسلا أولي أجنحة",
    ]


def test_quran_continuation_probe_tolerates_an_unfinished_last_asr_token(
    tmp_path,
):
    store = LiveStore(tmp_path / "continuation-probe.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    complete_prefix = normalize_arabic("الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ جاعِلِ")

    def continuation_probe(text: str) -> bool:
        return normalize_arabic(text) == complete_prefix

    speech = AdaptiveLocalSpeechSession(
        session,
        object(),
        SpeechSessionCallbacks(
            on_hypothesis=lambda _item: asyncio.sleep(0),
            on_degraded=lambda _reason: asyncio.sleep(0),
            on_recovered=lambda _component: asyncio.sleep(0),
        ),
        semantic_continuation_probe=continuation_probe,
    )

    assert (
        speech._semantic_continuation_expected(
            "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ " "جاعِلِ الْمَلاَئِ"
        )
        is True
    )
    assert speech._semantic_continuation_expected("نحمده ونستعينه ونستغفره") is False


def test_boundary_handoff_default_preserves_one_decoder_frame(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv("VAD_BOUNDARY_OVERLAP_SECONDS", raising=False)
    store = LiveStore(tmp_path / "overlap-default.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    speech = AdaptiveLocalSpeechSession(
        session,
        object(),
        SpeechSessionCallbacks(
            on_hypothesis=lambda _item: asyncio.sleep(0),
            on_degraded=lambda _reason: asyncio.sleep(0),
            on_recovered=lambda _component: asyncio.sleep(0),
        ),
    )

    assert speech.boundary_overlap_seconds == pytest.approx(1.2)


def test_voiced_empty_asr_result_is_reported_as_an_exact_gap(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    degraded = []
    gaps = []

    class EmptySpeechClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            raise NoSpeechDetected("WhisperKit returned an empty transcript")

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            EmptySpeechClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda reason: _append(degraded, reason),
                on_recovered=lambda _component: _noop(),
                on_audio_gap_interval=lambda reason, size, start, end: _append(
                    gaps,
                    (reason, size, start, end),
                ),
            ),
        )
        speech.vad.is_speech = lambda _pcm: True
        await speech.push(array("h", [500] * 1_600).tobytes())
        await speech.close()

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(run_session())
    assert "local_asr_empty_final:voiced_interval_unowned" in degraded
    assert gaps == [("asr_unrecoverable_voiced_interval", 3_200, 0.0, 0.1)]


def test_hybrid_asr_uses_whisper_partials_and_concurrent_cohere_final(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="cohere_arabic")
    hypotheses = []
    whisper_started = asyncio.Event()
    cohere_started = asyncio.Event()

    class WhisperClient:
        calls = 0

        async def transcribe(self, _pcm, _locale, _prompt):
            self.calls += 1
            if self.calls == 1:
                return EngineHypothesis(
                    text="إنما الأعمال",
                    final=True,
                    provider="whisperkit:test",
                )
            whisper_started.set()
            await cohere_started.wait()
            return EngineHypothesis(
                text="إنما العمال بالنيات",
                final=True,
                provider="whisperkit:test",
            )

    class CohereClient:
        calls = 0

        async def transcribe(self, _pcm, _locale, _prompt):
            self.calls += 1
            cohere_started.set()
            await whisper_started.wait()
            return EngineHypothesis(
                text="إنما الأعمال بالنيات",
                final=True,
                provider="cohere:test",
            )

    whisper = WhisperClient()
    cohere = CohereClient()

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            whisper,
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(hypotheses, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
            final_client=cohere,
        )
        await speech._transcribe(b"\0\0" * 16_000, final=False)
        await speech._transcribe(
            b"\0\0" * 16_000,
            final=True,
            start=0,
            end=1,
        )

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(run_session())
    assert whisper.calls == 2
    assert cohere.calls == 1
    assert [(item.final, item.provider) for item in hypotheses] == [
        (False, "whisperkit:test"),
        (True, "cohere:test"),
    ]
    assert hypotheses[-1].text == "إنما الأعمال بالنيات"


def test_hybrid_asr_falls_back_to_concurrent_whisper_final(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="cohere_arabic")
    hypotheses = []
    degraded = []

    class WhisperClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="الحمد لله رب العالمين",
                final=True,
                provider="whisperkit:test",
            )

    class FailingCohereClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            raise RuntimeError("sidecar unavailable")

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            WhisperClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(hypotheses, item),
                on_degraded=lambda reason: _append(degraded, reason),
                on_recovered=lambda _component: _noop(),
            ),
            final_client=FailingCohereClient(),
        )
        await speech._transcribe(
            b"\0\0" * 16_000,
            final=True,
            start=0,
            end=1,
        )

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(run_session())
    assert len(hypotheses) == 1
    assert hypotheses[0].final is True
    assert hypotheses[0].provider == "whisperkit:test"
    assert degraded == ["cohere_finalizer:RuntimeError:sidecar unavailable"]


def test_hybrid_asr_surfaces_material_engine_disagreement(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="cohere_arabic")
    hypotheses = []

    class WhisperClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="لا يجوز ترك الصلاة خمس مرات",
                final=True,
                provider="whisperkit:test",
                asr_latency_ms=120,
            )

    class CohereClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="يجوز ترك الصلاة",
                final=True,
                provider="cohere:test",
                asr_latency_ms=90,
            )

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            WhisperClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda item: _append(hypotheses, item),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
            final_client=CohereClient(),
        )
        await speech._transcribe(
            b"\0\0" * 16_000,
            final=True,
            start=0,
            end=1,
        )

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    asyncio.run(run_session())
    final = hypotheses[0]
    assert final.provider == "whisperkit:test"
    assert "لا يجوز" in final.text
    assert len(final.candidates) == 2
    assert "asr_engine_disagreement" in final.uncertainty_reasons
    assert "asr_critical_term_disagreement" in final.uncertainty_reasons


def test_hybrid_asr_deadline_uses_available_result_without_tail_wait(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="cohere_arabic")

    class WhisperClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="whisperkit:test",
            )

    class HangingCohereClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            await asyncio.Event().wait()

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            WhisperClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
            final_client=HangingCohereClient(),
        )
        speech.final_comparison_grace_seconds = 0.02
        speech.final_deadline_seconds = 0.1
        started = asyncio.get_running_loop().time()
        hypothesis, failures = await speech._hybrid_final(b"\0\0", None)
        return hypothesis, failures, asyncio.get_running_loop().time() - started

    async def _noop():
        return None

    hypothesis, failures, elapsed = asyncio.run(run_session())
    assert hypothesis is not None
    assert hypothesis.provider == "whisperkit:test"
    assert failures == ["cohere_finalizer:comparison_timeout"]
    assert elapsed < 0.08


def test_hybrid_asr_suppresses_optional_whisper_comparison_timeout(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="cohere_arabic")

    class HangingWhisperClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            await asyncio.Event().wait()

    class CohereClient:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="cohere:test",
            )

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            HangingWhisperClient(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
            final_client=CohereClient(),
        )
        speech.final_comparison_grace_seconds = 0.02
        # Far above the grace, so a slow computer cannot blur which one ended it.
        speech.final_deadline_seconds = 10.0
        started = asyncio.get_running_loop().time()
        hypothesis, failures = await speech._hybrid_final(b"\0\0", None)
        return hypothesis, failures, asyncio.get_running_loop().time() - started

    async def _noop():
        return None

    hypothesis, failures, elapsed = asyncio.run(run_session())
    assert hypothesis is not None
    assert hypothesis.provider == "cohere:test"
    assert failures == []
    assert elapsed < 5.0


def test_speechmatics_finalizer_gets_the_full_final_deadline(tmp_path):
    store = LiveStore(tmp_path / "speechmatics-deadline.sqlite3")
    session = create_session(store, asr_engine="speechmatics")

    class FastNemotron:
        async def transcribe(self, _pcm, _locale, _prompt):
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="nemotron:test",
            )

    class DelayedSpeechmatics:
        async def transcribe(self, _pcm, _locale, _prompt):
            await asyncio.sleep(0.04)
            return EngineHypothesis(
                text="الحمد لله",
                final=True,
                provider="speechmatics:test",
            )

    async def run_session():
        speech = AdaptiveLocalSpeechSession(
            session,
            FastNemotron(),
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
            final_client=DelayedSpeechmatics(),
        )
        speech.final_comparison_grace_seconds = 0.01
        speech.final_deadline_seconds = 0.1
        started = asyncio.get_running_loop().time()
        hypothesis, failures = await speech._hybrid_final(b"\0\0", None)
        return hypothesis, failures, asyncio.get_running_loop().time() - started

    async def _noop():
        return None

    hypothesis, failures, elapsed = asyncio.run(run_session())
    assert hypothesis is not None
    assert {candidate.provider for candidate in hypothesis.candidates} == {
        "nemotron:test",
        "speechmatics:test",
    }
    assert failures == []
    assert elapsed >= 0.03


def test_speech_factory_streams_nemotron_when_cohere_is_selected(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="cohere_arabic")

    class ReadyClient:
        async def status(self):
            return {"available": True}

    whisper = ReadyClient()
    cohere = ReadyClient()
    nemotron = ReadyClient()
    factory = SpeechProviderFactory(whisper, cohere, nemotron_client=nemotron)

    async def create(prefer_whisperkit=False):
        return await factory.create(
            session,
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
            prefer_whisperkit=prefer_whisperkit,
        )

    async def _noop():
        return None

    speech = asyncio.run(create())
    assert speech.client is nemotron
    assert speech.final_client is cohere
    backup = asyncio.run(create(prefer_whisperkit=True))
    assert backup.client is whisper
    assert backup.final_client is cohere


def test_speech_factory_falls_back_when_cohere_is_not_ready(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="cohere_arabic")
    degraded = []

    class ReadyWhisper:
        async def status(self):
            return {"available": True}

    class UnavailableCohere:
        async def status(self):
            return {"available": False}

    whisper = ReadyWhisper()
    nemotron = ReadyWhisper()
    factory = SpeechProviderFactory(
        whisper, UnavailableCohere(), nemotron_client=nemotron
    )

    async def create():
        return await factory.create(
            session,
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda reason: _append(degraded, reason),
                on_recovered=lambda _component: _noop(),
            ),
        )

    async def _append(items, item):
        items.append(item)

    async def _noop():
        return None

    speech = asyncio.run(create())
    assert speech.client is nemotron
    assert speech.final_client is None
    assert degraded == ["cohere_finalizer:unavailable"]


def test_adaptive_factory_uses_nemotron_with_checkpoint_cohere(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="adaptive")

    class ReadyClient:
        async def status(self):
            return {"available": True}

    whisper = ReadyClient()
    cohere = ReadyClient()
    nemotron = ReadyClient()
    factory = SpeechProviderFactory(whisper, cohere, nemotron_client=nemotron)

    async def create():
        return await factory.create(
            session,
            SpeechSessionCallbacks(
                on_hypothesis=lambda _item: _noop(),
                on_degraded=lambda _reason: _noop(),
                on_recovered=lambda _component: _noop(),
            ),
        )

    async def _noop():
        return None

    speech = asyncio.run(create())
    assert speech.client is nemotron
    assert speech.final_client is cohere


def test_review_suggestions_offer_contextual_arabic_and_english_replacements(
    tmp_path,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    session.phrase_hints = ["إنما الأعمال بالنيات"]
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="إنما العمال بالنيات والله أعلم",
            translation="Actions are judged by intentions, and God knows best.",
            asr_provider="test",
            translation_provider="test",
            stage="review_required",
        )
    )

    class FakeContextTranslations:
        async def suggest_translation_replacements(self, **_kwargs):
            return ["Allah", "the Almighty"]

    suggestions = ReviewSuggestionService(
        FakeContextTranslations(),
        normalize_arabic,
        lambda: [
            (
                "انما الاعمال بالنيات",
                "إِنَّمَا ٱلْأَعْمَالُ بِٱلنِّيَّاتِ",
                None,
            )
        ],
    )

    async def run_suggestions():
        arabic_start = segment.arabic_text.index("العمال")
        english_start = segment.translation.index("God")
        arabic = await suggestions.suggest(
            segment,
            session,
            "arabic",
            arabic_start,
            arabic_start + len("العمال"),
        )
        english = await suggestions.suggest(
            segment,
            session,
            "translation",
            english_start,
            english_start + len("God"),
        )
        phrase = await suggestions.suggest(
            segment,
            session,
            "arabic",
            0,
            len("إنما العمال"),
        )
        return arabic, english, phrase

    arabic, english, phrase = asyncio.run(run_suggestions())
    assert "الأعمال" in {suggestion.replacement for suggestion in arabic.suggestions}
    assert "الله" not in {suggestion.replacement for suggestion in arabic.suggestions}
    assert "Allah" in {suggestion.replacement for suggestion in english.suggestions}
    assert "إنما الأعمال" in {
        suggestion.replacement for suggestion in phrase.suggestions
    }
    assert all(
        not hasattr(suggestion, "confidence")
        for suggestion in [*arabic.suggestions, *english.suggestions]
    )


def test_review_suggestions_offer_contextual_german_replacements(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="إنما الأعمال بالنيات",
            translations={"de": "Taten werden nach den Absichten beurteilt."},
            asr_provider="test",
            stage="review_required",
        )
    )

    class FakeGermanContextTranslations:
        async def suggest_translation_replacements(self, **_kwargs):
            return ["Handlungen"]

    suggestions = ReviewSuggestionService(
        FakeGermanContextTranslations(),
        normalize_arabic,
        lambda: [],
    )

    result = asyncio.run(
        suggestions.suggest(
            segment,
            session,
            "translation_de",
            0,
            len("Taten"),
        )
    )
    assert result.field == "translation_de"
    assert {"Handlungen", "Werke"}.issubset(
        {suggestion.replacement for suggestion in result.suggestions}
    )


def test_alternate_full_translation_is_aligned_to_clicked_word():
    current = "Actions are judged by intentions, and Allah knows best."
    alternative = "The deeds are determined by intentions, and Allah knows best."
    actions_start = current.index("Actions")
    judged_start = current.index("judged")

    assert TranslationProviderSet._aligned_replacement(
        current,
        alternative,
        "Actions",
        actions_start,
        actions_start + len("Actions"),
    ) == ["The deeds"]
    assert TranslationProviderSet._aligned_replacement(
        current,
        alternative,
        "judged",
        judged_start,
        judged_start + len("judged"),
    ) == ["determined"]
    phrase = "Actions are judged"
    assert TranslationProviderSet._aligned_replacement(
        current,
        alternative,
        phrase,
        0,
        len(phrase),
    ) == ["The deeds are determined"]
    assert (
        TranslationProviderSet._aligned_replacement(
            current,
            "But the workers are determined by intentions, and Allah knows best.",
            "Actions",
            actions_start,
            actions_start + len("Actions"),
        )
        == []
    )


def test_local_translation_accepts_a_harmless_leading_response_label():
    assert (
        TranslationProviderSet._clean_local_translation_output(
            "CURRENT ARABIC:\nDer Mensch fällt nicht plötzlich."
        )
        == "Der Mensch fällt nicht plötzlich."
    )
    assert (
        TranslationProviderSet._clean_local_translation_output(
            "German translation: Die Taten hängen von den Absichten ab."
        )
        == "Die Taten hängen von den Absichten ab."
    )


def test_versioned_english_and_german_terminology_loads():
    english = TranslationProviderSet._load_terminology("en")
    german = TranslationProviderSet._load_terminology("de")

    assert english["لا نبي بعده"] == "there is no prophet after him"
    assert german["لا نبي بعده"] == "nach dem es keinen Propheten gibt"


def test_local_translation_prioritizes_each_locale_and_reports_it_immediately(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    store = LiveStore(tmp_path / "live.sqlite3")
    provider = TranslationProviderSet()
    session = create_session(
        store,
        target_locales=["en", "de"],
    )
    order: list[str] = []

    async def translate(text, locale, previous_context, timeout_seconds=None):
        order.append(f"start:{locale}")
        await asyncio.sleep(0)
        order.append(f"finish:{locale}")
        return f"{locale.upper()}: {text}"

    async def ready(locale, text, engine, latency):
        order.append(f"ready:{locale}")
        assert text.startswith(locale.upper())
        assert engine == "hy-mt1.5-1.8b-q4"
        assert latency >= 0

    monkeypatch.setattr(provider, "_local_translate", translate)
    result = asyncio.run(
        provider.translate_many(
            "إن الصبر نور",
            session,
            on_locale_ready=ready,
        )
    )

    assert order[:2] == ["start:en", "start:de"]
    assert order.index("finish:en") < order.index("ready:en")
    assert order.index("finish:de") < order.index("ready:de")
    assert result.translations == {
        "en": "EN: إن الصبر نور",
        "de": "DE: إن الصبر نور",
    }


def test_local_translation_retries_one_invalid_direct_result(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    monkeypatch.setenv("HY_MT_MAX_ATTEMPTS", "2")
    store = LiveStore(tmp_path / "live.sqlite3")
    provider = TranslationProviderSet()
    session = create_session(store)
    attempts = 0

    async def invalid(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("Local translation repeated Arabic source text")

    monkeypatch.setattr(provider, "_local_translate", invalid)
    result = asyncio.run(provider.translate_many("إن الصبر نور", session))

    assert attempts == 2
    assert "repeated Arabic source text" in result.errors["en"]


def test_invalid_direct_german_translation_falls_back_through_english(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    store = LiveStore(tmp_path / "live.sqlite3")
    provider = TranslationProviderSet()
    session = create_session(store, target_locales=["en", "de"])
    calls = []

    async def translate(text, locale, previous_context, timeout_seconds=None):
        calls.append((locale, text))
        if locale == "de":
            raise RuntimeError("Local translation repeated Arabic source text")
        return "Ibn Hibban narrated from Abdullah ibn Umar."

    async def german_from_english(text, timeout_seconds=None):
        calls.append(("en-de", text))
        return "Ibn Hibban berichtete von Abdullah ibn Umar."

    monkeypatch.setattr(provider, "_local_translate", translate)
    monkeypatch.setattr(
        provider,
        "_local_translate_german_from_english",
        german_from_english,
    )

    result = asyncio.run(
        provider.translate_many(
            "بن حبان من حديث عبد الله بن عمر",
            session,
        )
    )

    assert result.errors == {}
    assert result.translations["de"] == ("Ibn Hibban berichtete von Abdullah ibn Umar.")
    assert result.providers["de"] == ("hy-mt2-1.8b-q4:en-de-fallback")
    assert calls[0:2] == [
        ("en", "بن حبان من حديث عبد الله بن عمر"),
        ("de", "بن حبان من حديث عبد الله بن عمر"),
    ]
    assert calls.count(("de", "بن حبان من حديث عبد الله بن عمر")) == 2
    assert calls[-1] == (
        "en-de",
        "Ibn Hibban narrated from Abdullah ibn Umar.",
    )


def test_german_only_retry_uses_the_existing_english_translation(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    store = LiveStore(tmp_path / "live.sqlite3")
    provider = TranslationProviderSet()
    session = create_session(store, target_locales=["de"])
    calls = []

    async def invalid_german(text, locale, previous_context, timeout_seconds=None):
        calls.append((locale, text))
        raise RuntimeError("Local translation repeated Arabic source text")

    async def german_from_english(text, timeout_seconds=None):
        calls.append(("en-de", text))
        return "Die Geduld ist ein Licht."

    monkeypatch.setattr(provider, "_local_translate", invalid_german)
    monkeypatch.setattr(
        provider,
        "_local_translate_german_from_english",
        german_from_english,
    )

    result = asyncio.run(
        provider.translate_many(
            "إن الصبر نور",
            session,
            fallback_translations={"en": "Patience is a light."},
        )
    )

    assert result.errors == {}
    assert result.translations["de"] == "Die Geduld ist ein Licht."
    assert result.providers["de"].endswith(":en-de-fallback")
    assert calls[-1] == ("en-de", "Patience is a light.")


def test_german_retry_remasks_stored_reviewed_english_spans():
    pivot = TranslationProviderSet._prepare_german_pivot_source(
        "The introduction. Indeed, with hardship comes ease.",
        {
            "REFERENCESPAN1": {
                "en": "Indeed, with hardship comes ease.",
                "de": "Gewiss, mit der Erschwernis ist Erleichterung.",
            }
        },
    )

    assert pivot == "The introduction. REFERENCESPAN1"


def test_pipeline_emits_locales_and_persists_the_complete_translation_bundle(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    broker = LiveEventBroker(store)
    provider = TranslationProviderSet()
    pipeline = LivePipeline(store, broker, provider, FakeRelay())

    async def translate(text, locale, previous_context, timeout_seconds=None):
        await asyncio.sleep(0)
        return f"{locale.upper()}: {text}"

    monkeypatch.setattr(provider, "_local_translate", translate)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def run_pipeline():
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text="إن الصبر نور",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(run_pipeline())
    ready = [
        event
        for event in store.events_after(session.id, 0)
        if event.type == "translation.ready"
    ]

    assert {event.payload.get("locale") for event in ready} >= {"en", "de"}
    assert ready[-1].payload["segment"]["translations"] == {
        "en": "EN: إن الصبر نور",
        "de": "DE: إن الصبر نور",
    }
    events = store.events_after(session.id, 0)
    event_types = [event.type for event in events]
    assert event_types.count("segment.source_ready") == 1
    assert event_types.index("segment.source_ready") < event_types.index(
        "translation.started"
    )
    persisted = store.segments(session.id)[0]
    assert persisted.source_status == "ready"
    assert persisted.source_ready_at is not None


def test_partial_hadith_correction_uses_only_reviewed_corpus_excerpts(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    spoken = "إنما العمال بالنيات"
    canonical = "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ"
    reference = LiveReference(
        kind="hadith",
        reference="HadeethEnc 4560",
        title="HadeethEnc",
        confidence=0.96,
        status="verified",
        source_name="HadeethEnc reviewed multilingual",
        detected_text=spoken,
        canonical_arabic_text=canonical,
        canonical_replacement_text=canonical,
        canonical_translations={
            "en": (
                "Verily, the reward of deeds depends on the intentions, "
                "and each person will be rewarded according to what he intended."
            ),
            "de": (
                "Die Taten sind nur entsprechend der Absichten und jedem "
                "Menschen gebührt nur das, was er beabsichtigte."
            ),
        },
        canonical_translation_replacements={
            "en": "Verily, the reward of deeds depends on the intentions,",
            "de": "Die Taten sind nur entsprechend der Absichten",
        },
        canonical_translation_sources={
            "en": "HadeethEnc.com · reviewed verbatim edition",
            "de": "HadeethEnc.com · reviewed verbatim edition",
        },
        start_char=0,
        end_char=len(spoken),
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=spoken,
            translations={
                "en": "Machine English",
                "de": "Maschinelles Deutsch",
            },
            asr_provider="test",
            references=[reference],
            review_reasons=["hadith_requires_review"],
            stage="review_required",
        )
    )

    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda _text, _confidence: [
            ReferenceMatch(
                kind="hadith",
                title="HadeethEnc",
                reference="HadeethEnc 4560",
                confidence=0.96,
                excerpt=canonical,
                status="verified",
                source_name="HadeethEnc reviewed multilingual",
                canonical_arabic_text=canonical,
                translations=reference.canonical_translations,
                translation_sources=reference.canonical_translation_sources,
                canonical_translation_excerpts=(
                    reference.canonical_translation_replacements
                ),
                detected_text=canonical,
                start_char=0,
                end_char=len(canonical),
            )
        ],
    )

    result = asyncio.run(
        pipeline.accept_reference(
            segment.id,
            segment.revision,
            "hadith",
            "HadeethEnc 4560",
            "replace_with_canonical",
        )
    )

    assert result.arabic_text == canonical
    assert result.translations["en"] == (
        "Verily, the reward of deeds depends on the intentions,"
    )
    assert result.translations["de"] == (
        "Die Taten sind nur entsprechend der Absichten"
    )
    assert "and each person" not in result.translations["en"]
    assert any(item.accepted for item in result.references)
    assert "hadith_requires_review" not in result.review_reasons


def test_accepting_reference_atomically_applies_arabic_and_reviewed_excerpts(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    quotation = "إنما الأعمال بالنيات"
    spoken = f"قال النبي {quotation} ثم شرح المعنى"
    start = spoken.index(quotation)
    end = start + len(quotation)
    canonical = "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ"
    reviewed = {
        "en": "Actions are judged by intentions",
        "de": "Die Taten werden nach den Absichten beurteilt",
    }
    sources = {
        locale: "HadeethEnc.com · reviewed verbatim edition" for locale in reviewed
    }
    reference = LiveReference(
        kind="hadith",
        reference="HadeethEnc 4560",
        title="HadeethEnc",
        confidence=0.96,
        status="verified",
        source_name="HadeethEnc reviewed multilingual",
        detected_text=quotation,
        canonical_arabic_text=canonical,
        canonical_replacement_text=canonical,
        canonical_translations=reviewed,
        canonical_translation_replacements=reviewed,
        canonical_translation_sources=sources,
        start_char=start,
        end_char=end,
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=spoken,
            translations={
                "en": "Machine English",
                "de": "Maschinelles Deutsch",
            },
            translation_providers={
                "en": "fake-machine",
                "de": "fake-machine",
            },
            asr_provider="test",
            references=[reference],
            review_reasons=["hadith_requires_review"],
            stage="review_required",
        )
    )

    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda _text, _confidence: [
            ReferenceMatch(
                kind="hadith",
                title="HadeethEnc",
                reference="HadeethEnc 4560",
                confidence=0.96,
                excerpt=canonical,
                status="verified",
                source_name="HadeethEnc reviewed multilingual",
                canonical_arabic_text=canonical,
                translations=reviewed,
                translation_sources=sources,
                canonical_translation_excerpts=reviewed,
                detected_text=quotation,
                start_char=start,
                end_char=end,
            )
        ],
    )

    result = asyncio.run(
        pipeline.accept_reference(
            segment.id,
            segment.revision,
            "hadith",
            "HadeethEnc 4560",
            "accept_citation",
        )
    )

    assert result.arabic_text == (f"قال النبي {canonical} ثم شرح المعنى")
    assert reviewed["en"] in result.translations["en"]
    assert reviewed["de"] in result.translations["de"]
    assert "Machine English" not in result.translations["en"]
    assert any(item.accepted for item in result.references)
    assert "hadith_requires_review" not in result.review_reasons


def test_reapplying_reviewed_translation_keeps_published_caption_visible(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    quotation = "إنما الأعمال بالنيات"
    reviewed = {
        "en": "Actions are judged by intentions",
        "de": "Die Taten werden nach den Absichten beurteilt",
    }
    sources = {
        locale: "HadeethEnc.com · reviewed verbatim edition" for locale in reviewed
    }
    reference = LiveReference(
        kind="hadith",
        reference="HadeethEnc 4560",
        title="HadeethEnc",
        confidence=0.96,
        status="verified",
        source_name="HadeethEnc reviewed multilingual",
        detected_text=quotation,
        canonical_arabic_text=quotation,
        canonical_replacement_text=quotation,
        canonical_translations=reviewed,
        canonical_translation_replacements=reviewed,
        canonical_translation_sources=sources,
        start_char=0,
        end_char=len(quotation),
        accepted=True,
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=quotation,
            translations={
                "en": "Old machine English",
                "de": "Alte maschinelle Übersetzung",
            },
            translation_providers={
                "en": "fake-machine",
                "de": "fake-machine",
            },
            asr_provider="test",
            references=[reference],
            stage="published",
            published=True,
        )
    )

    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda _text, _confidence: [
            ReferenceMatch(
                kind="hadith",
                title="HadeethEnc",
                reference="HadeethEnc 4560",
                confidence=0.96,
                excerpt=quotation,
                status="verified",
                source_name="HadeethEnc reviewed multilingual",
                canonical_arabic_text=quotation,
                translations=reviewed,
                translation_sources=sources,
                canonical_translation_excerpts=reviewed,
                detected_text=quotation,
                start_char=0,
                end_char=len(quotation),
            )
        ],
    )

    result = asyncio.run(
        pipeline.accept_reference(
            segment.id,
            segment.revision,
            "hadith",
            "HadeethEnc 4560",
            "accept_citation",
        )
    )

    assert result.published is True
    assert result.stage == "published"
    assert reviewed["en"] in result.translations["en"]
    assert reviewed["de"] in result.translations["de"]
    audience_events = store.events_after(session.id, 0, audience_only=True)
    assert audience_events[-1].type == "segment.revised"
    assert audience_events[-1].payload["segment"]["published"] is True


def test_canonical_hadith_correction_keeps_german_when_corpus_has_no_german(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    spoken = "إنما العمال بالنيات"
    canonical = "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ"
    english = "Actions are judged by intentions"
    reference = LiveReference(
        kind="hadith",
        reference="HadeethEnc 4560",
        title="HadeethEnc",
        confidence=0.96,
        status="verified",
        source_name="HadeethEnc reviewed multilingual",
        detected_text=spoken,
        canonical_arabic_text=canonical,
        canonical_replacement_text=canonical,
        canonical_translations={"en": english},
        canonical_translation_replacements={"en": english},
        canonical_translation_sources={
            "en": "HadeethEnc.com · reviewed verbatim edition",
        },
        start_char=0,
        end_char=len(spoken),
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=spoken,
            translations={
                "en": "Machine English",
                "de": "Bestehende deutsche Übersetzung",
            },
            translation_providers={
                "en": "fake-machine",
                "de": "fake-machine",
            },
            asr_provider="test",
            references=[reference],
            review_reasons=["hadith_requires_review"],
            stage="review_required",
        )
    )

    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda _text, _confidence: [
            ReferenceMatch(
                kind="hadith",
                title="HadeethEnc",
                reference="HadeethEnc 4560",
                confidence=0.96,
                excerpt=canonical,
                status="verified",
                source_name="HadeethEnc reviewed multilingual",
                canonical_arabic_text=canonical,
                translations={"en": english},
                translation_sources={
                    "en": "HadeethEnc.com · reviewed verbatim edition",
                },
                canonical_translation_excerpts={"en": english},
                detected_text=canonical,
                start_char=0,
                end_char=len(canonical),
            )
        ],
    )

    result = asyncio.run(
        pipeline.accept_reference(
            segment.id,
            segment.revision,
            "hadith",
            "HadeethEnc 4560",
            "replace_with_canonical",
        )
    )

    assert result.arabic_text == canonical
    assert english in result.translations["en"]
    assert result.translations["de"] == "Bestehende deutsche Übersetzung"
    assert result.translation_providers["de"] == "fake-machine"
    assert any(item.accepted for item in result.references)


def test_partial_hadith_excerpt_stays_with_the_spoken_clause():
    canonical = (
        "«إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ، "
        "وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى، "
        "فَمَنْ كَانَتْ هِجْرَتُهُ إِلَى اللَّهِ وَرَسُولِهِ "
        "فَهِجْرَتُهُ إِلَى اللَّهِ وَرَسُولِهِ، "
        "وَمَنْ كَانَتْ هِجْرَتُهُ لِدُنْيَا يُصِيبُهَا "
        "أَوِ امْرَأَةٍ يَنْكِحُهَا فَهِجْرَتُهُ إِلَى مَا هَاجَرَ إِلَيْهِ»"
    )
    english = (
        'He said: "Verily, the reward of deeds depends on intentions, '
        "and each person will be rewarded according to what he intended. "
        "So, he whose emigration is for the sake of Allah and His Messenger, "
        "his emigration will be for the sake of Allah and His Messenger, "
        "and he whose emigration is to achieve some worldly gain or take some "
        'woman in marriage, his migration will be for what he has migrated for."'
    )
    german = (
        "Er sagte: „‚Die Taten sind nur entsprechend der Absichten und jedem "
        "(Menschen) gebührt nur das, was er beabsichtigte. Wer also seine "
        "Auswanderung zu Allah und Seinem Gesandten vollzog, dessen Auswanderung "
        "ist zu Allah und Seinem Gesandten; und wer seine Auswanderung für einen "
        "Teil des diesseitigen Lebens unternimmt oder eine Frau heiratet, so ist "
        "seine Auswanderung zu dem, zu dem er ausgewandert ist.‘“"
    )
    detected = "فمن كانت هجرته إلى الله ورسوله " "فهجرته إلى الله ورسوله"

    aligned_arabic_en, aligned_english = ReferenceService._aligned_hadith_passages(
        detected, canonical, english
    )
    aligned_arabic_de, aligned_german = ReferenceService._aligned_hadith_passages(
        detected, canonical, german
    )
    english_excerpt = ReferenceService._proportional_clause_excerpt(
        detected,
        aligned_arabic_en,
        aligned_english,
    )
    german_excerpt = ReferenceService._proportional_clause_excerpt(
        detected,
        aligned_arabic_de,
        aligned_german,
    )

    assert english_excerpt == (
        "So, he whose emigration is for the sake of Allah and His Messenger, "
        "his emigration will be for the sake of Allah and His Messenger,"
    )
    assert german_excerpt == (
        "Wer also seine Auswanderung zu Allah und Seinem Gesandten vollzog, "
        "dessen Auswanderung ist zu Allah und Seinem Gesandten;"
    )
    assert "worldly gain" not in english_excerpt
    assert "diesseitigen Lebens" not in german_excerpt


@pytest.mark.usefixtures("hadith_corpus")
def test_embedded_hadeethenc_quote_excludes_trailing_ameen_and_quran_false_match():
    text = (
        "ومع اللقاء الأربعين أحييكم بتحية الإسلام السلام عليكم ورحمة الله "
        "وبركاته طبتم وطاب ممشاكم وتبوأتم من الجنة منزلا آمين "
        "بسم الله الرحمن الرحيم"
    )
    matches = references.detect_local(text, 0.9)
    visit = next(
        item
        for item in matches
        if (item.kind == "hadith" and item.reference == "Jami' al-Tirmidhi 2008")
    )

    assert visit.detected_text == ("طبتم وطاب ممشاكم وتبوأتم من الجنة منزلا")
    assert "آمين" not in visit.detected_text
    # This is only the tail of the reviewed narration and the corpus does not
    # provide a clause boundary for it. Keep the full reviewed translation in
    # the source drawer, but do not label an inferred slice as canonical.
    assert visit.canonical_translation_excerpts == {}
    assert "may your footsteps be blessed" in visit.translations["en"]
    assert not any(
        item.kind == "quran" and item.detected_text == "في الله" for item in matches
    )


@pytest.mark.usefixtures("hadith_corpus")
def test_short_triggered_hadith_with_one_asr_error_keeps_reviewed_candidate():
    text = "قال النبي صلى الله عليه وسلم إنما العمال بالنيات"
    reviewed = [
        item
        for item in references.detect_local(text, 0.9)
        if item.source_name.startswith("HadeethEnc reviewed")
        and "Sahih al-Bukhari 1" in item.reference
    ]

    assert reviewed
    assert all(item.status != "verified" for item in reviewed)
    assert all(item.detected_text == "إنما العمال بالنيات" for item in reviewed)


@pytest.mark.usefixtures("hadith_corpus")
def test_hadeethenc_quote_excludes_invented_amin_and_exposes_source():
    text = "طُبُتُمْ وَطَابَ مَمْشَاكُمْ وَتَبَوَّأْتُمْ " "مِنَ الْجَنَّةِ مَنْزِلَ آمِنٍ"
    match = next(
        item
        for item in references.detect_local(text, 0.9)
        if (item.kind == "hadith" and item.reference == "Jami' al-Tirmidhi 2008")
    )
    live_reference = LivePipeline._to_live_reference(text, match)

    assert match.detected_text.endswith("الْجَنَّةِ مَنْزِلَ")
    assert "آمِنٍ" not in match.detected_text
    assert normalize_arabic(live_reference.canonical_replacement_text).endswith(
        "الجنه منزلا"
    )
    assert live_reference.source_url == ("https://hadeethenc.com/ar/browse/hadith/3442")
    assert live_reference.verification_url == ("https://sunnah.com/tirmidhi:2008")
    assert "الجنه منزلا" in normalize_arabic(live_reference.canonical_arabic_text)


def test_untriggered_generic_two_word_phrase_is_not_a_quran_candidate():
    assert not any(
        item.kind == "quran"
        for item in references.detect_local("ألستك في الله بنادم", 0.9)
    )


def test_phrase_replacement_parser_returns_multiple_bounded_alternatives():
    replacements = TranslationProviderSet._parse_phrase_replacements(
        (
            '["are evaluated according to their intentions", '
            '"depend upon intentions", "Actions follow intentions", '
            '"are judged by intentions"]'
        ),
        "are judged by intentions",
    )

    assert replacements == [
        "are evaluated according to their intentions",
        "depend upon intentions",
        "Actions follow intentions",
    ]


def test_suggestion_endpoint_is_revision_safe(monkeypatch):
    async def engines(_body):
        return "fake-asr", "fake-translation"

    class FakeSuggestions:
        async def suggest(
            self,
            segment,
            _session,
            field,
            start_char,
            end_char,
            _previous_context,
            include_model=True,
        ):
            return SegmentSuggestionResponse(
                segment_id=segment.id,
                revision=segment.revision,
                field=field,
                selected_text=segment.arabic_text[start_char:end_char],
                start_char=start_char,
                end_char=end_char,
                suggestions=[
                    TextSuggestion(
                        replacement="الأعمال",
                        source="local_context",
                        reason="Contextual candidate.",
                    )
                ],
            )

    monkeypatch.setattr(live_runtime, "select_engines", engines)
    monkeypatch.setattr(live_runtime, "suggestions", FakeSuggestions())
    client = TestClient(app)
    created = client.post(
        "/api/v2/sessions",
        json=session_body().model_dump(mode="json"),
    ).json()
    segment = live_runtime.store.create_segment(
        LiveSegment(
            session_id=created["id"],
            arabic_text="إنما العمال بالنيات",
            asr_provider="test",
        )
    )
    start = segment.arabic_text.index("العمال")
    response = client.post(
        f"/api/v2/segments/{segment.id}/suggestions",
        json={
            "expected_revision": 1,
            "field": "arabic",
            "start_char": start,
            "end_char": start + len("العمال"),
        },
    )
    assert response.status_code == 200
    assert response.json()["suggestions"][0]["replacement"] == "الأعمال"

    stale = client.post(
        f"/api/v2/segments/{segment.id}/suggestions",
        json={
            "expected_revision": 2,
            "field": "arabic",
            "start_char": start,
            "end_char": start + len("العمال"),
        },
    )
    assert stale.status_code == 409


def test_pipeline_publishes_ordinary_speech_and_keeps_audio_out_of_storage(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    relay = FakeRelay()
    pipeline = LivePipeline(store, broker, FakeTranslations(), relay)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def run_pipeline():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="هذا درس عن الصبر",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        for task in list(pipeline._enrichment_tasks):
            await task
        return created

    created = asyncio.run(run_pipeline())

    published = store.segment(created.id)
    assert published.published is True
    assert published.translation_provider == "fake-local"
    assert relay.events[-1]["type"] == "segment.published"
    assert not list(tmp_path.rglob("*.wav"))
    assert not list(tmp_path.rglob("*.webm"))
    assert not list(tmp_path.rglob("*.pcm"))


def test_semantic_unit_waits_and_merges_paused_arabic_before_translation(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    relay = FakeRelay()
    translated_sources = []

    class RecordingTranslations(FakeTranslations):
        async def translate_many(self, text, *args, **kwargs):
            translated_sources.append(text)
            return await super().translate_many(text, *args, **kwargs)

    pipeline = LivePipeline(
        store,
        broker,
        RecordingTranslations(),
        relay,
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        await pipeline.speech_started(session.id, 32.3)
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="مع الحديث السابع عشر أخرج الإمام",
                final=True,
                provider="test-asr",
                confidence=0.9,
                start_seconds=32.3,
                end_seconds=40.8,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        assert first.stage == "assembling"
        assert translated_sources == []
        assert relay.events == []

        # Speech resumes before the incomplete-phrase grace expires. The next
        # acoustic final must revise the same semantic caption.
        await pipeline.speech_started(session.id, 40.9)
        await pipeline.speech_ended(session.id, 47.5, "silence")
        merged = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="بن حبان رحمه الله تعالى من حديث عبد الله بن عمر",
                final=True,
                provider="test-asr",
                confidence=0.9,
                start_seconds=40.9,
                end_seconds=47.5,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        assert merged.id == first.id
        await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return first.id

    segment_id = asyncio.run(exercise())
    expected = (
        "مع الحديث السابع عشر أخرج الإمام بن حبان رحمه الله تعالى "
        "من حديث عبد الله بن عمر"
    )
    assert len(store.segments(session.id)) == 1
    assert store.segment(segment_id).arabic_text == expected
    assert translated_sources == [expected]
    assert store.segment(segment_id).published is True
    publication_events = [
        event
        for event in store.events_after(session.id, 0)
        if event.type == "segment.published"
    ]
    assert len(publication_events) == 1


def test_forced_asr_boundary_never_becomes_an_audience_caption(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    relay = FakeRelay()
    pipeline = LivePipeline(store, broker, FakeTranslations(), relay)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="قال رسول الله صلى الله عليه وسلم إنما",
                final=True,
                provider="test-asr",
                start_seconds=0,
                end_seconds=14,
                boundary_reason="forced",
            ),
            wait_for_continuation=True,
        )
        assert first.stage == "assembling"
        assert relay.events == []
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="الأعمال بالنيات",
                final=True,
                provider="test-asr",
                start_seconds=13.4,
                end_seconds=18,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        assert second.id == first.id
        await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return first.id

    segment_id = asyncio.run(exercise())
    assert len(store.segments(session.id)) == 1
    assert store.segment(segment_id).arabic_text.endswith("إنما الأعمال بالنيات")
    assert (
        len(
            [
                event
                for event in store.events_after(session.id, 0)
                if event.type == "segment.published"
            ]
        )
        == 1
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("مع الحديث السابع عشر أخرج الإمام", True),
        ("قال الإمام", True),
        ("هذا شرح الحديث السابع عشر", False),
        ("إن الصبر نور", False),
        ("انتهى الدرس.", False),
        ("وأشهد أن سيدنا ونبينا محمد", True),
        ("وأشهد أن سيدنا ونبينا محم", True),
        ("يا أيها الذين آمنوا اتقوا", True),
        ("يا أيها الناس اتقوا رب", True),
        ("الحمد لله الذي", True),
        ("وأشهد أن لا إله إ", True),
        ("يا أيها الذين آمنوا اتقوا الل", True),
        ("أما بعد فإن أصدق الحديث ك", True),
        ("كل محدثة بدعة وكل بدعة ض", True),
    ],
)
def test_arabic_semantic_tail_detection(text, expected):
    assert semantic_unit_looks_incomplete(text) is expected


def test_adaptive_semantic_boundary_defaults(tmp_path, monkeypatch):
    for name in (
        "SEMANTIC_SOFT_TOKENS",
        "SEMANTIC_MAX_TOKENS",
        "SEMANTIC_NATURAL_MIN_TOKENS",
        "SEMANTIC_REASSIGNMENT_MAX_TAIL_TOKENS",
        "SEMANTIC_REASSIGNMENT_MIN_LEFT_TOKENS",
        "SEMANTIC_AUDIO_CAPACITY_SECONDS",
        "SEMANTIC_UNIT_GRACE_SECONDS",
        "SEMANTIC_INCOMPLETE_GRACE_SECONDS",
        "SEMANTIC_EXPLICIT_GRACE_SECONDS",
        "SEMANTIC_HARD_DEADLINE_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)
    store = LiveStore(tmp_path / "semantic-defaults.sqlite3")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    assert pipeline.semantic_soft_tokens == 32
    assert pipeline.semantic_max_tokens == 52
    assert pipeline.semantic_natural_min_tokens == 16
    assert pipeline.semantic_reassignment_max_tail_tokens == 6
    assert pipeline.semantic_reassignment_min_left_tokens == 8
    assert pipeline.semantic_audio_capacity_seconds == 90.0
    assert pipeline.semantic_grace_seconds == 1.5
    assert pipeline.semantic_incomplete_grace_seconds == 3.0
    assert pipeline.semantic_explicit_grace_seconds == 0.35
    assert pipeline.semantic_hard_deadline_seconds == 15.0


def test_content_boundary_uses_arabic_syntax_and_speaker_cadence():
    cadence = typical_pause_seconds([0.55, 0.7, 0.8, 0.65])
    complete = score_boundary(
        "إن الصبر نور",
        pause_seconds=0.8,
        typical_pause=cadence,
    )
    dependent = score_boundary(
        "مع الحديث السابع عشر أخرج الإمام",
        pause_seconds=2.5,
        typical_pause=cadence,
    )

    assert complete.score >= 0.72
    assert complete.incomplete is False
    assert dependent.score < 0.72
    assert dependent.incomplete is True


def test_unstable_decoder_tail_cannot_close_mid_word():
    assert (
        AdaptiveLocalSpeechSession._stream_tail_is_unstable(
            "يَا أَيُّهَا النَّاسُ اتَّق",
            "يَا أَيُّهَا النَّاسُ",
        )
        is True
    )
    assert (
        AdaptiveLocalSpeechSession._stream_tail_is_unstable(
            "يَا أَيُّهَا النَّاسُ اتَّقُوا رَبَّكُمْ",
            "يَا أَيُّهَا النَّاسُ اتَّقُوا رَبَّكُمْ",
        )
        is False
    )
    assert AdaptiveLocalSpeechSession._unstable_tail_settle_seconds(0.3) == 0.62
    assert AdaptiveLocalSpeechSession._unstable_tail_settle_seconds(0.7) == 0.82


def test_forced_handoff_withholds_the_unresolved_edge_word():
    segment = LiveSegment(
        session_id=uuid4(),
        arabic_text="أحمده سبحانه وأست",
        asr_provider="nemotron:test",
    )
    visible, pending = LivePipeline._final_display_text(
        segment,
        EngineHypothesis(
            text=segment.arabic_text,
            stable_text=segment.arabic_text,
            final=True,
            provider="nemotron:test",
            boundary_reason="forced",
            boundary_pause_seconds=0.0,
        ),
    )

    assert visible == "أحمده سبحانه"
    assert pending is True

    visible, pending = LivePipeline._final_display_text(
        segment,
        EngineHypothesis(
            text=segment.arabic_text,
            stable_text=segment.arabic_text,
            final=True,
            provider="nemotron:test",
            boundary_reason="silence",
            boundary_pause_seconds=0.8,
        ),
    )
    assert visible == segment.arabic_text
    assert pending is False


def test_forced_handoff_cannot_publish_an_unresolved_edge_word(tmp_path):
    store = LiveStore(tmp_path / "forced-edge.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())

    async def exercise():
        segment = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="أحمده سبحانه وأست",
                stable_text="أحمده سبحانه وأست",
                final=True,
                provider="nemotron:test",
                utterance_id="forced-edge",
                boundary_reason="forced",
                boundary_pause_seconds=0.0,
            ),
            wait_for_continuation=True,
        )
        await asyncio.sleep(0)
        return segment

    segment = asyncio.run(exercise())
    assert segment.stage == "assembling"
    events = store.events_after(session.id, 0)
    final = next(event for event in events if event.type == "asr.final")
    assert final.payload["display_stable_text"] == "أحمده سبحانه"
    assert final.payload["edge_tail_pending"] is True
    assert not any(event.type == "semantic.unit_ready" for event in events)


def test_normal_pause_closes_a_complete_clause_but_not_an_attribution():
    complete = score_boundary(
        "الحمد لله نحمده ونستعينه",
        pause_seconds=0.55,
        typical_pause=0.55,
    )
    attribution = score_boundary(
        "أخرج الإمام",
        pause_seconds=1.5,
        typical_pause=0.55,
    )

    assert complete.natural is True
    assert attribution.natural is False
    assert attribution.incomplete is True


def test_stable_right_context_balances_semantic_split_and_continuation():
    complete = score_boundary(
        "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى",
        pause_seconds=1.0,
        typical_pause=0.55,
    )
    short_pause = score_boundary(
        "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى",
        pause_seconds=0.45,
        typical_pause=0.55,
    )
    incomplete = score_boundary(
        "أخرج الإمام",
        pause_seconds=1.2,
        typical_pause=0.55,
    )

    assert (
        right_context_confirms_boundary(
            "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى",
            "وأشهد أن محمدا",
            short_pause,
        )
        is True
    )
    assert (
        right_context_confirms_boundary(
            "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى",
            "بدأ الخطيب موضوعا جديدا",
            complete,
        )
        is True
    )
    assert (
        right_context_confirms_boundary(
            "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى",
            "بدأ الخطيب موضوعا جديدا",
            short_pause,
        )
        is False
    )
    assert (
        right_context_confirms_boundary(
            "نحمده ونستعينه ونستغفره ونعوذ بالله",
            "من شرور أنفسنا ومن سيئات أعمالنا",
            complete,
        )
        is False
    )
    assert (
        right_context_confirms_boundary(
            "أخرج الإمام",
            "بن حبان رحمه الله",
            incomplete,
        )
        is False
    )


@pytest.mark.parametrize(
    "text",
    [
        "نحمده ونستعينه ونستغفره",
        "نحمده ونستعينه ونستغفره ونعوذ بالله",
        "من يهده الله فلا مضل له",
    ],
)
def test_paired_khutbah_clause_is_a_delayed_not_permanent_boundary(text):
    decision = score_boundary(
        text,
        pause_seconds=0.65,
        typical_pause=0.55,
    )
    assert decision.natural is True
    assert decision.continuation_likely is True
    assert "continuation_expected" in decision.reason


def test_probable_continuing_quran_does_not_close_on_an_ordinary_pause():
    decision = score_boundary(
        "يا أيها الذين آمنوا اتقوا الله",
        pause_seconds=0.8,
        typical_pause=0.55,
        continuing_sacred_text=True,
    )
    assert decision.natural is False
    assert decision.continuation_likely is True


def test_complete_quran_ending_is_strong_boundary_evidence():
    verse = (
        "قال الله تعالى يا أيها الذين آمنوا اتقوا الله حق تقاته "
        "ولا تموتن إلا وأنتم مسلمون"
    )
    incomplete = "يا أيها الذين آمنوا اتقوا الله حق"

    assert references.has_complete_quran_ending(verse) is True
    assert references.has_complete_quran_ending(incomplete) is False
    assert references.has_likely_quran_continuation(incomplete) is True
    assert references.has_likely_quran_continuation(verse) is False
    decision = score_boundary(
        verse,
        pause_seconds=0.2,
        typical_pause=0.55,
        completed_sacred_text=True,
    )
    assert decision.natural is True
    assert "completed_quran_verse" in decision.reason
    assert references.has_likely_quran_continuation("وبث منهما رجالا كثيرا") is True


def test_completed_quran_prefix_is_split_from_following_speech():
    verse = (
        "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ "
        "جَاعِلِ الْمَلَائِكَةِ رُسُلًا أُولِي أَجْنِحَةٍ "
        "مَثْنَى وَثُلَاثَ وَرُبَاعَ يَزِيدُ فِي الْخَلْقِ "
        "مَا يَشَاءُ إِنَّ اللَّهَ عَلَى كُلِّ شَيْءٍ قَدِيرٌ"
    )

    split = references.completed_quran_prefix_split(f"{verse} مَا يَفْتَحِ")

    assert split is not None
    prefix, suffix, reference = split
    assert prefix == verse
    assert suffix == "مَا يَفْتَحِ"
    assert reference == "35:1"


def test_semantic_flush_carries_words_after_completed_ayah_forward(tmp_path):
    store = LiveStore(tmp_path / "quran-boundary.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    verse = (
        "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ "
        "جَاعِلِ الْمَلَائِكَةِ رُسُلًا أُولِي أَجْنِحَةٍ "
        "مَثْنَى وَثُلَاثَ وَرُبَاعَ يَزِيدُ فِي الْخَلْقِ "
        "مَا يَشَاءُ إِنَّ اللَّهَ عَلَى كُلِّ شَيْءٍ قَدِيرٌ"
    )

    words = f"{verse} مَا يَفْتَحِ الله".split()
    starts = [index * 0.38 for index in range(len(words))]
    tokens = [
        StableAsrToken(
            text=word,
            start_seconds=start,
            end_seconds=start + 0.28,
            posterior=0.9,
        )
        for word, start in zip(words, starts, strict=True)
    ]
    verse_count = len(verse.split())

    async def exercise():
        await pipeline.pause_candidate(
            session.id,
            tokens[verse_count - 1].end_seconds,
            tokens[verse_count].start_seconds,
        )
        completed = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(words),
                stable_text=" ".join(words),
                stable_tokens=tokens,
                final=True,
                provider="nemotron:test",
                start_seconds=0.0,
                end_seconds=tokens[-1].end_seconds,
                boundary_reason="forced",
            ),
            wait_for_continuation=True,
        )
        continuation = store.live_draft(session.id)
        assert continuation is not None
        assert pipeline._semantic_pending[session.id] == continuation.id
        for task in list(pipeline._enrichment_tasks):
            await task
        return store.segment(completed.id), continuation

    completed, continuation = asyncio.run(exercise())

    assert completed.arabic_text == verse
    assert completed.boundary_reason == "completed_quran_verse:35:1"
    assert continuation.finalized_text == "مَا يَفْتَحِ الله"
    events = store.events_after(session.id, 0)
    ready_index = next(
        index
        for index, event in enumerate(events)
        if event.type == "semantic.unit_ready"
    )
    continuation_index = next(
        index
        for index, event in enumerate(events)
        if event.type == "asr.final"
        and event.payload.get("live_draft", {}).get("finalized_text") == "مَا يَفْتَحِ الله"
    )
    assert ready_index < continuation_index


def test_complete_acoustic_fragment_waits_when_speech_resumes(tmp_path, monkeypatch):
    store = LiveStore(tmp_path / "semantic-resume.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="إن الصبر نور",
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=2,
                boundary_reason="silence",
                boundary_pause_seconds=1.2,
            ),
            wait_for_continuation=True,
        )
        assert first.stage == "assembling"
        # Three ordinary words stay provisional even after a long breath; the
        # following stable context decides whether they are a complete unit.
        assert session.id not in pipeline._semantic_settle_tasks

        await pipeline.speech_ended(session.id, 2.0, "silence")
        await pipeline.speech_started(session.id, 2.2)
        await asyncio.sleep(0)
        assert session.id not in pipeline._semantic_settle_tasks

        merged = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="ويهدي المؤمن إلى الثبات في الشدائد",
                final=True,
                provider="nemotron:test",
                start_seconds=2.2,
                end_seconds=7,
                boundary_reason="silence",
                boundary_pause_seconds=1.1,
            ),
            wait_for_continuation=True,
        )
        assert merged.id == first.id
        await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return first.id

    segment_id = asyncio.run(exercise())
    assert len(store.segments(session.id)) == 1
    assert store.segment(segment_id).arabic_text == (
        "إن الصبر نور ويهدي المؤمن إلى الثبات في الشدائد"
    )


def test_semantic_hard_deadline_never_publishes_a_dependent_tail(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "semantic-hard-deadline.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    pipeline.semantic_hard_deadline_seconds = 0.03
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        segment = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="مع الحديث السابع عشر أخرج الإمام",
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=2,
                boundary_reason="silence",
                boundary_pause_seconds=1.5,
            ),
            wait_for_continuation=True,
        )
        assert segment.stage == "assembling"
        await pipeline.speech_started(session.id, 2.1)
        assert session.id not in pipeline._semantic_settle_tasks
        assert session.id in pipeline._semantic_hard_deadline_tasks
        await asyncio.sleep(0.08)
        waiting = store.segment(segment.id)
        assert waiting.stage == "assembling"
        assert pipeline._semantic_pending[session.id] == segment.id

        continued = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="بن حبان رحمه الله تعالى",
                final=True,
                provider="nemotron:test",
                start_seconds=2.1,
                end_seconds=4.0,
                boundary_reason="silence",
                boundary_pause_seconds=1.0,
            ),
            wait_for_continuation=True,
        )
        assert continued.id == segment.id
        await pipeline.flush_semantic_unit(session.id)
        if pipeline._enrichment_tasks:
            await asyncio.gather(*list(pipeline._enrichment_tasks))
        return store.segment(segment.id)

    completed = asyncio.run(exercise())
    assert completed.stage != "assembling"
    assert session.id not in pipeline._semantic_pending
    assert completed.arabic_text == (
        "مع الحديث السابع عشر أخرج الإمام بن حبان رحمه الله تعالى"
    )
    # Continued speech at the watchdog time is normal operation. It waits for
    # that acoustic final without showing a misleading degraded/recovered
    # incident to the operator.
    assert not any(
        event.type == "pipeline.degraded"
        and event.payload.get("component") == "semantic_assembly"
        for event in store.events_after(session.id, 0)
    )


def test_atomic_acoustic_final_cannot_skip_a_safe_pause_horizon(tmp_path):
    store = LiveStore(tmp_path / "atomic-final-horizon.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    left = (
        "الحمد لله نحمده ونستعينه ونستغفره ونتوب إليه "
        "ونثني عليه الخير كله ونشكره"
    )
    right = (
        "ثم نوصيكم عباد الله بتقوى الله في السر والعلن "
        "والعمل بطاعته واجتناب معصيته"
    )

    async def exercise():
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text=left,
                stable_tokens=timed_tokens(left, start=0.0, step=0.3),
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=4,
                boundary_reason="silence",
                boundary_pause_seconds=1.0,
                utterance_id="first",
            ),
            wait_for_continuation=True,
        )
        await pipeline.pause_candidate(session.id, 4.0, 5.0)
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text=right,
                stable_tokens=timed_tokens(right, start=5.0, step=0.3),
                final=True,
                provider="nemotron:test",
                start_seconds=5,
                end_seconds=9,
                boundary_reason="silence",
                boundary_pause_seconds=0.7,
                utterance_id="second",
            ),
            wait_for_continuation=True,
        )
        if pipeline._enrichment_tasks:
            await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert [segment.arabic_text for segment in segments] == [left]
    assert store.live_draft(session.id).finalized_text == right


def test_cohere_verification_trims_only_previous_caption_preroll():
    previous = "وبادروا الأعمال الصالحة"
    current = "أن تشغلوه قم له وكثرت الصدقة"
    cohere = (
        "وأعمل الصالحة قبل أن تشغلوا وصلوا الذي بينكم وبين ربكم "
        "بكثرة ذكركم له وكثرة الصدقة"
    )
    assert trim_previous_verification_overlap(previous, cohere, current).startswith(
        "قبل أن تشغلوا وصلوا"
    )
    genuinely_repeated = "الحمد لله رب العالمين ونحمده مرة أخرى"
    assert trim_previous_verification_overlap(
        "نختم كلامنا بالحمد لله رب العالمين",
        genuinely_repeated,
        genuinely_repeated,
    ) == genuinely_repeated
    noisy_overlap = trim_previous_verification_overlap(
        "ألا أيها الناس توبوا وبادروا الأعمال الصالحة",
        (
            "وأعلم العالى الصالحة قبل أن تشغلوا وصلوا الذي بينكم "
            "وبين ربكم"
        ),
        "أن تشغلوه وصلوا وكثرة الصدقة",
    )
    assert noisy_overlap.startswith("قبل أن تشغلوا وصلوا")


def test_quran_continuation_is_not_finalized_at_jail(tmp_path):
    store = LiveStore(tmp_path / "quran-continuation-watchdog.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    pipeline.semantic_hard_deadline_seconds = 0.03
    opening = "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَأوَاتِ وَالْأَرْضِ جَاعِل"

    async def exercise():
        segment = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=opening,
                final=True,
                provider="nemotron:test",
                boundary_reason="silence",
                boundary_pause_seconds=0.6,
            ),
            wait_for_continuation=True,
        )
        await asyncio.sleep(0.08)
        return store.segment(segment.id)

    waiting = asyncio.run(exercise())

    assert waiting.stage == "assembling"
    assert waiting.arabic_text == opening
    assert pipeline._semantic_pending[session.id] == waiting.id
    assert not any(
        event.type in {"translation.started", "segment.published"}
        for event in store.events_after(session.id, 0)
    )


def test_semantic_hard_deadline_waits_for_active_acoustic_final(tmp_path):
    store = LiveStore(tmp_path / "semantic-active-acoustic.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    pipeline.semantic_hard_deadline_seconds = 0.03

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="الحمد لله فاطر السماوات والأرض",
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=4,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        await pipeline.speech_ended(session.id, 4, "silence")
        await pipeline.speech_started(session.id, 4.1)
        await asyncio.sleep(0.08)
        assert store.segment(first.id).stage == "assembling"

        await pipeline.speech_ended(session.id, 7, "silence")
        joined = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="وجاعل الملائكة رسلا أولي أجنحة",
                final=True,
                provider="nemotron:test",
                start_seconds=4.1,
                end_seconds=7,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        assert joined.id == first.id
        await pipeline.flush_semantic_unit(session.id)
        return store.segment(first.id)

    completed = asyncio.run(exercise())

    assert completed.arabic_text.endswith("الملائكة رسلا أولي أجنحة")
    assert completed.stage != "assembling"


def test_atomic_right_context_confirms_an_explicit_discourse_boundary(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "semantic-fast-resume.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    first_text = "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى " "وهو بكل شيء عليم"
    second_text = "وأشهد أن محمدا عبده ورسوله خير الورى"

    async def exercise():
        # The next breath has already begun by the time the native final is
        # returned. Keep the candidate pending until the following words show
        # whether they continue it or begin an explicit new discourse unit.
        await pipeline.speech_started(session.id, 0.0)
        await pipeline.speech_ended(session.id, 4.0, "silence")
        await pipeline.speech_started(session.id, 4.45)
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=first_text,
                stable_text=first_text,
                stable_tokens=timed_tokens(first_text, step=0.3),
                final=True,
                provider="nemotron:test",
                start_seconds=0.0,
                end_seconds=4.0,
                boundary_reason="silence",
                boundary_pause_seconds=0.45,
            ),
            wait_for_continuation=True,
        )
        assert first.stage == "assembling"
        assert session.id in pipeline._semantic_pending

        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=second_text,
                stable_text=second_text,
                stable_tokens=timed_tokens(second_text, start=4.45, step=0.35),
                final=True,
                provider="nemotron:test",
                start_seconds=4.45,
                end_seconds=8.0,
                boundary_reason="silence",
                boundary_pause_seconds=0.45,
            ),
            wait_for_continuation=True,
        )
        # A native final delivered seven right-side words without an earlier
        # partial. The explicit ``وأشهد`` discourse boundary must still be
        # observed once; otherwise every atomic update larger than six words
        # can skip its confirmation horizon and grow an unbounded draft.
        assert second.id == first.id
        draft = store.live_draft(session.id)
        assert draft is not None and draft.id != first.id
        assert draft.finalized_text == second_text
        assert [item.arabic_text for item in store.segments(session.id)] == [
            first_text
        ]
        await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert [segment.arabic_text for segment in segments] == [
        first_text,
        second_text,
    ]


@pytest.mark.parametrize(
    ("first_text", "second_text", "expected_text"),
    [
        (
            "نحمده ونستعينه ونستغفره ونعوذ بالله",
            "من شرور أنفسنا ومن سيئات أعمالنا",
            ("نحمده ونستعينه ونستغفره ونعوذ بالله " "من شرور أنفسنا ومن سيئات أعمالنا"),
        ),
        (
            "مَنْ يَهْدِهِ اللَّهُ فَلَا مُضِلَّ لَهُ",
            "وَمَنْ يُضْلِلْ فَلَا هَادِيَ لَهُ",
            ("مَنْ يَهْدِهِ اللَّهُ فَلَا مُضِلَّ لَهُ " "وَمَنْ يُضْلِلْ فَلَا هَادِيَ لَهُ"),
        ),
    ],
)
def test_brief_pause_keeps_paired_arabic_clauses_in_one_semantic_unit(
    tmp_path,
    monkeypatch,
    first_text,
    second_text,
    expected_text,
):
    store = LiveStore(tmp_path / "semantic-paired-clauses.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=first_text,
                final=True,
                provider="nemotron:test",
                start_seconds=0.0,
                end_seconds=3.0,
                boundary_reason="silence",
                boundary_pause_seconds=0.6,
            ),
            wait_for_continuation=True,
        )
        assert first.stage == "assembling"
        # The old 450 ms settle would publish here. A normal short breath must
        # still leave the paired continuation a chance to arrive.
        await asyncio.sleep(0.75)
        assert store.segment(first.id).stage == "assembling"

        await pipeline.speech_ended(session.id, 3.0, "silence")
        await pipeline.speech_started(session.id, 3.7)
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=second_text,
                final=True,
                provider="nemotron:test",
                start_seconds=3.7,
                end_seconds=6.7,
                boundary_reason="silence",
                boundary_pause_seconds=0.6,
            ),
            wait_for_continuation=True,
        )
        assert second.id == first.id
        if second.stage == "assembling":
            await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return first.id

    segment_id = asyncio.run(exercise())
    assert len(store.segments(session.id)) == 1
    assert store.segment(segment_id).arabic_text == expected_text


def test_new_arabic_discourse_confirms_the_previous_thought(tmp_path, monkeypatch):
    store = LiveStore(tmp_path / "semantic-discourse.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    first_text = "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى " "وهو بكل شيء عليم"
    second_text = "وأشهد أن محمدا عبده ورسوله خير الورى"

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=first_text,
                stable_text=first_text,
                stable_tokens=timed_tokens(first_text, step=0.3),
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=4,
                boundary_reason="silence",
                boundary_pause_seconds=0.8,
            ),
            wait_for_continuation=True,
        )
        await pipeline.speech_ended(session.id, 4.0, "silence")
        await pipeline.speech_started(session.id, 4.2)
        await pipeline.partial(
            session.id,
            EngineHypothesis(
                text="وأشهد أن محمدا عبده",
                stable_text="وأشهد أن محمدا عبده",
                stable_tokens=timed_tokens(
                    "وأشهد أن محمدا عبده",
                    start=4.2,
                    step=0.35,
                ),
                final=False,
                provider="nemotron:test",
                utterance_id="next-discourse",
                start_seconds=4.2,
                end_seconds=5.5,
            ),
        )
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=second_text,
                stable_text=second_text,
                stable_tokens=timed_tokens(second_text, start=4.2, step=0.35),
                final=True,
                provider="nemotron:test",
                utterance_id="next-discourse",
                start_seconds=4.2,
                end_seconds=8,
                boundary_reason="silence",
                boundary_pause_seconds=0.8,
            ),
            wait_for_continuation=True,
        )
        assert second.id != first.id
        draft = store.live_draft(session.id)
        assert draft is not None and draft.id != first.id
        await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert len(segments) == 2
    assert segments[0].arabic_text == first_text
    assert segments[1].arabic_text.startswith("وأشهد أن محمدا")


def test_stable_partial_confirms_previous_thought_before_next_acoustic_final(
    tmp_path,
):
    store = LiveStore(tmp_path / "semantic-partial-lookahead.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    pipeline.semantic_grace_seconds = 5.0

    first_text = "يعلم السر وأخفى وله الأسماء الحسنى وصفات العلى " "وهو بكل شيء عليم"
    partial_text = "وأشهد أن محمدا عبده"

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=first_text,
                stable_text=first_text,
                stable_tokens=timed_tokens(first_text, step=0.3),
                final=True,
                provider="nemotron:test",
                utterance_id="first",
                start_seconds=0,
                end_seconds=4,
                boundary_reason="silence",
                boundary_pause_seconds=0.45,
            ),
            wait_for_continuation=True,
        )
        await pipeline.speech_ended(session.id, 4.0, "silence")
        await pipeline.speech_started(session.id, 4.45)
        await pipeline.partial(
            session.id,
            EngineHypothesis(
                text=partial_text,
                stable_text="وأشهد أن محمدا",
                stable_tokens=timed_tokens(
                    "وأشهد أن محمدا",
                    start=4.45,
                    step=0.35,
                ),
                final=False,
                provider="nemotron:test",
                utterance_id="second",
                start_seconds=4.45,
                end_seconds=5.4,
            ),
        )
        assert store.segment(first.id).stage != "assembling"
        assert session.id in pipeline._semantic_pending
        live = store.live_draft(session.id)
        assert live is not None and live.id != first.id

        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="وأشهد أن محمدا عبده ورسوله",
                stable_text="وأشهد أن محمدا عبده ورسوله",
                stable_tokens=timed_tokens(
                    "وأشهد أن محمدا عبده ورسوله",
                    start=4.45,
                    step=0.35,
                ),
                final=True,
                provider="nemotron:test",
                utterance_id="second",
                start_seconds=4.45,
                end_seconds=7,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        assert second.id != first.id
        await pipeline.flush_semantic_unit(session.id)
        if pipeline._enrichment_tasks:
            await asyncio.gather(*list(pipeline._enrichment_tasks))
        return first, second

    first, second = asyncio.run(exercise())

    assert store.segment(first.id).arabic_text == first_text
    assert store.segment(second.id).arabic_text.startswith("وأشهد أن محمدا")


def test_clearing_a_live_draft_clears_dynamic_boundary_state(tmp_path):
    store = LiveStore(tmp_path / "discard-assembling.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    async def exercise():
        segment = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="مع الحديث أخرج الإمام",
                final=True,
                provider="nemotron:test",
                boundary_reason="silence",
                boundary_pause_seconds=1.4,
            ),
            wait_for_continuation=True,
        )
        assert segment.stage == "assembling"
        draft = store.live_draft(session.id)
        assert draft is not None and draft.id == segment.id
        store.delete_live_draft(session.id)
        pipeline.clear_session_transient(session.id)

    asyncio.run(exercise())
    assert session.id not in pipeline._semantic_pending
    assert session.id not in pipeline._semantic_candidates
    assert store.segments(session.id) == []


def test_session_end_preserves_an_incomplete_live_draft_as_a_held_caption(tmp_path):
    store = LiveStore(tmp_path / "incomplete-draft-end.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    async def exercise():
        provisional = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="أخرج الإمام",
                stable_text="أخرج الإمام",
                stable_tokens=timed_tokens("أخرج الإمام"),
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=1,
                boundary_reason="close",
            ),
            wait_for_continuation=True,
        )
        assert provisional.stage == "assembling"
        assert store.segments(session.id) == []
        completed = await pipeline.flush_semantic_unit(session.id)
        assert completed is not None
        return completed

    completed = asyncio.run(exercise())
    assert completed.stage == "review_required"
    assert completed.bundle_status == "held"
    assert completed.arabic_text == "أخرج الإمام"
    assert "incomplete_session_end" in completed.review_reasons
    assert completed.semantic_sequence == 1
    assert store.live_draft(session.id) is None


def test_verified_mode_runs_cohere_once_and_silently_confirms_identical_text(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "verified.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    broker = LiveEventBroker(store)

    class Finalizer:
        def __init__(self):
            self.calls = 0

        async def status(self):
            return {"available": True}

        async def transcribe(self, pcm, locale, prompt):
            self.calls += 1
            assert pcm
            return EngineHypothesis(
                text="إن الصبر نور",
                final=True,
                provider="cohere:test",
            )

    finalizer = Finalizer()
    pipeline = LivePipeline(
        store,
        broker,
        FakeTranslations(),
        FakeRelay(),
        adaptive_finalizer=finalizer,
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        hypothesis = EngineHypothesis(
            text="إن الصبر نور",
            final=True,
            provider="nemotron:test",
            utterance_id="verified-1",
            boundary_reason="silence",
            boundary_pause_seconds=0.8,
        )
        await pipeline.retain_final_audio(session.id, hypothesis, b"\0\0" * 1600)
        segment = await pipeline.final(
            session.id,
            hypothesis,
            wait_for_continuation=True,
        )
        if segment.stage == "assembling":
            await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    segment = store.segments(session.id)[0]
    assert finalizer.calls == 1
    assert segment.verification_status == "confirmed"
    assert segment.asr_candidates == []
    assert "asr_engine_disagreement" not in segment.review_reasons
    events = store.events_after(session.id, 0)
    assert (
        len([event for event in events if event.type == "asr.verification_ready"]) == 1
    )
    event_types = [event.type for event in events]
    assert event_types.index("asr.verification_ready") < event_types.index(
        "translation.started"
    )


def test_verified_quran_unit_drops_carried_boundary_audio_suffix(tmp_path):
    store = LiveStore(tmp_path / "verified-quran.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    verse = (
        "الْحَمْدُ لِلَّهِ فَاطِرِ السَّمَاوَاتِ وَالْأَرْضِ "
        "جَاعِلِ الْمَلَائِكَةِ رُسُلًا أُولِي أَجْنِحَةٍ "
        "مَثْنَى وَثُلَاثَ وَرُبَاعَ يَزِيدُ فِي الْخَلْقِ "
        "مَا يَشَاءُ إِنَّ اللَّهَ عَلَى كُلِّ شَيْءٍ قَدِيرٌ"
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=verse,
            asr_provider="nemotron:test",
            stage="final",
            boundary_reason="completed_quran_verse:35:1",
        )
    )

    class OverlappingFinalizer:
        async def status(self):
            return {"available": True}

        async def transcribe(self, *_args):
            return EngineHypothesis(
                text=f"{verse} مَا يَفْتَحِ",
                final=True,
                provider="cohere:test",
            )

    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
        adaptive_finalizer=OverlappingFinalizer(),
    )
    pipeline._semantic_audio[segment.id] = bytearray(b"\x01\x02" * 800)

    verified, changed = asyncio.run(pipeline._maybe_adaptive_refine(segment))

    assert changed is False
    assert verified.arabic_text == verse
    assert verified.verification_status == "confirmed"


def test_automatic_publication_waits_for_slow_earlier_segment(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    relay = FakeRelay()

    class ReorderedTranslations(FakeTranslations):
        async def translate_many(self, text, *args, **kwargs):
            if "الأول" in text:
                await asyncio.sleep(0.05)
            return await super().translate_many(text, *args, **kwargs)

    pipeline = LivePipeline(store, broker, ReorderedTranslations(), relay)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def run_pipeline():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الأول",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الثاني",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return first, second

    first, second = asyncio.run(run_pipeline())
    publication_events = [
        event
        for event in store.events_after(session.id, 0)
        if event.type == "segment.published"
    ]
    assert [event.segment_id for event in publication_events] == [
        first.id,
        second.id,
    ]
    assert store.segment(first.id).published is True
    assert store.segment(second.id).published is True


def test_auto_publish_grace_period_can_be_held_for_review(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(
        store,
        broker,
        FakeTranslations(),
        FakeRelay(),
    )
    store.set_auto_publish_delay(session.id, 0.5)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="هذا مقطع يحتاج وقتا للمراجعة",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        pending = store.segment(created.id)
        assert pending.stage == "auto_pending"
        assert pending.auto_publish_at is not None
        assert pending.published is False

        held = await pipeline.hold_auto_publish(
            pending.id,
            pending.revision,
        )
        assert held.stage == "review_required"
        assert held.auto_publish_at is None
        assert held.review_reasons == ["moderator_hold"]
        await asyncio.sleep(0.6)
        return held.id

    segment_id = asyncio.run(exercise())
    assert store.segment(segment_id).published is False
    assert not [
        event
        for event in store.events_after(session.id, 0)
        if event.type == "segment.published"
    ]


def test_direct_edit_temporarily_pauses_then_resumes_auto_publication(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    store.set_auto_publish_delay(session.id, 0.05)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="هذا نص قابل للتصحيح",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        pending = store.segment(created.id)
        paused = await pipeline.pause_auto_publish_for_editing(
            pending.id,
            pending.revision,
        )
        assert paused.stage == "review_required"
        assert paused.review_reasons == ["moderator_editing"]

        revised = await pipeline.revise(
            paused.id,
            None,
            None,
            {"en": "A corrected translation."},
            paused.revision,
        )
        assert revised.stage == "auto_pending"
        assert revised.bundle_status == "review_window"
        assert revised.review_reasons == []
        assert revised.auto_publish_at is not None
        await asyncio.sleep(0.08)
        return store.segment(revised.id)

    published = asyncio.run(exercise())
    assert published.published is True


def test_explicit_hold_survives_a_direct_edit(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله",
            asr_provider="test",
            stage="auto_pending",
            bundle_status="review_window",
            translations={"en": "Praise belongs to Allah."},
            auto_publish_at=datetime.now(timezone.utc) + timedelta(seconds=30),
        )
    )

    async def exercise():
        held = await pipeline.hold_auto_publish(segment.id, segment.revision)
        return await pipeline.revise(
            held.id,
            None,
            None,
            {"en": "All praise belongs to Allah."},
            held.revision,
        )

    revised = asyncio.run(exercise())
    assert revised.stage == "review_required"
    assert revised.bundle_status == "held"
    assert revised.review_reasons == ["moderator_hold"]
    assert revised.auto_publish_at is None


def test_reviewer_can_search_a_selected_span_in_one_sacred_corpus(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    selected = "الحمد لله رب العالمين"
    arabic = f"قال تعالى {selected} ثم واصل الشرح"
    start = arabic.index(selected)
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=arabic,
            asr_provider="test",
            stage="auto_pending",
            bundle_status="review_window",
            translations={"en": "The speaker continued."},
            auto_publish_at=datetime.now(timezone.utc) + timedelta(seconds=30),
        )
    )
    requested_kinds = []

    def find_selected(text, _confidence, explicit_kind):
        requested_kinds.append(explicit_kind)
        return [
            ReferenceMatch(
                kind="quran",
                title="Al-Fatihah",
                reference="1:2",
                confidence=0.99,
                excerpt=selected,
                status="verified",
                source_name="Tanzil",
                canonical_arabic_text=selected,
                detected_text=text,
                start_char=0,
                end_char=len(text),
                translations={"en": "All praise belongs to Allah."},
            )
        ]

    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        find_selected,
    )

    updated, matches = asyncio.run(
        pipeline.search_reference_span(
            segment.id,
            segment.revision,
            "quran",
            start,
            start + len(selected),
        )
    )

    assert requested_kinds == ["quran"]
    assert matches[0].reference == "1:2"
    assert matches[0].start_char == start
    assert matches[0].end_char == start + len(selected)
    assert any(run.kind == "quran" for run in updated.text_runs)
    assert updated.stage == "auto_pending"
    assert updated.auto_publish_at == segment.auto_publish_at


def test_exact_long_quran_excerpt_is_found_and_marked_without_inserting_full_ayah(
    tmp_path,
):
    selected = "وجعل لكم من أزواجكم بنين وحفدة"
    detected = [
        item
        for item in references.detect_local(selected, 0.9, "quran")
        if item.kind == "quran"
    ]

    assert detected
    assert detected[0].reference == "16:72"
    assert detected[0].detected_text == selected

    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=selected,
            asr_provider="test",
            stage="auto_pending",
            bundle_status="review_window",
            translations={"en": "A local translation."},
            auto_publish_at=datetime.now(timezone.utc) + timedelta(seconds=30),
        )
    )

    updated, matches = asyncio.run(
        pipeline.search_reference_span(
            segment.id,
            segment.revision,
            "quran",
            0,
            len(selected),
        )
    )

    assert matches[0].reference == "16:72"
    assert matches[0].display_verified is True
    assert matches[0].accepted is False
    assert matches[0].detected_text == selected
    assert updated.arabic_text == selected
    assert [(run.kind, run.text) for run in updated.text_runs] == [("quran", selected)]


@pytest.mark.parametrize(
    ("spoken", "reference"),
    [
        ("وجعل لكم من أزواجكم بنين وحفدة", "16:72"),
        ("إنا نبشرك بغلام اسمه يحيى", "19:7"),
        ("وأسبغ عليكم نعمه ظاهرة وباطنة", "31:20"),
    ],
)
def test_fast_quran_index_recovers_verified_exact_and_approximate_passages(
    spoken,
    reference,
):
    matches = references.detect_quran_fast(spoken, 0.94)

    assert matches
    assert matches[0].reference == reference
    assert matches[0].start_char == 0
    assert matches[0].end_char == len(spoken)
    assert matches[0].translations.get("en")
    assert matches[0].translations.get("de")


def test_fast_quran_index_verifies_long_uthmani_excerpt_with_punctuation():
    spoken = (
        "الحمد لله فاطر السماوات والأرض، جاعِل الملائكة رُسُلًا أولي "
        "أجنحةٍ مثنَى وثُلاثَ ورُباع، يزيدُ في الخلقِ ما يَدعُون"
    )

    matches = references.detect_quran_fast(spoken, 0.8)

    assert matches
    assert matches[0].reference == "35:1"
    assert matches[0].status == "verified"
    assert matches[0].confidence >= 0.96
    assert "رُسُلًا أولي أجنحةٍ" in (matches[0].detected_text or "")


def test_auto_publish_grace_period_expires_in_speech_order(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    store.set_auto_publish_delay(session.id, 0.5)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الأول",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الثاني",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        assert store.segment(first.id).stage == "auto_pending"
        assert store.segment(second.id).stage == "auto_pending"
        await asyncio.wait_for(asyncio.gather(*pipeline._auto_publish_tasks.values()), 3)
        return first, second

    first, second = asyncio.run(exercise())
    publication_events = [
        event
        for event in store.events_after(session.id, 0)
        if event.type == "segment.published"
    ]
    assert [event.segment_id for event in publication_events] == [
        first.id,
        second.id,
    ]


def test_persisted_auto_publish_timer_resumes_after_restart(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            stage="auto_pending",
            arabic_text="مقطع جاهز",
            translation="A ready caption.",
            translations={"en": "A ready caption."},
            asr_provider="test-asr",
            auto_publish_at=(datetime.now(timezone.utc) - timedelta(seconds=1)),
        )
    )
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    async def exercise():
        await pipeline.resume_auto_publish(session.id)
        await asyncio.sleep(0.01)

    asyncio.run(exercise())
    assert store.segment(segment.id).published is True


def test_review_blocker_holds_later_caption_until_published(
    tmp_path,
    monkeypatch,
):
    # Low confidence stands in for a reason that still holds a caption (a
    # moderator's hold): these tests are about the hold queue itself.
    monkeypatch.setattr("app.live_service.HOLD_REASONS", HOLD_REASONS | {"low_asr_confidence"})
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    relay = FakeRelay()
    pipeline = LivePipeline(store, broker, FakeTranslations(), relay)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def run_pipeline():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الأول يحتاج مراجعة",
                final=True,
                provider="test-asr",
                confidence=0.5,
            ),
        )
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الثاني جاهز",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        assert store.segment(first.id).stage == "review_required"
        assert store.segment(second.id).stage == "queued"
        assert store.segment(second.id).published is False
        with pytest.raises(
            RuntimeError,
            match="earlier caption",
        ):
            await pipeline.publish_segment(
                second.id,
                store.segment(second.id).revision,
            )
        await pipeline.publish_segment(
            first.id,
            store.segment(first.id).revision,
        )
        return first, second

    first, second = asyncio.run(run_pipeline())
    assert store.segment(first.id).published is True
    assert store.segment(second.id).published is True
    publication_events = [
        event
        for event in store.events_after(session.id, 0)
        if event.type == "segment.published"
    ]
    assert [event.segment_id for event in publication_events] == [
        first.id,
        second.id,
    ]


def test_discarding_review_blocker_deletes_it_and_releases_next_caption(
    tmp_path,
    monkeypatch,
):
    # Low confidence stands in for a reason that still holds a caption (a
    # moderator's hold): these tests are about the hold queue itself.
    monkeypatch.setattr("app.live_service.HOLD_REASONS", HOLD_REASONS | {"low_asr_confidence"})
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    relay = FakeRelay()
    pipeline = LivePipeline(store, broker, FakeTranslations(), relay)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="نص خاطئ يجب تجاهله",
                final=True,
                provider="test-asr",
                confidence=0.5,
            ),
        )
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="النص التالي الصحيح",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        assert store.segment(first.id).stage == "review_required"
        assert store.segment(second.id).stage == "queued"
        await pipeline.discard_segment(
            first.id,
            store.segment(first.id).revision,
        )
        return first, second

    first, second = asyncio.run(exercise())
    with pytest.raises(KeyError):
        store.segment(first.id)
    assert store.segment(second.id).published is True
    assert not [
        event
        for event in store.events_after(session.id, 0)
        if event.segment_id == first.id
    ]
    discarded = [
        event
        for event in store.events_after(
            session.id,
            0,
            audience_only=True,
        )
        if event.type == "segments.discarded"
    ]
    assert discarded[-1].payload["segment_ids"] == [str(first.id)]


def test_pipeline_translates_and_persists_english_and_german_together(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def run_pipeline():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="هذا درس عن الصبر",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        for task in list(pipeline._enrichment_tasks):
            await task
        return store.segment(created.id)

    result = asyncio.run(run_pipeline())
    assert result.published is True
    assert result.translations == {
        "en": "EN: هذا درس عن الصبر",
        "de": "DE: هذا درس عن الصبر",
    }
    assert result.translation == result.translations["en"]
    restarted = LiveStore(store.path)
    assert restarted.session(session.id).target_locales == ["en", "de"]
    assert restarted.segment(result.id).translations == result.translations


def test_failed_translation_can_retry_only_missing_locale_and_preserve_order(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"], review_policy="review_all")
    broker = LiveEventBroker(store)
    relay = FakeRelay()

    class PartialThenRecoveredTranslations:
        def __init__(self):
            self.requested = []

        async def translate_many(
            self,
            text,
            requested_session,
            previous_context=None,
            sacred_replacements=None,
            usage_text=None,
        ):
            self.requested.append(list(requested_session.target_locales))
            if requested_session.target_locales == ["en", "de"]:
                return TranslationBatchResult(
                    translations={"en": f"EN: {text}"},
                    providers={"en": "fake-en"},
                    latencies_ms={"en": 10},
                    errors={"de": "local:TimeoutError"},
                )
            return TranslationBatchResult(
                translations={"de": f"DE: {text}"},
                providers={"de": "fake-de"},
                latencies_ms={"de": 12},
                errors={},
            )

    translations = PartialThenRecoveredTranslations()
    pipeline = LivePipeline(store, broker, translations, relay)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def run_pipeline():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="إن الصبر نور",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        failed = store.segment(created.id)
        assert failed.stage == "review_required"
        assert failed.translations == {"en": "EN: إن الصبر نور"}
        assert "translation_de_unavailable" in failed.review_reasons

        retrying = await pipeline.retry_translations(
            failed.id,
            failed.revision,
        )
        assert retrying.stage == "translating"
        assert retrying.translations == failed.translations
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return store.segment(created.id)

    recovered = asyncio.run(run_pipeline())

    assert translations.requested == [["en", "de"], ["de"]]
    assert recovered.translations == {
        "en": "EN: إن الصبر نور",
        "de": "DE: إن الصبر نور",
    }
    assert recovered.translation_providers == {
        "en": "fake-en",
        "de": "fake-de",
    }
    assert recovered.published is False
    assert recovered.bundle_status == "held"
    assert "moderator_hold" in recovered.review_reasons
    event_types = [event.type for event in store.events_after(session.id, 0)]
    assert "translation.failed" in event_types
    assert "translation.retrying" in event_types
    assert event_types[-1] == "segment.review_required"


@pytest.mark.parametrize(
    ("arabic", "canonical_provider"),
    [
        ("إِنَّ مَعَ الْعُسْرِ يُسْرًا", "canonical:quranenc"),
        (
            "قال الله تعالى إِنَّ مَعَ الْعُسْرِ يُسْرًا وهذا يعلمنا الصبر",
            None,
        ),
        (
            "قال النبي صلى الله عليه وسلم إنما الأعمال بالنيات",
            None,
        ),
    ],
)
def test_v2_sacred_text_publication_policy(
    tmp_path,
    arabic,
    canonical_provider,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    async def run_pipeline():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=arabic,
                final=True,
                provider="test-asr",
                confidence=0.95,
            ),
        )
        for task in list(pipeline._enrichment_tasks):
            await task
        return store.segment(created.id)

    result = asyncio.run(run_pipeline())
    assert result.published is True
    assert result.review_reasons == []
    if canonical_provider:
        assert result.translation_provider == canonical_provider
    assert all(
        reference.decision != "ambiguous" or not reference.accepted
        for reference in result.references
    )


def test_exact_quran_uses_pinned_english_and_german_editions(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    async def run_pipeline():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="إِنَّ مَعَ الْعُسْرِ يُسْرًا",
                final=True,
                provider="test-asr",
                confidence=0.95,
            ),
        )
        for task in list(pipeline._enrichment_tasks):
            await task
        return store.segment(created.id)

    result = asyncio.run(run_pipeline())
    assert result.published is True
    assert set(result.translations) == {"en", "de"}
    assert result.translation_providers == {
        "en": "canonical:quranenc",
        "de": "canonical:quranenc",
    }
    assert any(
        reference.accepted and set(reference.canonical_translations) == {"en", "de"}
        for reference in result.references
    )


def test_v2_event_websocket_reconnects_after_sequence(monkeypatch):
    async def engines(_body):
        return "fake-asr", "fake-translation"

    monkeypatch.setattr(live_runtime, "select_engines", engines)
    client = TestClient(app)
    created = client.post(
        "/api/v2/sessions",
        json=session_body().model_dump(mode="json"),
    )
    assert created.status_code == 201
    session_id = created.json()["id"]

    with client.websocket_connect(
        f"/api/v2/sessions/{session_id}/events?role=moderator&after_seq=0"
    ) as socket:
        ready = socket.receive_json()
        assert ready["type"] == "session.ready"
        first_seq = ready["seq"]

    live_runtime.broker.publish(
        live_runtime.store.session(created.json()["id"]).id,
        "pipeline.degraded",
        {"reason": "test"},
    )
    with client.websocket_connect(
        f"/api/v2/sessions/{session_id}/events" f"?role=moderator&after_seq={first_seq}"
    ) as socket:
        replay = socket.receive_json()
        assert replay["type"] == "pipeline.degraded"
        assert replay["seq"] == first_seq + 1


def test_v2_revision_history_can_restore_an_earlier_caption(monkeypatch):
    async def engines(_body):
        return "fake-asr", "fake-translation"

    monkeypatch.setattr(live_runtime, "select_engines", engines)
    client = TestClient(app)
    created = client.post(
        "/api/v2/sessions",
        json=session_body(review_policy="review_all").model_dump(mode="json"),
    ).json()
    session = live_runtime.store.session(created["id"])
    segment = live_runtime.store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله",
            translations={"en": "Praise belongs to Allah."},
            asr_provider="test",
            stage="review_required",
        )
    )
    revised = live_runtime.store.update_segment(
        segment.id,
        arabic_text="الحمد لله رب العالمين",
    )

    history = client.get(f"/api/v2/segments/{segment.id}/revisions")
    assert history.status_code == 200
    assert len(history.json()) == 2

    restored = client.post(
        f"/api/v2/segments/{segment.id}/revisions/restore",
        json={
            "expected_revision": revised.revision,
            "source_revision": segment.revision,
        },
    )
    assert restored.status_code == 200
    assert restored.json()["arabic_text"] == "الحمد لله"


def test_capture_lease_rejects_second_device_and_allows_explicit_handoff(
    monkeypatch,
):
    session = create_session(live_runtime.store)

    async def start_stream(_self):
        return None

    async def close_stream(self, *, drain=True):
        self._accepting = False

    monkeypatch.setattr(LiveAudioStream, "start", start_stream)
    monkeypatch.setattr(LiveAudioStream, "close", close_stream)

    async def exercise():
        first = await live_runtime.open_audio(
            session,
            "mac-capture",
            "Studio Mac",
        )
        with pytest.raises(CaptureConflict):
            await live_runtime.open_audio(
                session,
                "phone-capture",
                "Reviewer phone",
            )
        second = await live_runtime.open_audio(
            session,
            "phone-capture",
            "Reviewer phone",
            takeover=True,
        )
        assert first is not second
        assert live_runtime.owns_audio(
            session.id,
            "phone-capture",
            second,
        )
        await live_runtime.close_audio(
            session.id,
            "phone-capture",
            stopped=True,
        )

    asyncio.run(exercise())
    events = live_runtime.store.events_after(session.id, 0)
    assert [event.type for event in events[-2:]] == [
        "capture.acquired",
        "capture.handed_off",
    ]


def test_audio_stream_accepts_packets_before_slow_inference_finishes(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    gate = asyncio.Event()

    class SlowEngine:
        async def push(self, _pcm, _seq=None):
            await gate.wait()

        async def close(self):
            return None

    class Factory:
        async def create(self, _session, _callbacks):
            return SlowEngine()

    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())

    async def exercise():
        stream = LiveAudioStream(session, pipeline, broker, Factory())
        await stream.start()
        started = asyncio.get_running_loop().time()
        await stream.push(0, b"\0\0" * 1_600)
        accepted_in = asyncio.get_running_loop().time() - started
        assert accepted_in < 0.02
        assert stream.last_seq == 0
        gate.set()
        await stream.close()

    asyncio.run(exercise())


def test_audio_restart_replays_only_through_failed_packet_and_counts_it_once(tmp_path):
    store = LiveStore(tmp_path / "replay.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    replacement_packets: list[int] = []

    class FailingEngine:
        async def push(self, _pcm, _seq=None):
            raise RuntimeError("restart me")

        async def close(self):
            return None

    class ReplacementEngine:
        async def push(self, _pcm, seq=None):
            replacement_packets.append(seq)

        async def close(self):
            return None

    class Factory:
        def __init__(self):
            self.calls = 0

        async def create(self, _session, _callbacks):
            self.calls += 1
            return FailingEngine() if self.calls == 1 else ReplacementEngine()

    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())

    async def exercise():
        stream = LiveAudioStream(session, pipeline, broker, Factory())
        await stream.start()
        await stream.push(0, b"\0\0" * 1600)
        await stream.push(1, b"\1\0" * 1600)
        await stream.push(2, b"\2\0" * 1600)
        await stream.close()
        return stream.audio_metrics

    metrics = asyncio.run(exercise())
    # Replay starts with the failed packet exactly once; duplicating it would
    # corrupt timing and inflate committed coverage.
    assert replacement_packets == [0, 1, 2]
    assert metrics["coverage_ratio"] == 1.0
    assert metrics["committed_bytes"] == metrics["accepted_bytes"]


def test_edge_buffer_overflow_reports_actual_dropped_audio_size(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    stream = LiveAudioStream(session, pipeline, broker, object())
    stream.max_buffer_bytes = 4

    asyncio.run(stream.push(0, b"\0" * 8))

    event = store.events_after(session.id, 0)[-1]
    assert event.type == "audio.gap"
    assert event.payload["reason"] == "edge_buffer_overflow"
    assert event.payload["dropped_bytes"] == 8
    assert event.payload["missing_samples"] == 4
    assert event.payload["start_seconds"] == 0.0
    assert event.payload["end_seconds"] == 0.00025
    assert stream.buffered_seconds == 0


def test_audio_delivery_guard_discards_model_silence_annotation(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    stream = LiveAudioStream(session, pipeline, broker, object())

    asyncio.run(
        stream._hypothesis(
            EngineHypothesis(
                text="@@@@فراغ",
                final=True,
                provider="cohere:test",
            )
        )
    )

    assert store.segments(session.id) == []
    assert store.events_after(session.id, 0) == []


def test_adaptive_cohere_timeout_keeps_nemotron_and_erases_audio(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله رب العالمين",
            asr_provider="nemotron:test",
            asr_uncertainty_reasons=["asr_forced_boundary"],
        )
    )

    class TimedOutCohere:
        async def status(self):
            return {"available": True}

        async def transcribe(self, *_args):
            raise TimeoutError("specialist deadline")

    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
        adaptive_finalizer=TimedOutCohere(),
    )
    retained = bytearray(b"\x01\x02" * 1_600)
    pipeline._semantic_audio[segment.id] = retained

    refined, changed = asyncio.run(pipeline._maybe_adaptive_refine(segment))

    assert changed is False
    assert refined.arabic_text == segment.arabic_text
    assert "cohere_invocation" in refined.stage_timings_ms
    assert segment.id not in pipeline._semantic_audio
    assert retained == bytearray()


def test_verified_mode_awaits_every_cohere_pass_instead_of_old_two_second_budget(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "verified-awaits-cohere.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله رب العالمين",
            asr_provider="nemotron:test",
            stage="final",
        )
    )
    monkeypatch.setenv("COHERE_ADAPTIVE_TIMEOUT_SECONDS", "0.001")

    class SlowConfirmingCohere:
        def __init__(self):
            self.calls = 0

        async def status(self):
            return {"available": True}

        async def transcribe(self, *_args):
            self.calls += 1
            await asyncio.sleep(0.03)
            return EngineHypothesis(
                text="الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ",
                final=True,
                provider="cohere:test",
            )

    finalizer = SlowConfirmingCohere()
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
        adaptive_finalizer=finalizer,
    )
    pipeline._semantic_audio[segment.id] = bytearray(b"\x01\x02" * 800)

    confirmed, changed = asyncio.run(pipeline._maybe_adaptive_refine(segment))

    assert finalizer.calls == 1
    assert changed is False
    assert confirmed.verification_status == "confirmed"
    assert confirmed.verification_provider == "cohere:test"


def test_adaptive_confirmation_suppresses_identical_comparison(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله رب العالمين",
            asr_provider="nemotron:test",
            asr_candidates=[],
            asr_uncertainty_reasons=["asr_low_tail_posterior"],
            review_reasons=["asr_low_tail_posterior"],
        )
    )

    class ConfirmingCohere:
        async def status(self):
            return {"available": True}

        async def transcribe(self, *_args):
            return EngineHypothesis(
                text="الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ",
                final=True,
                provider="cohere:test",
                asr_latency_ms=12,
            )

    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
        adaptive_finalizer=ConfirmingCohere(),
    )
    pipeline._semantic_audio[segment.id] = bytearray(b"\x01\x02" * 800)

    confirmed, changed = asyncio.run(pipeline._maybe_adaptive_refine(segment))

    assert changed is False
    assert confirmed.arabic_text == segment.arabic_text
    assert confirmed.asr_candidates == []
    assert confirmed.asr_uncertainty_reasons == []
    assert confirmed.review_reasons == []


def test_pipeline_recovery_resolves_one_component_without_hiding_others(
    tmp_path,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    stream = LiveAudioStream(session, pipeline, broker, object())

    async def exercise():
        await stream._degraded("local_asr:timeout")
        await stream._degraded("cohere_finalizer:unavailable")
        await stream._recovered("local_asr")

    asyncio.run(exercise())
    recovered = store.events_after(session.id, 0)[-1]
    assert recovered.type == "pipeline.recovered"
    assert recovered.payload["remaining_reasons"] == ["cohere_finalizer:unavailable"]


def test_internal_stream_recovery_does_not_restart_the_outer_engine(tmp_path):
    store = LiveStore(tmp_path / "stream-recovery-state.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    stream = LiveAudioStream(session, pipeline, broker, object())

    async def exercise():
        await stream._degraded("local_asr_stream:stalled_recovering")
        assert stream._recovery_requested is False
        await stream._recovered("local_asr_stream")
        await stream._degraded("local_asr_stream:RuntimeError")
        assert stream._recovery_requested is True

    asyncio.run(exercise())


def test_edge_restart_reconciles_persisted_asr_degradations(
    monkeypatch,
):
    session = create_session(
        live_runtime.store,
        asr_engine="cohere_arabic",
    )
    live_runtime.store.set_session_status(session.id, "live")

    class ReadyClient:
        async def status(self):
            return {"available": True}

    monkeypatch.setattr(live_runtime, "local_asr", ReadyClient())
    monkeypatch.setattr(live_runtime, "cohere_asr", ReadyClient())

    asyncio.run(live_runtime.reconcile_pipeline_state())

    recovered = [
        event
        for event in live_runtime.store.events_after(session.id, 0)
        if event.type == "pipeline.recovered"
    ]
    assert [event.payload["component"] for event in recovered] == [
        "local_asr",
        "cohere_finalizer",
    ]
    assert recovered[-1].payload["remaining_reasons"] == []


def test_edge_restart_does_not_warm_models_for_stale_preflight_rooms(
    monkeypatch,
):
    stale = create_session(live_runtime.store, asr_engine="adaptive")
    active = create_session(live_runtime.store, asr_engine="adaptive")
    live_runtime.store.set_session_status(active.id, "live")
    prepared = []

    class ReadyClient:
        async def status(self):
            return {"available": True}

    async def prepare(session):
        prepared.append(session.id)

    monkeypatch.setattr(live_runtime, "nemotron_asr", ReadyClient())
    monkeypatch.setattr(live_runtime, "local_asr", ReadyClient())
    monkeypatch.setattr(live_runtime, "cohere_asr", ReadyClient())
    monkeypatch.setattr(live_runtime, "prepare_session", prepare)

    asyncio.run(live_runtime.reconcile_pipeline_state())

    assert stale.status == "preflight"
    assert prepared == [active.id]


def test_edge_restart_does_not_warm_models_for_a_forgotten_live_session(
    monkeypatch,
):
    from datetime import datetime, timedelta, timezone

    forgotten = create_session(live_runtime.store, asr_engine="adaptive")
    current = create_session(live_runtime.store, asr_engine="adaptive")
    for session in (forgotten, current):
        live_runtime.store.set_session_status(session.id, "live")
    prepared = []

    class ReadyClient:
        async def status(self):
            return {"available": True}

    async def prepare(session):
        prepared.append(session.id)

    real_last_activity = live_runtime.store.last_activity
    monkeypatch.setattr(
        live_runtime.store,
        "last_activity",
        lambda session_id: datetime.now(timezone.utc) - timedelta(hours=7)
        if session_id == forgotten.id
        else real_last_activity(session_id),
    )
    monkeypatch.setattr(live_runtime, "nemotron_asr", ReadyClient())
    monkeypatch.setattr(live_runtime, "local_asr", ReadyClient())
    monkeypatch.setattr(live_runtime, "cohere_asr", ReadyClient())
    monkeypatch.setattr(live_runtime, "prepare_session", prepare)

    asyncio.run(live_runtime.reconcile_pipeline_state())

    assert prepared == [current.id]


def test_translation_language_can_be_cancelled_without_discarding_ready_language(
    tmp_path,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله",
            translations={"en": "Praise belongs to Allah."},
            asr_provider="test",
            stage="translating",
        )
    )
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())

    async def exercise():
        pending = asyncio.create_task(asyncio.Event().wait())
        pipeline._track_enrichment(pending, session.id, segment.id)
        updated = await pipeline.cancel_translations(
            segment.id,
            segment.revision,
            ["de"],
        )
        return updated, pending

    updated, pending = asyncio.run(exercise())
    assert pending.cancelled()
    assert updated.translations == {"en": "Praise belongs to Allah."}
    assert updated.translation_errors["de"] == "moderator: translation cancelled"
    assert "translation_de_unavailable" in updated.review_reasons


def test_moderator_translation_clears_resolved_translation_review_reasons(
    tmp_path,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله",
            asr_provider="test",
            stage="review_required",
            translation_errors={
                "en": "no_free_engine",
                "de": "no_free_engine",
            },
            review_reasons=[
                "review_all",
                "translation_unavailable",
                "translation_en_unavailable",
                "translation_de_unavailable",
            ],
        )
    )
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    async def exercise():
        english = await pipeline.revise(
            segment.id,
            None,
            None,
            {"en": "Praise belongs to Allah."},
            segment.revision,
        )
        german = await pipeline.revise(
            segment.id,
            None,
            None,
            {"de": "Alles Lob gebührt Allah."},
            english.revision,
        )
        return english, german

    english, german = asyncio.run(exercise())
    assert "translation_en_unavailable" not in english.review_reasons
    assert "translation_de_unavailable" in english.review_reasons
    assert "translation_unavailable" in english.review_reasons
    assert german.review_reasons == ["review_all"]
    assert german.translation_errors == {}
    assert "".join(run.text for run in german.translation_runs["en"]) == (
        "Praise belongs to Allah."
    )
    assert "".join(run.text for run in german.translation_runs["de"]) == (
        "Alles Lob gebührt Allah."
    )


def test_complete_bundle_starts_review_window_and_emits_bundle_ready(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    store.set_auto_publish_delay(session.id, 0.25)
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="إن الصبر نور",
                final=True,
                provider="test-asr",
                confidence=0.95,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return store.segment(created.id)

    segment = asyncio.run(exercise())
    assert segment.bundle_status == "review_window"
    assert segment.review_deadline_at == segment.auto_publish_at
    assert set(segment.translations) == {"en", "de"}
    event_types = [event.type for event in store.events_after(session.id, 0)]
    assert event_types.index("translation.ready") < event_types.index(
        "segment.bundle_ready"
    )


def test_final_enrichment_during_session_end_is_held_without_failure(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "ending-enrichment.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="المرء على دين خليله",
            asr_provider="speechmatics:test",
            confidence=0.95,
        )
    )
    store.set_session_status(session.id, "ending")
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    updated = asyncio.run(pipeline.enrich(segment.id))

    assert updated.stage == "review_required"
    assert updated.bundle_status == "held"
    assert updated.translations.keys() == {"en", "de"}
    assert updated.review_reasons == ["session_ended_before_publication"]
    assert not any(
        event.type == "pipeline.degraded"
        for event in store.events_after(session.id, 0)
    )


def test_embedded_exact_quran_creates_typed_runs(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    store.set_auto_publish_delay(session.id, 0)
    text = "قال الله تعالى إِنَّ مَعَ الْعُسْرِ يُسْرًا " "وهذا يعلمنا الصبر"

    async def exercise():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=text,
                final=True,
                provider="test-asr",
                confidence=0.97,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return store.segment(created.id)

    segment = asyncio.run(exercise())
    quran_run = next(run for run in segment.text_runs if run.kind == "quran")
    reference = next(
        item for item in segment.references if item.id == quran_run.reference_id
    )
    assert reference.reference == "94:6"
    assert reference.decision == "auto_verified"
    assert "قال الله تعالى" not in quran_run.text
    assert all(
        any(run.kind == "quran" for run in segment.translation_runs[locale])
        for locale in ("en", "de")
    )


def test_canonical_replacement_shifts_later_reference_offsets():
    first_spoken = "فبشرناه بغلام حليم"
    first_canonical = "فَبَشَّرْنَـٰهُ بِغُلَـٰمٍ حَلِيمٍ"
    second_spoken = "إن الله يبشرك بكلمة منه اسمه المسيح عيسى ابن مريم"
    text = f"قال تعالى {first_spoken} ثم {second_spoken}"
    first_start = text.index(first_spoken)
    second_start = text.index(second_spoken)
    references_ = [
        LiveReference(
            id="first",
            kind="quran",
            reference="37:101",
            title="Qur'an",
            confidence=1,
            status="verified",
            source_name="Tanzil",
            accepted=True,
            display_verified=True,
            detected_text=first_spoken,
            canonical_replacement_text=first_canonical,
            start_char=first_start,
            end_char=first_start + len(first_spoken),
        ),
        LiveReference(
            id="second",
            kind="quran",
            reference="3:45",
            title="Qur'an",
            confidence=0.98,
            status="verified",
            source_name="Tanzil",
            display_verified=True,
            detected_text=second_spoken,
            start_char=second_start,
            end_char=second_start + len(second_spoken),
        ),
    ]

    corrected, shifted = LivePipeline._apply_automatic_arabic(text, references_)
    second = next(item for item in shifted if item.id == "second")

    assert corrected[second.start_char : second.end_char] == second_spoken
    quran_run = next(
        run
        for run in LivePipeline._text_runs(corrected, shifted)
        if run.reference_id == "second"
    )
    assert quran_run.text.endswith("مريم")


def test_quran_trial_corrects_trailing_asr_error_and_protects_german(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    text = (
        "وَهُمْ بِشَارَةٌ لِلْآبَاءِ وَالْأُمَّهَاتِ، قال عن إبراهيم عليه السلام: "
        "(فَبَشَّرْنَـٰهُ بِغُلَـٰمٍ حَلِيمٍ) فقال لزكريا عليه السلام: "
        "إنا نبشرك بغلام اسمه يحيى، وقال عن سارة عليه السلام: "
        "فبشرناها بإسحاق ومن وراء إسحاق إخوة والملائكة قالت لمريم عليه السلام: "
        "إن الله يبشرك بكلمة منه اسمه المسيح عيسى ابن مريم"
    )

    async def exercise():
        created = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=text,
                final=True,
                provider="test-asr",
                confidence=0.97,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return store.segment(created.id)

    segment = asyncio.run(exercise())
    quran = {
        item.reference: item for item in segment.references if item.kind == "quran"
    }
    maryam = quran["3:45"]

    assert "وَمِن وَرَآءِ إِسْحَـٰقَ يَعْقُوبَ" in segment.arabic_text
    assert "إخوة" not in segment.arabic_text
    assert segment.arabic_text[maryam.start_char : maryam.end_char].endswith("مريم")
    assert (
        "und da verkündeten Wir ihr Ishaq, und nach Ishaq Ya’qub."
        in (segment.translations["de"])
    )
    assert "Allah verkündet dir ein Wort von Ihm" in segment.translations["de"]
    assert "Brüder" not in segment.translations["de"]
    assert {
        run.reference_id
        for run in segment.translation_runs["de"]
        if run.kind == "quran"
    } >= {quran["11:71"].id, quran["3:45"].id}


def test_two_quran_quotations_do_not_resolve_to_unrelated_ayah():
    text = (
        "يا أيها الذين آمنوا اتقوا الله حق تقاته ولا تموتن إلا وأنتم مسلمون "
        "ثم يا أيها الذين آمنوا اتقوا الله وقولوا قولا سديدا"
    )
    found = references.detect_local(text, 0.97)
    quran_references = {item.reference for item in found if item.kind == "quran"}
    assert {"3:102", "33:70"} <= quran_references
    assert "9:119" not in quran_references


@pytest.mark.parametrize(
    ("text", "accepted", "display_only"),
    [
        (
            "قطوفها دانية كلوا واشربوا هنيئا بما أثلفتم في الأيام الخالية",
            {"69:23", "69:24"},
            set(),
        ),
        (
            "يا ليتها كانت القاضية ما أغنى عني مالية هدك عني سلطانية",
            {"69:27", "69:28"},
            {"69:29"},
        ),
        (
            "خُذُوه فغُلُّوه ثم الجحيم صلُّوه ثُمَّ فِى سِلْسِلَةٍ " "ذَرْعُهَا سَبْعُونَ ذِرَاعًا فَٱسْلُكُوهُ",
            {"69:30", "69:31", "69:32"},
            set(),
        ),
        (
            "إنه كان لا يؤمن بالله لك",
            set(),
            {"69:33"},
        ),
    ],
)
def test_quran_detection_recovers_sequential_ayat_with_asr_errors(
    text,
    accepted,
    display_only,
):
    candidates = references.detect_local(text, 0.90)
    resolved = LivePipeline._resolve_live_references(
        text,
        [
            LivePipeline._to_live_reference(text, candidate)
            for candidate in candidates
            if candidate.kind == "quran"
        ],
    )

    assert {item.reference for item in resolved if item.accepted} == accepted
    assert {
        item.reference
        for item in resolved
        if item.display_verified and not item.accepted
    } == display_only


def test_longer_quran_continuation_beats_shared_exact_prefix():
    text = "لا تخفى منكم خافية فأما من أوتي كتابه بيمينه " "فيقول ها أمقرأوا كتابيه"
    candidates = references.detect_local(text, 0.90)
    resolved = LivePipeline._resolve_live_references(
        text,
        [
            LivePipeline._to_live_reference(text, candidate)
            for candidate in candidates
            if candidate.kind == "quran"
        ],
    )

    selected = {
        item.reference for item in resolved if item.accepted or item.display_verified
    }
    assert {"69:18", "69:19"} <= selected
    assert "84:7" not in selected


def test_generic_dhikr_has_no_arbitrary_hadith_citation():
    found = references.detect_local(
        "لا إله إلا الله وحده لا شريك له",
        0.98,
    )
    assert not [item for item in found if item.kind == "hadith"]


@pytest.mark.usefixtures("hadith_corpus")
def test_hadith_variants_resolve_to_one_reviewed_numbered_cluster():
    text = "تعاهدوا القرآن فوالذي نفسي بيده لهو أشد تفصيا " "من الإبل في عقلها"
    candidates = references.detect_local(text, 0.97)
    resolved = LivePipeline._resolve_live_references(
        text,
        [LivePipeline._to_live_reference(text, candidate) for candidate in candidates],
    )
    primary = next(item for item in resolved if item.accepted)

    # This exact wording (notably ``نفسي`` and ``تفصيا``) is the Bukhari
    # variant. Muslim 791 is the related ``نفس محمد`` / ``تفلتا`` wording and
    # remains available as an alternate collection reference.
    assert primary.reference == "Sahih al-Bukhari 5033"
    assert "Sahih Muslim 791" in primary.alternate_references
    assert "Sahih al-Bukhari 5033" not in primary.alternate_references
    assert primary.decision == "auto_verified"
    assert "4645" not in " ".join(primary.alternate_references)


def test_close_accounts_only_submitted_trailing_digital_silence(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    stream = LiveAudioStream(session, pipeline, broker, object())

    async def exercise():
        await stream.push(0, b"\1\0")
        await stream.push(1, b"\0\0")
        stream.coverage.submit(0, 2)
        stream._record_committed(1, 4)
        await stream.close()

    asyncio.run(exercise())
    gaps = [e for e in store.events_after(session.id, 0) if e.type == "audio.gap"]
    assert len(gaps) == 1 and gaps[0].payload["missing_samples"] == 1
    assert stream.coverage.summary().finalized_samples == 1


def test_audio_reconnect_deduplicates_and_reorders_without_gap(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    stream = LiveAudioStream(session, pipeline, broker, object())

    async def exercise():
        assert await stream.push(0, b"\0\0") == 0
        assert await stream.push(2, b"\2\0") == 0
        assert await stream.push(0, b"\0\0") == 0
        assert await stream.push(1, b"\1\0") == 2
        return [packet.seq for packet in stream._queue._queue]

    queued = asyncio.run(exercise())
    assert queued == [0, 1, 2]
    assert not [
        event
        for event in store.events_after(session.id, 0)
        if event.type == "audio.gap"
    ]


def write_open_hadith_corpus(root: Path, **texts: str) -> None:
    for index, folder in enumerate(
        (
            "Maliks_Muwataa", "Musnad_Ahmad_Ibn-Hanbal", "Sahih_Al-Bukhari",
            "Sahih_Muslim", "Sunan_Abu-Dawud", "Sunan_Al-Darimi", "Sunan_Al-Nasai",
            "Sunan_Al-Tirmidhi", "Sunan_Ibn-Maja",
        ),
        start=1,
    ):
        directory = root / folder
        directory.mkdir(parents=True)
        text = texts.get(folder.rpartition("-")[2], "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ")
        (directory / f"{folder}_mushakkala.utf8.csv").write_text(
            f'"{index}","{text}"\n',
            encoding="utf-8",
        )


def test_open_hadith_import_requires_all_nine_collections(tmp_path):
    store = LocalReferenceStore(
        tmp_path / "references.sqlite",
        normalize_arabic,
    )
    write_open_hadith_corpus(tmp_path / "corpus")

    imported = store.import_open_hadith_data(
        tmp_path / "corpus",
        corpus_version="test-revision",
    )
    assert imported == 9
    assert store.status()["hadiths"] == 9
    assert store.meta("open_hadith_data_revision") == "test-revision"


def test_reviewed_clause_alignments_round_trip_and_require_complete_clause(
    tmp_path,
):
    store = LocalReferenceStore(
        tmp_path / "references.sqlite",
        normalize_arabic,
    )
    arabic = (
        "قال رسول الله صلى الله عليه وسلم: «إنما الأعمال بالنيات، "
        "وإنما لكل امرئ ما نوى»"
    )
    english = (
        'The Messenger of Allah said: "Actions are judged by intentions; '
        'each person will have what they intended."'
    )
    german = (
        "Der Gesandte Allahs sagte: „Die Taten werden nach den Absichten "
        "beurteilt; jeder erhält, was er beabsichtigt hat.“"
    )
    assert (
        store.import_hadeethenc_hadith(
            [
                {
                    "language": "ar",
                    "hadeethenc_id": "fixture-1",
                    "text": arabic,
                    "title": "إنما الأعمال بالنيات",
                    "reviewed_translations": {"en": english, "de": german},
                    "reviewed_translation_titles": {
                        "en": "Actions are judged by intentions",
                        "de": "Die Taten werden nach den Absichten beurteilt",
                    },
                }
            ]
        )
        == 1
    )

    record = store.search_hadith("إنما الأعمال بالنيات", limit=1)[0]
    assert any(
        alignment["kind"] == "reviewed_title" for alignment in record.clause_alignments
    )
    match = ReferenceMatch(
        kind="hadith",
        title="Hadith",
        reference="fixture-1",
        confidence=0.99,
        excerpt=arabic,
        canonical_arabic_text=arabic,
        detected_text="إنما الأعمال بالنيات",
        translations={"en": english, "de": german},
        clause_alignments=list(record.clause_alignments),
    )
    reviewed = ReferenceService._reviewed_alignment_excerpts(match)
    assert reviewed is not None
    assert reviewed[0] == {
        "en": "Actions are judged by intentions",
        "de": "Die Taten werden nach den Absichten beurteilt",
    }

    match.detected_text = "الأعمال بالنيات"
    assert ReferenceService._reviewed_alignment_excerpts(match) is None


def test_v2_audio_ack_uses_sequenced_pcm_without_creating_audio_file(
    tmp_path,
    monkeypatch,
):
    async def engines(_body):
        return "fake-asr", "fake-translation"

    class FakeStream:
        bytes_per_second = 32_000
        timeline_end_seconds = 0.0

        def __init__(self):
            self.ring = bytearray()
            self.received = []
            self.last_seq = None

        @property
        def buffered_seconds(self):
            return len(self.ring) / self.bytes_per_second

        async def push(self, seq, pcm, *, packet_start_sample=None):
            self.last_seq = seq
            self.received.append((seq, pcm))
            self.ring.extend(pcm)
            return seq

        async def close(self):
            self.ring.clear()

    stream = FakeStream()

    async def open_audio(_session, *_args, **_kwargs):
        return stream

    async def close_audio(*_args, **_kwargs):
        await stream.close()

    monkeypatch.setattr(live_runtime, "select_engines", engines)
    monkeypatch.setattr(live_runtime, "open_audio", open_audio)
    monkeypatch.setattr(live_runtime, "owns_audio", lambda *_args: True)
    monkeypatch.setattr(live_runtime, "close_audio", close_audio)
    client = TestClient(app)
    created = client.post(
        "/api/v2/sessions",
        json=session_body().model_dump(mode="json"),
    ).json()
    envelope = struct.pack("<IdB", 0, 123.5, 0) + b"\x00\x00" * 1_600

    before = {path for path in tmp_path.rglob("*") if path.is_file()}
    with client.websocket_connect(f"/api/v2/sessions/{created['id']}/audio") as socket:
        ready = socket.receive_json()
        assert ready["type"] == "capture.ready"
        socket.send_bytes(envelope)
        ack = socket.receive_json()
        assert ack["type"] == "audio.ack"
        assert ack["payload"]["audio_seq"] == 0
    after = {path for path in tmp_path.rglob("*") if path.is_file()}

    assert stream.received[0][0] == 0
    assert len(stream.received[0][1]) == 3_200
    assert after == before


def test_a_connected_capture_that_stops_sending_audio_is_reported(monkeypatch):
    # Safari stops Web Audio in a muted background tab without closing the
    # socket. The moderator must hear about it within seconds, not minutes.
    async def engines(_body):
        return "fake-asr", "fake-translation"

    class FakeStream:
        timeline_end_seconds = 0.0
        last_seq = None
        buffered_seconds = 0.0

        async def push(self, seq, pcm, *, packet_start_sample=None):
            self.last_seq = seq
            return seq

    stream = FakeStream()

    async def open_audio(_session, *_args, **_kwargs):
        return stream

    async def close_audio(*_args, **_kwargs):
        return None

    monkeypatch.setattr(live_runtime, "select_engines", engines)
    monkeypatch.setattr(live_runtime, "open_audio", open_audio)
    monkeypatch.setattr(live_runtime, "owns_audio", lambda *_args: True)
    monkeypatch.setattr(live_runtime, "close_audio", close_audio)
    monkeypatch.setattr("app.v2.NO_AUDIO_WARNING_SECONDS", 0.2)
    client = TestClient(app)
    created = client.post("/api/v2/sessions", json=session_body().model_dump(mode="json")).json()
    session_id = UUID(created["id"])

    def capture_events():
        return [
            (event.type, event.payload.get("component"))
            for event in live_runtime.store.events_after(session_id, 0)
            if event.type in {"pipeline.degraded", "pipeline.recovered"}
        ]

    with client.websocket_connect(
        f"/api/v2/sessions/{created['id']}/audio?owner=Studio%20moderator"
    ) as socket:
        assert socket.receive_json()["type"] == "capture.ready"
        time.sleep(0.6)  # nothing sent: the browser's audio engine stopped
        assert capture_events() == [("pipeline.degraded", "capture_audio")]
        warning = [e for e in live_runtime.store.events_after(session_id, 0) if e.type == "pipeline.degraded"][0]
        assert "Studio moderator" in warning.payload["message"]
        socket.send_bytes(struct.pack("<IdB", 0, 0.0, 4) + b"\x00\x00" * 1_600)
        assert socket.receive_json()["type"] == "audio.ack"

    assert capture_events() == [
        ("pipeline.degraded", "capture_audio"),
        ("pipeline.recovered", "capture_audio"),
    ]


def test_the_mac_stays_awake_while_capture_is_connected(monkeypatch):
    # On battery an idle Mac slept mid-session and recognition stopped.
    from app import keep_awake as module

    started = []

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            started.append(command)
            self.running = True

        def poll(self):
            return None if self.running else 0

        def terminate(self):
            self.running = False

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(module.sys, "platform", "darwin")
    monkeypatch.setattr(module.shutil, "which", lambda _name: "/usr/bin/caffeinate")
    monkeypatch.setattr(module.subprocess, "Popen", FakeProcess)
    FakeProcess.stdin = None
    awake = module.KeepAwake()
    awake.hold()
    awake.hold()  # a second capture (takeover) shares the assertion
    assert awake.active and len(started) == 1
    assert started[0][:2] == ["caffeinate", "-di"]
    awake.release()
    assert awake.active
    awake.release()
    assert not awake.active

    # The Windows PC runs the API in WSL2: Windows itself is asked to stay
    # awake through PowerShell, until the API closes the pipe.
    monkeypatch.setattr(module.sys, "platform", "linux")
    monkeypatch.setattr(module, "_wsl", lambda: True)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/mnt/c/WINDOWS/powershell.exe" if name == "powershell.exe" else None)
    started.clear()
    awake.hold()
    assert started[0][0].endswith("powershell.exe") and "SetThreadExecutionState" in started[0][-1]
    awake.release()
    assert not awake.active
    # Plain Linux (no Windows underneath): nothing to ask.
    monkeypatch.setattr(module, "_wsl", lambda: False)
    started.clear()
    awake.hold()
    assert not started and not awake.active
    awake.release()


def test_v2_export_contains_text_only_and_ended_session_can_be_deleted(
    monkeypatch,
):
    async def engines(_body):
        return "fake-asr", "fake-translation"

    monkeypatch.setattr(live_runtime, "select_engines", engines)
    client = TestClient(app)
    created = client.post(
        "/api/v2/sessions",
        json=session_body().model_dump(mode="json"),
    ).json()
    session = live_runtime.store.session(created["id"])
    live_runtime.store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="الحمد لله",
            translation="All praise is for Allah.",
            asr_provider="test",
            translation_provider="test",
            stage="published",
            published=True,
        )
    )

    response = client.get(f"/api/v2/sessions/{session.id}/export.zip")
    assert response.status_code == 200
    with ZipFile(BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {
            "README.txt",
            "session.json",
            "transcript.txt",
            "transcript.html",
            "captions-ar.srt", "captions-ar.vtt",
            "captions-en.srt", "captions-en.vtt",
        }
        assert not any(
            name.endswith((".wav", ".webm", ".pcm", ".mp3"))
            for name in archive.namelist()
        )
        assert "All praise is for Allah." in archive.read("transcript.txt").decode()

    assert client.post(f"/api/v2/sessions/{session.id}/end").status_code == 200
    deleted = client.delete(f"/api/v2/sessions/{session.id}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v2/sessions/{session.id}").status_code == 404


def test_names_and_previous_text_never_become_whisper_prompt_tokens(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(
        store,
        phrase_hints=["عبد الله بن عمر", "الإمام ابن حبان"],
    )

    async def noop(*_args):
        return None

    speech = AdaptiveLocalSpeechSession(
        session,
        object(),
        SpeechSessionCallbacks(
            on_hypothesis=noop,
            on_degraded=noop,
            on_recovered=noop,
        ),
    )
    speech._last_final_text = "نص سابق لا ينبغي تلقينه"
    assert speech._prompt() is None


def test_partial_and_final_events_keep_the_same_utterance_id(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    async def exercise():
        await pipeline.partial(
            session.id,
            EngineHypothesis(
                text="الحمد لله",
                stable_text="الحمد",
                utterance_id="utterance-7",
                final=False,
                provider="test-asr",
            ),
        )
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text="الحمد لله",
                utterance_id="utterance-7",
                final=True,
                provider="test-asr",
            ),
            wait_for_continuation=True,
        )

    asyncio.run(exercise())
    events = store.events_after(session.id, 0)
    assert (
        next(item for item in events if item.type == "asr.partial").payload[
            "utterance_id"
        ]
        == "utterance-7"
    )
    assert (
        next(item for item in events if item.type == "asr.final").payload[
            "utterance_id"
        ]
        == "utterance-7"
    )


def test_live_publication_delay_change_reschedules_all_waiting_captions(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, auto_publish_delay_seconds=30)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الأول",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        second = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="المقطع الثاني",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        assert store.segment(first.id).stage == "auto_pending"
        assert store.segment(second.id).stage == "auto_pending"
        updated_session = await pipeline.update_publication_delay(session.id, 0)
        return first, second, updated_session

    first, second, updated_session = asyncio.run(exercise())
    assert updated_session.auto_publish_delay_seconds == 0
    assert store.segment(first.id).published is True
    assert store.segment(second.id).published is True
    event_types = [item.type for item in store.events_after(session.id, 0)]
    assert "session.publication_settings_changed" in event_types
    assert event_types.count("segment.auto_publish_rescheduled") == 2


def test_publication_settings_api_persists_the_session_delay(monkeypatch):
    async def engines(_body):
        return "fake-asr", "fake-translation"

    monkeypatch.setattr(live_runtime, "select_engines", engines)
    client = TestClient(app)
    created = client.post(
        "/api/v2/sessions",
        json=session_body(auto_publish_delay_seconds=5).model_dump(mode="json"),
    ).json()

    changed = client.patch(
        f"/api/v2/sessions/{created['id']}/publication",
        json={"auto_publish_delay_seconds": 12},
    )
    assert changed.status_code == 200
    assert changed.json()["auto_publish_delay_seconds"] == 12
    assert live_runtime.store.session(created["id"]).auto_publish_delay_seconds == 12

    rejected = client.patch(
        f"/api/v2/sessions/{created['id']}/publication",
        json={"auto_publish_delay_seconds": 61},
    )
    assert rejected.status_code == 422


def test_immediate_publication_preserves_a_held_chronological_blocker(
    tmp_path,
    monkeypatch,
):
    # Low confidence stands in for a reason that still holds a caption (a
    # moderator's hold): these tests are about the hold queue itself.
    monkeypatch.setattr("app.live_service.HOLD_REASONS", HOLD_REASONS | {"low_asr_confidence"})
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, auto_publish_delay_seconds=30)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        held = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="مقطع غير مؤكد",
                final=True,
                provider="test-asr",
                confidence=0.4,
            ),
        )
        later = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="مقطع لاحق جاهز",
                final=True,
                provider="test-asr",
                confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        await pipeline.update_publication_delay(session.id, 0)
        return held, later

    held, later = asyncio.run(exercise())
    assert store.segment(held.id).stage == "review_required"
    assert store.segment(later.id).stage == "queued"
    assert store.segment(later.id).published is False


def test_expired_review_hold_lets_later_captions_publish_without_the_held_one(
    tmp_path,
    monkeypatch,
):
    # Low confidence stands in for a reason that still holds a caption (a
    # moderator's hold): these tests are about the hold queue itself.
    monkeypatch.setattr("app.live_service.HOLD_REASONS", HOLD_REASONS | {"low_asr_confidence"})
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, auto_publish_delay_seconds=30)
    broker = LiveEventBroker(store)
    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        held = await pipeline.final(
            session.id,
            EngineHypothesis(text="مقطع غير مؤكد", final=True, provider="test-asr", confidence=0.4),
        )
        later = await pipeline.final(
            session.id,
            EngineHypothesis(text="مقطع لاحق جاهز", final=True, provider="test-asr", confidence=0.9),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        await pipeline.update_publication_delay(session.id, 0)
        # Within the hold window the held caption still blocks.
        assert store.segment(later.id).published is False
        pipeline.review_hold_max_seconds = 0.01
        await asyncio.sleep(0.05)
        await pipeline._flush_publication_queue(session.id)
        return held, later

    held, later = asyncio.run(exercise())
    assert store.segment(later.id).published is True
    # The uncertain caption never reaches the audience on its own...
    assert store.segment(held.id).published is False
    assert store.segment(held.id).stage == "review_required"
    # ...and remains the next caption a moderator can still publish late.
    pending = [item for item in store.segments(session.id) if not item.published]
    assert pending[0].id == held.id


def test_misheard_khutbah_formula_is_restored_before_translation(tmp_path, monkeypatch):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(store, LiveEventBroker(store), FakeTranslations(), FakeRelay())
    monkeypatch.setattr("app.live_service.references.detect_local", lambda text, confidence: [])

    async def exercise():
        segment = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="وَضَلَّ اللهم عن الخلفاء الراشدين أبي بكر وعمر وعثمان وعلي",
                final=True, provider="test-asr", confidence=0.9,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return segment

    segment = store.segment(asyncio.run(exercise()).id)
    assert segment.arabic_text.startswith("وارض اللهم عن الخلفاء الراشدين")
    # The canonical formula is safe to publish; it must not hold the caption.
    assert segment.stage != "review_required"
    original = [c for c in segment.asr_candidates if c.provider == "asr:before-formula-repair"]
    assert original and original[0].text.startswith("وَضَلَّ")


def test_strict_partial_sacred_matches_are_display_only_and_clickable():
    quran_text = "إن الله مع الصابرين في كل حين"
    quran = LiveReference(
        id="quran-partial",
        kind="quran",
        reference="2:153",
        title="Al-Baqarah",
        confidence=0.995,
        status="verified",
        source_name="Tanzil",
        detected_text=quran_text,
        canonical_arabic_text=f"{quran_text} إلى يوم الدين",
        canonical_replacement_text=quran_text,
        start_char=0,
        end_char=len(quran_text),
    )
    resolved_quran = LivePipeline._resolve_live_references(
        quran_text,
        [quran],
    )[0]
    assert resolved_quran.display_verified is True
    assert resolved_quran.accepted is False
    assert LivePipeline._text_runs(quran_text, [resolved_quran])[0].kind == "quran"

    hadith_text = "إنما الأعمال بالنيات وإنما لكل امرئ ما نوى"
    hadith = LiveReference(
        id="hadith-partial",
        kind="hadith",
        reference="Sahih al-Bukhari 1",
        title="Sahih al-Bukhari",
        confidence=0.99,
        status="verified",
        source_name="HadeethEnc reviewed corpus",
        detected_text=hadith_text,
        canonical_arabic_text=f"قال رسول الله {hadith_text} ثم ذكر بقية الحديث",
        canonical_replacement_text=hadith_text,
        canonical_translations={"en": "The complete reviewed translation."},
        start_char=0,
        end_char=len(hadith_text),
    )
    resolved_hadith = LivePipeline._resolve_live_references(
        hadith_text,
        [hadith],
    )[0]
    assert resolved_hadith.display_verified is True
    assert resolved_hadith.accepted is False
    assert LivePipeline._text_runs(hadith_text, [resolved_hadith])[0].kind == "hadith"


def test_translation_recovers_when_model_drops_adjacent_sacred_markers(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en"])
    provider = TranslationProviderSet()
    provider.local_max_attempts = 1
    calls: list[str] = []

    async def fake_local_translate(
        text,
        target_locale,
        previous_context,
        timeout_seconds=None,
    ):
        calls.append(text)
        if "REFERENCESPAN" in text:
            # Reproduce HY-MT omitting both adjacent opaque markers.
            return "in a lofty Garden"
        assert text == "في جنة عالية"
        return "in a lofty Garden"

    monkeypatch.setattr(provider, "_local_translate", fake_local_translate)
    replacements = {
        "REFERENCESPAN1": {
            "en": "So he will be in a pleasant life -",
        },
        "REFERENCESPAN2": {
            "en": ("Indeed, I was certain that I would be meeting my account."),
        },
    }

    result = asyncio.run(
        provider.translate_many(
            "REFERENCESPAN2 REFERENCESPAN1 في جنة عالية",
            session,
            sacred_replacements=replacements,
        )
    )

    assert result.errors == {}
    assert result.providers["en"].endswith(":protected-fragments")
    assert result.translations["en"] == (
        "Indeed, I was certain that I would be meeting my account. "
        "So he will be in a pleasant life - in a lofty Garden"
    )
    assert calls == [
        "REFERENCESPAN2 REFERENCESPAN1 في جنة عالية",
        "في جنة عالية",
    ]


def test_protected_fragment_recovery_never_guesses_missing_canonical_text(
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    provider = TranslationProviderSet()

    async def exercise():
        with pytest.raises(
            RuntimeError,
            match="No reviewed reference translation",
        ):
            await provider._translate_protected_fragments(
                "QURANSPAN1",
                {"QURANSPAN1": {"de": "Geprüfter Text"}},
                "en",
                asyncio.get_running_loop().time() + 1,
            )

    asyncio.run(exercise())


def test_continuous_adaptive_audio_includes_packets_outside_vad_utterance(tmp_path):
    store = LiveStore(tmp_path / "continuous.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    first = b"\x01\x00" * 1600
    quiet_boundary = b"\x02\x00" * 1600
    pipeline.retain_stream_audio(session.id, first)
    pipeline.retain_stream_audio(session.id, quiet_boundary)

    hypothesis = EngineHypothesis(
        text="الحمد لله",
        final=True,
        provider="nemotron:test",
        utterance_id="continuous-1",
        end_seconds=0.2,
    )
    # The VAD-owned utterance omits the quiet boundary packet. The independent
    # accepted-audio copy must still preserve it for specialist verification.
    asyncio.run(pipeline.retain_final_audio(session.id, hypothesis, first))

    retained = pipeline._pending_final_audio[(session.id, "continuous-1")]
    assert bytes(retained) == first + quiet_boundary
    pipeline.release_stream_audio(session.id)


def test_asr_selector_routes_missing_or_low_posteriors_but_skips_healthy_units():
    policy = AsrSelectionPolicy()
    healthy = LiveSegment(
        session_id="00000000-0000-0000-0000-000000000001",
        arabic_text="الحمد لله رب العالمين والصلاة والسلام على رسوله",
        asr_provider="nemotron:test",
        start_seconds=0,
        end_seconds=4,
        stage_timings_ms={
            "asr_token_posterior_mean_milli": 900,
            "asr_token_posterior_p20_milli": 800,
            "asr_token_posterior_min_milli": 500,
            "asr_audio_coverage_milli": 800,
            "asr_revision_rate_milli": 100,
        },
    )
    low_tail = healthy.model_copy(
        update={
            "stage_timings_ms": {
                **healthy.stage_timings_ms,
                "asr_token_posterior_p20_milli": 180,
            }
        }
    )
    missing = healthy.model_copy(update={"stage_timings_ms": {}})

    assert (
        policy.verification_decision(healthy, sacred_near_match=False).invoke is False
    )
    assert (
        policy.verification_decision(low_tail, sacred_near_match=False).invoke is True
    )
    missing_decision = policy.verification_decision(missing, sacred_near_match=False)
    assert missing_decision.invoke is True
    assert "missing_token_posteriors" in missing_decision.reasons


def test_asr_candidate_selector_protects_negation():
    policy = AsrSelectionPolicy()
    segment = LiveSegment(
        session_id="00000000-0000-0000-0000-000000000001",
        arabic_text="لا يضل من هداه الله أبدا",
        asr_provider="nemotron:test",
    )
    selected = policy.choose_candidate(
        segment,
        "لا يضل من هداه الله قط",
        risk_score=1.0,
    )
    dropped_negation = policy.choose_candidate(
        segment,
        "يضل من هداه الله أبدا",
        risk_score=1.0,
    )
    assert selected.use_cohere is True
    assert dropped_negation.use_cohere is False
    assert dropped_negation.hold is True
    assert dropped_negation.advantage < selected.advantage


def test_verified_selector_prefers_cohere_when_it_recovers_dropped_speech():
    policy = AsrSelectionPolicy()
    segment = LiveSegment(
        session_id="00000000-0000-0000-0000-000000000001",
        arabic_text=(
            "أما بعد فإن أصدق الحديث كتاب الله وخير الهدي هدي محمد "
            "وشر الأمور محدثاتها وكل"
        ),
        asr_provider="nemotron:test",
    )
    recovered = policy.choose_candidate(
        segment,
        (
            "أما بعد فإن أصدق الحديث كتاب الله وخير الهدي هدي محمد "
            "وشر الأمور محدثاتها وكل محدثة بدعة وكل ضلالة في النار"
        ),
        risk_score=0.43,
    )
    omitted = policy.choose_candidate(
        segment,
        "أما بعد فإن أصدق الحديث كتاب الله",
        risk_score=0.8,
    )

    assert recovered.use_cohere is True
    assert "cohere_recovers_coverage" in recovered.reason
    assert omitted.use_cohere is False
    assert "cohere_omits_content" in omitted.reason


def test_asr_selector_allows_quran_to_disprove_hallucinated_negation():
    policy = AsrSelectionPolicy()
    segment = LiveSegment(
        session_id="00000000-0000-0000-0000-000000000001",
        arabic_text=(
            "الحمد لله فاطر السماوات والأرض جاعل الم لن أولي أجنحة "
            "مثنى وثلاث ورباع يزيد في الخل"
        ),
        asr_provider="nemotron:test",
    )

    decision = policy.choose_candidate(
        segment,
        (
            "الحمد لله فاطر السماوات والأرض جاعل الملائكة رسلا أولي "
            "أجنحة مثنى وثلاث ورباع يزيد في الخلق"
        ),
        risk_score=0.5,
        nemo_sacred_score=0.80,
        cohere_sacred_score=0.96,
    )

    assert decision.use_cohere is True
    assert "sacred_source_disproves_nemotron_negation" in decision.reason


def test_asr_selector_uses_total_sacred_coverage_across_multiple_ayat():
    nemo_text = (
        "يا أيها الذين آمنوا اتقوا الله حق تقاته ولا تموتن إلا وأنتم "
        "مسلمون يا أيها الناس اتقوا ربكم الذي خلقكم من نفس واحدة وخلق "
        "منها زوجها وبث منهما رجالا كثيرا ونساء واتقوا الله الذي تساءلون "
        "به والأرحام عليكم رقيبا يا أيها الذين آمنوا اتقوا الله وقولوا "
        "قولا سديدا"
    )
    cohere_text = nemo_text.replace(
        "عليكم رقيبا",
        "إن الله كان عليكم رقيبا",
    )

    def resolved(text):
        return LivePipeline._resolve_live_references(
            text,
            [
                LivePipeline._to_live_reference(text, item)
                for item in references.detect_sacred_fast(text, 0.9, 0.8)
            ],
        )

    nemo_support = LivePipeline._aggregate_sacred_support(
        nemo_text,
        resolved(nemo_text),
    )
    cohere_support = LivePipeline._aggregate_sacred_support(
        cohere_text,
        resolved(cohere_text),
    )
    assert cohere_support > nemo_support + 0.20

    decision = AsrSelectionPolicy().choose_candidate(
        LiveSegment(
            session_id="00000000-0000-0000-0000-000000000001",
            arabic_text=nemo_text,
            asr_provider="nemotron:test",
        ),
        cohere_text,
        risk_score=0.5,
        nemo_sacred_score=nemo_support,
        cohere_sacred_score=cohere_support,
    )
    assert decision.use_cohere is True
    assert "cohere_matches_sacred_source" in decision.reason


def test_internal_hadith_gap_recovery_requires_decoder_gap_evidence(tmp_path, monkeypatch):
    # Its own corpus: which collections a computer has installed must not decide
    # the result (only Open Hadith Data and reviewed rows may repair speech).
    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)
    write_open_hadith_corpus(
        tmp_path / "corpus",
        Nasai=(
            "إن أصدق الحديث كتاب الله وأحسن الهدي هدي محمد وشر الأمور محدثاتها "
            "وكل محدثة بدعة وكل بدعة ضلالة وكل ضلالة في النار"
        ),
    )
    store.import_open_hadith_data(tmp_path / "corpus", corpus_version="test-revision")
    store.ensure_hadith_fast_index()
    monkeypatch.setattr(references, "local_store", store)
    text = (
        "أما بعد فإن أصدق الحديث كتاب الله وخير الهدي هدي محمد صلى الله "
        "عليه وسلم وشر الأمور محدثاتها وكل محدثة بدعة وكل ضلالة في النار"
    )
    ordinary = references.detect_hadith_fast(
        text,
        0.9,
        allow_internal_gap_recovery=False,
    )
    assert not any(item.canonical_gap_recovery for item in ordinary)

    recovered = references.detect_hadith_fast(
        text,
        0.9,
        allow_internal_gap_recovery=True,
        internal_gap_after_token=21,
    )
    match = next(item for item in recovered if item.canonical_gap_recovery)
    assert match.canonical_gap_token_count == 3
    assert normalize_arabic("وكل بدعة ضلالة") in normalize_arabic(
        match.canonical_gap_replacement_text
    )

    live = LivePipeline._resolve_live_references(
        text,
        [LivePipeline._to_live_reference(text, item) for item in recovered],
    )
    corrected, _references = LivePipeline._apply_automatic_arabic(text, live)
    assert normalize_arabic("وكل بدعة ضلالة") in normalize_arabic(corrected)

    unrelated_gap = references.detect_hadith_fast(
        text,
        0.9,
        allow_internal_gap_recovery=True,
        internal_gap_after_token=8,
    )
    assert not any(item.canonical_gap_recovery for item in unrelated_gap)


def test_unexplained_stable_token_gap_is_recorded_as_decoder_loss(tmp_path):
    store = LiveStore(tmp_path / "decoder-token-gap.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    draft = LiveDraft(
        session_id=session.id,
        finalized_text="وشر الأمور محدثاتها وكل محدثة بدعة وكل ضلالة في النار",
        start_seconds=0,
        end_seconds=5,
        stable_tokens=[
            *timed_tokens("وشر الأمور محدثاتها وكل محدثة بدعة", step=0.3),
            *timed_tokens("وكل ضلالة في النار", start=3.2, step=0.3),
        ],
    )

    assert pipeline._unexplained_stable_gap_ms(session.id, draft, 5) >= 1_400


def test_translation_anchor_validation_distinguishes_umm_name_and_conjunction():
    assert (
        TranslationProviderSet._validate_critical_anchors(
            "ثم انتهى إلى أم سيف",
            "Then he arrived at Umm Sayf.",
            "en",
        )
        == []
    )
    assert (
        TranslationProviderSet._validate_critical_anchors(
            "أم لم يلد قبلي أحد",
            "Or had no one before me given birth?",
            "en",
        )
        == []
    )
    assert (
        TranslationProviderSet._validate_critical_anchors(
            "رواه ابن حبان",
            "It was narrated by Ibn Hibban.",
            "en",
        )
        == []
    )

    warnings = TranslationProviderSet._validate_critical_anchors(
        "ذهبت أم الطفل إلى البيت",
        "The guardian went to the house.",
        "en",
    )
    assert [warning.code for warning in warnings] == ["missing_role"]
    assert warnings[0].source_text == "أم"


def test_reviewable_translation_failure_keeps_draft_and_repairs_from_it(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    monkeypatch.setenv("HY_MT_MAX_ATTEMPTS", "2")
    store = LiveStore(tmp_path / "translation-draft.sqlite3")
    provider = TranslationProviderSet()
    session = create_session(store)
    calls = []

    async def translate(
        text,
        locale,
        previous_context,
        timeout_seconds=None,
        recovery=False,
        recovery_candidate=None,
        recovery_warnings=None,
    ):
        calls.append((recovery_candidate, list(recovery_warnings or [])))
        return "The guardian went to the house."

    monkeypatch.setattr(provider, "_local_translate", translate)
    result = asyncio.run(provider.translate_many("ذهبت أم الطفل إلى البيت", session))

    assert result.translations == {}
    assert result.drafts["en"] == "The guardian went to the house."
    assert result.warnings["en"][0].code == "missing_role"
    assert calls[0][0] is None
    assert calls[1][0] == "The guardian went to the house."
    assert calls[1][1][0].code == "missing_role"


def test_pipeline_persists_editable_translation_draft_until_moderator_saves(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "persisted-translation-draft.sqlite3")
    session = create_session(store, review_policy="review_all")
    broker = LiveEventBroker(store)

    class DraftTranslations:
        async def translate_many(self, *args, **kwargs):
            warning = TranslationWarning(
                code="missing_role",
                message="Translation may omit the role أم",
                source_text="أم",
                start_char=4,
                end_char=6,
            )
            return TranslationBatchResult(
                translations={},
                providers={},
                latencies_ms={},
                errors={"en": "local: translation needs review"},
                drafts={"en": "The guardian went home."},
                warnings={"en": [warning]},
            )

    pipeline = LivePipeline(store, broker, DraftTranslations(), FakeRelay())
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        segment = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="ذهبت أم الطفل إلى البيت",
                final=True,
                provider="nemotron:test",
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        held = store.segment(segment.id)
        saved = await pipeline.revise(
            held.id,
            None,
            None,
            {"en": "The child's mother went home."},
            held.revision,
        )
        return held, saved

    held, saved = asyncio.run(exercise())
    assert held.stage == "review_required"
    assert held.translation_drafts["en"] == "The guardian went home."
    assert held.translation_warnings["en"][0].code == "missing_role"
    assert "translation_en_review_required" in held.review_reasons
    assert saved.translations["en"] == "The child's mother went home."
    assert saved.translation_drafts == {}
    assert saved.translation_warnings == {}
    assert "translation.draft_ready" in [
        event.type for event in store.events_after(session.id, 0)
    ]


def test_explicit_publish_accepts_visible_warning_drafts_without_editing(tmp_path):
    store = LiveStore(tmp_path / "publish-warning-draft.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    warning = TranslationWarning(
        code="missing_role",
        message="Translation may omit a role",
        source_text="أم",
    )
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="ذهبت أم الطفل إلى البيت",
            asr_provider="nemotron:test",
            stage="review_required",
            bundle_status="held",
            translation_drafts={
                "en": "The guardian went to the house.",
                "de": "Die Aufsichtsperson ging zum Haus.",
            },
            translation_warnings={"en": [warning], "de": [warning]},
            translation_errors={
                "en": "translation needs review",
                "de": "translation needs review",
            },
            review_reasons=[
                "translation_en_review_required",
                "translation_de_review_required",
            ],
        )
    )
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )

    published = asyncio.run(pipeline.publish_segment(segment.id, segment.revision))

    assert published.published is True
    assert published.translations == {
        "en": "The guardian went to the house.",
        "de": "Die Aufsichtsperson ging zum Haus.",
    }
    assert published.translation_drafts == {}
    assert published.translation_warnings == {}
    assert published.translation_errors == {}


def test_token_reconciler_moves_clause_from_inside_previous_acoustic_chunk():
    result = reconcile_token_boundary(
        "الحمد لله رب العالمين ما يفتح الله للناس من رحمة",
        acoustic_seam=6,
        pause_candidates={4: 0.7},
    )

    assert result is not None and result.confirmed
    assert result.split_index == 4
    assert result.left_text == "الحمد لله رب العالمين"
    assert result.right_text == "ما يفتح الله للناس من رحمة"


def test_token_reconciler_prefers_balanced_formula_boundary_over_manager_seam():
    result = reconcile_token_boundary(
        "أحمده سبحانه وأشكره وأستعينه وأستغفره وأشهد أن لا إله إلا الله "
        "وحده لا شريك له وأشهد أن محمدا عبده ورسوله",
        # The manager flushed after it had already decoded the next formula's
        # first two words. Semantic ownership must remain before وأشهد.
        acoustic_seam=17,
        pause_candidates={},
    )

    assert result is not None and result.confirmed
    assert result.left_text.endswith("وحده لا شريك له")
    assert result.right_text == "وأشهد أن محمدا عبده ورسوله"


def test_long_unit_rejects_stale_tiny_prefix_and_carries_only_recent_tail(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "tail-preserving-unit.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    pipeline.semantic_soft_tokens = 36
    pipeline.semantic_max_tokens = 64
    pipeline.semantic_natural_min_tokens = 16
    first_words = ["حكمة"] * 45
    following_words = ["بيان"] * 10

    def boundary(text, **_kwargs):
        words = text.split()
        split_index = 5 if len(words) == 45 else 50
        return TokenBoundaryReconciliation(
            split_index=split_index,
            left_text=" ".join(words[:split_index]),
            right_text=" ".join(words[split_index:]),
            score=0.72,
            margin=0.04,
            confirmed=False,
            reason="token_timeline_reconciled:test_pause",
        )

    monkeypatch.setattr("app.live_service.reconcile_token_boundary", boundary)
    monkeypatch.setattr(
        "app.live_service.references.has_likely_quran_continuation",
        lambda _text: False,
    )
    monkeypatch.setattr(
        "app.live_service.references.has_complete_quran_ending",
        lambda _text: False,
    )
    monkeypatch.setattr(
        "app.live_service.references.completed_quran_prefix_split",
        lambda *_args, **_kwargs: None,
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(first_words),
                stable_text=" ".join(first_words),
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=15,
                boundary_reason="forced",
            ),
            wait_for_continuation=True,
        )
        # The remembered early pause is not allowed to produce a five-word
        # caption merely because the assembling unit crossed its soft size.
        assert first.stage == "assembling"
        assert store.segments(session.id) == []
        assert len(store.live_draft(session.id).finalized_text.split()) == 45
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(following_words),
                stable_text=" ".join(following_words),
                final=True,
                provider="nemotron:test",
                start_seconds=15,
                end_seconds=19,
                boundary_reason="forced",
            ),
            wait_for_continuation=True,
        )

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert segments == []
    draft = store.live_draft(session.id)
    assert draft is not None
    assert len(draft.finalized_text.split()) == 55


def test_pipeline_splits_same_acoustic_final_at_token_aligned_pause(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "token-timeline.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )
    left_words = (
        "الحمد لله رب العالمين نحمده ونستعينه ونستغفره ونتوب إليه " "في كل حين"
    ).split()
    right_words = "ما يفتح الله للناس من رحمة".split()
    words = [*left_words, *right_words]
    left_starts = [0.2 + index * 0.4 for index in range(len(left_words))]
    right_starts = [
        left_starts[-1] + 1.1 + index * 0.35 for index in range(len(right_words))
    ]
    starts = [*left_starts, *right_starts]
    tokens = [
        StableAsrToken(
            text=word,
            start_seconds=start,
            end_seconds=start + 0.25,
            posterior=0.9,
        )
        for word, start in zip(words, starts, strict=True)
    ]

    async def exercise():
        await pipeline.pause_candidate(
            session.id,
            left_starts[-1] + 0.25,
            right_starts[0],
        )
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(words),
                stable_text=" ".join(words),
                stable_tokens=tokens,
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=starts[-1] + 0.3,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert [segment.arabic_text for segment in segments] == [" ".join(left_words)]
    draft = store.live_draft(session.id)
    assert draft is not None
    assert draft.finalized_text == "ما يفتح الله للناس من رحمة"
    assert "token_timeline_reconciled:" in segments[0].boundary_reason
    assert " ".join([segments[0].arabic_text, draft.finalized_text]) == " ".join(words)


def test_pipeline_does_not_move_most_visible_words_to_a_new_caption(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "bounded-token-reassignment.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.completed_quran_prefix_split",
        lambda *_args, **_kwargs: None,
    )
    words = "هذا بيان واضح للناس في أمر دينهم وفي صلاح دنياهم".split()
    starts = [0.2 + index * 0.4 for index in range(len(words))]
    tokens = [
        StableAsrToken(
            text=word,
            start_seconds=start,
            end_seconds=start + 0.25,
            posterior=0.9,
        )
        for word, start in zip(words, starts, strict=True)
    ]

    async def exercise():
        await pipeline.pause_candidate(session.id, 1.8, 2.55)
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(words),
                stable_text=" ".join(words),
                stable_tokens=tokens,
                final=True,
                provider="nemotron:test",
                start_seconds=0,
                end_seconds=5,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert segments == []
    draft = store.live_draft(session.id)
    assert draft is not None
    assert draft.finalized_text == " ".join(words)


def test_token_timeline_keeps_pause_until_next_manager_supplies_right_context(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "cross-manager-token-timeline.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )
    left_words = (
        "الحمد لله رب العالمين نحمده ونستعينه ونستغفره ونتوب إليه " "في كل حين"
    ).split()
    first_words = [*left_words, "ما", "يفتح"]
    second_words = "الله للناس من رحمة".split()
    left_starts = [0.2 + index * 0.4 for index in range(len(left_words))]
    first_starts = [*left_starts, left_starts[-1] + 1.1, left_starts[-1] + 1.45]
    second_starts = [first_starts[-1] + 0.35 * (index + 1) for index in range(4)]

    def timed(words, starts):
        return [
            StableAsrToken(
                text=word,
                start_seconds=start,
                end_seconds=start + 0.25,
                posterior=0.9,
            )
            for word, start in zip(words, starts, strict=True)
        ]

    async def exercise():
        await pipeline.pause_candidate(
            session.id,
            left_starts[-1] + 0.25,
            first_starts[len(left_words)],
        )
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(first_words),
                stable_text=" ".join(first_words),
                stable_tokens=timed(first_words, first_starts),
                final=True,
                provider="nemotron:manager-a",
                start_seconds=0,
                end_seconds=first_starts[-1] + 0.3,
                boundary_reason="forced",
            ),
            wait_for_continuation=True,
        )
        assert store.segments(session.id) == []
        await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(second_words),
                stable_text=" ".join(second_words),
                stable_tokens=timed(second_words, second_starts),
                final=True,
                provider="nemotron:manager-b",
                start_seconds=4.65,
                end_seconds=second_starts[-1] + 0.3,
                boundary_reason="silence",
            ),
            wait_for_continuation=True,
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert [segment.arabic_text for segment in segments] == [" ".join(left_words)]
    draft = store.live_draft(session.id)
    assert draft is not None
    assert draft.finalized_text == "ما يفتح الله للناس من رحمة"
    assert " ".join([segments[0].arabic_text, draft.finalized_text]) == " ".join(
        [*first_words, *second_words]
    )


def test_stable_partial_resolves_token_ownership_before_next_acoustic_final(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "early-token-ownership.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )
    left_words = (
        "الحمد لله رب العالمين نحمده ونستعينه ونستغفره ونتوب إليه " "في كل حين"
    ).split()
    first_words = [*left_words, "ما", "يفتح"]
    next_words = "الله للناس من رحمة".split()

    def timed(words, starts):
        return [
            StableAsrToken(
                text=word,
                start_seconds=start,
                end_seconds=start + 0.25,
                posterior=0.9,
            )
            for word, start in zip(words, starts, strict=True)
        ]

    async def exercise():
        left_starts = [0.2 + index * 0.4 for index in range(len(left_words))]
        first_starts = [
            *left_starts,
            left_starts[-1] + 1.1,
            left_starts[-1] + 1.45,
        ]
        await pipeline.pause_candidate(
            session.id,
            left_starts[-1] + 0.25,
            first_starts[len(left_words)],
        )
        current = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=" ".join(first_words),
                stable_text=" ".join(first_words),
                stable_tokens=timed(first_words, first_starts),
                final=True,
                provider="nemotron:manager-a",
                utterance_id="manager-a",
                start_seconds=0,
                end_seconds=first_starts[-1] + 0.3,
                boundary_reason="forced",
            ),
            wait_for_continuation=True,
        )
        assert current.stage == "assembling"
        await pipeline.partial(
            session.id,
            EngineHypothesis(
                text=" ".join(next_words),
                stable_text=" ".join(next_words),
                stable_tokens=timed(
                    next_words,
                    [first_starts[-1] + 0.35 * (index + 1) for index in range(4)],
                ),
                final=False,
                provider="nemotron:manager-b",
                utterance_id="manager-b",
                start_seconds=4.65,
                end_seconds=7,
            ),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    segments = store.segments(session.id)
    assert [segment.arabic_text for segment in segments] == [" ".join(left_words)]
    assert segments[0].stage != "assembling"
    draft = store.live_draft(session.id)
    assert draft is not None
    assert draft.finalized_text == "ما يفتح"
    assert draft.display_text.endswith("الله للناس من رحمة")


def test_short_truncated_handoff_fragment_waits_and_merges_without_duplication(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "truncated-handoff.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        first = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="أحمده سبحانه وأشكره وأست",
                final=True,
                provider="nemotron:manager-a",
                start_seconds=0,
                end_seconds=3.2,
                boundary_reason="silence",
                boundary_pause_seconds=1.5,
            ),
            wait_for_continuation=True,
        )
        assert first.stage == "assembling"
        assert session.id not in pipeline._semantic_settle_tasks
        merged = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="وأستعينه وأستغفره وأشهد أن لا إله إلا الله وحده لا شريك له",
                final=True,
                provider="nemotron:manager-b",
                start_seconds=2.55,
                end_seconds=8.5,
                boundary_reason="silence",
                boundary_pause_seconds=1.0,
            ),
            wait_for_continuation=True,
        )
        await pipeline.flush_semantic_unit(session.id)
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return store.segment(merged.id)

    merged = asyncio.run(exercise())
    assert merged.arabic_text == (
        "أحمده سبحانه وأشكره وأستعينه وأستغفره وأشهد أن لا إله إلا الله "
        "وحده لا شريك له"
    )
    assert "وأست وأستعينه" not in merged.arabic_text


def test_stable_continuation_partial_cancels_old_settle_timer(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "continuation-cancels-settle.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        current = await pipeline.final(
            session.id,
            EngineHypothesis(
                text="وأشهد أنه بلغ الرسالة وأدى الأمانة ونصح للأمة وجاهد في الله حق الجهاد",
                final=True,
                provider="nemotron:manager-a",
                start_seconds=0,
                end_seconds=7,
                boundary_reason="silence",
                boundary_pause_seconds=1.0,
            ),
            wait_for_continuation=True,
        )
        # A content-dependent ending may either have a cadence settle task or
        # wait solely for right context; neither representation is committed.
        assert store.live_draft(session.id) is not None
        await pipeline.partial(
            session.id,
            EngineHypothesis(
                # The first stable word alone must cancel the timer. In the
                # live trace the three-word partial arrived two milliseconds
                # after the old timer had already finalized ``حتى أتا``.
                text="حتى أتا",
                stable_text="حتى",
                final=False,
                provider="nemotron:manager-b",
                utterance_id="manager-b",
                start_seconds=6.35,
                end_seconds=8.2,
            ),
        )
        await asyncio.sleep(0)
        assert session.id not in pipeline._semantic_settle_tasks
        assert store.segment(current.id).stage == "assembling"
        draft = store.live_draft(session.id)
        assert draft is not None
        assert draft.active_utterances["manager-b"] == "حتى"

    asyncio.run(exercise())


def test_pending_manager_handoff_blocks_semantic_commit_before_first_partial(
    tmp_path,
    monkeypatch,
):
    store = LiveStore(tmp_path / "handoff-semantic-gate.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    pipeline.semantic_grace_seconds = 0.02
    monkeypatch.setattr(
        "app.live_service.references.detect_local",
        lambda text, confidence: [],
    )

    async def exercise():
        # Ownership is announced before manager A's final reaches the pipeline.
        await pipeline.acoustic_handoff_state(session.id, True)
        current = await pipeline.final(
            session.id,
            EngineHypothesis(
                text=("الحمد لله فاطر السماوات والأرض " "جاعل الملائك"),
                final=True,
                provider="nemotron:manager-a",
                start_seconds=0,
                end_seconds=8.5,
                boundary_reason="silence",
                boundary_pause_seconds=1.5,
            ),
            wait_for_continuation=True,
        )
        assert session.id not in pipeline._semantic_settle_tasks
        await asyncio.sleep(0.08)
        assert store.segment(current.id).stage == "assembling"

        await pipeline.acoustic_handoff_state(session.id, False)
        await pipeline.partial(
            session.id,
            EngineHypothesis(
                text="الملائكة رسلا أولي أجنحة",
                stable_text="الملائكة رسلا أولي أجنحة",
                final=False,
                provider="nemotron:manager-b",
                utterance_id="manager-b",
                start_seconds=7.85,
                end_seconds=10.5,
            ),
        )
        assert store.segment(current.id).stage == "assembling"

    asyncio.run(exercise())


def test_cohere_cannot_replace_owned_semantic_opening_from_audio_overlap(
    tmp_path,
):
    store = LiveStore(tmp_path / "verified-opening-anchor.sqlite3")
    session = create_session(store, asr_engine="adaptive")
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text=("حتى أتاه اليقين صلوات الله وتسليماته وتبريكاته عليه"),
            asr_provider="nemotron:test",
            stage="final",
        )
    )

    class OverlappingFinalizer:
        async def status(self):
            return {"available": True}

        async def transcribe(self, *_args):
            return EngineHypothesis(
                text="وأداه اليقين صلوات الله وتسليماته وتبريكاته عليه",
                final=True,
                provider="cohere:test",
            )

    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
        adaptive_finalizer=OverlappingFinalizer(),
    )
    pipeline._semantic_audio[segment.id] = bytearray(b"\x01\x02" * 800)

    verified, changed = asyncio.run(pipeline._maybe_adaptive_refine(segment))

    assert changed is False
    assert verified.arabic_text == segment.arabic_text
    assert verified.verification_status == "confirmed"


def test_cross_manager_token_ledger_collapses_timed_overlap(tmp_path):
    store = LiveStore(tmp_path / "token-ledger-overlap.sqlite3")
    session = create_session(store)
    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        FakeTranslations(),
        FakeRelay(),
    )
    pipeline._record_stable_tokens(
        session.id,
        [
            StableAsrToken(
                text="يزيد",
                start_seconds=1.0,
                end_seconds=1.3,
                posterior=0.82,
            )
        ],
    )
    pipeline._record_stable_tokens(
        session.id,
        [
            StableAsrToken(
                text="يَزِيدُ",
                start_seconds=1.02,
                end_seconds=1.31,
                posterior=0.91,
            )
        ],
    )

    assert len(pipeline._stable_token_ledgers[session.id]) == 1


def test_segment_processing_generation_rejects_late_model_commit(tmp_path):
    store = LiveStore(tmp_path / "generation-cas.sqlite3")
    session = create_session(store)
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="النص الأول",
            asr_provider="nemotron:test",
        )
    )
    edited = store.update_segment(
        segment.id,
        expected_revision=segment.revision,
        processing_generation=segment.processing_generation + 1,
        arabic_text="النص المصحح",
    )

    with pytest.raises(RevisionConflict):
        store.update_segment(
            segment.id,
            expected_processing_generation=segment.processing_generation,
            translations={"en": "stale result"},
        )

    assert store.segment(segment.id).arabic_text == edited.arabic_text
    assert store.segment(segment.id).translations == {}


def test_inflight_translation_is_discarded_after_source_generation_changes(tmp_path):
    store = LiveStore(tmp_path / "generation-inference.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id,
            arabic_text="النص قبل المراجعة",
            asr_provider="nemotron:test",
            stage="final",
        )
    )
    entered = asyncio.Event()
    release = asyncio.Event()

    class BarrierTranslations(FakeTranslations):
        async def translate_many(self, *args, **kwargs):
            entered.set()
            await release.wait()
            return await super().translate_many(*args, **kwargs)

    pipeline = LivePipeline(
        store,
        LiveEventBroker(store),
        BarrierTranslations(),
        FakeRelay(),
    )

    async def exercise():
        task = asyncio.create_task(pipeline.enrich(segment.id))
        await asyncio.wait_for(entered.wait(), timeout=1)
        current = store.segment(segment.id)
        store.update_segment(
            current.id,
            expected_revision=current.revision,
            processing_generation=current.processing_generation + 1,
            ready_generation=None,
            arabic_text="النص بعد المراجعة",
            translations={},
        )
        release.set()
        await asyncio.wait_for(task, timeout=1)

    asyncio.run(exercise())
    current = store.segment(segment.id)
    assert current.arabic_text == "النص بعد المراجعة"
    assert current.translations == {}
    assert current.ready_generation is None


def test_same_capture_reconnect_old_socket_cannot_expire_new_generation(monkeypatch):
    session = create_session(live_runtime.store)

    async def start_stream(_self):
        return None

    async def close_stream(self, *, drain=True):
        self._accepting = False

    monkeypatch.setattr(LiveAudioStream, "start", start_stream)
    monkeypatch.setattr(LiveAudioStream, "close", close_stream)

    async def exercise():
        stream = await live_runtime.open_audio(session, "same-id", "Studio")
        old_connection = stream.connection_generation
        reconnected = await live_runtime.open_audio(session, "same-id", "Studio")
        new_connection = reconnected.connection_generation
        assert reconnected is stream
        assert new_connection > old_connection

        await live_runtime.close_audio(
            session.id,
            "same-id",
            stopped=False,
            connection_generation=old_connection,
        )
        assert live_runtime.owns_audio(
            session.id,
            "same-id",
            stream,
            new_connection,
        )
        await live_runtime.close_audio(
            session.id,
            "same-id",
            stopped=True,
            connection_generation=new_connection,
        )

    asyncio.run(exercise())


def test_partial_dispatcher_serializes_revisions_and_rejects_older_delivery():
    delivered: list[int] = []
    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    async def callback(_utterance_id, hypothesis, _stable):
        if hypothesis.stream_revision == 1:
            first_entered.set()
            await release_first.wait()
        delivered.append(hypothesis.stream_revision)

    async def exercise():
        utterance = SimpleNamespace(
            callback_tail=None,
            delivered_revision=0,
            on_partial=callback,
        )
        WhisperKitPCMStream._dispatch_partial(
            utterance,
            "u1",
            1,
            EngineHypothesis(text="الأول", final=False, provider="test"),
            "الأول",
        )
        await first_entered.wait()
        WhisperKitPCMStream._dispatch_partial(
            utterance,
            "u1",
            2,
            EngineHypothesis(text="الأول الثاني", final=False, provider="test"),
            "الأول الثاني",
        )
        release_first.set()
        await utterance.callback_tail
        WhisperKitPCMStream._dispatch_partial(
            utterance,
            "u1",
            1,
            EngineHypothesis(text="قديم", final=False, provider="test"),
            "قديم",
        )
        await utterance.callback_tail

    asyncio.run(exercise())
    assert delivered == [1, 2]


def test_event_pages_replay_through_watermark_without_assuming_contiguous_roles(
    tmp_path,
):
    store = LiveStore(tmp_path / "event-pages.sqlite3")
    session = create_session(store)
    audience_sequences = []
    for index in range(725):
        event = store.append_event(
            session.id,
            "segment.published" if index % 3 == 0 else "asr.partial",
            {"index": index},
            audience_visible=index % 3 == 0,
        )
        if index % 3 == 0:
            audience_sequences.append(event.seq)
    _minimum, watermark = store.event_window(session.id)
    replayed = []
    cursor = 0
    while cursor < watermark:
        page = store.events_after(
            session.id,
            cursor,
            audience_only=True,
            through_seq=watermark,
            limit=37,
        )
        if not page:
            break
        replayed.extend(event.seq for event in page)
        cursor = page[-1].seq

    assert replayed == audience_sequences


def test_handoff_seed_stays_on_pcm16_sample_boundaries(tmp_path):
    store = LiveStore(tmp_path / "aligned-handoff.sqlite3")
    session = create_session(store, asr_engine="nemotron")
    speech = AdaptiveLocalSpeechSession(
        session,
        object(),
        SpeechSessionCallbacks(
            on_hypothesis=lambda _item: asyncio.sleep(0),
            on_degraded=lambda _reason: asyncio.sleep(0),
            on_recovered=lambda _component: asyncio.sleep(0),
        ),
    )
    utterance = array("h", range(-16_000, 16_000)).tobytes()  # 2 s of distinct samples
    # Decoder-derived voice timestamps are not packet aligned. A silence that
    # maps to an odd byte count used to start the next stream mid-sample:
    # every later int16 was byte-shifted noise and Nemotron emitted no words.
    for silence in (0.2, 0.20004687, 0.5433, 0.77560031):
        tail = speech._voiced_handoff_tail(utterance, silence)
        assert len(tail) % 2 == 0, silence
        assert (len(utterance) - len(tail)) % 2 == 0, silence
        # The seed must decode to the original samples, not shifted bytes.
        assert array("h", tail).tolist() == array("h", utterance[-len(tail):]).tolist()


def test_pcm_byte_conversion_is_sample_aligned():
    for seconds in (0.0, 0.00003125, 0.1, 0.5433, 1.2, 1.23456, 2.0000001, 77.56003124999997):
        assert AdaptiveLocalSpeechSession._pcm_bytes(seconds) % 2 == 0
    assert AdaptiveLocalSpeechSession._sample_floor(17_385) == 17_384
    assert AdaptiveLocalSpeechSession._sample_floor(-3) == 0


def test_pointing_at_a_caption_pauses_its_countdown_and_leaving_resumes_it(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, auto_publish_delay_seconds=30)
    pipeline = LivePipeline(store, LiveEventBroker(store), FakeTranslations(), FakeRelay())
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id, arabic_text="الحمد لله", asr_provider="test",
            stage="auto_pending", bundle_status="review_window", source_status="ready",
            translations={"en": "Praise belongs to Allah."},
            auto_publish_at=datetime.now(timezone.utc) + timedelta(seconds=0.4),
        )
    )

    async def exercise():
        pipeline._schedule_auto_publish(segment.id, segment.auto_publish_at)
        pipeline.outputs.offer(segment, "en", segment.translations["en"], status="provisional")
        pipeline.outputs.reschedule(session.id, 0.4)
        await pipeline.pause_countdown(segment.id)
        await asyncio.sleep(0.8)  # well past the original deadline
        assert store.segment(segment.id).published is False
        assert not pipeline.outputs.published(session.id)
        resumed = await pipeline.resume_countdown(segment.id)
        assert not pipeline.outputs.published(session.id)
        # It continues from the time left (at least 1 s), not a fresh window.
        left = (resumed.auto_publish_at - datetime.now(timezone.utc)).total_seconds()
        assert 0.5 < left <= 1.05
        await asyncio.sleep(1.3)
        assert pipeline.outputs.published(session.id)[0].text == segment.translations["en"]
        pipeline.clear_session_transient(session.id)

    asyncio.run(exercise())
    assert store.segment(segment.id).published is True


def test_a_countdown_pause_expires_if_the_studio_disappears(tmp_path, monkeypatch):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, auto_publish_delay_seconds=30)
    pipeline = LivePipeline(store, LiveEventBroker(store), FakeTranslations(), FakeRelay())
    monkeypatch.setattr("app.live_service.ATTENTION_LEASE_SECONDS", 0.3)
    segment = store.create_segment(
        LiveSegment(
            session_id=session.id, arabic_text="الحمد لله", asr_provider="test",
            stage="auto_pending", bundle_status="review_window", source_status="ready",
            translations={"en": "Praise belongs to Allah."},
            auto_publish_at=datetime.now(timezone.utc) + timedelta(seconds=0.2),
        )
    )

    async def exercise():
        pipeline._schedule_auto_publish(segment.id, segment.auto_publish_at)
        await pipeline.pause_countdown(segment.id)  # never followed by a resume
        await asyncio.sleep(1.8)
        pipeline.clear_session_transient(session.id)

    asyncio.run(exercise())
    assert store.segment(segment.id).published is True


def test_pointing_at_a_held_caption_keeps_the_feed_waiting_for_the_reviewer(tmp_path, monkeypatch):
    # Low confidence stands in for a reason that still holds a caption (a
    # moderator's hold): these tests are about the hold queue itself.
    monkeypatch.setattr("app.live_service.HOLD_REASONS", HOLD_REASONS | {"low_asr_confidence"})
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, auto_publish_delay_seconds=30)
    pipeline = LivePipeline(store, LiveEventBroker(store), FakeTranslations(), FakeRelay())
    monkeypatch.setattr("app.live_service.references.detect_local", lambda text, confidence: [])

    async def exercise():
        held = await pipeline.final(
            session.id,
            EngineHypothesis(text="مقطع غير مؤكد", final=True, provider="test-asr", confidence=0.4),
        )
        later = await pipeline.final(
            session.id,
            EngineHypothesis(text="مقطع لاحق جاهز", final=True, provider="test-asr", confidence=0.9),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        await pipeline.update_publication_delay(session.id, 0)
        await pipeline.pause_countdown(held.id)
        # Longer than the steps above can take on a slow computer: the hold
        # counts from when the caption was ready.
        pipeline.review_hold_max_seconds = 1.0
        await asyncio.sleep(1.2)
        await pipeline._flush_publication_queue(session.id)
        assert store.segment(later.id).published is False  # reviewer is looking
        await pipeline.resume_countdown(held.id)
        # The time spent looking does not count against the hold.
        assert store.segment(later.id).published is False
        await asyncio.sleep(1.2)
        await pipeline._flush_publication_queue(session.id)
        assert store.segment(later.id).published is True
        pipeline.clear_session_transient(session.id)

    asyncio.run(exercise())


def test_a_wedged_nemotron_sidecar_is_restarted_and_the_audio_replayed(tmp_path):
    # Seen live under memory pressure: Nemotron's decoders stay stuck, every
    # new stream fails, the WhisperKit backup is not installed, and captions
    # stopped for the rest of the session. The stream must restart the
    # sidecar itself and replay the audio it retained.
    store = LiveStore(tmp_path / "wedged.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    replayed: list[int] = []
    restarts: list[bool] = []

    class WedgedEngine:
        async def push(self, _pcm, _seq=None):
            raise RuntimeError("Nemotron stream did not start in time")

        async def close(self):
            return None

    class HealthyEngine:
        async def push(self, _pcm, seq=None):
            replayed.append(seq)

        async def close(self):
            return None

    class NemotronClient:
        healthy = False

        async def restart_sidecar(self):
            restarts.append(True)
            NemotronClient.healthy = True
            return True

    class Factory:
        nemotron_client = NemotronClient()
        backup_attempts = 0

        async def create(self, session, _callbacks, **_kwargs):
            if session.asr_engine == "whisperkit" or _kwargs.get("prefer_whisperkit"):
                Factory.backup_attempts += 1
                raise RuntimeError("WhisperKit is not installed")
            return HealthyEngine() if NemotronClient.healthy else WedgedEngine()

    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())

    async def exercise():
        stream = LiveAudioStream(session, pipeline, broker, Factory())
        await stream.start()
        for seq in range(6):
            await stream.push(seq, bytes([seq, 0]) * 1600)
        for _ in range(200):
            if replayed[-1:] == [5]:
                break
            await asyncio.sleep(0.05)
        await stream.close()

    asyncio.run(exercise())
    assert restarts == [True]
    assert Factory.backup_attempts <= 1  # an unavailable backup is not retried in a loop
    assert sorted(set(replayed)) == [0, 1, 2, 3, 4, 5]


def test_a_decoder_stuck_mid_sentence_is_restarted_while_audio_keeps_arriving(tmp_path, monkeypatch):
    # Seen live: Nemotron stopped answering in a sentence hand-off. Audio was
    # still accepted and acknowledged, so nothing noticed for 35 minutes. The
    # stream must notice the silent decoder and restart it with replay.
    monkeypatch.setattr("app.live_service.ENGINE_STALL_SECONDS", 0.5)
    store = LiveStore(tmp_path / "stuck.sqlite3")
    session = create_session(store)
    broker = LiveEventBroker(store)
    engines: list[object] = []

    class StuckEngine:
        def __init__(self, callbacks):
            self.callbacks = callbacks
            self.pushed: list[int] = []

        async def push(self, _pcm, seq=None):
            if not self.pushed:
                await self.callbacks.on_speech_started(0.0)  # mid-sentence, then nothing
            self.pushed.append(seq)

        async def close(self):
            return None

    class Factory:
        async def create(self, _session, callbacks, **_kwargs):
            engine = StuckEngine(callbacks)
            engines.append(engine)
            return engine

    pipeline = LivePipeline(store, broker, FakeTranslations(), FakeRelay())

    async def exercise():
        stream = LiveAudioStream(session, pipeline, broker, Factory())
        await stream.start()
        seq = 0
        for _ in range(60):  # ~3 s of live audio
            await stream.push(seq, bytes([1, 0]) * 1600)
            seq += 1
            await asyncio.sleep(0.05)
            if len(engines) > 1:
                break
        await stream.close(drain=False)

    asyncio.run(exercise())
    assert len(engines) >= 2, "the stuck decoder was never replaced"
    assert engines[1].pushed[0] == 0  # the replacement got the retained audio replayed
    reasons = [
        event.payload.get("reason")
        for event in store.events_after(session.id, 0)
        if event.type == "pipeline.degraded"
    ]
    assert "speech_engine:stalled" in reasons


def test_a_two_word_phrase_is_not_cited_as_quran():
    # Seen live: "أو نذراً" in ordinary speech was shown as Quran 77:6.
    text = "صلاة كانت أو دعاء أو ذبحا أو نذراً أو توكلا أو رجاء"
    candidates = references.detect_local(text, 0.90)
    resolved = LivePipeline._resolve_live_references(
        text,
        [LivePipeline._to_live_reference(text, c) for c in candidates if c.kind == "quran"],
    )
    assert not [item.reference for item in resolved if item.accepted or item.display_verified]


def test_default_mode_publishes_everything_and_marks_only_evidence_of_errors(tmp_path, monkeypatch):
    # Other people run the system without watching it: nothing waits for a
    # reviewer. A translation that lost a role is published, marked; a
    # language no engine could translate does not hold the caption back; a
    # low-confidence caption alone is not marked.
    from app.caption_outputs import output_status

    store = LiveStore(tmp_path / "default-mode.sqlite3")
    session = create_session(store, target_locales=["en", "de"])
    broker = LiveEventBroker(store)

    class MixedTranslations:
        async def translate_many(self, text, *args, **kwargs):
            if "أم" in text:
                warning = TranslationWarning(code="missing_role", message="Translation may omit the role أم",
                                             source_text="أم", start_char=4, end_char=6)
                return TranslationBatchResult(
                    translations={"de": "Die Mutter des Kindes ging nach Hause."},
                    providers={"de": "deepl"}, latencies_ms={"de": 1},
                    errors={"en": "deepl: translation needs review"},
                    drafts={"en": "The guardian went home."}, warnings={"en": [warning]},
                )
            return TranslationBatchResult(
                translations={"en": "Patience is light."}, providers={"en": "deepl"}, latencies_ms={"en": 1},
                errors={"de": "every engine failed"},
            )

    pipeline = LivePipeline(store, broker, MixedTranslations(), FakeRelay())
    monkeypatch.setattr("app.live_service.references.detect_local", lambda text, confidence: [])

    async def exercise():
        drafted = await pipeline.final(session.id, EngineHypothesis(
            text="ذهبت أم الطفل إلى البيت", final=True, provider="nemotron:test", confidence=0.95))
        partial = await pipeline.final(session.id, EngineHypothesis(
            text="إن الصبر نور", final=True, provider="nemotron:test", confidence=0.4))
        await asyncio.gather(*list(pipeline._enrichment_tasks))
        return store.segment(drafted.id), store.segment(partial.id)

    drafted, partial = asyncio.run(exercise())
    assert drafted.published and drafted.translations["en"] == "The guardian went home."
    assert output_status(drafted) == "unverified"  # evidence: a role was lost
    assert partial.published and partial.translations == {"en": "Patience is light."}
    assert output_status(partial) == "verified"  # low confidence alone is not marked


def test_a_misheard_negation_in_a_quoted_verse_is_corrected_from_its_source():
    # "لا" heard in a verse that has none would invert its meaning. When the
    # rest of the quotation matches, the verse's own wording is shown.
    assert LivePipeline._only_negation_differs(
        "إن الله لا يأمر بالعدل والإحسان وإيتاء ذي القربى",
        "إن الله يأمر بالعدل والإحسان وإيتاء ذي القربى",
    )
    assert LivePipeline._only_negation_differs(
        "وما خلقت الجن والإنس لا يعبدون ربهم وحده",
        "وما خلقت الجن والإنس ليعبدون ربهم وحده",
    )  # لا يعبدون heard for ليعبدون
    # A different quotation is not "only a negation".
    assert not LivePipeline._only_negation_differs(
        "إن الله لا يحب المعتدين ويحب المحسنين دائما",
        "إن الله يأمر بالعدل والإحسان وإيتاء ذي القربى",
    )
    text = "إن الله لا يأمر بالعدل والإحسان وإيتاء ذي القربى"
    candidates = references.detect_local(text, 0.90)
    resolved = LivePipeline._resolve_live_references(
        text, [LivePipeline._to_live_reference(text, c) for c in candidates if c.kind == "quran"],
    )
    verse = [item for item in resolved if item.reference == "16:90"]
    assert verse and verse[0].accepted
    corrected, _ = LivePipeline._apply_automatic_arabic(text, resolved)
    assert "لا يأمر" not in corrected

@pytest.mark.parametrize("held", [False, True])
def test_a_translation_correction_shows_at_once_unless_the_caption_is_on_hold(tmp_path, held):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en"])
    pipeline = LivePipeline(store, LiveEventBroker(store), FakeTranslations(), FakeRelay())
    item = store.create_segment(LiveSegment(
        session_id=session.id, arabic_text="الحمد لله", asr_provider="test",
        stage="published", bundle_status="published", published=True,
        ready_generation=1, translations={"en": "Original"},
        review_reasons=["moderator_hold"] if held else [],
    ))
    pipeline.outputs.offer(item, "en", "Original", status="verified", manual=True)

    async def exercise():
        edited = await pipeline.revise(item.id, None, "Corrected", None, item.revision)
        pipeline.outputs.flush(session.id)
        shown = "Original" if held else "Corrected"
        assert [o.text for o in pipeline.outputs.published(session.id)] == [shown]
        await pipeline.publish_segment(item.id, edited.revision)
        assert [o.text for o in pipeline.outputs.published(session.id)] == ["Corrected"]

    asyncio.run(exercise())


def test_rejected_revision_preserves_publication_timer(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, target_locales=["en"])
    pipeline = LivePipeline(store, LiveEventBroker(store), FakeTranslations(), FakeRelay())
    deadline = datetime.now(timezone.utc) + timedelta(milliseconds=50)
    item = store.create_segment(LiveSegment(
        session_id=session.id, arabic_text="الحمد لله", asr_provider="test",
        stage="auto_pending", bundle_status="review_window", auto_publish_at=deadline,
        ready_generation=1, translations={"en": "Original"},
    ))

    async def exercise():
        store.update_segment(item.id, translations={"en": "Current"})
        pipeline._schedule_auto_publish(item.id, deadline)
        timer = pipeline._auto_publish_tasks[item.id]
        with pytest.raises(RevisionConflict):
            await pipeline.revise(item.id, None, "Stale", None, item.revision)
        await asyncio.wait_for(timer, 2)
        assert store.segment(item.id).published
        assert [o.text for o in pipeline.outputs.published(session.id)] == ["Current"]

    asyncio.run(exercise())


def test_end_pressed_during_a_translation_is_not_reported_as_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("app.live_service.references.detect_local", lambda text, confidence: [])
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store, auto_publish_delay_seconds=0)
    store.set_session_status(session.id, "live")

    class EndsWhileTranslating(FakeTranslations):
        async def translate_many(self, *args, **kwargs):
            store.set_session_status(session.id, "ending")
            return await super().translate_many(*args, **kwargs)

    pipeline = LivePipeline(store, LiveEventBroker(store), EndsWhileTranslating(), FakeRelay())

    async def exercise():
        await pipeline.final(
            session.id,
            EngineHypothesis(text="هذا مثال واضح يبين المقصود", final=True, provider="test-asr", confidence=0.95),
        )
        await asyncio.gather(*list(pipeline._enrichment_tasks))

    asyncio.run(exercise())
    caption = store.segments(session.id)[0]
    assert caption.review_reasons == ["session_ended_before_publication"]
    assert caption.translations and not caption.published
    assert not [e for e in store.events_after(session.id, 0) if e.type == "pipeline.degraded"]


def test_previous_captions_come_in_speech_order_and_stop_at_the_caption(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    captions = [
        store.create_segment(
            LiveSegment(
                session_id=session.id, arabic_text=str(i), asr_provider="test", start_seconds=i, end_seconds=i + 1
            )
        )
        for i in (3, 0, 2, 1, 4)  # stored out of order: slow checks finish late
    ]
    assert [s.arabic_text for s in store.previous_segments(captions[0], 2)] == ["1", "2"]
    assert [s.arabic_text for s in store.previous_segments(captions[0], 20)] == ["0", "1", "2"]
    assert store.previous_segments(captions[1], 20) == []


def test_previous_live_captions_use_commit_order_and_isolate_sessions(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    session = create_session(store)
    other = create_session(store)
    def add(s, seq, seconds):
        return store.create_segment(LiveSegment(
            session_id=s.id, asr_provider="test", semantic_sequence=seq,
            arabic_text="caption", start_seconds=seconds, end_seconds=seconds + 1,
        ))
    add(session, None, 0)
    add(session, 1, 30)
    add(other, 3, 5)
    add(session, 4, 20)
    add(session, 2, 10)
    current = add(session, 5, 1)
    assert [s.semantic_sequence for s in store.previous_segments(current, 2)] == [2, 4]
    assert [s.semantic_sequence for s in store.previous_segments(current, 20)] == [1, 2, 4]


def test_automatic_translation_is_ready_only_with_an_engine_it_really_uses(monkeypatch):
    for name in ("ACCOUNT_ID", "API_KEY", "PROFILE_ID"):
        monkeypatch.setenv(f"SMARTCAT_{name}", "test")
    provider = TranslationProviderSet()
    local = {"available": True, "license_accepted": False}

    async def local_status():
        return local

    monkeypatch.setattr(provider, "local_status", local_status)
    ready = lambda mode: asyncio.run(provider.engine_ready("auto", mode))  # noqa: E731
    # Smartcat is chosen by hand only; the local model needs its license first.
    assert not ready("cloud_allowed") and not ready("local_only")
    local["license_accepted"] = True
    assert ready("cloud_allowed") and ready("local_only")
