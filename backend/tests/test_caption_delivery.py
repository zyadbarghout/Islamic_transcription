"""Focused runtime invariants; no model downloads, audio files, or WER benchmark."""
import asyncio
from io import BytesIO
from zipfile import ZipFile

from app.caption_outputs import CaptionOutputs, MediaClockAnchor, output_status
from app.inference_scheduler import InferenceGate
from app.live_broker import LiveEventBroker
from app.live_exports import subtitle_text
from app.live_models import AsrCandidate, EngineHypothesis, LiveDraft, LiveSegment, LiveSessionCreate
from app.live_store import LiveStore
from app.review_corrections import alternative_phrase, rebase_candidates


def setup_store(tmp_path, **settings):
    # These delivery invariants exercise early publication on the adaptive
    # path; the production default for adaptive is verified delivery.
    settings.setdefault("asr_engine", "adaptive")
    settings.setdefault("caption_delivery", "early")
    store = LiveStore(tmp_path / "live.sqlite")
    session = store.create_session(LiveSessionCreate(title="Rehearsal", speaker="Test", target_locales=["en", "de"], **settings), selected_asr="test", selected_translation="test")
    broker = LiveEventBroker(store)
    return store, session, broker, CaptionOutputs(store, broker)


def caption(store, session, text="هذا مثال واضح يبين المقصود من الكلام", **kwargs):
    return store.create_segment(LiveSegment(session_id=session.id, arabic_text=text, asr_provider="test", start_seconds=1, end_seconds=4, **kwargs))


def test_independent_languages_order_corrections_and_reopen(tmp_path):
    store, session, broker, outputs = setup_store(tmp_path)
    first, second = caption(store, session), caption(store, session)
    outputs.offer(first, "en", "First", status="provisional")
    outputs.offer(second, "en", "Second", status="provisional")
    outputs.offer(second, "de", "Zweite", status="provisional")
    assert [(o.locale, o.text) for o in outputs.published(session.id)] == [("en", "First"), ("en", "Second")]
    outputs.offer(first, "de", "Erste", status="verified")
    before = next(o for o in outputs.published(session.id) if o.segment_id == first.id and o.locale == "en").published_at
    outputs.offer(first, "en", "Corrected first", status="verified")
    public = outputs.published(session.id)
    assert len(public) == 4
    corrected = next(o for o in public if o.segment_id == first.id and o.locale == "en")
    assert corrected.text == "Corrected first" and corrected.revision == 2
    assert corrected.published_at == before
    assert CaptionOutputs(LiveStore(store.path), broker).published(session.id) == public


def test_settled_outputs_are_skipped_when_correcting_an_older_caption(tmp_path, monkeypatch):
    store, session, _, outputs = setup_store(tmp_path)
    items = [caption(store, session, published=True, stage="published") for _ in range(5)]
    for item in items:
        outputs.offer(item, "en", "Original", status="verified")
    decoded = []
    decode = store._segment_from_row

    def track(row):
        decoded.append(row["id"])
        return decode(row)

    monkeypatch.setattr(store, "_segment_from_row", track)
    outputs.offer(items[1], "en", "Revised", status="reviewed")
    outputs.flush(session.id)
    assert decoded == [str(items[1].id)]
    assert any(o.segment_id == items[1].id and o.text == "Revised" for o in outputs.published(session.id))


def test_stale_generation_and_hold_do_not_publish(tmp_path):
    store, session, _, outputs = setup_store(tmp_path)
    old = caption(store, session)
    edited = store.update_segment(old.id, processing_generation=2, arabic_text="النص الجديد", review_reasons=["moderator_editing"])
    outputs.offer(old, "en", "Stale result", status="verified")
    outputs.offer(edited, "en", "New result", status="verified")
    assert not outputs.published(session.id)
    store.update_segment(old.id, review_reasons=[])
    outputs.flush(session.id)
    assert outputs.published(session.id)[0].text == "New result"


def test_output_pause_and_revoke_are_persisted(tmp_path):
    from app.live_auth import LiveAuth
    store, session, _, outputs = setup_store(tmp_path)
    store.set_output_paused(session.id, True)
    item = caption(store, session)
    outputs.offer(item, "en", "Waiting", status="provisional")
    assert not outputs.published(session.id)
    store.set_output_paused(session.id, False)
    outputs.flush(session.id)
    assert len(outputs.published(session.id)) == 1
    auth = LiveAuth()
    token = auth.issue_output(session.id, 0)
    assert auth.output_allowed(token, session.id, 0)
    assert not auth.audience_allowed(token, session.id)
    changed = store.revoke_output_tokens(session.id)
    assert not auth.output_allowed(token, session.id, changed.output_token_version)


def test_review_delay_immediate_reschedule(tmp_path):
    async def run():
        store, session, _, outputs = setup_store(tmp_path, auto_publish_delay_seconds=30)
        item = caption(store, session)
        outputs.offer(item, "en", "Waiting", status="provisional")
        assert not outputs.published(session.id)
        outputs.reschedule(session.id, 0)
        assert outputs.published(session.id)[0].text == "Waiting"
        outputs.close_session(session.id)
    asyncio.run(run())


def test_ending_blocks_delayed_and_late_outputs(tmp_path):
    async def run():
        store, session, _, outputs = setup_store(tmp_path, auto_publish_delay_seconds=30)
        item = caption(store, session)
        outputs.offer(item, "en", "Waiting", status="provisional")
        store.set_session_status(session.id, "ending")
        outputs.reschedule(session.id, 0)
        assert session.id not in outputs._timers
        store.set_session_status(session.id, "ended")
        outputs.offer(item, "de", "Late", status="verified", manual=True)
        assert not outputs.published(session.id)
    asyncio.run(run())


def test_subtitles_use_speech_time_offset_and_drift(tmp_path):
    store, session, _, _ = setup_store(tmp_path)
    item = caption(store, session, translations={"en": "Good morning", "de": "Guten Morgen"})
    markers = [MediaClockAnchor(session_seconds=0, media_seconds=10), MediaClockAnchor(session_seconds=10, media_seconds=21)]
    srt = subtitle_text([item], "de", "srt", anchors=markers, offset_seconds=2)
    assert "00:00:13,100 --> 00:00:16,400" in srt
    assert "Guten Morgen" in srt
    assert subtitle_text([item], "en", "vtt").startswith("WEBVTT\n")


def test_subtitles_at_seek_use_each_side_of_the_recording_clock(tmp_path):
    store, session, _, _ = setup_store(tmp_path)
    before = caption(store, session, translations={"en": "Before"})
    after = before.model_copy(update={"start_seconds": 4, "end_seconds": 5, "translations": {"en": "After"}})
    for jump in (1, 58):
        anchors = [MediaClockAnchor(session_seconds=0, media_seconds=50, epoch="first"),
                   MediaClockAnchor(session_seconds=4, media_seconds=jump, epoch="second")]
        for fmt, sep in (("srt", ","), ("vtt", ".")):
            text = subtitle_text([before, after], "en", fmt, anchors=anchors)
            assert f"00:00:51{sep}000 --> 00:00:54{sep}000\nBefore" in text
            assert f"00:00:{jump:02}{sep}000 --> 00:00:{jump + 1:02}{sep}000\nAfter" in text


def test_pending_start_cancellation_and_correction_fairness():
    async def run():
        gate = InferenceGate()
        order = []
        async def work(name, priority):
            async with gate.lease(priority):
                order.append(name)
        async with gate.lease():
            cancelled = asyncio.create_task(work("cancelled", 0))
            await asyncio.sleep(0)
            cancelled.cancel()
            await asyncio.gather(cancelled, return_exceptions=True)
            tasks = [asyncio.create_task(work(str(i), 0)) for i in range(5)]
            tasks.append(asyncio.create_task(work("correction", 1)))
            tasks.append(asyncio.create_task(work("suggestion", 2)))
            await asyncio.sleep(0)
        await asyncio.gather(*tasks)
        assert "cancelled" not in order
        assert order.index("correction") < 5
        assert order[-1] == "suggestion"
        assert not gate._waiters and not gate._active
    asyncio.run(run())


def test_partial_prefix_commit_and_later_final_keep_ownership(tmp_path):
    from app.live_service import LivePipeline
    from app.semantic_boundaries import score_boundary
    store, session, broker, _ = setup_store(tmp_path, asr_engine="whisperkit")
    pipeline = LivePipeline(store, broker, None, None)
    prefix = "إن الحمد لله نحمده ونستعينه ونستغفره ونعوذ بالله من شرور أنفسنا ومن سيئات أعمالنا"
    tail = "أما بعد فإن أصدق الحديث كتاب الله"
    text = prefix + " " + tail
    draft = store.save_live_draft(LiveDraft(session_id=session.id, active_utterances={"live": text}, start_seconds=0, end_seconds=12))
    pipeline._semantic_audio[session.id] = bytearray(12 * 32000)
    pipeline._semantic_audio_start_seconds[session.id] = 0
    result = pipeline._commit_draft_locked(session.id, split_index=len(prefix.split()), decision=score_boundary(prefix), boundary_seconds=8)
    assert result is not None
    committed, remainder = result
    assert committed.arabic_text == prefix
    assert pipeline._draft_display_text(remainder) == tail
    assert remainder.committed_prefixes["live"] == prefix
    hypothesis = EngineHypothesis(text=text, final=True, provider="test", utterance_id="live", start_seconds=0, end_seconds=12)
    final_draft = pipeline._save_final_draft_locked(session.id, hypothesis, text)
    assert pipeline._draft_display_text(final_draft) == tail
    assert len(pipeline._semantic_audio[session.id]) + len(pipeline._semantic_audio[committed.id]) >= 12 * 32000
    pipeline.clear_session_transient(session.id)


def test_complete_live_prefix_remains_owned_until_acoustic_final(tmp_path):
    from app.live_service import LivePipeline
    from app.semantic_boundaries import score_boundary
    store, session, broker, _ = setup_store(tmp_path, asr_engine="whisperkit")
    pipeline = LivePipeline(store, broker, None, None)
    text = "إن الحمد لله نحمده ونستعينه ونستغفره"
    store.save_live_draft(LiveDraft(
        session_id=session.id, active_utterances={"live": text},
        start_seconds=0, end_seconds=5,
    ))
    result = pipeline._commit_draft_locked(
        session.id, split_index=len(text.split()), decision=score_boundary(text),
    )
    assert result is not None
    _, remainder = result
    assert remainder is not None
    assert remainder.committed_prefixes["live"] == text
    assert not pipeline._draft_display_text(remainder)
    final = pipeline._save_final_draft_locked(
        session.id,
        EngineHypothesis(
            text=text, final=True, provider="test", utterance_id="live",
            start_seconds=0, end_seconds=5,
        ),
        text,
    )
    assert not pipeline._draft_display_text(final)
    pipeline.clear_session_transient(session.id)


def test_checkpoint_final_retires_covered_partial_from_prior_manager(tmp_path):
    from app.live_service import LivePipeline
    store, session, broker, _ = setup_store(tmp_path, asr_engine="adaptive")
    pipeline = LivePipeline(store, broker, None, None)
    opening = "إن الحمد لله نحمده ونستعينه ونستغفره ونعوذ بالله من شرور أنفسنا"
    pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text=opening, stable_text=opening, final=False, provider="nemotron",
        utterance_id="old-manager", start_seconds=0, end_seconds=20,
    ))
    pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text="أما بعد فاتقوا الله", stable_text="أما بعد فاتقوا الله", final=False,
        provider="nemotron", utterance_id="standby", start_seconds=19.5,
        end_seconds=22,
    ))
    final = pipeline._save_final_draft_locked(session.id, EngineHypothesis(
        text=opening, final=True, provider="cohere", utterance_id="checkpoint",
        start_seconds=0, end_seconds=20,
    ), opening)
    assert "old-manager" not in final.active_utterances
    assert final.active_utterances["standby"] == "أما بعد فاتقوا الله"
    assert pipeline._draft_display_text(final) == opening + " أما بعد فاتقوا الله"
    pipeline.clear_session_transient(session.id)


def test_standby_partial_rebinds_cumulative_text_before_final(tmp_path):
    from app.live_service import LivePipeline
    store, session, broker, _ = setup_store(tmp_path, asr_engine="adaptive")
    pipeline = LivePipeline(store, broker, None, None)
    opening = "إن الحمد لله نحمده ونستعينه ونستغفره ونعوذ بالله من شرور أنفسنا"
    pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text=opening, stable_text=opening, final=False, provider="nemotron",
        utterance_id="primary", start_seconds=0, end_seconds=29,
    ))
    draft = pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text=opening, stable_text=opening, final=False, provider="nemotron",
        utterance_id="standby", start_seconds=27, end_seconds=29.2,
    ))
    assert draft is not None
    assert list(draft.active_utterances) == ["standby"]
    assert pipeline._draft_display_text(draft) == opening
    assert pipeline._active_utterance_ranges[session.id]["standby"][0] == 0
    stale = pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text=opening, stable_text=opening, final=False, provider="nemotron",
        utterance_id="primary", start_seconds=0, end_seconds=29.5,
    ))
    assert stale is not None and list(stale.active_utterances) == ["standby"]
    pipeline.clear_session_transient(session.id)


def test_rebound_standby_does_not_repeat_the_retired_managers_final(tmp_path):
    from app.live_service import LivePipeline
    store, session, broker, _ = setup_store(tmp_path, asr_engine="adaptive")
    pipeline = LivePipeline(store, broker, None, None)
    opening = "إن الحمد لله نحمده ونستعينه ونستغفره ونعوذ بالله من شرور أنفسنا"
    continuation = "ومن سيئات أعمالنا"
    pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text=opening, stable_text=opening, final=False, provider="nemotron",
        utterance_id="primary", start_seconds=0, end_seconds=29,
    ))
    pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text=opening, stable_text=opening, final=False, provider="nemotron",
        utterance_id="standby", start_seconds=27, end_seconds=31,
    ))
    # The retired primary still delivers its final for the same words, while
    # the standby manager already holds speech beyond that final's end.
    final = pipeline._save_final_draft_locked(session.id, EngineHypothesis(
        text=opening, stable_text=opening, final=True, provider="nemotron",
        utterance_id="primary", start_seconds=0, end_seconds=29,
    ), opening)
    assert pipeline._draft_display_text(final).split() == opening.split()
    later = pipeline._save_partial_draft_locked(session.id, EngineHypothesis(
        text=f"{opening} {continuation}", stable_text=f"{opening} {continuation}",
        final=False, provider="nemotron", utterance_id="standby",
        start_seconds=27, end_seconds=33, stream_revision=1,
    ))
    assert later is not None
    assert pipeline._draft_display_text(later).split() == f"{opening} {continuation}".split()
    pipeline.clear_session_transient(session.id)


def test_rebase_keeps_only_unresolved_corrections():
    old = "قال أحمد إن الخبر صحيح اليوم"
    candidate = AsrCandidate(text="قال محمد إن الخبر سليم اليوم", provider="cohere", selected=False)
    rebased = rebase_candidates(old, "قال محمد إن الخبر صحيح اليوم", [candidate])
    assert rebased and rebased[0].text == "قال محمد إن الخبر سليم اليوم"


def test_existing_asr_phrase_applies_all_changes_together():
    source = "قال أحمد إن الخبر صحيح اليوم"
    candidate = "قال محمد إن الخبر سليم اليوم"
    start, end = source.index("أحمد"), source.index(" اليوم")
    replacement = alternative_phrase(source, candidate, start, end)
    assert replacement == "محمد إن الخبر سليم"
    assert source[:start] + replacement + source[end:] == candidate
    assert alternative_phrase("abcd", "xyz", 1, 3) is None


def test_checkpoint_verification_precedes_commit_and_is_not_repeated(tmp_path):
    from app.live_service import LivePipeline
    from app.semantic_boundaries import score_boundary
    async def run():
        store, session, broker, _ = setup_store(tmp_path)
        class Finalizer:
            calls = 0
            async def transcribe(self, *_args):
                self.calls += 1
                return EngineHypothesis(text="الحمد لله رب العالمين والصلاة والسلام على رسول الله", final=True, provider="cohere:test")
        finalizer = Finalizer()
        pipeline = LivePipeline(store, broker, None, None, finalizer)
        # Per-checkpoint verification is off in production; exercised directly here.
        pipeline.checkpoint_verification_enabled = True
        hypothesis = EngineHypothesis(text="الحمد لله رب العالمين والصلاة على رسول الله", final=True,
            provider="nemotron:test", start_seconds=0, end_seconds=4, utterance_id="part-1")
        pipeline._pending_final_audio[(session.id, "part-1")] = bytearray(4 * 32000)
        pipeline._pending_final_audio_start[(session.id, "part-1")] = 0
        checked = await pipeline.verify_acoustic_checkpoint(session.id, hypothesis)
        assert checked.checkpoint_verification == "replaced"
        assert "والسلام" in checked.text and finalizer.calls == 1
        draft = pipeline._save_final_draft_locked(session.id, checked, checked.text)
        pipeline._attach_semantic_audio(session.id, session.id, "part-1")
        committed, _ = pipeline._commit_draft_locked(session.id, split_index=len(checked.text.split()),
            decision=score_boundary(checked.text), boundary_seconds=4)
        assert committed.verification_status == "replaced"
        assert committed.stage_timings_ms["cohere_checkpoint_count"] == 1
        await pipeline._maybe_adaptive_refine(committed)
        assert finalizer.calls == 1
        assert committed.id not in pipeline._semantic_audio
        pipeline.clear_session_transient(session.id)
        assert not pipeline._checkpoint_tails
    asyncio.run(run())


def test_cropped_verification_audio_cannot_confirm_complete_source(tmp_path):
    from app.live_service import LivePipeline
    async def run():
        store, session, broker, _ = setup_store(tmp_path)
        item = caption(store, session, verification_status="pending")
        class Finalizer:
            async def status(self): raise AssertionError("A cropped interval must not be verified")
        pipeline = LivePipeline(store, broker, None, None, Finalizer())
        retained = bytearray(32000)
        pipeline._semantic_audio[item.id] = retained
        pipeline._semantic_audio_start_seconds[item.id] = 2  # caption spans 1–4s
        updated, changed = await pipeline._maybe_adaptive_refine(item)
        assert not changed
        assert updated.verification_status == "review_required"
        assert "asr_audio_gap" in updated.review_reasons
        assert updated.stage_timings_ms["verification_missing_prefix_ms"] == 1000
        assert updated.stage_timings_ms["verification_missing_suffix_ms"] == 1000
        assert not retained and not pipeline._semantic_audio_start_seconds
        pipeline.clear_session_transient(session.id)
    asyncio.run(run())


def test_per_language_reviewed_excerpts_never_expand_partial_quote():
    from app.live_service import LivePipeline
    from app.live_models import LiveReference
    text = "قول معروف"
    reference = LiveReference(kind="quran", reference="2:263", title="", confidence=1, status="verified", source_name="test", accepted=True,
        start_char=0, end_char=len(text), detected_text=text, canonical_arabic_text="قول معروف ومغفرة خير من صدقة يتبعها أذى",
        canonical_translations={"en": "The full verse", "de": "Der ganze Vers"},
        canonical_translation_replacements={"en": "Kind words"})
    sources = LivePipeline._reference_translation_sources(text, [reference], ["en", "de"])
    assert sources["en"][0] == "REFERENCESPAN1"
    assert sources["en"][1]["REFERENCESPAN1"]["en"] == "Kind words"
    assert sources["de"] == (text, {})


def test_pipeline_publishes_english_before_verification_and_german(tmp_path, monkeypatch):
    from app.live_service import LivePipeline
    from app.live_providers import TranslationBatchResult
    async def run():
        english_ready, verify_started, finish_verify, finish_german = (asyncio.Event() for _ in range(4))
        store, session, broker, outputs = setup_store(tmp_path)
        item = caption(store, session)
        calls = []
        class Translator:
            async def translate_many(self, text, session, previous_context=None, sacred_replacements=None, usage_text=None, on_locale_ready=None, **kwargs):
                calls.append(text)
                await on_locale_ready("en", "A clear example", "fake", 1)
                english_ready.set()
                await finish_german.wait()
                await on_locale_ready("de", "Ein klares Beispiel", "fake", 2)
                return TranslationBatchResult({"en": "A clear example", "de": "Ein klares Beispiel"}, {"en": "fake", "de": "fake"}, {"en": 1, "de": 2}, {})
        class Finalizer:
            async def status(self): return {"available": True}
            async def transcribe(self, *args):
                verify_started.set()
                await finish_verify.wait()
                return EngineHypothesis(text=item.arabic_text, final=True, provider="cohere:test")
        class Relay:
            async def publish(self, event): pass
        pipeline = LivePipeline(store, broker, Translator(), Relay(), Finalizer())
        monkeypatch.setattr(pipeline, "_detect_references_bounded", lambda *args: [])
        pipeline._semantic_audio[item.id] = bytearray(32000)
        task = asyncio.create_task(pipeline.enrich(item.id))
        await asyncio.wait_for(english_ready.wait(), 2)
        await asyncio.wait_for(verify_started.wait(), 2)
        assert [o.locale for o in outputs.published(session.id)] == ["en"]
        assert outputs.published(session.id)[0].status == "provisional"
        held = await pipeline.hold_auto_publish(item.id, store.segment(item.id).revision)
        assert "moderator_hold" in held.review_reasons
        finish_verify.set()
        finish_german.set()
        result = await asyncio.wait_for(task, 3)
        assert "moderator_hold" in result.review_reasons
        assert len(calls) == 1  # identical verification reuses the initial decode
        assert [o.locale for o in outputs.published(session.id)] == ["en"]
        assert not pipeline._semantic_audio
        pipeline.clear_session_transient(session.id)
    asyncio.run(run())


def test_newer_active_partial_is_not_evidence_of_repeated_audio(tmp_path):
    from app.live_service import LivePipeline
    from app.live_models import StableAsrToken
    store, session, broker, _ = setup_store(tmp_path)
    pipeline = LivePipeline(store, broker, None, None)
    store.save_live_draft(LiveDraft(
        session_id=session.id, finalized_text="هذا ذكر الله",
        active_utterances={"next": "الله أكبر والله"}, end_seconds=9,
        stage_timings_ms={"asr_finalized_through": 3000},
    ))
    hypothesis = EngineHypothesis(
        text="الله أكبر والله", final=True, provider="test", utterance_id="next",
        start_seconds=4, end_seconds=9,
        stable_tokens=[StableAsrToken(text="الله", start_seconds=4, end_seconds=4.4, stable=True)],
    )
    result = pipeline._save_final_draft_locked(session.id, hypothesis, hypothesis.text)
    assert result.finalized_text == "هذا ذكر الله الله أكبر والله"
    pipeline.clear_session_transient(session.id)


def test_output_routes_are_scoped_and_export_speech_times(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app import v2
    store, session, broker, outputs = setup_store(tmp_path)
    item = caption(store, session, translations={"en": "A timed thought"})
    outputs.offer(item, "en", "A timed thought", status="provisional")
    monkeypatch.setattr(v2, "live_runtime", SimpleNamespace(store=store, broker=broker, pipeline=SimpleNamespace(outputs=outputs)))
    app = FastAPI()
    app.include_router(v2.router)
    client = TestClient(app)
    token = v2.live_auth.issue_output(session.id, session.output_token_version)
    url = f"/api/v2/sessions/{session.id}"
    assert client.get(f"{url}/outputs?token=invalid").status_code == 401
    snapshot = client.get(f"{url}/outputs", params={"token": token}).json()
    assert snapshot["outputs"][0]["text"] == "A timed thought"
    assert "audience_token" not in snapshot["session"]
    assert "phrase_hints" not in snapshot["session"]
    with client.websocket_connect(f"{url}/events?role=output&token={token}") as socket:
        event = socket.receive_json()
        assert event["type"] == "caption.published"
        event = socket.receive_json()
        assert event["type"] == "stream.snapshot"
        assert event["payload"]["segments"] == []
        assert "phrase_hints" not in event["payload"]["session"]
    app.dependency_overrides[v2.live_auth.require_admin] = lambda: None
    subtitles = client.get(f"{url}/subtitles?locale=en&format=srt")
    assert subtitles.status_code == 200
    assert "00:00:01,000 --> 00:00:04,000" in subtitles.text
    assert client.get(f"{url}/subtitles?clock=media").status_code == 422
    store.revoke_output_tokens(session.id)
    assert client.get(f"{url}/outputs", params={"token": token}).status_code == 401


def test_legacy_output_fallback_never_exposes_managed_unpublished_candidate(tmp_path):
    store, session, _, outputs = setup_store(tmp_path, caption_delivery="verified")
    item = caption(store, session, published=True, translations={"en": "Previously broadcast"})
    assert outputs.published(session.id)[0].text == "Previously broadcast"
    store.set_output_paused(session.id, True)
    outputs.offer(item, "en", "Not broadcast", status="provisional")
    assert not outputs.published(session.id)


def test_manual_publication_releases_an_identical_held_locale(tmp_path):
    store, session, _, outputs = setup_store(tmp_path, review_policy="review_all")
    item = caption(store, session)
    outputs.offer(item, "en", "Reviewed text", status="verified")
    assert outputs.published(session.id) == []
    outputs.offer(item, "en", "Reviewed text", status="verified", manual=True)
    assert [output.text for output in outputs.published(session.id)] == ["Reviewed text"]


def test_verified_mode_shows_fast_captions_while_cohere_is_offline(tmp_path, monkeypatch):
    from app.live_service import LivePipeline
    from app.live_providers import TranslationBatchResult
    async def run():
        store, session, broker, outputs = setup_store(tmp_path, caption_delivery="verified")
        item = caption(store, session)
        class Translator:
            async def translate_many(self, text, session, *args, **kwargs):
                return TranslationBatchResult({"en": "A clear example", "de": "Ein klares Beispiel"}, {"en": "fake", "de": "fake"}, {"en": 1, "de": 1}, {})
        warmed = []
        class OfflineFinalizer:
            async def status(self): return {"available": False}
            async def warm_for_session(self, session_id): warmed.append(session_id)
            async def transcribe(self, *args): raise AssertionError("offline verifier must not be called")
        class Relay:
            async def publish(self, event): pass
        pipeline = LivePipeline(store, broker, Translator(), Relay(), OfflineFinalizer())
        monkeypatch.setattr(pipeline, "_detect_references_bounded", lambda *args: [])
        pipeline._semantic_audio[item.id] = bytearray(32000)
        result = await asyncio.wait_for(pipeline.enrich(item.id), 3)
        second = caption(store, session, text="ثم قال النبي صلى الله عليه وسلم لأصحابه")
        pipeline._semantic_audio[second.id] = bytearray(32000)
        await asyncio.wait_for(pipeline.enrich(second.id), 3)
        await asyncio.sleep(0)
        assert result.published and not result.review_reasons
        assert store.segment(second.id).published
        emitted = outputs.published(session.id)
        assert len(emitted) == 4 and all(output.status == "verified" for output in emitted)
        degraded = [e for e in store.events_after(session.id, 0) if e.type == "pipeline.degraded"]
        assert [e.payload["component"] for e in degraded] == ["asr_verification"]  # once
        assert warmed == [str(session.id)]
        pipeline.clear_session_transient(session.id)
    asyncio.run(run())


def test_a_doubtful_check_is_applied_when_obvious_and_marked_unsure_when_content_is_missing(tmp_path, monkeypatch):
    from app.live_service import LivePipeline
    from app.live_providers import TranslationBatchResult

    async def run(cohere_text):
        store, session, broker, outputs = setup_store(tmp_path / cohere_text[:4], caption_delivery="verified")
        item = caption(store, session, text="ومن تبعهم بإحسان إلى يوم الدين أما بعد ما بعد فأوصيكم أيها الناس")
        class Translator:
            async def translate_many(self, text, session, *args, **kwargs):
                return TranslationBatchResult({"en": "x", "de": "y"}, {"en": "f", "de": "f"}, {"en": 1, "de": 1}, {})
        class Finalizer:
            async def status(self): return {"available": True}
            async def transcribe(self, *args, **kwargs):
                return EngineHypothesis(text=cohere_text, final=True, provider="cohere:test",
                                        verification_content_doubt=True)
        class Relay:
            async def publish(self, event): pass
        pipeline = LivePipeline(store, broker, Translator(), Relay(), Finalizer())
        monkeypatch.setattr(pipeline, "_detect_references_bounded", lambda *args: [])
        pipeline._semantic_audio[item.id] = bytearray(32000)
        result = await asyncio.wait_for(pipeline.enrich(item.id), 3)
        pipeline.clear_session_transient(session.id)
        return result

    (tmp_path / "ومن ").mkdir(); (tmp_path / "فقال").mkdir()
    # Cohere only drops Nemotron's stutter ("أما بعد ما بعد"): the fix a
    # reviewer would click anyway is applied and the caption published.
    won = asyncio.run(run("ومن تبعهم بإحسان إلى يوم الدين أما بعد فأوصيكم أيها الناس"))
    assert won.published and "asr_verification_incomplete" not in won.review_reasons
    assert won.arabic_text.endswith("أما بعد فأوصيكم أيها الناس")
    # Cohere lacks real words ("إلى يوم الدين"): that added deletions on the
    # held-out split, so the live wording is kept. It is published at once,
    # marked unsure for the audience, rather than held back.
    missing = asyncio.run(run("ومن تبعهم بإحسان أما بعد فأوصيكم أيها الناس"))
    assert missing.published and "asr_verification_incomplete" in missing.review_reasons
    assert missing.arabic_text.endswith("أما بعد ما بعد فأوصيكم أيها الناس")
    assert output_status(missing) == "unverified"
    # Cohere opens on an unrelated word, so the live text is kept; with the
    # check in doubt, nothing verified it: published, marked unsure.
    lost = asyncio.run(run("فقالوا تبعهم بإحسان إلى يوم الدين أما بعد فأوصيكم أيها الناس"))
    assert lost.published and output_status(lost) == "unverified"


def test_a_caption_skipped_for_review_does_not_freeze_later_outputs(tmp_path):
    # The segment queue publishes later captions once a held one is skipped;
    # the per-language outputs (speech, overlay) must follow, not stay stuck
    # behind the held caption for the rest of the session.
    store, session, broker, outputs = setup_store(tmp_path, caption_delivery="verified")
    held = caption(store, session, verification_status="review_required")
    later = caption(store, session)
    outputs.offer(later, "en", "Later caption", status="verified", manual=True)
    assert outputs.published(session.id) == []  # the held caption still comes first
    store.update_segment(later.id, published=True)
    outputs.flush(session.id)
    assert [o.text for o in outputs.published(session.id)] == ["Later caption"]
    assert not store.segment(held.id).published
