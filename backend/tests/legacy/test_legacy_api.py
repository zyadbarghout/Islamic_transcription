import json
import os
from io import BytesIO
from uuid import UUID
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

# Legacy endpoints are an explicit compatibility surface in production. The
# legacy regression module opts into that surface before importing the app;
# the default runtime remains v2-only.
os.environ["ENABLE_LEGACY_API"] = "true"

from app.asr import cohere_arabic, huggingface_whisper, speechmatics
from app.evaluation import asr_metrics, reference_metrics, translation_metrics
from app.main import app, build_correction_context
from app.references import LocalReferenceStore
from app.schemas import ReferenceMatch
from app.services import asr_router, gemma_audio, normalize_arabic, references, store, translator, whisper
from app.translation.masking import replace_placeholders


client = TestClient(app)


def test_live_review_flow():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Friday Khutbah", "speaker": "Imam Ahmad", "languages": ["en", "de"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "قال الله تعالى إن مع العسر يسرا"},
    ).json()
    assert len(segment["translations"]) == 2
    assert segment["references"][0]["reference"] == "94:6"

    updated = client.patch(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}",
        json={"status": "published"},
    ).json()
    assert updated["status"] == "published"
    assert all(item["approved"] for item in updated["translations"])


def test_no_moderator_publishes_immediately():
    lecture = client.post(
        "/api/lectures",
        json={
            "title": "Automatic Session",
            "speaker": "Imam Ali",
            "source_language": "ar",
            "languages": ["en"],
            "moderator_enabled": False,
        },
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "السلام عليكم"},
    ).json()
    assert segment["status"] == "published"
    assert segment["translations"][0]["approved"] is True


def test_common_greeting_is_not_mislabeled_as_hadith():
    greeting = "السلام عليكم ورحمة الله وبركاته"
    assert references.detect(greeting) == []

    lecture = client.post(
        "/api/lectures",
        json={
            "title": "Greeting Session",
            "speaker": "Imam Ali",
            "languages": ["en"],
            "moderator_enabled": False,
        },
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": greeting},
    ).json()
    assert segment["references"] == []


def test_no_moderator_auto_accepts_high_confidence_reference_annotation():
    lecture = client.post(
        "/api/lectures",
        json={
            "title": "Automatic References",
            "speaker": "Imam Ali",
            "languages": ["en"],
            "moderator_enabled": False,
        },
    ).json()
    source = "قال الله تعالى ان مع العسر يسرى وهذا يعلمنا الصبر"
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": source, "confidence": 0.85},
    ).json()
    assert segment["arabic_text"] == source
    assert segment["references"][0]["reference"] == "94:6"
    assert segment["references"][0]["status"] == "auto_applied"
    assert segment["references"][0]["suggestion_accepted"] is True
    start = segment["references"][0]["start_char"]
    end = segment["references"][0]["end_char"]
    assert source[start:end] == segment["references"][0]["detected_text"]

    hadith_source = (
        "قال النبي صلى الله عليه وسلم من كان يؤمن بالله واليوم الآخر فليقل خيرا أو ليصمت"
    )
    hadith = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": hadith_source, "confidence": 0.85},
    ).json()
    assert len(hadith["references"]) == 1
    assert hadith["references"][0]["kind"] == "hadith"
    assert hadith["references"][0]["status"] == "auto_applied"


def test_automatic_reference_threshold_defaults_to_eighty_percent_and_is_editable():
    lecture = client.post(
        "/api/lectures",
        json={
            "title": "Threshold Session",
            "speaker": "Imam Ali",
            "languages": ["en"],
            "moderator_enabled": False,
        },
    ).json()
    assert lecture["reference_auto_accept_threshold"] == 0.8
    assert lecture["auto_segmentation_pause_seconds"] == 0.8

    updated = client.patch(
        f"/api/lectures/{lecture['id']}",
        json={"reference_auto_accept_threshold": 0.92, "auto_segmentation_pause_seconds": 1.3},
    ).json()
    assert updated["reference_auto_accept_threshold"] == 0.92
    assert updated["auto_segmentation_pause_seconds"] == 1.3


def test_audio_transcription_creates_segment(monkeypatch):
    lecture = client.post(
        "/api/lectures",
        json={"title": "Audio Session", "speaker": "Imam Omar", "languages": ["en"], "moderator_enabled": False},
    ).json()
    monkeypatch.setattr(
        whisper,
        "transcribe",
        lambda path, language, model, prompt: {
            "text": "السلام عليكم",
            "language": "ar",
            "confidence": 0.91,
            "segments": [
                {
                    "text": "السلام عليكم",
                    "start": 1.2,
                    "end": 2.8,
                    "confidence": 0.91,
                }
            ],
        },
    )
    response = client.post(
        f"/api/lectures/{lecture['id']}/audio/transcribe",
        files={"audio": ("sample.webm", b"fake-audio-content", "audio/webm")},
    )
    assert response.status_code == 200
    assert "transcription;dur=" in response.headers["server-timing"]
    assert response.headers["x-asr-provider"] == "whisper"
    assert response.json()[0]["arabic_text"] == "السلام عليكم"
    assert response.json()[0]["status"] == "published"
    assert response.json()[0]["translations"][0]["text"].rstrip(".") == "Peace be upon you"
    assert response.json()[0]["start_seconds"] == 1.2
    performance = client.get("/api/performance").json()
    assert performance["transcribe:whisper"]["samples"] >= 1
    assert performance["transcribe:whisper"]["stages_ms"]["transcription"]["avg"] >= 0

    export = client.get(f"/api/lectures/{lecture['id']}/export")
    assert export.status_code == 200
    assert export.headers["content-type"] == "application/zip"
    with ZipFile(BytesIO(export.content)) as archive:
        names = set(archive.namelist())
        assert {
            "README.txt",
            "lecture.json",
            "transcript.html",
            "transcript.txt",
            "subtitles/transcript_ar.srt",
            "subtitles/translation_en.srt",
            "audio/manifest.json",
            "audio/sample.webm",
        } <= names
        manifest = json.loads(archive.read("lecture.json"))
        assert manifest["lecture"]["title"] == "Audio Session"
        assert manifest["segments"][0]["arabic_text"] == "السلام عليكم"
        assert "path" not in manifest["audio"][0]
        assert manifest["audio"][0]["archive_path"] == "audio/sample.webm"
        assert archive.read("audio/sample.webm") == b"fake-audio-content"


def test_huggingface_audio_transcription_routes_to_hosted_service(monkeypatch):
    monkeypatch.setattr(
        huggingface_whisper,
        "status",
        lambda: {"available": True, "configured": True},
    )
    lecture = client.post(
        "/api/lectures",
        json={
            "title": "Hosted Audio Session",
            "speaker": "Imam Omar",
            "languages": ["en"],
            "moderator_enabled": False,
            "transcription_provider": "huggingface",
        },
    ).json()
    received = {}

    def transcribe(path, language, model, prompt):
        received.update(language=language, model=model, prompt=prompt)
        return {
            "text": "السلام عليكم",
            "language": "ar",
            "confidence": 0.85,
            "segments": [
                {
                    "text": "السلام عليكم",
                    "start": 0.0,
                    "end": 1.5,
                    "confidence": 0.85,
                    "asr_model": "huggingface:openai/whisper-large-v3",
                }
            ],
        }

    monkeypatch.setattr(huggingface_whisper, "transcribe", transcribe)
    response = client.post(
        f"/api/lectures/{lecture['id']}/audio/transcribe",
        files={"audio": ("sample.wav", b"fake-audio-content", "audio/wav")},
    )

    assert response.status_code == 200
    assert received["language"] == "ar"
    assert response.json()[0]["asr_model"] == "huggingface:openai/whisper-large-v3"


def test_auto_transcription_falls_back_when_speechmatics_request_fails(monkeypatch):
    monkeypatch.setenv(
        "ASR_AUTO_PROVIDER_ORDER",
        "speechmatics,huggingface,cohere,whisper",
    )
    monkeypatch.setattr(speechmatics, "status", lambda: {"available": True})
    monkeypatch.setattr(huggingface_whisper, "status", lambda: {"available": False})
    monkeypatch.setattr(cohere_arabic, "status", lambda: {"configured": False})
    monkeypatch.setattr(whisper, "status", lambda: {"available": True})
    monkeypatch.setattr(
        speechmatics,
        "transcribe",
        lambda *args: (_ for _ in ()).throw(RuntimeError("temporary cloud failure")),
    )
    monkeypatch.setattr(
        whisper,
        "transcribe",
        lambda *args: {
            "text": "السلام عليكم",
            "language": "ar",
            "confidence": 0.91,
            "segments": [
                {
                    "text": "السلام عليكم",
                    "start": 0.0,
                    "end": 1.0,
                    "confidence": 0.91,
                }
            ],
        },
    )
    lecture = client.post(
        "/api/lectures",
        json={
            "title": "Automatic ASR Fallback",
            "speaker": "Imam Omar",
            "languages": ["en"],
            "moderator_enabled": False,
            "transcription_provider": "auto",
        },
    ).json()

    response = client.post(
        f"/api/lectures/{lecture['id']}/audio/transcribe",
        files={"audio": ("sample.wav", b"fake-audio-content", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["x-asr-provider"] == "whisper"
    assert response.json()[0]["arabic_text"] == "السلام عليكم"


def test_privacy_mode_rejects_huggingface_audio_transcription(monkeypatch):
    response = client.post(
        "/api/lectures",
        json={
            "title": "Private Hosted Session",
            "speaker": "Imam Omar",
            "transcription_provider": "huggingface",
            "privacy_mode": True,
        },
    )

    assert response.status_code == 400
    assert "privacy mode" in response.json()["detail"].lower()


def test_huggingface_transcription_rejects_unsupported_whisper_model(monkeypatch):
    monkeypatch.setattr(
        huggingface_whisper,
        "status",
        lambda: {"available": True, "configured": True},
    )
    response = client.post(
        "/api/lectures",
        json={
            "title": "Unsupported Hosted Model",
            "speaker": "Imam Omar",
            "transcription_provider": "huggingface",
            "whisper_model": "medium",
        },
    )

    assert response.status_code == 400
    assert "large-v3" in response.json()["detail"]


def test_audio_transcription_uses_recent_lecture_context(monkeypatch):
    lecture = client.post(
        "/api/lectures",
        json={"title": "Context Session", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "قال الله تعالى"},
    )
    received = {}

    def transcribe(path, language, model, prompt):
        received["prompt"] = prompt
        return {"text": "", "language": "ar", "confidence": 0, "segments": []}

    monkeypatch.setattr(whisper, "transcribe", transcribe)
    response = client.post(
        f"/api/lectures/{lecture['id']}/audio/transcribe",
        files={"audio": ("sample.webm", b"fake-audio-content", "audio/webm")},
    )
    assert response.status_code == 200
    assert "قال الله تعالى" in received["prompt"]


def test_selected_local_model_can_be_warmed_before_listening(monkeypatch):
    loaded = []
    monkeypatch.setattr(whisper, "load_model", lambda model: loaded.append(model))

    response = client.post(
        "/api/asr/warmup",
        data={"provider": "whisper", "model": "small"},
    )

    assert response.status_code == 200
    assert response.json()["loaded"] is True
    assert loaded == ["small"]


def test_segment_creation_runs_reference_detection_once(monkeypatch):
    lecture = client.post(
        "/api/lectures",
        json={"title": "Single Citation Pass", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    calls = 0
    original = references.detect

    def counted_detect(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(references, "detect", counted_detect)
    response = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "قال الله تعالى إن مع العسر يسرا"},
    )

    assert response.status_code == 201
    assert calls == 1


def test_publish_best_reuses_complete_canonical_translation(monkeypatch):
    lecture = client.post(
        "/api/lectures",
        json={"title": "Fast Citation Publish", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "قال الله تعالى إن مع العسر يسرا"},
    ).json()
    canonical = next(
        reference["translations"]["en"]
        for reference in segment["references"]
        if reference["source_name"] == "Tanzil"
    )
    assert canonical in segment["translations"][0]["text"]
    monkeypatch.setattr(
        translator,
        "translate_with_references",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("a complete canonical translation must not run twice")
        ),
    )

    response = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references/publish-best"
    )

    assert response.status_code == 200
    assert "translation;dur=" in response.headers["server-timing"]
    assert canonical in response.json()["translations"][0]["text"]


def test_google_provider_requires_server_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_TRANSLATE_API_KEY", raising=False)
    response = client.post(
        "/api/lectures",
        json={
            "title": "Google Session",
            "speaker": "Imam Omar",
            "languages": ["en"],
            "translation_provider": "google",
        },
    )
    assert response.status_code == 400


def test_deepl_provider_requires_server_key(monkeypatch):
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    response = client.post(
        "/api/lectures",
        json={
            "title": "DeepL Session",
            "speaker": "Imam Omar",
            "languages": ["en"],
            "translation_provider": "deepl",
        },
    )
    assert response.status_code == 400


def test_smartcat_provider_is_rejected_in_privacy_mode():
    response = client.post(
        "/api/lectures",
        json={
            "title": "Private Smartcat",
            "speaker": "Imam Ahmad",
            "languages": ["en"],
            "translation_provider": "smartcat",
            "privacy_mode": True,
        },
    )
    assert response.status_code == 400
    assert "privacy mode" in response.json()["detail"]


def test_local_translation_does_not_return_unrelated_canned_text():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Local Translation", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا نص مختلف تماما"},
    ).json()
    assert "Indeed, with hardship" not in segment["translations"][0]["text"]
    assert "Google Translate" not in segment["translations"][0]["text"]


def test_transcript_edit_retranslates_and_preserves_timestamps():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Transcript Edit", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا نص مختلف تماما", "start_seconds": 12.5, "end_seconds": 16.2},
    ).json()
    updated = client.patch(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}",
        json={"arabic_text": "قال الله تعالى إن مع العسر يسرا"},
    ).json()
    assert updated["references"][0]["reference"] == "94:6"
    assert updated["translations"][0]["text"] == updated["references"][0]["translations"]["en"]
    assert updated["translations"][0]["provider"] == "canonical_local"
    assert updated["start_seconds"] == 12.5


def test_retranslate_uses_requested_provider_and_preserves_publication(monkeypatch):
    monkeypatch.setattr(
        translator,
        "_translate_nllb",
        lambda text, source, target: f"NLLB: {text}",
    )
    lecture = client.post(
        "/api/lectures",
        json={"title": "Retranslation", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا نص مختلف تماما"},
    ).json()
    client.patch(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}",
        json={"status": "published"},
    )

    response = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/translations/retranslate",
        json={"language": "en", "provider": "nllb"},
    )

    assert response.status_code == 200
    updated = response.json()
    assert updated["status"] == "published"
    assert updated["translations"][0]["provider"] == "nllb"
    assert updated["translations"][0]["text"].startswith("NLLB:")
    assert updated["translations"][0]["retranslated"] is True
    assert updated["translations"][0]["approved"] is True


def test_retranslate_rejects_language_not_enabled_for_lecture():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Retranslation", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا نص مختلف تماما"},
    ).json()

    response = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/translations/retranslate",
        json={"language": "de", "provider": "local"},
    )

    assert response.status_code == 400
    assert "not enabled" in response.json()["detail"]


def test_reviewer_history_keeps_modified_flag_after_rejection():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Review Audit", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "السلام عليكم"},
    ).json()
    edited = client.patch(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/translations/en",
        json={"text": "Peace be upon everyone.", "approved": True},
    ).json()
    rejected = client.patch(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}",
        json={"status": "rejected"},
    ).json()

    assert edited["translations"][0]["edited"] is True
    assert rejected["status"] == "rejected"
    assert rejected["translations"][0]["edited"] is True


def test_fuzzy_quran_and_hadith_detection_handles_transcription_variants():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Reference Detection", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    quran = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "قال الله تعالى ان مع العسر يسرى"},
    ).json()
    hadith = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "وقال النبي صلى الله عليه وسلم إنما الأعمال بالنية"},
    ).json()
    assert quran["references"][0]["kind"] == "quran"
    assert quran["references"][0]["reference"] == "94:6"
    assert hadith["references"][0]["kind"] == "hadith"
    assert not hadith["references"][0]["reference"].startswith("HadeethEnc ")
    assert hadith["references"][0]["source_name"] in {
        "HadeethEnc reviewed multilingual",
        "LK Hadith Corpus (Bukhari gold)",
        "bundled_experimental_hadith_v1",
        "Reviewed corpus · hadith npm offline English",
    }
    assert hadith["translations"][0]["text"] == "Actions are judged by intentions."


def test_reference_translation_does_not_drop_surrounding_speech(monkeypatch):
    from app.services import translator

    monkeypatch.setattr(
        translator,
        "_translate_argos",
        lambda text, source, target: f"FULL: {text}",
    )
    lecture = client.post(
        "/api/lectures",
        json={"title": "Mixed Reference", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    text = "قال الله تعالى إن مع العسر يسرا وهذا يعلمنا الصبر والثبات"
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": text},
    ).json()
    assert segment["references"][0]["kind"] == "quran"
    canonical = references.local_store.quran_translations("94:6")["en"]
    assert segment["translations"][0]["text"].count(canonical) == 1
    assert "FULL:" in segment["translations"][0]["text"]
    assert "الصبر والثبات" in segment["translations"][0]["text"]


def test_multiple_quran_references_are_replaced_without_duplicate_translation(monkeypatch):
    from app.services import references, translator

    monkeypatch.setattr(translator, "_translate_argos", lambda text, source, target: text)
    text = "قال تعالى فإن مع العسر يسرا إن مع العسر يسرا وهذا يعلمنا الصبر"

    result = translator.translate(text, ["en"], "ar", "local")[0]
    first_ease = references.local_store.quran_translations("94:5")["en"]
    second_ease = references.local_store.quran_translations("94:6")["en"]

    assert result.used_placeholders is True
    assert result.text.count(first_ease) == 1
    assert result.text.count(second_ease) == 1


def test_moderator_can_mark_selected_text_as_quran():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Manual Reference", "speaker": "Imam Omar", "languages": ["en"], "translation_provider": "local"},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا شرح ثم إن مع العسر يسرا ثم نواصل"},
    ).json()
    updated = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references",
        json={"kind": "quran", "excerpt": "إن مع العسر يسرا"},
    ).json()
    assert updated["references"][0]["kind"] == "quran"
    assert updated["references"][0]["reference"] == "94:6"
    assert updated["references"][0]["source_name"] != "moderator"
    assert updated["references"][0]["suggestion_accepted"] is False
    start = updated["references"][0]["start_char"]
    end = updated["references"][0]["end_char"]
    assert updated["arabic_text"][start:end] == updated["references"][0]["detected_text"]


def test_moderator_cannot_create_an_unsupported_reference():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Unsupported Citation", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا نص يحتاج مراجعة"},
    ).json()
    response = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references",
        json={"kind": "quran", "excerpt": "نص يحتاج مراجعة"},
    )
    assert response.status_code == 404
    assert "No supported Quran match" in response.json()["detail"]


def test_moderator_can_accept_detected_reference_suggestion_with_one_request():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Citation Review", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    source = "قال النبي صلى الله عليه وسلم من كان يؤمن بالله واليوم الآخر فليقل خيرا أو ليصمت"
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": source},
    ).json()
    suggestion = segment["references"][0]
    assert suggestion["suggestion_accepted"] is False
    assert source[suggestion["start_char"]:suggestion["end_char"]] == suggestion["detected_text"]

    updated = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references/apply",
        json={"kind": suggestion["kind"], "reference": suggestion["reference"]},
    ).json()
    assert updated["arabic_text"] == source
    assert updated["references"][0]["status"] == "admin_approved"
    assert updated["references"][0]["suggestion_accepted"] is True


def test_verified_citation_can_be_accepted_and_published_with_canonical_translation():
    lecture = client.post(
        "/api/lectures",
        json={"title": "One Click Citation", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "قال الله تعالى إن مع العسر يسرا"},
    ).json()
    suggestion = segment["references"][0]

    updated = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references/apply",
        json={"kind": suggestion["kind"], "reference": suggestion["reference"], "publish": True},
    ).json()

    assert updated["status"] == "published"
    assert updated["references"][0]["status"] == "admin_approved"
    assert updated["translations"][0]["text"] == suggestion["translations"]["en"]
    assert updated["translations"][0]["provider"] == "canonical_local"
    assert updated["translations"][0]["approved"] is True


def test_unverified_citation_cannot_use_combined_publish_action():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Unverified Citation", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا نص يحتاج مراجعة"},
    ).json()
    stored = store.segment(UUID(lecture["id"]), UUID(segment["id"]))
    stored.references = [
        ReferenceMatch(
            kind="hadith",
            title="Hadith candidate",
            reference="test 1",
            confidence=0.86,
            excerpt=stored.arabic_text,
            canonical_arabic_text=stored.arabic_text,
            detected_text=stored.arabic_text,
            start_char=0,
            end_char=len(stored.arabic_text),
            status="probable",
            translations={"en": "A candidate translation."},
        )
    ]

    response = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references/apply",
        json={"kind": "hadith", "reference": "test 1", "publish": True},
    )

    assert response.status_code == 409
    assert "verified corpus translation" in response.json()["detail"]


def test_unprovenanced_local_phrase_cannot_use_combined_publish_action():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Local Phrase", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "إنما الأعمال بالنيات"},
    ).json()
    local_match = next(
        item
        for item in segment["references"]
        if item["source_name"]
        in {"local_reference_corpus", "bundled_experimental_hadith_v1"}
    )

    response = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references/apply",
        json={"kind": local_match["kind"], "reference": local_match["reference"], "publish": True},
    )

    assert response.status_code == 409


def test_reviewer_publishes_best_non_overlapping_citations_for_multiple_verses(monkeypatch):
    monkeypatch.setattr(translator, "_translate_argos", lambda text, source, target: text)
    lecture = client.post(
        "/api/lectures",
        json={"title": "Multiple Verses", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    text = "قال تعالى فإن مع العسر يسرا إن مع العسر يسرا قل هو الله أحد"
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": text},
    ).json()
    detected = {item["reference"] for item in segment["references"]}
    assert {"94:5", "94:6", "112:1"} <= detected

    updated = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references/publish-best"
    ).json()

    accepted = {item["reference"] for item in updated["references"]}
    assert {"94:5", "94:6", "112:1"} <= accepted
    assert updated["status"] == "published"
    assert all(item["status"] == "admin_approved" for item in updated["references"])
    for item in updated["references"]:
        if item["kind"] == "quran":
            assert item["translation_excerpts"]["en"] in updated["translations"][0]["text"]


def test_publish_best_chooses_highest_probable_candidate_per_span(monkeypatch):
    monkeypatch.setattr(translator, "_translate_argos", lambda text, source, target: f"GENERAL: {text}")
    lecture = client.post(
        "/api/lectures",
        json={"title": "Probable Choices", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "هذا نص يحتمل مرجعًا"},
    ).json()
    stored = store.segment(UUID(lecture["id"]), UUID(segment["id"]))
    stored.references = [
        ReferenceMatch(
            kind="hadith",
            title="Lower candidate",
            reference="test 1",
            confidence=0.84,
            excerpt=stored.arabic_text,
            canonical_arabic_text=stored.arabic_text,
            detected_text=stored.arabic_text,
            start_char=0,
            end_char=len(stored.arabic_text),
            status="probable",
            translations={"en": "UNVERIFIED LOWER"},
        ),
        ReferenceMatch(
            kind="hadith",
            title="Higher candidate",
            reference="test 2",
            confidence=0.91,
            excerpt=stored.arabic_text,
            canonical_arabic_text=stored.arabic_text,
            detected_text=stored.arabic_text,
            start_char=0,
            end_char=len(stored.arabic_text),
            status="probable",
            translations={"en": "UNVERIFIED HIGHER"},
        ),
    ]

    updated = client.post(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}/references/publish-best"
    ).json()

    assert [item["reference"] for item in updated["references"]] == ["test 2"]
    assert updated["status"] == "published"
    assert updated["translations"][0]["text"].startswith("GENERAL:")
    assert "UNVERIFIED" not in updated["translations"][0]["text"]


def test_local_gemma_translation_uses_local_generator(monkeypatch):
    monkeypatch.setattr(translator, "_local_gemma_model", lambda: "gemma3:4b")
    monkeypatch.setattr(
        translator,
        "_generate_gemma",
        lambda prompt, **kwargs: "Local Gemma translation",
    )
    result = translator.translate("هذا اختبار", ["en"], "ar", "gemma")
    assert result[0].text == "Local Gemma translation"
    assert result[0].provider == "gemma"


def test_auto_translation_prefers_microsoft_when_configured(monkeypatch):
    monkeypatch.setattr(translator.router.providers["deepl"], "available", lambda: False)
    provider = translator.router.providers["microsoft"]
    monkeypatch.setattr(provider, "available", lambda: True)
    monkeypatch.setattr(provider, "translate", lambda request: f"MS: {request.text}")
    result = translator.translate("هذا اختبار", ["en"], "ar", "auto")
    assert result[0].text == "MS: هذا اختبار"
    assert result[0].provider == "microsoft"


def test_auto_translation_prefers_deepl_when_multiple_clouds_are_available(monkeypatch):
    deepl = translator.router.providers["deepl"]
    microsoft = translator.router.providers["microsoft"]
    monkeypatch.setattr(deepl, "available", lambda: True)
    monkeypatch.setattr(deepl, "translate", lambda request: f"DEEPL: {request.text}")
    monkeypatch.setattr(microsoft, "available", lambda: True)
    monkeypatch.setattr(microsoft, "translate", lambda request: f"MS: {request.text}")

    result = translator.translate("هذا اختبار", ["en"], "ar", "auto")

    assert result[0].text == "DEEPL: هذا اختبار"
    assert result[0].provider == "deepl"


def test_privacy_mode_routes_auto_translation_to_local_nllb(monkeypatch):
    monkeypatch.setattr(translator.router.providers["microsoft"], "available", lambda: True)
    monkeypatch.setattr(translator.router.providers["google"], "available", lambda: True)
    monkeypatch.setattr(translator.router.providers["libretranslate"], "available", lambda: False)
    monkeypatch.setattr(translator, "_hunyuan_available", lambda: False)
    monkeypatch.setattr(translator, "_translate_nllb", lambda text, source, target: "LOCAL NLLB")
    result = translator.translate("هذا اختبار", ["en"], "ar", "auto", privacy_mode=True)
    assert result[0].text == "LOCAL NLLB"
    assert result[0].provider == "nllb"


def test_hunyuan_translation_uses_local_server_adapter(monkeypatch):
    monkeypatch.setattr(translator, "_hunyuan_available", lambda: True)
    monkeypatch.setattr(
        translator,
        "_translate_hunyuan",
        lambda text, source, target: "A complete local translation.",
    )
    result = translator.translate("هذا اختبار", ["en"], "ar", "hunyuan")
    assert result[0].text == "A complete local translation."
    assert result[0].provider == "hunyuan"


def test_auto_translation_prefers_hunyuan_before_legacy_local_models(monkeypatch):
    for provider in translator.router.providers.values():
        monkeypatch.setattr(provider, "available", lambda: False)
    monkeypatch.setattr(translator, "_hunyuan_available", lambda: True)
    monkeypatch.setattr(translator, "_translate_hunyuan", lambda text, source, target: "HUNYUAN")
    monkeypatch.setattr(translator, "_translate_nllb", lambda text, source, target: "NLLB")
    result = translator.translate("هذا اختبار", ["en"], "ar", "auto")
    assert result[0].text == "HUNYUAN"
    assert result[0].provider == "hunyuan"


def test_translation_masks_exact_verified_religious_reference(monkeypatch):
    monkeypatch.setattr(translator, "_translate_argos", lambda text, source, target: f"MT: {text}")
    result = translator.translate("قال الله تعالى إِنَّ مَعَ الْعُسْرِ يُسْرًا ثم شرح الشيخ المعنى", ["en"])
    assert "[QURAN_REF_94_6]" not in result[0].text
    assert references.local_store.quran_translations("94:6")["en"] in result[0].text
    assert "MT:" in result[0].text
    assert result[0].used_placeholders is True


def test_partial_quran_quote_uses_only_aligned_verified_translation(monkeypatch):
    spoken = "لا تأخذه سنة ولا نوم"
    canonical = (
        "اللَّهُ لَا إِلَهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ "
        "لَهُ مَا فِي السَّمَاوَاتِ وَمَا فِي الْأَرْضِ"
    )
    verified = (
        "Allāh - there is no deity except Him, the Ever-Living, the Self-Sustaining. "
        "Neither drowsiness overtakes Him nor sleep. To Him belongs whatever is in the heavens "
        "and whatever is on the earth."
    )
    reference = ReferenceMatch(
        kind="quran",
        title="Qur'an",
        reference="2:255",
        confidence=0.99,
        excerpt=canonical,
        canonical_arabic_text=canonical,
        detected_text=spoken,
        start_char=0,
        end_char=len(spoken),
        source_name="Tanzil",
        translation_sources={"en": "QuranEnc.com · test"},
        translations={"en": verified},
    )
    translator.reference_excerpt_cache.clear()

    def translate_phrase(text, source, target, provider, privacy):
        assert text == spoken
        return "Neither sleep nor wakefulness can take it away", "deepl"

    monkeypatch.setattr(translator, "_translate_general", translate_phrase)

    result = translator.translate_with_reference(
        spoken, ["en"], reference, "ar", "deepl", False
    )[0]

    assert result.text == "Neither drowsiness overtakes Him nor sleep."
    assert result.text != verified
    assert result.provider == "canonical_local"
    assert result.used_placeholders is True
    assert reference.translation_excerpts["en"] == result.text
    assert reference.translation_excerpt_sources["en"].endswith("aligned excerpt")


def test_full_quran_quote_keeps_complete_verified_translation(monkeypatch):
    canonical = "إن مع العسر يسرا"
    verified = "Indeed, with hardship comes ease.[98]"
    reference = ReferenceMatch(
        kind="quran",
        title="Qur'an",
        reference="94:6",
        confidence=1.0,
        excerpt=canonical,
        canonical_arabic_text=canonical,
        detected_text=canonical,
        start_char=0,
        end_char=len(canonical),
        source_name="Tanzil",
        translation_sources={"en": "QuranEnc.com · test"},
        translations={"en": verified},
    )
    monkeypatch.setattr(
        translator,
        "_translate_general",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("complete verified verses do not need machine alignment")
        ),
    )

    result = translator.translate_with_reference(canonical, ["en"], reference)[0]

    assert result.text == "Indeed, with hardship comes ease."
    assert reference.translation_excerpts["en"] == result.text
    assert reference.translation_excerpt_sources["en"].endswith("full verified translation")
    assert result.provider == "canonical_local"


def test_gemma_assisted_transcription_keeps_suggestion_separate(monkeypatch):
    monkeypatch.setattr(gemma_audio, "status", lambda: {"available": True})
    monkeypatch.setattr(
        whisper,
        "transcribe",
        lambda path, language, model, prompt: {
            "text": "ان مع العسر يسرى",
            "language": "ar",
            "confidence": 0.8,
            "segments": [{"text": "ان مع العسر يسرى", "start": 1, "end": 3, "confidence": 0.8}],
        },
    )
    monkeypatch.setattr(translator, "refine_transcript", lambda text, language, context: "إن مع العسر يسرا")
    result = gemma_audio.transcribe("unused", "ar")
    assert result["segments"][0]["text"] == "ان مع العسر يسرى"
    assert result["segments"][0]["raw_text"] == "ان مع العسر يسرى"
    assert result["segments"][0]["corrected_text"] == "إن مع العسر يسرا"
    assert result["segments"][0]["start"] == 1


def test_asr_router_prefers_configured_arabic_model(monkeypatch):
    monkeypatch.setenv("ARABIC_WHISPER_MODEL", "org/arabic-whisper-primary")
    monkeypatch.setenv("ARABIC_WHISPER_MODEL_EGYPTIAN", "org/egyptian-whisper")
    assert asr_router.select("ar", requested_model="large-v3") == "org/arabic-whisper-primary"
    assert asr_router.select("ar", dialect="egyptian", requested_model="large-v3") == "org/egyptian-whisper"
    assert asr_router.select("de", requested_model="large-v3-turbo") == "large-v3-turbo"


def test_gemma_text_correction_preserves_raw_asr_and_uses_last_two_segments(monkeypatch):
    monkeypatch.setattr(
        translator,
        "status",
        lambda: {
            "local": True,
            "argos": [],
            "nllb": False,
            "gemma": True,
            "gemma_model": "gemma3:4b",
            "google": False,
        },
    )
    lecture = client.post(
        "/api/lectures",
        json={
            "title": "Correction Session",
            "speaker": "Imam Omar",
            "languages": ["en"],
            "transcript_correction_provider": "gemma",
        },
    ).json()
    for text in ["الجزء الأول", "الجزء الثاني", "الجزء الثالث"]:
        client.post(f"/api/lectures/{lecture['id']}/segments", json={"arabic_text": text})

    received = {}

    def transcribe(path, language, model, prompt):
        received["whisper_prompt"] = prompt
        return {
            "text": "ان مع العسر يسرى",
            "language": "ar",
            "confidence": 0.8,
            "segments": [{"text": "ان مع العسر يسرى", "start": 1, "end": 3, "confidence": 0.8}],
        }

    def refine(text, language, context):
        received["correction_context"] = context
        return "إن مع العسر يسرا"

    monkeypatch.setattr(whisper, "transcribe", transcribe)
    monkeypatch.setattr(translator, "refine_transcript", refine)
    response = client.post(
        f"/api/lectures/{lecture['id']}/audio/transcribe",
        files={"audio": ("sample.webm", b"fake-audio-content", "audio/webm")},
    )
    assert response.status_code == 200
    segment = response.json()[0]
    assert segment["raw_text"] == "ان مع العسر يسرى"
    assert segment["llm_corrected_text"] == "إن مع العسر يسرا"
    assert segment["arabic_text"] == "ان مع العسر يسرى"
    assert segment["correction_model"] == "gemma3:4b"
    assert "الجزء الثاني" in received["correction_context"]
    assert "الجزء الثالث" in received["correction_context"]
    assert "الجزء الأول" not in received["correction_context"]
    assert "Islamic lecture" in received["correction_context"]


def test_gemma_correction_prompt_keeps_the_complete_two_segment_context(monkeypatch):
    captured = {}

    def generate(prompt, max_new_tokens=512):
        captured["prompt"] = prompt
        return "نص مصحح"

    monkeypatch.setattr(translator, "_generate_gemma", generate)
    previous_one = "السياق الأول " * 80
    previous_two = "السياق الثاني " * 80
    context = build_correction_context("ar", [previous_one, previous_two])
    assert translator.refine_transcript("نص تجريبي", "ar", context) == "نص مصحح"
    assert previous_one.strip() in captured["prompt"]
    assert previous_two.strip() in captured["prompt"]
    assert "Islamic lecture" in captured["prompt"]


def test_admin_transcript_edit_preserves_raw_asr_text():
    lecture = client.post(
        "/api/lectures",
        json={"title": "Raw Preservation", "speaker": "Imam Omar", "languages": ["en"]},
    ).json()
    segment = client.post(
        f"/api/lectures/{lecture['id']}/segments",
        json={"arabic_text": "ان مع العسر يسرى", "raw_text": "ان مع العسر يسرى"},
    ).json()
    updated = client.patch(
        f"/api/lectures/{lecture['id']}/segments/{segment['id']}",
        json={"arabic_text": "إن مع العسر يسرا"},
    ).json()
    assert updated["raw_text"] == "ان مع العسر يسرى"
    assert updated["admin_corrected_text"] == "إن مع العسر يسرا"
    assert updated["arabic_text"] == "إن مع العسر يسرا"
