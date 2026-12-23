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


