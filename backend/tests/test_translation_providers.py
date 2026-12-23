import base64
import json

import pytest

from app.translation.base import TranslationRequest
from app.translation.providers import (
    DeepLTranslatorProvider,
    LibreTranslateProvider,
    SmartcatTranslatorProvider,
)
import app.translation.providers as provider_module


class JsonResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_deepl_reuses_http_client_and_posts_expected_languages(monkeypatch):
    monkeypatch.setenv("DEEPL_API_KEY", "server-only-key")
    factories = []
    requests = []

    class Response:
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {"translations": [{"text": "Faith &amp; patience"}]}

    class Client:
        def post(self, url, json, headers):
            requests.append({"url": url, "json": json, "headers": headers})
            return Response()

    def client_factory(**options):
        factories.append(options)
        return Client()

    provider = DeepLTranslatorProvider()
    provider._client_factory = client_factory

    first = provider.translate(TranslationRequest("الإيمان والصبر", "ar", "en"))
    second = provider.translate(TranslationRequest("هذا اختبار", "ar", "de"))

    assert first == "Faith & patience"
    assert second == "Faith & patience"
    # Captions come every 7-9 s: the connection must stay open in between.
    assert factories[0]["limits"].keepalive_expiry >= 30
    assert len(factories) == 1 and factories[0]["timeout"] == 5.0
    assert len(requests) == 2
    assert requests[0]["url"] == "https://api-free.deepl.com/v2/translate"
    assert requests[0]["json"] == {
        "text": ["الإيمان والصبر"],
        "source_lang": "AR",
        "target_lang": "EN-US",
    }
    assert requests[1]["json"]["target_lang"] == "DE"
    assert requests[0]["headers"]["Authorization"] == "DeepL-Auth-Key server-only-key"

    provider.translate(
        TranslationRequest("كلا والله", "ar", "en", metadata={"context": "ما كان يحمله من الأخلاق"})
    )
    assert requests[2]["json"]["context"] == "ما كان يحمله من الأخلاق"


def test_live_translation_passes_only_the_previous_arabic_as_cloud_context():
    from app.live_providers import _previous_arabic

    block = "Previous Arabic: إن الحمد لله\nPrevious en translation: Praise be to Allah"
    assert _previous_arabic(block) == "إن الحمد لله"
    assert _previous_arabic(None) == ""


def test_libretranslate_checks_for_loaded_arabic_model(monkeypatch):
    monkeypatch.setenv("LIBRETRANSLATE_URL", "http://localhost:5000/")
    monkeypatch.setattr(
        provider_module,
        "urlopen",
        lambda request, timeout: JsonResponse([{"code": "ar", "name": "Arabic", "targets": ["en"]}]),
    )

    assert LibreTranslateProvider().available() is True


def test_libretranslate_posts_text_and_unescapes_translation(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return JsonResponse({"translatedText": "Faith &amp; patience"})

    monkeypatch.setenv("LIBRETRANSLATE_URL", "http://localhost:5000/")
    monkeypatch.setenv("LIBRETRANSLATE_API_KEY", "server-only-key")
    monkeypatch.setenv("LIBRETRANSLATE_TIMEOUT_SECONDS", "12")
    monkeypatch.setattr(provider_module, "urlopen", fake_urlopen)

    result = LibreTranslateProvider().translate(TranslationRequest("الإيمان والصبر", "ar", "en"))

    assert result == "Faith & patience"
    assert captured == {
        "url": "http://localhost:5000/translate",
        "payload": {
            "q": "الإيمان والصبر",
            "source": "ar",
            "target": "en",
            "format": "text",
            "api_key": "server-only-key",
        },
        "timeout": 12.0,
    }


def test_libretranslate_rejects_empty_response(monkeypatch):
    monkeypatch.setenv("LIBRETRANSLATE_URL", "http://localhost:5000")
    monkeypatch.setattr(provider_module, "urlopen", lambda request, timeout: JsonResponse({}))

    with pytest.raises(RuntimeError, match="no translatedText"):
        LibreTranslateProvider().translate(TranslationRequest("اختبار", "ar", "en"))


def test_smartcat_posts_real_time_translation_with_domain_context(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data)
        return JsonResponse({"translations": {"en": [{"translation": "Patience is light.", "error": False}]}})

    monkeypatch.setenv("SMARTCAT_ACCOUNT_ID", "account-id")
    monkeypatch.setenv("SMARTCAT_API_KEY", "api-key")
    monkeypatch.setenv("SMARTCAT_PROFILE_ID", "profile-id")
    monkeypatch.setenv("SMARTCAT_API_URL", "https://smartcat.ai/")
    monkeypatch.setattr(provider_module, "urlopen", fake_urlopen)

    provider = SmartcatTranslatorProvider()
    result = provider.translate(TranslationRequest("الصبر ضياء", "ar", "en"))

    assert provider.available() is True
    assert result == "Patience is light."
    assert captured["url"] == "https://smartcat.ai/api/integration/v1/smartTranslation/translate"
    assert captured["headers"]["Authorization"] == (
        "Basic " + base64.b64encode(b"account-id:api-key").decode()
    )
    assert captured["payload"]["sourceLanguage"] == "ar"
    assert captured["payload"]["targetLanguages"] == ["en"]
    assert captured["payload"]["profile"] == "profile-id"
    assert captured["payload"]["texts"][0]["text"] == "الصبر ضياء"
    assert "Islamic lecture" in captured["payload"]["texts"][0]["context"]


def test_smartcat_requires_all_three_settings(monkeypatch):
    monkeypatch.setenv("SMARTCAT_ACCOUNT_ID", "account-id")
    monkeypatch.delenv("SMARTCAT_API_KEY", raising=False)
    monkeypatch.setenv("SMARTCAT_PROFILE_ID", "profile-id")

    provider = SmartcatTranslatorProvider()
    assert provider.available() is False
    with pytest.raises(RuntimeError, match="not all configured"):
        provider.translate(TranslationRequest("اختبار", "ar", "en"))


def test_smartcat_refuses_privacy_mode(monkeypatch):
    monkeypatch.setenv("SMARTCAT_ACCOUNT_ID", "account-id")
    monkeypatch.setenv("SMARTCAT_API_KEY", "api-key")
    monkeypatch.setenv("SMARTCAT_PROFILE_ID", "profile-id")

    with pytest.raises(RuntimeError, match="privacy mode"):
        SmartcatTranslatorProvider().translate(
            TranslationRequest("اختبار", "ar", "en", privacy_mode=True)
        )
