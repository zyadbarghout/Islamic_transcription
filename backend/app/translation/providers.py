import base64
import html
import json
import os
from threading import Lock
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .base import TranslationProvider, TranslationRequest

# A live caption waits for this before the next engine takes over, so a hung
# connection must fail fast. Normal answers arrive in well under a second.
CLOUD_TIMEOUT_SECONDS = 5.0


class MicrosoftTranslatorProvider(TranslationProvider):
    name = "microsoft"

    def available(self) -> bool:
        return bool(os.getenv("MICROSOFT_TRANSLATOR_KEY") and os.getenv("MICROSOFT_TRANSLATOR_REGION"))

    def translate(self, request: TranslationRequest) -> str:
        key = os.getenv("MICROSOFT_TRANSLATOR_KEY")
        region = os.getenv("MICROSOFT_TRANSLATOR_REGION")
        endpoint = os.getenv("MICROSOFT_TRANSLATOR_ENDPOINT", "https://api.cognitive.microsofttranslator.com").rstrip("/")
        if not key or not region:
            raise RuntimeError("Microsoft Translator is selected but credentials are not configured")
        url = f"{endpoint}/translate?{urlencode({'api-version': '3.0', 'from': request.source_lang, 'to': request.target_lang})}"
        body = json.dumps([{"text": request.text}]).encode()
        api_request = Request(
            url,
            data=body,
            headers={
                "Ocp-Apim-Subscription-Key": key,
                "Ocp-Apim-Subscription-Region": region,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(api_request, timeout=CLOUD_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
        return html.unescape(payload[0]["translations"][0]["text"])


class GoogleTranslateProvider(TranslationProvider):
    name = "google"

    def available(self) -> bool:
        return bool(os.getenv("GOOGLE_TRANSLATE_API_KEY"))

    def translate(self, request: TranslationRequest) -> str:
        api_key = os.getenv("GOOGLE_TRANSLATE_API_KEY")
        if not api_key:
            raise RuntimeError("Google Translate is selected but GOOGLE_TRANSLATE_API_KEY is not configured")
        body = urlencode(
            {"q": request.text, "source": request.source_lang, "target": request.target_lang, "format": "text"}
        ).encode()
        api_request = Request(
            f"https://translation.googleapis.com/language/translate/v2?key={api_key}",
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urlopen(api_request, timeout=CLOUD_TIMEOUT_SECONDS) as response:
                payload = json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"Google Translate request failed: {detail}") from exc
        return html.unescape(payload["data"]["translations"][0]["translatedText"])


class DeepLTranslatorProvider(TranslationProvider):
    name = "deepl"

    def __init__(self) -> None:
        self._client_factory: Callable[..., Any] | None = None
        self._cached_client: Any | None = None
        self._client_lock = Lock()

    def available(self) -> bool:
        return bool(os.getenv("DEEPL_API_KEY"))

    def _client(self):
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("DeepL requires httpx") from exc
        with self._client_lock:
            if self._cached_client is None:
                factory = self._client_factory or httpx.Client
                self._cached_client = factory(
                    timeout=float(os.getenv("DEEPL_TIMEOUT_SECONDS", CLOUD_TIMEOUT_SECONDS)),
                    # Captions come every 7-9 s and httpx drops an idle
                    # connection after 5: each one paid ~0.13 s to reconnect.
                    limits=httpx.Limits(keepalive_expiry=60),
                )
            return self._cached_client

    def usage(self) -> dict:
        """Characters used and allowed in the current billing period."""

        api_key = os.getenv("DEEPL_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPL_API_KEY is not configured")
        endpoint = os.getenv("DEEPL_API_URL", "https://api-free.deepl.com").rstrip("/")
        response = self._client().get(
            f"{endpoint}/v2/usage",
            headers={"Authorization": f"DeepL-Auth-Key {api_key}"},
        )
        response.raise_for_status()
        payload = response.json()
        return {
            "character_count": int(payload.get("character_count", 0)),
            "character_limit": int(payload.get("character_limit", 0)),
        }

    def translate(self, request: TranslationRequest) -> str:
        api_key = os.getenv("DEEPL_API_KEY")
        if not api_key:
            raise RuntimeError("DeepL is selected but DEEPL_API_KEY is not configured")
        target_languages = {"en": "EN-US", "de": "DE", "fr": "FR", "tr": "TR", "id": "ID"}
        target = target_languages.get(request.target_lang, request.target_lang.upper())
        endpoint = os.getenv("DEEPL_API_URL", "https://api-free.deepl.com").rstrip("/")
        body = {
            "text": [request.text],
            "source_lang": request.source_lang.upper(),
            "target_lang": target,
        }
        # DeepL uses `context` to disambiguate the text without translating
        # it (for example the previous spoken sentence).
        context = (request.metadata or {}).get("context")
        if context:
            body["context"] = context
        ignore_tag = (request.metadata or {}).get("ignore_tag")
        if ignore_tag:
            # The text is XML: words inside this tag are kept untranslated.
            body["tag_handling"] = "xml"
            body["ignore_tags"] = [ignore_tag]
        response = self._client().post(
            f"{endpoint}/v2/translate",
            json=body,
            headers={
                "Authorization": f"DeepL-Auth-Key {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            response.raise_for_status()
        except Exception as exc:
            detail = getattr(response, "text", "") or str(exc)
            raise RuntimeError(f"DeepL request failed: {detail}") from exc
        payload = response.json()
        return html.unescape(payload["translations"][0]["text"])


class LibreTranslateProvider(TranslationProvider):
    name = "libretranslate"

    def _base_url(self) -> str:
        return os.getenv("LIBRETRANSLATE_URL", "").strip().rstrip("/")

    def _timeout(self) -> float:
        try:
            return float(os.getenv("LIBRETRANSLATE_TIMEOUT_SECONDS", "30"))
        except ValueError:
            return 30.0

    def available(self) -> bool:
        base_url = self._base_url()
        if not base_url:
            return False
        try:
            with urlopen(f"{base_url}/languages", timeout=min(self._timeout(), 2)) as response:
                languages = json.load(response)
            return isinstance(languages, list) and any(
                item.get("code") == "ar" and "en" in item.get("targets", [])
                for item in languages
                if isinstance(item, dict)
            )
        except Exception:
            return False

    def translate(self, request: TranslationRequest) -> str:
        base_url = self._base_url()
        if not base_url:
            raise RuntimeError("LibreTranslate is selected but LIBRETRANSLATE_URL is not configured")
        payload = {
            "q": request.text,
            "source": request.source_lang,
            "target": request.target_lang,
            "format": "text",
        }
        api_key = os.getenv("LIBRETRANSLATE_API_KEY")
        if api_key:
            payload["api_key"] = api_key
        api_request = Request(
            f"{base_url}/translate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urlopen(api_request, timeout=self._timeout()) as response:
                data = json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"LibreTranslate request failed ({exc.code}): {detail}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"LibreTranslate request failed: {exc}") from exc
        translated = data.get("translatedText")
        if not isinstance(translated, str) or not translated.strip():
            raise RuntimeError("LibreTranslate returned no translatedText")
        return html.unescape(translated.strip())


class SmartcatTranslatorProvider(TranslationProvider):
    name = "smartcat"

    def _credentials(self) -> tuple[str | None, str | None, str | None]:
        return (
            os.getenv("SMARTCAT_ACCOUNT_ID"),
            os.getenv("SMARTCAT_API_KEY"),
            os.getenv("SMARTCAT_PROFILE_ID"),
        )

    def available(self) -> bool:
        return all(self._credentials())

    def translate(self, request: TranslationRequest) -> str:
        if request.privacy_mode:
            raise RuntimeError("Smartcat cannot be used while privacy mode is enabled")
        account_id, api_key, profile_id = self._credentials()
        if not account_id or not api_key or not profile_id:
            raise RuntimeError(
                "Smartcat is selected but SMARTCAT_ACCOUNT_ID, SMARTCAT_API_KEY, "
                "and SMARTCAT_PROFILE_ID are not all configured"
            )
        base_url = os.getenv("SMARTCAT_API_URL", "https://smartcat.ai").strip().rstrip("/")
        context = os.getenv(
            "SMARTCAT_TRANSLATION_CONTEXT",
            "Islamic lecture transcript. Preserve Quran and Hadith wording, names, and religious terminology.",
        )
        payload = {
            "sourceLanguage": request.source_lang,
            "targetLanguages": [request.target_lang],
            "profile": profile_id,
            "isHtml": False,
            "texts": [{"text": request.text, "context": context}],
            "externalTag": "iltp-live-segment",
        }
        encoded_credentials = base64.b64encode(f"{account_id}:{api_key}".encode()).decode()
        api_request = Request(
            f"{base_url}/api/integration/v1/smartTranslation/translate",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Basic {encoded_credentials}",
                "Content-Type": "application/json-patch+json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(api_request, timeout=30) as response:
                data = json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"Smartcat request failed ({exc.code}): {detail}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Smartcat request failed: {exc}") from exc

        results = data.get("translations", {}).get(request.target_lang, [])
        if not results or results[0].get("error"):
            raise RuntimeError("Smartcat returned no successful translation")
        translated = results[0].get("translation")
        if not isinstance(translated, str) or not translated.strip():
            raise RuntimeError("Smartcat returned an empty translation")
        return html.unescape(translated.strip())
