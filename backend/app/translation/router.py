from .base import TranslationRequest
from .providers import (
    DeepLTranslatorProvider,
    GoogleTranslateProvider,
    LibreTranslateProvider,
    MicrosoftTranslatorProvider,
    SmartcatTranslatorProvider,
)


class TranslationRouter:
    CLOUD_ORDER = ("deepl", "microsoft", "google", "libretranslate", "local")
    LOCAL_ORDER = ("libretranslate", "local")

    def __init__(self) -> None:
        self.providers = {
            "deepl": DeepLTranslatorProvider(),
            "microsoft": MicrosoftTranslatorProvider(),
            "google": GoogleTranslateProvider(),
            "libretranslate": LibreTranslateProvider(),
            "smartcat": SmartcatTranslatorProvider(),
        }

    def status(self) -> dict:
        return {name: provider.available() for name, provider in self.providers.items()}

    def select_provider(self, request: TranslationRequest, requested: str = "auto") -> str:
        if request.text_type == "quran":
            return "canonical_quran"
        if request.text_type == "hadith":
            return "canonical_hadith"
        if requested not in {"auto", "", None}:
            return requested
        order = self.LOCAL_ORDER if request.privacy_mode else self.CLOUD_ORDER
        for name in order:
            if name == "local" or self.providers[name].available():
                return name
        return "local"
