from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class TranslationRequest:
    text: str
    source_lang: str
    target_lang: str
    text_type: str = "general"
    privacy_mode: bool = False
    metadata: dict | None = None


class TranslationProvider(ABC):
    name: str

    @abstractmethod
    def available(self) -> bool:
        pass

    @abstractmethod
    def translate(self, request: TranslationRequest) -> str:
        pass
