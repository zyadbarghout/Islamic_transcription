from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TranslationRequest:
    text: str
    source_lang: str
    target_lang: str
    text_type: str = "general"
    privacy_mode: bool = False
    metadata: dict | None = None


@dataclass(frozen=True)
class TranslationResult:
    translated_text: str
    provider: str
    source_lang: str
    target_lang: str
    used_placeholders: bool = False
    source_references: list[dict] = field(default_factory=list)


class TranslationProvider(ABC):
    name: str

    @abstractmethod
    def available(self) -> bool:
        pass

    @abstractmethod
    def translate(self, request: TranslationRequest) -> str:
        pass
