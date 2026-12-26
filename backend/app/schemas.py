from typing import Any, Literal

from pydantic import BaseModel, Field


class Translation(BaseModel):
    language: str
    text: str
    provider: str = "local"
    used_placeholders: bool = False
    edited: bool = False
    retranslated: bool = False
    approved: bool = False


class ReferenceMatch(BaseModel):
    kind: str
    title: str
    reference: str
    confidence: float
    excerpt: str
    status: Literal[
        "verified", "probable", "admin_approved", "auto_applied", "rejected"
    ] = "verified"
    source_name: str = "local_corpus"
    source_url: str | None = None
    canonical_arabic_text: str | None = None
    canonical_arabic_title: str | None = None
    normalized_query: str | None = None
    translations: dict[str, str] = Field(default_factory=dict)
    translation_sources: dict[str, str] = Field(default_factory=dict)
    translation_titles: dict[str, str] = Field(default_factory=dict)
    canonical_translation_excerpts: dict[str, str] = Field(default_factory=dict)
    detected_text: str | None = None
    start_char: int | None = None
    end_char: int | None = None
    alternate_references: list[str] = Field(default_factory=list)
    source_attribution: str | None = None
    corpus_version: str | None = None
    translation_excerpt_confidence: float | None = Field(default=None, ge=0, le=1)
    clause_alignments: list[dict[str, Any]] = Field(default_factory=list)
    # A decoder can omit a short run while continuing to decode exact words
    # on both sides.  The live matcher records this separately from ordinary
    # fuzzy matching so canonical recovery remains narrow and auditable.
    canonical_gap_recovery: bool = False
    canonical_gap_token_count: int = Field(default=0, ge=0)
    canonical_gap_replacement_text: str | None = None
