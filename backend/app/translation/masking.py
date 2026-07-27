import re
from typing import Any


PUBLIC_REFERENCE_STATUSES = {"verified", "admin_approved", "auto_applied"}


def _ref_value(ref: Any, name: str, default: Any = None) -> Any:
    if isinstance(ref, dict):
        return ref.get(name, default)
    return getattr(ref, name, default)


def _placeholder(kind: str, reference: str) -> str:
    key = reference.replace(":", "_").replace("-", "_").replace(" ", "_")
    return f"[{kind.upper()}_REF_{key}]"


def mask_religious_references(text: str, detected_refs: list[Any]) -> tuple[str, dict[str, Any]]:
    masked_text = text
    placeholder_map: dict[str, Any] = {}
    for ref in detected_refs:
        if _ref_value(ref, "status") not in PUBLIC_REFERENCE_STATUSES:
            continue
        kind = _ref_value(ref, "kind") or _ref_value(ref, "type")
        if kind not in {"quran", "hadith"}:
            continue
        excerpt = _ref_value(ref, "excerpt") or _ref_value(ref, "canonical_arabic_text")
        reference = _ref_value(ref, "reference") or _ref_value(ref, "reference_key")
        if not excerpt or not reference:
            continue
        match = re.search(rf"(?<!\w){re.escape(excerpt)}(?!\w)", masked_text)
        if not match:
            continue
        placeholder = _placeholder(kind, reference)
        masked_text = f"{masked_text[:match.start()]}{placeholder}{masked_text[match.end():]}"
        placeholder_map[placeholder] = ref
    return masked_text, placeholder_map


def replace_placeholders(translated_text: str, placeholder_map: dict[str, Any], target_lang: str) -> str:
    output = translated_text
    for placeholder, ref in placeholder_map.items():
        translations = _ref_value(ref, "translations", {}) or {}
        replacement = translations.get(target_lang) or _ref_value(ref, "canonical_arabic_text") or _ref_value(ref, "excerpt")
        if replacement:
            parts = re.findall(r"[A-Z0-9]+", placeholder.upper())
            translated_placeholder = r"\[\s*" + r"[\s_-]*".join(map(re.escape, parts)) + r"\s*\]"
            if replacement.rstrip().endswith((".", "!", "?")):
                translated_placeholder += r"\s*[,;:]?"
            output = re.sub(translated_placeholder, lambda _: replacement, output, flags=re.IGNORECASE)
    # The optional punctuation in the placeholder expression prevents cloud
    # punctuation from following a verified sentence as ".," without touching
    # legitimate punctuation inside the verified translation itself.
    return re.sub(r"\s+([,.;:!?])", r"\1", output)
