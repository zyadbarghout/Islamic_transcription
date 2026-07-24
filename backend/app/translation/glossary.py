from dataclasses import dataclass


@dataclass(frozen=True)
class GlossaryTerm:
    source_lang: str
    target_lang: str
    source_term: str
    preferred_translation: str


DEFAULT_GLOSSARY = [
    GlossaryTerm("ar", "en", "taqwa", "taqwa"),
    GlossaryTerm("ar", "en", "tawhid", "Tawhid"),
    GlossaryTerm("ar", "en", "sunnah", "Sunnah"),
    GlossaryTerm("ar", "en", "hadith", "Hadith"),
    GlossaryTerm("ar", "en", "ihsan", "ihsan"),
    GlossaryTerm("ar", "de", "taqwa", "Taqwa"),
    GlossaryTerm("ar", "de", "tawhid", "Tawhid"),
    GlossaryTerm("ar", "de", "sunnah", "Sunna"),
    GlossaryTerm("ar", "de", "hadith", "Hadith"),
    GlossaryTerm("ar", "de", "ihsan", "Ihsan"),
]


def apply_glossary(text: str, source_lang: str, target_lang: str) -> str:
    output = text
    for term in DEFAULT_GLOSSARY:
        if term.source_lang != source_lang or term.target_lang != target_lang:
            continue
        for variant in {term.source_term, term.source_term.lower(), term.source_term.title()}:
            output = output.replace(variant, term.preferred_translation)
    return output
