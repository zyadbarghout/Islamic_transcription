"""Turn a caption into the words a voice should say.

A reader sees "z. B." and thinks "zum Beispiel"; a voice model spells it out
("Z Punkt B"), and the full stops also cut the sentence into pieces. Only the
voice gets this text: the caption on screen keeps its short form.
"""

from __future__ import annotations

import re

_GAP = r"[ \u00a0\u202f]?"


def _short(*letters: str) -> str:
    """Pattern for a dotted abbreviation as people type it: z.B. / z. B. / z.B"""
    return rf"\.{_GAP}".join(letters) + r"(?:\.|(?!\w))"


# (pattern, words). Matched as whole words, ignoring case.
_ABBREVIATIONS = {
    "de": [
        (_short("z", "B"), "zum Beispiel"),
        (_short("d", "h"), "das heißt"),
        (_short("i", "d", "R"), "in der Regel"),
        (_short("m", "a", "W"), "mit anderen Worten"),
        (_short("u", "a"), "unter anderem"),
        (_short("v", "a"), "vor allem"),
        (_short("u", "U"), "unter Umständen"),
        (_short("z", "T"), "zum Teil"),
        (_short("s", "o"), "siehe oben"),
        (_short("s", "u"), "siehe unten"),
        (rf"[ou]\.{_GAP}ä\.", "oder Ähnliches"),
        (rf"v\.{_GAP}Chr\.", "vor Christus"),
        (rf"n\.{_GAP}Chr\.", "nach Christus"),
        (rf"n\.{_GAP}(?:d\.{_GAP})?H\.", "nach der Hidschra"),
        (r"usw\.", "und so weiter"),
        (r"etc\.", "et cetera"),
        (r"bzw\.", "beziehungsweise"),
        (r"bspw\.", "beispielsweise"),
        (r"ca\.", "circa"),
        (r"vgl\.", "vergleiche"),
        (r"ggf\.", "gegebenenfalls"),
        (r"evtl\.", "eventuell"),
        (r"inkl\.", "inklusive"),
        (r"sog\.", "sogenannte"),
        (r"Dr\.", "Doktor"),
        (r"Prof\.", "Professor"),
        (r"Jh\.", "Jahrhundert"),
        (r"Mio\.", "Millionen"),
        (r"Mrd\.", "Milliarden"),
        (r"Nr\.", "Nummer"),
        (r"Kap\.", "Kapitel"),
        (r"Bd\.(?=\s*\d)", "Band"),
        (r"S\.(?=\s*\d)", "Seite"),
        (r"V\.(?=\s*\d)", "Vers"),
    ],
    "en": [
        (_short("e", "g"), "for example"),
        (_short("i", "e"), "that is"),
        (r"etc\.", "et cetera"),
        (r"vs\.", "versus"),
        (r"approx\.", "approximately"),
        (r"cf\.", "compare"),
        (r"Mr\.", "Mister"),
        (r"Mrs\.", "Missus"),
        (r"Dr\.", "Doctor"),
        (r"Prof\.", "Professor"),
        (r"(?-i:No)\.(?=\s*\d)", "number"),
        (r"vol\.(?=\s*\d)", "volume"),
        (r"pp?\.(?=\s*\d)", "page"),
    ],
}
# These can also end a sentence: "usw. Danach" must keep its full stop.
_MAY_END = {"usw.", "etc."}

# Honorifics, only where the form is unmistakable: in brackets, dotted, as the
# Arabic ligature, or PBUH/SAW/SWT in capitals ("saw" is an English verb).
_HONORIFICS = [
    (r"ﷺ|\(\s*(?:(?i:pbuh|saws?)|s\.?\s?a\.?\s?w\.?(?:\s?s\.?)?|s\.?\s?a\.?\s?s\.?)\s*\)|\b(?:PBUH|SAWS?)\b|\bs\.\s?a\.\s?[ws]\.",
     {"en": "peace and blessings be upon him", "de": "Allahs Segen und Friede auf ihm"}),
    (r"ﷻ|\(\s*(?i:s\.?\s?w\.?\s?t)\.?\s*\)|\bSWT\b|\bs\.\s?w\.\s?t\.",
     {"en": "glorified and exalted is He", "de": "gepriesen und erhaben ist Er"}),
    (r"\(\s*a\.?\s?s\.?\s*\)", {"en": "peace be upon him", "de": "Friede sei mit ihm"}),
    # Said of men, women and groups alike, so no "him" or "her".
    (r"\(\s*r\.?\s?a\.?\s*\)", {"en": "may Allah be pleased with them", "de": "Allahs Wohlgefallen auf ihnen"}),
]

_VERSE = re.compile(
    r"(?P<open>[(\[]\s*)?(?P<name>(?:Surah?|Sure|Quran|Qur['’]an|Koran)\s+)?"
    r"(?P<sura>\d{1,3}):\s?(?P<first>\d{1,3})(?:\s?[-–]\s?(?P<last>\d{1,3}))?(?P<close>\s*[)\]])?",
    re.IGNORECASE,
)


def _verse(match: re.Match[str], locale: str) -> str:
    # A bare 10:30 may be a time of day.
    if not (match["name"] or (match["open"] and match["close"])):
        return match[0]
    chapter, verse, verses, to = (
        ("Sure", "Vers", "Vers", "bis") if locale == "de" else ("Surah", "verse", "verses", "to")
    )
    said = f"{chapter} {match['sura']}, "
    said += f"{verses} {match['first']} {to} {match['last']}" if match["last"] else f"{verse} {match['first']}"
    bracketed = match["open"] and match["close"]
    return f", {said}," if bracketed else (match["open"] or "") + said + (match["close"] or "")


def spoken_text(text: str, locale: str) -> str:
    text = " ".join(text.split())
    for pattern, words in _HONORIFICS:
        if locale in words:
            text = re.sub(rf"\s*,?\s*(?:{pattern})", f", {words[locale]},", text)
    if locale in _ABBREVIATIONS:
        text = _VERSE.sub(lambda match: _verse(match, locale), text)
    for pattern, words in _ABBREVIATIONS.get(locale, []):

        def say(match: re.Match[str], words: str = words) -> str:
            rest = text[match.end():].lstrip()
            ends = not rest or (match[0].lower() in _MAY_END and rest[0].isupper())
            return words + ("." if ends else "")

        text = re.sub(rf"(?<![\w.]){pattern}", say, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",(?:\s*,)+", ",", text)
    return re.sub(r",\s*([.!?;:)])", r"\1", text).strip(" ,")
