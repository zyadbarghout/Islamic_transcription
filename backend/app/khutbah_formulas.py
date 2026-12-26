"""Repair near-miss ASR errors inside standard khutbah formulas.

Friday sermons repeat a small set of fixed Arabic formulas. A single misheard
word inside one can invert its meaning for the audience: on the SAT dev split
Nemotron heard "وارض اللهم عن الخلفاء" (be pleased with the caliphs) as
"وضل اللهم عن الخلفاء", which every translator then rendered as a prayer
against them. These formulas are known in advance, so a near-exact match is
restored to its canonical wording before translation.

The repair is deliberately narrow: same word count, only word substitutions,
each substituted word must sound similar to the canonical one, and most of the
formula must already match exactly. Quran and hadith text is handled by the
reference corpus, not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable

FORMULAS: tuple[str, ...] = (
    "الحمد لله نحمده ونستعينه ونستغفره",
    "ونعوذ بالله من شرور أنفسنا ومن سيئات أعمالنا",
    "من يهده الله فلا مضل له ومن يضلل فلا هادي له",
    "وأشهد أن لا إله إلا الله وحده لا شريك له",
    "وأشهد أن محمدا عبده ورسوله",
    "فإن خير الحديث كتاب الله وخير الهدي هدي محمد",
    "وشر الأمور محدثاتها وكل محدثة بدعة وكل بدعة ضلالة",
    "أقول قولي هذا وأستغفر الله لي ولكم",
    "بارك الله لي ولكم في القرآن العظيم",
    "ونفعني وإياكم بما فيه من الآيات والذكر الحكيم",
    "اللهم صل وسلم وبارك على عبدك ورسولك نبينا محمد",
    "وارض اللهم عن الخلفاء الراشدين",
    "أبي بكر وعمر وعثمان وعلي",
    "اللهم أعز الإسلام والمسلمين",
    "وأذل الشرك والمشركين",
    "واحم حوزة الدين وانصر عبادك المؤمنين",
    "اللهم آمنا في أوطاننا وأصلح أئمتنا وولاة أمورنا",
    "اللهم وفق ولاة أمور المسلمين",
    "واجعلهم رحمة لعبادك المؤمنين",
    "يا ذا الجلال والإكرام",
)


# Mishearings that are acoustically close but not spelled alike, observed on
# real sermons. Every other substitution must look like the canonical word.
KNOWN_MISHEARINGS: dict[str, frozenset[str]] = {
    "وارض": frozenset({"وضل", "وارد", "وعرض"}),
}
MIN_WORD_SIMILARITY = 0.65


@dataclass(frozen=True)
class FormulaRepair:
    formula: str
    original: str
    repaired: str


def _max_substitutions(length: int) -> int:
    return 1 if length <= 4 else 2 if length <= 7 else 3


def repair_formulas(
    text: str,
    normalize: Callable[[str], str],
) -> tuple[str, list[FormulaRepair]]:
    """Return text with near-miss formulas restored, plus what changed."""

    words = text.split()
    keys = [normalize(word) for word in words]
    KNOWN_MISHEARING_KEYS = {
        normalize(canonical): {normalize(heard) for heard in heard_as}
        for canonical, heard_as in KNOWN_MISHEARINGS.items()
    }
    repairs: list[FormulaRepair] = []
    for formula in FORMULAS:
        canonical = formula.split()
        canonical_keys = [normalize(word) for word in canonical]
        length = len(canonical)
        start = 0
        while start + length <= len(words):
            window = keys[start : start + length]
            differing = [i for i in range(length) if window[i] != canonical_keys[i]]
            exact = length - len(differing)
            if (
                differing
                and len(differing) <= _max_substitutions(length)
                and exact >= 3
                and all(
                    window[i] in KNOWN_MISHEARING_KEYS.get(canonical_keys[i], ())
                    or SequenceMatcher(None, window[i], canonical_keys[i]).ratio()
                    >= MIN_WORD_SIMILARITY
                    for i in differing
                )
            ):
                original = " ".join(words[start : start + length])
                for i in differing:
                    words[start + i] = canonical[i]
                    keys[start + i] = canonical_keys[i]
                repairs.append(
                    FormulaRepair(formula, original, " ".join(words[start : start + length]))
                )
                start += length
                continue
            start += 1
    return " ".join(words), repairs
