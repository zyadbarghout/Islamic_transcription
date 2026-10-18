from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median
from typing import Iterable, Literal


BoundaryKind = Literal["natural", "soft", "emergency"]

_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_TERMINAL = re.compile(r"[.!?؟؛…]\s*$")
_TOKEN = re.compile(r"[\u0600-\u06ff]+|[A-Za-z0-9]+")

_DEPENDENT_WORDS = {
    "ان",
    "الى",
    "ثم",
    "حتى",
    "عن",
    "على",
    "عند",
    "في",
    "قال",
    "قالت",
    "اشهد",
    "واشهد",
    "فاشهد",
    "كان",
    "كانت",
    "كما",
    "كي",
    "لان",
    "لكن",
    "ما",
    "فان",
    "وان",
    "متى",
    "من",
    "كل",
    "وكل",
    "فكل",
    "اذا",
    "اذ",
    "لو",
    "لما",
    "قبل",
    "بعد",
    "بين",
    "دون",
    "غير",
    "مثل",
    "جاعل",
    "ذو",
    "ذي",
    "ذات",
    "اولي",
    "ولا",
    "يا",
    "الامام",
    "الحافظ",
    "الشيخ",
    "النبي",
    "الصحابي",
    "العلامه",
    "اخرج",
    "اخبرنا",
    "حدثنا",
    "اتقوا",
    "الذي",
    "التي",
    "الذين",
    "اللاتي",
    "اللائي",
}
_DEPENDENT_PHRASES = (
    "اخرج الامام",
    "اخرج الحافظ",
    "اخرج الشيخ",
    "اخبرنا الامام",
    "حدثنا الامام",
    "رحمه الله",
    "رضي الله",
    "قال الامام",
    "قال النبي",
    "قال رسول",
    "من حديث",
    "عن ابي",
    "عن ابن",
)
_NEW_DISCOURSE = (
    "اما بعد",
    "واشهد ان",
    "اشهد ان",
    "فاشهد ان",
    "ايها المسلمون",
    "ايها المومنون",
    "يا ايها",
    "اوصيكم",
    "فاوصيكم",
    "ثم قال",
    "وقال تعالى",
    "قال الله تعالى",
    "وقال رسول الله",
    "ومن ذلك",
    "والحديث التالي",
    "قال الله",
    "قال تعالى",
    "قال رسول الله",
    "قال النبي",
    "وفي الحديث",
    "وفي الايه",
    "وفي الايات",
    # Common khutbah transitions. These are meaningful clause openings even
    # when they begin with a conjunction; treating every leading ``و``/``ف``
    # as attachment caused safe pauses to be ignored for entire paragraphs.
    "عباد الله",
    "يا عباد الله",
    "اللهم",
    "اصلوا وسلموا",
    "وصلوا وسلموا",
    "ومن كان",
    "فمن كان",
    "فاذكروا الله",
)

_RIGHT_CONTEXT_CONTINUATIONS = (
    # Paired khutbah clauses and common dependent continuations.
    "ونستعينه",
    "ونستغفره",
    "ونعوذ",
    "من شرور",
    "ومن سييات",
    "ومن يضلل",
    "فلا مضل",
    "فلا هادي",
    # Attribution/name tails must stay with the title on their left.
    "بن ",
    "ابن ",
    "ابي ",
    "ابو ",
    "رحمه الله",
    "رضي الله",
)

_RIGHT_CONTEXT_DEPENDENT_WORDS = {
    "ان",
    "انه",
    "الذي",
    "التي",
    "الذين",
    "الى",
    "او",
    "بل",
    "ثم",
    "حتى",
    "عن",
    "على",
    "عند",
    "في",
    "كما",
    "كي",
    "لكن",
    "ما",
    "من",
    "ولا",
    # Prepositions carrying an attached pronoun refer back to the left side
    # ("نقل | عنه ابن رجب"): never evidence that a new thought started.
    *{
        preposition + pronoun
        for preposition in ("عن", "من", "ل", "ب", "في", "علي", "الي", "مع", "عند")
        for pronoun in ("ه", "ها", "هم", "هما", "هن", "ك", "كم", "نا")
    },
}

_INCOMPLETE_PATTERNS = (
    re.compile(r"(?:و?اشهد)\s+ان(?:\s+\S+){0,7}\s+محم(?:د[ا]?)?$"),
    re.compile(r"يا\s+ايها(?:\s+\S+){1,7}\s+اتقوا$"),
    re.compile(r"يا\s+ايها(?:\s+\S+){1,7}\s+اتقوا\s+رب(?:كم)?$"),
    re.compile(r"يا\s+ايها\s+الذين\s+امنوا\s+اتقوا\s+الله$"),
    re.compile(r"يا\s+ايها\s+الناس\s+اتقوا\s+ربكم$"),
)

_LIKELY_CONTINUATION_PATTERNS = (
    # Conventional paired clauses in the khutbah opening. A speaker often
    # takes a short breath between the halves, but translating either half in
    # isolation loses the parallel meaning.
    re.compile(r"نحمده(?:\s+ونستعينه)(?:\s+ونستغفره)?$"),
    re.compile(r"ونعوذ\s+بالله$"),
    re.compile(r"من\s+يهده\s+الله\s+فلا\s+مضل\s+له$"),
    re.compile(r"وكل\s+محدثه\s+بدعه$"),
    re.compile(r"وكل\s+بدعه\s+ضلاله$"),
    # Common Quran openings that are syntactically well-formed prefixes but
    # normally continue into a predicate, qualification, or paired command.
    re.compile(r"يا\s+ايها\s+الذين\s+امنوا\s+اتقوا\s+الله$"),
    re.compile(r"يا\s+ايها\s+الناس\s+اتقوا\s+ربكم$"),
)

# Decoder fragments observed when an acoustic stream was committed between
# syllables. These are not valid semantic endings and must always wait for the
# following acoustic chunk. Single Arabic letters are included generically;
# the longer entries cover common sacred-text/name prefixes from venue traces.
_TRUNCATED_TAILS = {
    "الل",
    "محم",
    "الارحا",
    "والارحا",
}


def normalize_boundary_arabic(text: str) -> str:
    text = _DIACRITICS.sub("", text)
    text = text.translate(
        str.maketrans(
            {
                "أ": "ا",
                "إ": "ا",
                "آ": "ا",
                "ٱ": "ا",
                "ى": "ي",
                "ؤ": "و",
                "ئ": "ي",
                "ة": "ه",
                "ـ": "",
            }
        )
    )
    return " ".join(_TOKEN.findall(text.casefold()))


def boundary_tokens(text: str) -> list[str]:
    return normalize_boundary_arabic(text).split()


_NORMALIZED_DEPENDENT_WORDS = {
    normalize_boundary_arabic(value) for value in _DEPENDENT_WORDS
}
_NORMALIZED_RIGHT_CONTEXT_DEPENDENT_WORDS = {
    normalize_boundary_arabic(value)
    for value in _RIGHT_CONTEXT_DEPENDENT_WORDS
}
_NORMALIZED_TRUNCATED_TAILS = {
    normalize_boundary_arabic(value) for value in _TRUNCATED_TAILS
}


def looks_incomplete(text: str) -> bool:
    compact = " ".join(text.split()).strip()
    if not compact:
        return True
    words = boundary_tokens(compact)
    if not words:
        return True
    tail = " ".join(words[-4:])
    last = words[-1]
    if len(last) == 1 or last in _NORMALIZED_TRUNCATED_TAILS:
        return True
    if last in _NORMALIZED_DEPENDENT_WORDS or (
        last.startswith("و") and last[1:] in _NORMALIZED_DEPENDENT_WORDS
    ):
        return True
    if any(tail.endswith(phrase) for phrase in _DEPENDENT_PHRASES):
        return True
    return any(pattern.search(" ".join(words)) for pattern in _INCOMPLETE_PATTERNS)


def starts_new_discourse(text: str) -> bool:
    normalized = normalize_boundary_arabic(text)
    return any(normalized.startswith(phrase) for phrase in _NEW_DISCOURSE)


def right_context_continues(text: str) -> bool:
    """Whether the new stable words are grammatically tied to the left side."""

    normalized = normalize_boundary_arabic(text)
    if not normalized or starts_new_discourse(normalized):
        return False
    if any(normalized.startswith(phrase) for phrase in _RIGHT_CONTEXT_CONTINUATIONS):
        return True
    first = normalized.split()[0]
    if first in _NORMALIZED_RIGHT_CONTEXT_DEPENDENT_WORDS:
        return True
    # A leading conjunction normally continues the current thought. Explicit
    # discourse openings such as ``وأشهد`` were handled above first.
    return bool(
        len(first) > 1
        and first[0] in {"و", "ف"}
        and first[1:] not in {"اشهد", "اوصيكم"}
    )


def right_context_confirms_boundary(
    left: str,
    right: str,
    decision: "SemanticBoundaryDecision",
    *,
    continuing_sacred_text: bool = False,
    completed_sacred_text: bool = False,
) -> bool:
    """Use stable words after a pause to confirm a semantic boundary.

    This is deliberately asymmetric: continuation evidence wins easily,
    while a generic split needs an independent left clause, three stable
    right-side words, and a pause substantially longer than the speaker's
    median. It therefore resolves a boundary early without turning ordinary
    khutbah breaths into sentence breaks.
    """

    right_tokens = boundary_tokens(right)
    if not right_tokens or decision.incomplete or decision.continuation_likely:
        return False
    if continuing_sacred_text or likely_continuation(left):
        return False
    if right_context_continues(right):
        return False
    if starts_new_discourse(right):
        return len(right_tokens) >= 2
    if completed_sacred_text or "completed_quran_verse" in decision.reason:
        return len(right_tokens) >= 2
    if "terminal_punctuation" in decision.reason:
        return len(right_tokens) >= 2

    pause = decision.pause_seconds or 0.0
    typical = decision.typical_pause_seconds or 0.5
    return bool(
        decision.score >= 0.74
        and decision.token_count >= 5
        and len(right_tokens) >= 3
        and pause >= max(0.85, typical * 1.35)
    )


def likely_continuation(text: str) -> bool:
    normalized = normalize_boundary_arabic(text)
    return any(pattern.search(normalized) for pattern in _LIKELY_CONTINUATION_PATTERNS)


def typical_pause_seconds(samples: Iterable[float], default: float = 0.50) -> float:
    usable = [value for value in samples if 0.15 <= value <= 8.0]
    if not usable:
        return default
    return max(0.30, min(2.0, float(median(usable))))


@dataclass(frozen=True)
class SemanticBoundaryDecision:
    score: float
    reason: str
    kind: BoundaryKind
    incomplete: bool
    token_count: int
    continuation_likely: bool = False
    pause_seconds: float | None = None
    typical_pause_seconds: float | None = None

    @property
    def natural(self) -> bool:
        return self.kind == "natural" and self.score >= 0.72


@dataclass(frozen=True)
class TokenBoundaryReconciliation:
    """A semantic split selected independently of an acoustic chunk seam."""

    split_index: int
    left_text: str
    right_text: str
    score: float
    margin: float
    confirmed: bool
    reason: str


def _right_can_open_clause(text: str) -> bool:
    tokens = boundary_tokens(text)
    if not tokens:
        return False
    if starts_new_discourse(text):
        return True
    first = tokens[0]
    if first in {"قال", "قالت", "اما", "ان", "انه"}:
        return len(tokens) >= 2
    # ``ثم`` can either attach a short continuation or introduce the next
    # independently predicated clause. Once a subject/verb follows it, the
    # right side is coherent and must not receive the generic dependency
    # penalty merely because it begins with a conjunction.
    if first == "ثم":
        return len(tokens) >= 3 and tokens[1] not in {
            "ان",
            "الى",
            "في",
            "على",
            "عن",
        }
    if first in {"ومن", "فمن"} and len(tokens) >= 3:
        return tokens[1] == "كان" or (
            len(tokens[1]) >= 3 and tokens[1][0] in {"ا", "ت", "ن", "ي"}
        )
    # Conditional/relative clauses such as ``ما يفتح الله`` and ``من يهده
    # الله`` are coherent new units even though their first token is normally
    # classified as dependent without right-hand context.
    if first in {"ما", "من"} and len(tokens) >= 3:
        second = tokens[1]
        return len(second) >= 3 and second[0] in {"ا", "ت", "ن", "ي"}
    return False


def rank_token_boundary_candidates(
    combined_text: str,
    *,
    acoustic_seam: int,
    pause_candidates: dict[int, float] | None = None,
    window_tokens: int = 24,
    min_right_tokens: int = 3,
    typical_pause: float = 0.5,
) -> list[TokenBoundaryReconciliation]:
    """Rank inter-word boundaries without granting acoustic chunks ownership.

    Callers can impose a short confirmation horizon on this complete list
    instead of rediscovering an old high score after a paragraph has grown.
    """

    words = combined_text.split()
    if len(words) < min_right_tokens + 2:
        return []
    pause_candidates = pause_candidates or {}
    lower = max(2, acoustic_seam - window_tokens)
    upper = min(len(words) - min_right_tokens, acoustic_seam + window_tokens)
    ranked: list[tuple[float, int, str]] = []
    for index in range(lower, upper + 1):
        left = " ".join(words[:index]).strip()
        right = " ".join(words[index:]).strip()
        if not left or not right:
            continue
        pause = pause_candidates.get(index)
        decision = score_boundary(
            left,
            pause_seconds=pause,
            typical_pause=typical_pause,
        )
        score = decision.score
        reasons = [decision.reason]
        new_discourse = starts_new_discourse(right)
        right_opens = _right_can_open_clause(right)
        if right_opens:
            # A named discourse/formula opening is stronger than a generic
            # grammatical opening and can reveal a boundary that lies several
            # words before an acoustic-manager seam.
            score += 0.30 if new_discourse else 0.18
            reasons.append("independent_right_clause")
        elif right_context_continues(right):
            score -= 0.45
            reasons.append("right_attaches_left")
        if decision.incomplete or decision.continuation_likely:
            score -= 0.30
        if pause is not None:
            # A pause at this exact word position is considerably stronger
            # than the acoustic manager seam, which may occur several words
            # later because of the eight-second streaming target.
            score += min(0.24, 0.10 + max(0.0, pause - 0.25) * 0.18)
            reasons.append("token_aligned_pause")
        if index == acoustic_seam and pause is None:
            score += 0.02
        # Prefer useful, balanced semantic units.  This is deliberately a
        # small tie-breaker: syntax and an observed pause still decide the
        # boundary, but a four-word caption should not beat a nearby complete
        # 12-word clause and leave an oversized continuation.
        if index < 6:
            score -= 0.22
            reasons.append("undersized_left_unit")
        elif 10 <= index <= 32:
            score += 0.06
            reasons.append("balanced_left_unit")
        elif index > 44:
            score -= min(0.10, (index - 44) * 0.006)
            reasons.append("oversized_left_unit")
        ranked.append((max(0.0, min(1.0, score)), index, "+".join(reasons)))

    if not ranked:
        return []
    ranked.sort(key=lambda item: item[0], reverse=True)
    results: list[TokenBoundaryReconciliation] = []
    for rank, (score, index, reason) in enumerate(ranked):
        competitor = max(
            (other_score for other_rank, (other_score, _, _) in enumerate(ranked) if other_rank != rank),
            default=0.0,
        )
        margin = max(0.0, score - competitor)
        right_count = len(words) - index
        explicit = "terminal_punctuation" in reason or "completed_quran" in reason
        required_right = 2 if explicit else min_right_tokens
        results.append(
            TokenBoundaryReconciliation(
                split_index=index,
                left_text=" ".join(words[:index]).strip(),
                right_text=" ".join(words[index:]).strip(),
                score=score,
                margin=margin,
                confirmed=bool(
                    right_count >= required_right
                    and score >= 0.78
                    and margin >= 0.12
                ),
                reason=f"token_timeline_reconciled:{reason}",
            )
        )
    return results


def reconcile_token_boundary(
    combined_text: str,
    *,
    acoustic_seam: int,
    pause_candidates: dict[int, float] | None = None,
    window_tokens: int = 24,
    min_right_tokens: int = 3,
    typical_pause: float = 0.5,
) -> TokenBoundaryReconciliation | None:
    """Return the strongest boundary for compatibility callers."""

    ranked = rank_token_boundary_candidates(
        combined_text,
        acoustic_seam=acoustic_seam,
        pause_candidates=pause_candidates,
        window_tokens=window_tokens,
        min_right_tokens=min_right_tokens,
        typical_pause=typical_pause,
    )
    return ranked[0] if ranked else None


def score_boundary(
    text: str,
    *,
    pause_seconds: float | None = None,
    typical_pause: float = 0.50,
    stable: bool = True,
    boundary_reason: str | None = None,
    completed_sacred_text: bool = False,
    continuing_sacred_text: bool = False,
) -> SemanticBoundaryDecision:
    """Score semantic completion without making elapsed time the decision.

    Silence contributes evidence relative to this speaker's cadence. Arabic
    syntax and stable text decide whether that evidence is safe to act on.
    """

    compact = " ".join(text.split()).strip()
    tokens = boundary_tokens(compact)
    token_count = len(tokens)
    incomplete = looks_incomplete(compact) and not completed_sacred_text
    continuation_expected = bool(
        not completed_sacred_text
        and (continuing_sacred_text or likely_continuation(compact))
    )
    # A stable, syntactically independent Arabic clause should normally cross
    # the natural-boundary threshold at this speaker's *typical* pause.  The
    # syntax penalty below still makes incomplete attributions and dependent
    # tails decisively non-final.
    score = 0.14 if stable and token_count else 0.0
    reasons: list[str] = []

    if _TERMINAL.search(compact):
        score += 0.38
        reasons.append("terminal_punctuation")
    if completed_sacred_text:
        score += 0.40
        reasons.append("completed_quran_verse")
    if token_count >= 3 and not incomplete:
        score += 0.40
        # This is a candidate clause, not proof of syntactic independence.
        # Context arriving after the pause still gets a chance to merge it.
        reasons.append("arabic_clause_candidate")
    elif token_count >= 2 and not incomplete:
        score += 0.18

    if pause_seconds is not None and pause_seconds > 0:
        ratio = pause_seconds / max(0.25, typical_pause)
        score += max(0.04, min(0.30, 0.12 + 0.12 * (ratio - 0.5)))
        reasons.append("speaker_cadence")

    if incomplete:
        score -= 0.55
        reasons.append("dependent_arabic_tail")
    elif continuing_sacred_text:
        # A likely continuing recitation is stronger than an ordinary paired
        # clause: do not start the settle timer until the next ayah boundary or
        # later context resolves it.
        score -= 0.38
        reasons.append("continuation_expected")
    elif continuation_expected:
        reasons.append("continuation_expected")
    if boundary_reason == "close":
        score = 1.0
        reasons = ["session_end"]
    elif boundary_reason == "emergency":
        return SemanticBoundaryDecision(
            score=max(0.0, min(1.0, score)),
            reason="audio_memory_safeguard",
            kind="emergency",
            incomplete=incomplete,
            token_count=token_count,
            continuation_likely=continuation_expected,
            pause_seconds=pause_seconds,
            typical_pause_seconds=typical_pause,
        )

    kind: BoundaryKind = "natural"
    if token_count >= 32 and score >= 0.64:
        kind = "soft"
        reasons.append("long_unit_best_break")
    elif token_count >= 52:
        kind = "soft"
        score = max(score, 0.56)
        reasons.append("long_unit_best_available_break")

    return SemanticBoundaryDecision(
        score=max(0.0, min(1.0, score)),
        reason="+".join(dict.fromkeys(reasons)) or "insufficient_boundary_evidence",
        kind=kind,
        incomplete=incomplete,
        token_count=token_count,
        continuation_likely=continuation_expected,
        pause_seconds=pause_seconds,
        typical_pause_seconds=typical_pause,
    )
