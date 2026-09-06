"""Rebase remaining ASR recommendations without re-running inference."""
from difflib import SequenceMatcher

from .live_models import AsrCandidate


def alternative_phrase(source: str, candidate: str, start: int, end: int) -> str | None:
    """Apply one decoder's changes together, never mixing competing patches.

    A suggestion must fit the selection exactly. If a changed region crosses
    its edge, leave that larger change to the phrase editor instead of cutting
    a word or silently editing text outside the reviewer's selection.
    """
    changes = []
    for tag, i, j, a, b in SequenceMatcher(None, source, candidate, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        touches = (i < end and j > start) or (i == j and start <= i <= end)
        if not touches:
            continue
        if i < start or j > end:
            return None
        changes.append((i - start, j - start, candidate[a:b]))
    phrase = source[start:end]
    for i, j, replacement in reversed(changes):
        phrase = phrase[:i] + replacement + phrase[j:]
    return phrase if phrase.strip() and phrase != source[start:end] else None


def rebase_candidates(old: str, edited: str, candidates: list[AsrCandidate]) -> list[AsrCandidate]:
    before, after = old.split(), edited.split()
    mapping = {}
    for block in SequenceMatcher(None, before, after, autojunk=False).get_matching_blocks():
        mapping.update({block.a + offset: block.b + offset for offset in range(block.size)})
    rebased = []
    for candidate in candidates:
        alternative = candidate.text.split()
        replacements = []
        for tag, i, j, a, b in SequenceMatcher(None, before, alternative, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            if i == j:
                # An insertion is still anchored only if both neighbors survived.
                if i > 0 and i < len(before) and mapping.get(i) == mapping.get(i - 1, -2) + 1:
                    replacements.append((mapping[i], mapping[i], alternative[a:b]))
            elif all(k in mapping for k in range(i, j)) and mapping[j - 1] - mapping[i] == j - i - 1:
                replacements.append((mapping[i], mapping[j - 1] + 1, alternative[a:b]))
        words = list(after)
        for start, end, replacement in sorted(replacements, reverse=True):
            words[start:end] = replacement
        text = " ".join(words)
        if text != edited or candidate.selected:
            rebased.append(candidate.model_copy(update={"text": text}))
    return rebased
