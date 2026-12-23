"""How likely it is that a phrase ends between two spoken Arabic words.

Live speech has no punctuation, and hand-written word lists missed most real
phrase ends. The weights are learned from punctuated Arabic by
``scripts/train_phrase_ends.py``; scoring one gap takes microseconds.
"""

from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .semantic_boundaries import normalize_boundary_arabic

WEIGHTS_PATH = Path(__file__).with_name("phrase_ends.npy")
SIZE = 1 << 17


@lru_cache(maxsize=1)
def _weights() -> np.ndarray:
    return np.load(WEIGHTS_PATH).astype(np.float32)


@lru_cache(maxsize=20_000)
def _normal(word: str) -> str:
    return normalize_boundary_arabic(word).replace(" ", "")


def features(words: list[str], index: int) -> list[int]:
    """Hashed clues around the gap before ``words[index]``: words, endings, openings."""
    l3, l2, l1, r1, r2 = (
        _normal(words[i]) if 0 <= i < len(words) else "" for i in range(index - 3, index + 2)
    )
    clues = (
        "b", f"a{l1}", f"c{l2} {l1}", f"n{l3} {l2} {l1}", f"d{r1}", f"e{r1} {r2}", f"f{l1} {r1}",
        f"g{l1[-1:]}", f"h{l1[-2:]}", f"i{l1[-3:]}", f"j{r1[:1]}", f"k{r1[:2]}", f"l{r1[:3]}",
        f"m{l1[-2:]} {r1[:2]}", f"o{r2[:3]} {r1[:1]}", f"p{l2[:3]} {l1[:2]}{l1[-1:]}",
    )
    return [zlib.crc32(clue.encode()) % SIZE for clue in clues]


def phrase_end_score(words: list[str], index: int) -> float:
    """Log-odds that a phrase ends before ``words[index]``; above 0 means likely.

    With ``index == len(words)`` nothing has been said after the gap yet and
    only the left side is judged.
    """
    return float(_weights()[features(words, index)].sum())
