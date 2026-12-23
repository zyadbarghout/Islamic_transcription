#!/usr/bin/env python3
"""Learn where Arabic phrases end, from punctuated hadith texts and Quran verses.

Reads the HadeethEnc rows of the reference database, hides the punctuation and
fits a small logistic model to it. Verse ends teach it Quran openings, which
sermons quote all the time. One hadith text in five is kept out of training
and used for the printed score. Writes backend/app/phrase_ends.npy (~10 s).
"""

from __future__ import annotations

import os
import random
import re
import sqlite3
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.phrase_ends import SIZE, WEIGHTS_PATH, features  # noqa: E402


def parse(text: str) -> tuple[list[str], list[bool]]:
    """Words without punctuation, and whether a phrase ends after each one."""
    text = re.sub(r"[«»\"“”\u200e\u200f\[\]()\-–]", " ", text)
    text = re.sub(r"\s+([،,.؟!؛:])", r"\1", text)
    words: list[str] = []
    ends: list[bool] = []
    for raw in text.split():
        if re.search(r"[\u0621-\u064a]", raw):
            words.append(re.sub(r"[^\w\u0600-\u06ff]|[،؛؟]", "", raw))
            # Not ":" - what follows "he said:" belongs to it.
            ends.append(bool(re.search(r"[.؟!؛،,]", raw[-2:])))
    return words, ends


def verses(database: sqlite3.Connection) -> list[tuple[list[str], list[bool | None]]]:
    """Each surah as one text. None marks gaps in long verses: they contain
    stops that this edition does not print, so nothing can be learned there."""
    surahs: dict[int, tuple[list[str], list[bool | None]]] = {}
    for surah, printed, plain in database.execute(
        "SELECT surah_number, text_uthmani, text_normalized FROM quran_ayahs ORDER BY surah_number, ayah_number"
    ):
        spoken = plain.split()
        if len(printed.split()) != len(spoken):
            continue
        # The plain text writes a final "\u0649\u0670" with an extra alef.
        spoken = [w[:-1] if p.endswith("\u0649\u0670") and w.endswith("\u0627") else w
                  for p, w in zip(printed.split(), spoken)]
        words, ends = surahs.setdefault(surah, ([], []))
        words += spoken
        ends += [False if len(spoken) <= 15 else None] * (len(spoken) - 1) + [True]
    return list(surahs.values())


def held_out(key: str) -> bool:
    return zlib.crc32(f"{key}:7".encode()) % 5 == 0


def fit(x: np.ndarray, y: np.ndarray, epochs: int = 8, rate: float = 0.1) -> np.ndarray:
    """Logistic regression over hashed features (AdaGrad)."""
    weights, squares = np.zeros(SIZE, np.float32), np.full(SIZE, 1e-6, np.float32)
    order = np.random.default_rng(0)
    for _ in range(epochs):
        for batch in np.array_split(order.permutation(len(x)), max(1, len(x) // 2048)):
            error = 1 / (1 + np.exp(-weights[x[batch]].sum(1))) - y[batch]
            step = np.bincount(x[batch].ravel(), np.repeat(error, x.shape[1]), SIZE) * 100 / len(batch)
            used = np.nonzero(step)[0]
            squares[used] += step[used] ** 2
            weights[used] -= rate * step[used] / np.sqrt(squares[used])
    return weights


def ranking_quality(score: np.ndarray, y: np.ndarray) -> float:
    """Chance that a real phrase end scores above another gap (AUC)."""
    rank = np.empty(len(score))
    rank[np.argsort(score)] = np.arange(len(score))
    ends = y.sum()
    return float((rank[y > 0].sum() - ends * (ends - 1) / 2) / (ends * (len(y) - ends)))


def main() -> None:
    database = os.getenv("REFERENCE_DB_PATH") or str(ROOT / "data" / "references.sqlite")
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    rows = connection.execute(
        "SELECT hadith_key, arabic_text FROM hadiths WHERE source_name LIKE 'HadeethEnc%' ORDER BY hadith_key"
    ).fetchall()
    train, test = [], []
    for key, text in rows:
        words, ends = parse(text)
        # Texts with hardly any punctuation would teach that nothing ends.
        if len(words) >= 6 and sum(ends) * 14 >= len(words):
            (test if held_out(key) else train).append((words, ends))
    if not test:
        raise SystemExit("The HadeethEnc texts are missing; run scripts/import_quranlab_hadith.py first")
    # The same hadith is often listed twice: four words around a gap that
    # appear in a test text are never trained on.
    seen = {tuple(words[i - 2:i + 2]) for words, _ in test for i in range(2, len(words))}
    chance = random.Random(0)
    x, y = [], []
    for words, ends in train + verses(connection):
        for i in range(2, len(words)):
            if ends[i - 1] is None or tuple(words[i - 2:i + 2]) in seen:
                continue
            # Live, the words after a gap arrive one by one: also learn
            # from one word, and from none.
            heard = chance.choices((i, i + 1, i + 2), (0.15, 0.25, 0.6))[0]
            x.append(features(words[:heard], i))
            y.append(ends[i - 1])
    weights = fit(np.array(x, np.int32), np.array(y, np.float32))
    truth = np.array([ends[i - 1] for words, ends in test for i in range(2, len(words))], np.float32)
    print(f"{len(x)} gaps learned, {len(truth)} held out")
    for heard in (0, 1, 2):
        held = np.array([features(words[:i + heard], i) for words, _ in test for i in range(2, len(words))])
        print(f"  {heard} following words: AUC {ranking_quality(weights[held].sum(1), truth):.3f}")
    np.save(WEIGHTS_PATH, weights.astype(np.float16))
    print(f"Saved {WEIGHTS_PATH} ({WEIGHTS_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
