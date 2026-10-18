import csv
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from rapidfuzz import fuzz


INSERT_RE = re.compile(r"INSERT\s+INTO\s+[`\"]?(?P<table>\w+)[`\"]?.*?VALUES\s*(?P<values>.+?);", re.I | re.S)


def best_window_similarity(query: str, candidate: str) -> tuple[float, float]:
    query_tokens = query.split()
    candidate_tokens = candidate.split()
    if not query_tokens or not candidate_tokens:
        return 0.0, 0.0
    if len(query_tokens) <= len(candidate_tokens):
        target_tokens = query_tokens
        search_tokens = candidate_tokens
    else:
        target_tokens = candidate_tokens
        search_tokens = query_tokens
    target_set = set(target_tokens)
    best_similarity = 0.0
    best_overlap = 0.0
    ranked_windows = []
    if len(search_tokens) <= len(target_tokens) + 2:
        ranked_windows.append((0.0, search_tokens))
    else:
        # Same overlap as rebuilding set(window) per position, maintained with
        # a sliding token count: this ran ~7k times per caption lookup.
        for size in range(max(2, len(target_tokens) - 1), len(target_tokens) + 2):
            counts: dict[str, int] = {}
            shared = 0
            for token in search_tokens[:size]:
                counts[token] = counts.get(token, 0) + 1
                if counts[token] == 1 and token in target_set:
                    shared += 1
            for start in range(len(search_tokens) - size + 1):
                if start:
                    leaving = search_tokens[start - 1]
                    counts[leaving] -= 1
                    if counts[leaving] == 0:
                        del counts[leaving]
                        if leaving in target_set:
                            shared -= 1
                    entering = search_tokens[start + size - 1]
                    counts[entering] = counts.get(entering, 0) + 1
                    if counts[entering] == 1 and entering in target_set:
                        shared += 1
                overlap = shared / max(1, min(len(target_set), len(counts)))
                ranked_windows.append((overlap, start, size))
        ranked_windows.sort(key=lambda item: item[0], reverse=True)
        ranked_windows = [
            (overlap, search_tokens[start:start + size])
            for overlap, start, size in ranked_windows[:6]
        ]
    for precomputed_overlap, window in ranked_windows:
        window_text = " ".join(window)
        target_text = " ".join(target_tokens)
        similarity = fuzz.ratio(target_text, window_text) / 100
        overlap = precomputed_overlap or (
            len(target_set & set(window)) / max(1, min(len(target_set), len(set(window))))
        )
        if similarity + overlap > best_similarity + best_overlap:
            best_similarity = similarity
            best_overlap = overlap
    return best_similarity, best_overlap


@dataclass(frozen=True)
class QuranAyah:
    ayah_key: str
    surah_number: int
    ayah_number: int
    text_uthmani: str
    text_normalized: str
    source_name: str = "Tanzil"
    source_url: str = "https://tanzil.net/download/"


@dataclass(frozen=True)
class HadithRecord:
    hadith_key: str
    collection: str
    hadith_number: str
    arabic_text: str
    normalized_text: str
    arabic_matn: str | None = None
    normalized_matn: str | None = None
    english_text: str | None = None
    grade: str | None = None
    source_name: str = "sanad-hadith dev import"
    source_url: str = "https://github.com/ceefour/sanad-hadith"
    arabic_title: str | None = None
    translations: dict[str, str] = field(default_factory=dict)
    translation_titles: dict[str, str] = field(default_factory=dict)
    translation_sources: dict[str, str] = field(default_factory=dict)
    bibliographic_references: tuple[str, ...] = ()
    source_attribution: str | None = None
    clause_alignments: tuple[dict[str, Any], ...] = ()


class LocalReferenceStore:
    def __init__(self, db_path: Path, normalizer) -> None:
        self.db_path = db_path
        self.normalize = normalizer
        self._reviewed_title_index: list[tuple[str, str]] | None = None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def status(self) -> dict:
        return {
            "sqlite_path": str(self.db_path),
            "quran_ayahs": self._count("quran_ayahs"),
            "quran_translations": self._count("quran_translations"),
            "quran_translation_sources": self._translation_source_counts(),
            "hadiths": self._count("hadiths"),
            "hadith_sources": self._source_counts(),
            "hadiths_with_bibliography": self._count_hadith_bibliography(),
            "hadith_fast_clusters": self._count("hadith_clusters"),
        }

    def _hadith_cluster_text(self, row: sqlite3.Row) -> str:
        return str(
            row["normalized_matn"]
            or self.normalize(row["arabic_title"] or "")
            or row["normalized_text"]
            or ""
        ).strip()

    @staticmethod
    def _cluster_shingles(normalized: str, *, limit: int = 12) -> list[str]:
        tokens = normalized.split()
        if len(tokens) < 3:
            return []
        shingles = {
            " ".join(tokens[index : index + 3])
            for index in range(len(tokens) - 2)
        }
        # Long lexical anchors are generally much more distinctive in Arabic
        # narration text than conjunction-heavy short shingles.
        ranked = sorted(
            shingles,
            key=lambda value: (
                -sum(len(token) for token in value.split()),
                hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(),
            ),
        )
        ordered = [
            *(
                " ".join(tokens[index : index + 3])
                for index in range(min(4, len(tokens) - 2))
            ),
            *(
                " ".join(tokens[index : index + 3])
                for index in range(max(0, len(tokens) - 4), len(tokens) - 2)
            ),
            *ranked,
        ]
        return list(dict.fromkeys(ordered))[:limit]

    @staticmethod
    def _cluster_source_quality(row: sqlite3.Row) -> tuple[int, int, int]:
        source = str(row["source_name"] or "")
        reviewed = int(
            source.startswith("HadeethEnc reviewed")
            or source.startswith("Reviewed corpus")
            or source == "LK Hadith Corpus (Bukhari gold)"
        )
        try:
            translations = json.loads(row["translations_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            translations = {}
        translated = len(translations) + int(bool(row["english_text"]))
        try:
            citations = json.loads(row["bibliographic_references_json"] or "[]")
        except (TypeError, ValueError, json.JSONDecodeError):
            citations = []
        return reviewed, translated, len(citations)

    def ensure_hadith_fast_index(self) -> None:
        """Build the versioned narration-cluster index when corpus rows change."""

        with self._connect() as db:
            row_count = int(db.execute("SELECT COUNT(*) FROM hadiths").fetchone()[0])
            version = db.execute(
                "SELECT value FROM reference_meta WHERE key = 'hadith_fast_index_version'"
            ).fetchone()
            indexed_rows = db.execute(
                "SELECT value FROM reference_meta WHERE key = 'hadith_fast_index_rows'"
            ).fetchone()
            if (
                version
                and version["value"] == "3"
                and indexed_rows
                and int(indexed_rows["value"]) == row_count
            ):
                return
            self._rebuild_hadith_fast_index(db, row_count)

    def _rebuild_hadith_fast_index(
        self,
        db: sqlite3.Connection,
        row_count: int,
    ) -> None:
        db.execute("DELETE FROM hadith_cluster_members")
        db.execute("DELETE FROM hadith_cluster_tokens")
        db.execute("DELETE FROM hadith_cluster_shingles")
        db.execute("DELETE FROM hadith_clusters")
        db.execute("DELETE FROM hadith_clusters_fts")
        if row_count == 0:
            db.executemany(
                "INSERT OR REPLACE INTO reference_meta (key, value) VALUES (?, ?)",
                (("hadith_fast_index_version", "3"), ("hadith_fast_index_rows", "0")),
            )
            return

        rows = db.execute(
            """
            SELECT hadith_key, collection, hadith_number, normalized_text,
                   normalized_matn, arabic_title, english_text, source_name,
                   translations_json, bibliographic_references_json
            FROM hadiths
            ORDER BY COALESCE(NULLIF(normalized_matn, ''), normalized_text), hadith_key
            """
        )
        exact_groups: list[dict[str, Any]] = []
        members: list[tuple[int, str]] = []
        current_normalized = ""
        current_rows: list[sqlite3.Row] = []

        def finish_exact_group() -> None:
            if not current_rows:
                return
            group_index = len(exact_groups)
            representative = max(current_rows, key=self._cluster_source_quality)
            citations: list[str] = []
            for item in current_rows:
                citation = f'{item["collection"]} {item["hadith_number"]}'.strip()
                if citation:
                    citations.append(citation)
                try:
                    citations.extend(
                        json.loads(item["bibliographic_references_json"] or "[]")
                    )
                except (TypeError, ValueError, json.JSONDecodeError):
                    pass
                members.append((group_index, str(item["hadith_key"])))
            exact_groups.append(
                {
                    "normalized": current_normalized,
                    "representative": str(representative["hadith_key"]),
                    "quality": self._cluster_source_quality(representative),
                    "citations": list(dict.fromkeys(citations)),
                }
            )

        for row in rows:
            normalized = self._hadith_cluster_text(row)
            if not normalized:
                continue
            if current_rows and normalized != current_normalized:
                finish_exact_group()
                current_rows = []
            current_normalized = normalized
            current_rows.append(row)
        finish_exact_group()

        parent = list(range(len(exact_groups)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        # Each exact group enters only a handful of distinctive shingle
        # buckets. Candidate pairs are therefore bounded before the 94%
        # near-variant comparison is attempted.
        buckets: dict[str, list[int] | None] = {}
        for index, group in enumerate(exact_groups):
            candidates: set[int] = set()
            for shingle in self._cluster_shingles(group["normalized"], limit=6):
                bucket = buckets.get(shingle)
                if bucket is not None:
                    candidates.update(bucket)
            left_tokens = group["normalized"].split()
            for candidate in candidates:
                right = exact_groups[candidate]
                right_tokens = right["normalized"].split()
                length_ratio = len(left_tokens) / max(1, len(right_tokens))
                if 0.90 <= length_ratio <= 1.11 and fuzz.ratio(
                    group["normalized"], right["normalized"]
                ) >= 94:
                    union(index, candidate)
            for shingle in self._cluster_shingles(group["normalized"], limit=6):
                bucket = buckets.get(shingle)
                if bucket is None and shingle in buckets:
                    continue
                if bucket is None:
                    buckets[shingle] = [index]
                elif len(bucket) < 12:
                    bucket.append(index)
                else:
                    buckets[shingle] = None

        grouped: dict[int, list[int]] = defaultdict(list)
        for index in range(len(exact_groups)):
            grouped[find(index)].append(index)
        cluster_ids: dict[int, int] = {}
        cluster_rows: list[tuple[int, str, str, str]] = []
        final_groups: dict[int, dict[str, Any]] = {}
        for cluster_id, indexes in enumerate(grouped.values(), start=1):
            best = max(indexes, key=lambda item: exact_groups[item]["quality"])
            citations = list(
                dict.fromkeys(
                    citation
                    for item in indexes
                    for citation in exact_groups[item]["citations"]
                )
            )
            representative = exact_groups[best]
            cluster_rows.append(
                (
                    cluster_id,
                    representative["representative"],
                    representative["normalized"],
                    json.dumps(citations, ensure_ascii=False),
                )
            )
            final_groups[cluster_id] = representative
            for item in indexes:
                cluster_ids[item] = cluster_id

        db.executemany(
            """
            INSERT INTO hadith_clusters
            (cluster_id, representative_key, normalized_matn, citations_json)
            VALUES (?, ?, ?, ?)
            """,
            cluster_rows,
        )
        db.executemany(
            "INSERT INTO hadith_cluster_members (cluster_id, hadith_key) VALUES (?, ?)",
            ((cluster_ids[group_index], key) for group_index, key in members),
        )
        db.executemany(
            "INSERT INTO hadith_clusters_fts (rowid, normalized_matn) VALUES (?, ?)",
            ((cluster_id, normalized, ) for cluster_id, _key, normalized, _citations in cluster_rows),
        )

        token_frequency: Counter[str] = Counter()
        for _cluster_id, _key, normalized, _citations in cluster_rows:
            token_frequency.update(set(normalized.split()))
        token_rows: list[tuple[str, int, float]] = []
        shingle_rows: list[tuple[str, int]] = []
        for cluster_id, _key, normalized, _citations in cluster_rows:
            tokens = set(normalized.split())
            rare_tokens = sorted(
                tokens,
                key=lambda token: (token_frequency[token], -len(token), token),
            )[:12]
            token_rows.extend(
                (token, cluster_id, 1.0 / max(1, token_frequency[token]))
                for token in rare_tokens
            )
            shingle_rows.extend(
                (shingle, cluster_id)
                for shingle in self._cluster_shingles(normalized, limit=12)
            )
        db.executemany(
            "INSERT OR IGNORE INTO hadith_cluster_tokens (token, cluster_id, weight) VALUES (?, ?, ?)",
            token_rows,
        )
        db.executemany(
            "INSERT OR IGNORE INTO hadith_cluster_shingles (shingle, cluster_id) VALUES (?, ?)",
            shingle_rows,
        )
        db.executemany(
            "INSERT OR REPLACE INTO reference_meta (key, value) VALUES (?, ?)",
            (
                ("hadith_fast_index_version", "3"),
                ("hadith_fast_index_rows", str(row_count)),
            ),
        )

    def search_hadith_clusters(
        self,
        text: str,
        *,
        limit: int = 12,
    ) -> list[HadithRecord]:
        query = self.normalize(text)
        tokens = query.split()
        # Three-token matn excerpts are useful reviewer candidates (for
        # example ``إنما الأعمال بالنيات``). Verification policy remains much
        # stricter, so allowing retrieval here cannot auto-cite a short phrase.
        if len(tokens) < 3:
            return []
        self.ensure_hadith_fast_index()
        shingles = {
            " ".join(tokens[index : index + 3])
            for index in range(len(tokens) - 2)
        }
        with self._connect() as db:
            votes: Counter[int] = Counter()
            # FTS ranks every plausible clause in one indexed query and is
            # tolerant of one corrupted ASR token (for example ``العمال`` for
            # ``الأعمال``). It also avoids several large IN/GROUP BY scans on
            # common sermon vocabulary.
            stop_tokens = {
                "قال", "الله", "عليه", "وسلم", "صلى", "النبي", "رسول",
            }
            fts_tokens = [
                token
                for token in dict.fromkeys(tokens)
                if len(token) >= 3 and token not in stop_tokens
            ][:32]
            if fts_tokens:
                fts_query = " OR ".join(
                    f'"{token.replace(chr(34), chr(34) * 2)}"'
                    for token in fts_tokens
                )
                try:
                    fts_rows = db.execute(
                        """
                        SELECT rowid AS cluster_id,
                               bm25(hadith_clusters_fts) AS rank
                        FROM hadith_clusters_fts
                        WHERE hadith_clusters_fts MATCH ?
                        ORDER BY rank
                        LIMIT 48
                        """,
                        (fts_query,),
                    ).fetchall()
                except sqlite3.OperationalError:
                    fts_rows = []
                for rank, row in enumerate(fts_rows):
                    votes[int(row["cluster_id"])] += max(1, 48 - rank)
            # Rare postings remain the precision fallback when FTS finds too
            # few rows. They are not repeated for every attribution clause.
            if shingles and len(votes) < 24:
                values = list(shingles)[:200]
                placeholders = ",".join("?" for _ in values)
                for row in db.execute(
                    f"SELECT cluster_id, COUNT(*) AS matches FROM hadith_cluster_shingles "
                    f"WHERE shingle IN ({placeholders}) GROUP BY cluster_id "
                    "ORDER BY matches DESC LIMIT 36",
                    values,
                ):
                    votes[int(row["cluster_id"])] += int(row["matches"]) * 4
            unique_tokens = list(dict.fromkeys(tokens))[:120]
            if unique_tokens and len(votes) < 24:
                placeholders = ",".join("?" for _ in unique_tokens)
                for row in db.execute(
                    f"SELECT cluster_id, SUM(weight) AS score FROM hadith_cluster_tokens "
                    f"WHERE token IN ({placeholders}) GROUP BY cluster_id "
                    "ORDER BY score DESC LIMIT 48",
                    unique_tokens,
                ):
                    votes[int(row["cluster_id"])] += float(row["score"] or 0)
            cluster_ids = [item[0] for item in votes.most_common(max(24, limit * 2))]
            if not cluster_ids:
                return []
            placeholders = ",".join("?" for _ in cluster_ids)
            rows = db.execute(
                f"""
                SELECT h.*, c.cluster_id, c.citations_json
                FROM hadith_clusters AS c
                JOIN hadiths AS h ON h.hadith_key = c.representative_key
                WHERE c.cluster_id IN ({placeholders})
                """,
                cluster_ids,
            ).fetchall()
        ranked = self._rank_hadith(query, rows, limit)
        by_key = {str(row["hadith_key"]): row for row in rows}
        return [
            record.__class__(
                **{
                    **record.__dict__,
                    "bibliographic_references": tuple(
                        dict.fromkeys(
                            [
                                *record.bibliographic_references,
                                *json.loads(
                                    by_key[record.hadith_key]["citations_json"] or "[]"
                                ),
                            ]
                        )
                    ),
                }
            )
            for record in ranked
        ]

    def quran_memory_index(
        self,
    ) -> list[tuple[str, str, dict[str, str], dict[str, str]]]:
        """Load normalized ayat and pinned QuranEnc translations for live masking."""
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT q.text_normalized,
                       q.text_uthmani,
                       (
                         SELECT t.text
                         FROM quran_translations AS t
                         WHERE t.ayah_key = q.ayah_key
                           AND t.language = 'en'
                           AND t.source_name LIKE 'QuranEnc.com%'
                         ORDER BY t.edition
                         LIMIT 1
                       ) AS english_text,
                       (
                         SELECT t.text
                         FROM quran_translations AS t
                         WHERE t.ayah_key = q.ayah_key
                           AND t.language = 'de'
                           AND t.source_name LIKE 'QuranEnc.com%'
                         ORDER BY t.edition
                         LIMIT 1
                       ) AS german_text,
                       (
                         SELECT t.source_name || ' · ' || t.edition
                         FROM quran_translations AS t
                         WHERE t.ayah_key = q.ayah_key
                           AND t.language = 'en'
                           AND t.source_name LIKE 'QuranEnc.com%'
                         ORDER BY t.edition
                         LIMIT 1
                       ) AS english_source,
                       (
                         SELECT t.source_name || ' · ' || t.edition
                         FROM quran_translations AS t
                         WHERE t.ayah_key = q.ayah_key
                           AND t.language = 'de'
                           AND t.source_name LIKE 'QuranEnc.com%'
                         ORDER BY t.edition
                         LIMIT 1
                       ) AS german_source
                FROM quran_ayahs AS q
                ORDER BY length(q.text_normalized) DESC
                """
            ).fetchall()
        return [
            (
                row["text_normalized"],
                row["text_uthmani"],
                {
                    locale: text
                    for locale, text in (
                        ("en", row["english_text"]),
                        ("de", row["german_text"]),
                    )
                    if text
                },
                {
                    locale: source
                    for locale, source in (
                        ("en", row["english_source"]),
                        ("de", row["german_source"]),
                    )
                    if source
                },
            )
            for row in rows
        ]

    def quran_ayah_index(self) -> list[QuranAyah]:
        """Load the small canonical Quran index for exact live span checks."""
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT ayah_key, surah_number, ayah_number, text_uthmani,
                       text_normalized, source_name, source_url
                FROM quran_ayahs
                ORDER BY length(text_normalized) DESC
                """
            ).fetchall()
        return [QuranAyah(**dict(row)) for row in rows]

    def ensure_imports(self) -> None:
        quran_path = self._find_quran_sql()
        if quran_path and self._count("quran_ayahs") == 0:
            self.import_tanzil_sql(quran_path)
        translation_path = self._find_quran_translation_json()
        if translation_path and self._count("quran_translations") == 0:
            self.import_quran_translation_json(translation_path)
        for quranenc_path in self._find_quranenc_translation_jsons():
            self.import_quran_translation_json(quranenc_path)
        sanad_dir = self._find_sanad_dir()
        if sanad_dir and self._count("hadiths") == 0:
            self.import_sanad_hadith(sanad_dir)
        lk_dir = self._find_lk_hadith_dir()
        if lk_dir and self._count_source("hadiths", "LK Hadith Corpus%") == 0:
            self.import_lk_hadith(lk_dir)

    def search_quran(self, text: str, limit: int = 10) -> list[QuranAyah]:
        query = self.normalize(text)
        if len(query.split()) < 2:
            return []
        tokens = [token for token in query.split() if len(token) > 1]
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT ayah_key, surah_number, ayah_number, text_uthmani, text_normalized, source_name, source_url
                FROM quran_ayahs
                WHERE text_normalized LIKE ?
                LIMIT ?
                """,
                (f"%{query}%", limit),
            ).fetchall()
            if len(rows) < limit:
                if tokens:
                    rare_tokens = self._rare_fts_tokens(
                        db,
                        "quran_ayahs_vocab",
                        tokens,
                        limit=12,
                    )
                    fts_query = " OR ".join(
                        f'"{token}"' for token in rare_tokens
                    )
                    rows.extend(
                        db.execute(
                            """
                            SELECT q.ayah_key, q.surah_number, q.ayah_number,
                                   q.text_uthmani, q.text_normalized,
                                   q.source_name, q.source_url
                            FROM quran_ayahs_fts
                            JOIN quran_ayahs AS q ON q.rowid = quran_ayahs_fts.rowid
                            WHERE quran_ayahs_fts MATCH ?
                            ORDER BY bm25(quran_ayahs_fts)
                            LIMIT ?
                            """,
                            (fts_query, max(80, limit * 12)),
                        ).fetchall()
                    )
        return self._rank_quran(query, rows, limit)

    def search_quran_windows(
        self,
        texts: list[str],
        limit_per_window: int = 16,
        total_limit: int = 256,
    ) -> list[QuranAyah]:
        """Retrieve a diverse candidate set for multiple possible quote spans.

        All window queries share one SQLite connection. Ranking each window
        independently prevents one long or repeated quotation from consuming
        the candidate budget for every other quotation in the segment.
        """
        queries = list(dict.fromkeys(
            query
            for text in texts
            for query in [self.normalize(text)]
            if len(query.split()) >= 2
        ))
        if not queries:
            return []
        candidates: dict[str, QuranAyah] = {}
        with self._connect() as db:
            for query in queries:
                rows = db.execute(
                    """
                    SELECT ayah_key, surah_number, ayah_number, text_uthmani,
                           text_normalized, source_name, source_url
                    FROM quran_ayahs
                    WHERE text_normalized LIKE ?
                    LIMIT ?
                    """,
                    (f"%{query}%", limit_per_window),
                ).fetchall()
                tokens = [token for token in query.split() if len(token) > 2][:12]
                if tokens:
                    fts_query = " OR ".join(f'"{token}"' for token in tokens)
                    rows.extend(db.execute(
                        """
                        SELECT q.ayah_key, q.surah_number, q.ayah_number,
                               q.text_uthmani, q.text_normalized,
                               q.source_name, q.source_url
                        FROM quran_ayahs_fts
                        JOIN quran_ayahs AS q ON q.rowid = quran_ayahs_fts.rowid
                        WHERE quran_ayahs_fts MATCH ?
                        ORDER BY bm25(quran_ayahs_fts)
                        LIMIT ?
                        """,
                        (fts_query, max(48, limit_per_window * 4)),
                    ).fetchall())
                for ayah in self._rank_quran(query, rows, limit_per_window):
                    candidates.setdefault(ayah.ayah_key, ayah)
                    if len(candidates) >= total_limit:
                        return list(candidates.values())
        return list(candidates.values())

    def search_quran_phrase(self, text: str, limit: int = 10) -> list[QuranAyah]:
        query = self.normalize(text)
        if len(query.split()) < 2:
            return []
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT ayah_key, surah_number, ayah_number, text_uthmani, text_normalized, source_name, source_url
                FROM quran_ayahs
                WHERE text_normalized LIKE ?
                LIMIT ?
                """,
                (f"%{query}%", limit),
            ).fetchall()
        return [QuranAyah(**dict(row)) for row in rows]

    def search_hadith(self, text: str, limit: int = 10) -> list[HadithRecord]:
        query = self.normalize(text)
        if len(query.split()) < 2:
            return []
        tokens = [token for token in query.split() if len(token) > 2]
        if not tokens:
            return []
        with self._connect() as db:
            rows: list[sqlite3.Row] = []
            # Long lecture segments often begin with common connective words.
            # Taking the first tokens made FTS rank greetings and isnads ahead
            # of the rare words that actually identify a quotation. The FTS5
            # vocabulary gives us corpus document frequency, so one query over
            # the rarest useful tokens remains fast and much more selective.
            rare_tokens = self._rare_fts_tokens(
                db,
                "hadiths_vocab",
                tokens,
                limit=12,
            )
            # One pairwise-shingle query keeps the candidate set small without
            # requiring every ASR token to be correct. Any two of the eight
            # rarest terms may retrieve a narration; isolated common words no
            # longer expand the scan to thousands of rows.
            shingle_tokens = rare_tokens[:8]
            fts_query = (
                " OR ".join(
                    f'("{left}" AND "{right}")'
                    for index, left in enumerate(shingle_tokens)
                    for right in shingle_tokens[index + 1 :]
                )
                if len(shingle_tokens) >= 2
                else " OR ".join(
                    f'"{token}"' for token in rare_tokens
                )
            )
            # Rank inside the FTS index first and join only the leading
            # candidates. Joining every match (often tens of thousands of wide
            # rows) before sorting cost up to seconds per caption. The source
            # CASE only breaks exact bm25 ties, which the 4x margin preserves.
            candidate_limit = max(80, limit * 12)
            rows.extend(
                db.execute(
                    """
                    WITH ranked AS (
                        SELECT rowid, bm25(hadiths_fts) AS score
                        FROM hadiths_fts
                        WHERE hadiths_fts MATCH ?
                        ORDER BY score
                        LIMIT ?
                    )
                    SELECT h.hadith_key, h.collection, h.hadith_number, h.arabic_text, h.normalized_text,
                           h.arabic_matn, h.normalized_matn,
                           h.english_text, h.grade, h.source_name, h.source_url,
                           h.arabic_title, h.translations_json,
                           h.translation_titles_json,
                           h.translation_sources_json,
                           h.bibliographic_references_json,
                           h.source_attribution,
                           h.clause_alignments_json
                    FROM ranked
                    JOIN hadiths AS h ON h.rowid = ranked.rowid
                    ORDER BY ranked.score,
                        CASE
                            WHEN h.source_name LIKE 'HadeethEnc reviewed%' THEN 0
                            WHEN h.source_name LIKE 'Reviewed corpus · %' THEN 0
                            WHEN h.source_name LIKE 'Open Hadith Data ODbL%' THEN 0
                            WHEN h.source_name = 'LK Hadith Corpus (Bukhari gold)' THEN 0
                            WHEN h.source_name LIKE 'LK Hadith Corpus%' THEN 1
                            ELSE 2
                        END
                    LIMIT ?
                    """,
                    (fts_query, candidate_limit * 4, candidate_limit),
                ).fetchall()
            )
            # The broad English corpus contains many duplicate narrations. A
            # globally ranked FTS result can consequently fill its candidate
            # window before the smaller multilingual HadeethEnc record is
            # reached. Always reserve a small retrieval lane for HadeethEnc so
            # its reviewed translations, canonical citation and provenance can
            # enrich the winning narration cluster.
            rows.extend(
                db.execute(
                    """
                    SELECT h.hadith_key, h.collection, h.hadith_number, h.arabic_text, h.normalized_text,
                           h.arabic_matn, h.normalized_matn,
                           h.english_text, h.grade, h.source_name, h.source_url,
                           h.arabic_title, h.translations_json,
                           h.translation_titles_json,
                           h.translation_sources_json,
                           h.bibliographic_references_json,
                           h.source_attribution,
                           h.clause_alignments_json
                    FROM hadiths_fts
                    JOIN hadiths AS h ON h.rowid = hadiths_fts.rowid
                    WHERE hadiths_fts MATCH ?
                      AND h.source_name LIKE 'HadeethEnc reviewed%'
                    ORDER BY bm25(hadiths_fts)
                    LIMIT ?
                    """,
                    (fts_query, max(24, limit * 2)),
                ).fetchall()
            )
        return self._rank_hadith(query, rows, limit)

    def search_reviewed_hadith_titles(
        self, text: str, limit: int = 8
    ) -> list[HadithRecord]:
        """Recover short reviewed quotations when one ASR token is wrong.

        Full-corpus FTS deliberately requires a two-token shingle to keep live
        lookup bounded. A short famous matn can therefore be missed when ASR
        corrupts one of its few distinctive words. HadeethEnc is small enough
        to keep only its normalized titles in memory and fuzzy-rank them before
        fetching the handful of complete records that survive.
        """
        query = self.normalize(text)
        if len(query.split()) < 3:
            return []
        if self._reviewed_title_index is None:
            with self._connect() as db:
                self._reviewed_title_index = [
                    (row["hadith_key"], self.normalize(row["arabic_title"]))
                    for row in db.execute(
                        """
                        SELECT hadith_key, arabic_title
                        FROM hadiths
                        WHERE source_name LIKE 'HadeethEnc reviewed%'
                          AND arabic_title IS NOT NULL
                          AND arabic_title != ''
                        """
                    ).fetchall()
                ]
        ranked: list[tuple[float, float, str]] = []
        for hadith_key, title in self._reviewed_title_index:
            similarity, overlap = best_window_similarity(query, title)
            if similarity >= 0.72 and overlap >= 0.32:
                ranked.append((similarity, overlap, hadith_key))
        ranked.sort(reverse=True)
        keys = [item[2] for item in ranked[: max(limit * 2, 12)]]
        if not keys:
            return []
        placeholders = ",".join("?" for _ in keys)
        with self._connect() as db:
            rows = db.execute(
                f"""
                SELECT h.hadith_key, h.collection, h.hadith_number,
                       h.arabic_text, h.normalized_text, h.arabic_matn,
                       h.normalized_matn, h.english_text, h.grade,
                       h.source_name, h.source_url, h.arabic_title,
                       h.translations_json, h.translation_titles_json,
                       h.translation_sources_json,
                       h.bibliographic_references_json,
                       h.source_attribution, h.clause_alignments_json
                FROM hadiths AS h
                WHERE h.hadith_key IN ({placeholders})
                """,
                keys,
            ).fetchall()
        return self._rank_hadith(query, rows, limit)

    def quran_translations(self, ayah_key: str) -> dict[str, str]:
        return {
            language: record["text"]
            for language, record in self.quran_translation_records(ayah_key).items()
        }

    def quran_translation_sources(self, ayah_key: str) -> dict[str, str]:
        return {
            language: f'{record["source_name"]} · {record["edition"]}'
            for language, record in self.quran_translation_records(ayah_key).items()
        }

    def quran_translation_records(self, ayah_key: str) -> dict[str, dict[str, str]]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT language, edition, text, source_name, source_url
                FROM quran_translations
                WHERE ayah_key = ?
                ORDER BY CASE WHEN source_name = 'QuranEnc.com' THEN 0 ELSE 1 END, edition
                """,
                (ayah_key,),
            ).fetchall()
        records = {}
        for row in rows:
            records.setdefault(row["language"], dict(row))
        return records

    def import_tanzil_sql(self, sql_path: Path) -> int:
        text = sql_path.read_text(encoding="utf-8", errors="replace")
        inserted = 0
        with self._connect() as db:
            for match in INSERT_RE.finditer(text):
                for values in self._parse_insert_values(match.group("values")):
                    row = self._parse_quran_values(values)
                    if not row:
                        continue
                    ayah = QuranAyah(
                        ayah_key=f"{row[0]}:{row[1]}",
                        surah_number=row[0],
                        ayah_number=row[1],
                        text_uthmani=row[2],
                        text_normalized=self.normalize(row[2]),
                    )
                    db.execute(
                        """
                        INSERT OR REPLACE INTO quran_ayahs
                        (ayah_key, surah_number, ayah_number, text_uthmani, text_normalized, source_name, source_url)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ayah.ayah_key,
                            ayah.surah_number,
                            ayah.ayah_number,
                            ayah.text_uthmani,
                            ayah.text_normalized,
                            ayah.source_name,
                            ayah.source_url,
                        ),
                    )
                    inserted += 1
        return inserted

    def import_quran_translation_json(
        self,
        json_path: Path,
        language: str = "en",
        edition: str = "Pickthall",
        source_name: str = "Quran API / Pickthall",
        source_url: str = "https://github.com/fawazahmed0/quran-api",
    ) -> int:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        metadata = payload.get("metadata", {})
        language = metadata.get("language", language)
        edition = metadata.get("edition", edition)
        source_name = metadata.get("source_name", source_name)
        source_url = metadata.get("source_url", source_url)
        inserted = 0
        with self._connect() as db:
            if metadata:
                db.execute(
                    """
                    DELETE FROM quran_translations
                    WHERE language = ? AND source_name = ? AND edition <> ?
                    """,
                    (language, source_name, edition),
                )
            for item in payload.get("quran", []):
                chapter = item.get("chapter")
                verse = item.get("verse")
                text = (item.get("text") or "").strip()
                if not chapter or not verse or not text:
                    continue
                db.execute(
                    """
                    INSERT OR REPLACE INTO quran_translations
                    (ayah_key, language, edition, text, source_name, source_url)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{chapter}:{verse}",
                        language,
                        edition,
                        text,
                        source_name,
                        source_url,
                    ),
                )
                inserted += 1
        return inserted

    def import_sanad_hadith(self, sanad_dir: Path) -> int:
        collections = self._read_sanad_collections(sanad_dir / "hadithcollection.tsv")
        grades = self._read_sanad_grades(sanad_dir / "authenticityproperty-hadith.tsv")
        literal_path = sanad_dir / "literal-hadith.tsv"
        if not literal_path.exists() and (sanad_dir / "literal-hadith.tsv.xz").exists():
            literal_path = self._extract_xz_to_temp(sanad_dir / "literal-hadith.tsv.xz")
        if not literal_path.exists():
            return 0
        inserted = 0
        with literal_path.open("r", encoding="utf-8", newline="") as handle, self._connect() as db:
            reader = csv.reader(handle, delimiter="\t", escapechar="\\")
            for columns in reader:
                if len(columns) < 8 or not columns[0].endswith("_text") or columns[5] != "ar":
                    continue
                parent_key = columns[8] if len(columns) > 8 and not self._is_null(columns[8]) else columns[0].removesuffix("_text")
                arabic_text = self._clean_sanad_text(columns[3] or columns[4] or columns[6])
                if len(self.normalize(arabic_text).split()) < 3:
                    continue
                collection_key = self._collection_key(parent_key)
                collection = collections.get(collection_key, collection_key.replace("hadithcollection_", "").replace("_", " ").title())
                hadith_number = parent_key.rsplit("_", 1)[-1] if parent_key.rsplit("_", 1)[-1].isdigit() else parent_key
                db.execute(
                    """
                    INSERT OR REPLACE INTO hadiths
                    (hadith_key, collection, hadith_number, arabic_text, normalized_text,
                     english_text, grade, source_name, source_url)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        parent_key,
                        collection,
                        hadith_number,
                        arabic_text,
                        self.normalize(arabic_text),
                        None,
                        grades.get(parent_key),
                        "sanad-hadith dev import",
                        "https://github.com/ceefour/sanad-hadith",
                    ),
                )
                inserted += 1
        return inserted

    def import_lk_hadith(self, corpus_dir: Path) -> int:
        root = corpus_dir / "LK Hadith Cropus" if (corpus_dir / "LK Hadith Cropus").exists() else corpus_dir
        inserted = 0
        for csv_path in sorted(root.glob("*/*.csv")):
            collection = csv_path.parent.name
            source_name = (
                "LK Hadith Corpus (Bukhari gold)"
                if collection == "Bukhari"
                else "LK Hadith Corpus (automatic segmentation)"
            )
            with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle, self._connect() as db:
                for row in csv.DictReader(handle):
                    arabic_matn = self._clean_lk_text(row.get("Arabic_Matn"))
                    english_matn = self._clean_lk_text(row.get("English_Matn"))
                    hadith_number = self._clean_hadith_number(row.get("Hadith_number"))
                    if not arabic_matn or not hadith_number or len(self.normalize(arabic_matn).split()) < 2:
                        continue
                    hadith_key = f"lk_{collection.lower().replace(' ', '_')}_{hadith_number}"
                    grade = self._clean_lk_text(row.get("English_Grade")) or self._clean_lk_text(row.get("Arabic_Grade"))
                    db.execute(
                        """
                        INSERT OR REPLACE INTO hadiths
                        (hadith_key, collection, hadith_number, arabic_text, normalized_text,
                         english_text, grade, source_name, source_url)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            hadith_key,
                            collection,
                            hadith_number,
                            arabic_matn,
                            self.normalize(arabic_matn),
                            english_matn,
                            grade,
                            source_name,
                            "https://aclanthology.org/2020.lrec-1.415/",
                        ),
                    )
                    inserted += 1
        return inserted

    def import_quranlab_hadith(
        self, rows: Iterable[dict[str, Any]]
    ) -> int:
        """Import explicitly public-domain Arabic rows from QuranLab."""
        collection_names = {
            "abudawud": "Sunan Abi Dawud",
            "ahmad": "Musnad Ahmad",
            "bukhari": "Sahih al-Bukhari",
            "darimi": "Sunan al-Darimi",
            "ibnmajah": "Sunan Ibn Majah",
            "malik": "Muwatta Malik",
            "muslim": "Sahih Muslim",
            "nasai": "Sunan an-Nasa'i",
            "tirmidhi": "Jami' al-Tirmidhi",
        }
        inserted = 0
        with self._connect() as db:
            for row in rows:
                arabic_text = str(row.get("text") or "").strip()
                hadith_number = self._clean_hadith_number(
                    str(row.get("hadith_number") or "")
                )
                collection = str(
                    row.get("collection_name_en")
                    or collection_names.get(str(row.get("collection") or ""))
                    or row.get("collection")
                    or ""
                ).strip()
                collection_id = str(
                    row.get("collection_id")
                    or row.get("collection")
                    or ""
                ).strip()
                license_text = str(row.get("license") or "").casefold()
                pinned_public_domain_row = bool(
                    collection_id in collection_names
                    and str(row.get("hadith_key") or "").startswith(
                        f"{collection_id}:"
                    )
                    and str(row.get("sunnah_url") or "").startswith(
                        "https://sunnah.com/"
                    )
                )
                if (
                    row.get("language") != "ar"
                    or not (
                        (
                            row.get("commercial_ok") is True
                            and "public domain" in license_text
                        )
                        or pinned_public_domain_row
                    )
                    or not arabic_text
                    or not hadith_number
                    or not collection
                    or len(self.normalize(arabic_text).split()) < 2
                ):
                    continue
                hadith_key = (
                    f"quranlab_{collection_id}_{hadith_number}"
                )
                arabic_matn = self._extract_arabic_matn(arabic_text)
                db.execute(
                    """
                    INSERT INTO hadiths
                    (hadith_key, collection, hadith_number, arabic_text,
                     normalized_text, arabic_matn, normalized_matn,
                     english_text, grade, source_name, source_url)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                    ON CONFLICT(hadith_key) DO UPDATE SET
                        collection = excluded.collection,
                        hadith_number = excluded.hadith_number,
                        arabic_text = excluded.arabic_text,
                        normalized_text = excluded.normalized_text,
                        arabic_matn = excluded.arabic_matn,
                        normalized_matn = excluded.normalized_matn,
                        english_text = NULL,
                        grade = excluded.grade,
                        source_name = excluded.source_name,
                        source_url = excluded.source_url
                    """,
                    (
                        hadith_key,
                        collection,
                        hadith_number,
                        arabic_text,
                        self.normalize(arabic_text),
                        arabic_matn,
                        self.normalize(arabic_matn),
                        str(row.get("grade_summary") or "").strip()
                        or "row ungraded; collection-level status only",
                        f"QuranLab Arabic PD · {collection}",
                        "https://huggingface.co/datasets/quranlab/hadith",
                    ),
                )
                inserted += 1
        return inserted

    def import_open_hadith_data(
        self,
        corpus_dir: Path,
        *,
        corpus_version: str,
    ) -> int:
        """Import the nine ODbL Open-Hadith-Data Arabic collections."""
        collections = {
            "Maliks_Muwataa": "Muwatta Malik",
            "Musnad_Ahmad_Ibn-Hanbal": "Musnad Ahmad",
            "Sahih_Al-Bukhari": "Sahih al-Bukhari",
            "Sahih_Muslim": "Sahih Muslim",
            "Sunan_Abu-Dawud": "Sunan Abi Dawud",
            "Sunan_Al-Darimi": "Sunan al-Darimi",
            "Sunan_Al-Nasai": "Sunan an-Nasa'i",
            "Sunan_Al-Tirmidhi": "Jami' al-Tirmidhi",
            "Sunan_Ibn-Maja": "Sunan Ibn Majah",
        }
        inserted = 0
        with self._connect() as db:
            for folder, collection in collections.items():
                directory = corpus_dir / folder
                paths = sorted(directory.glob("*_mushakkala*.utf8.csv"))
                if not paths:
                    raise FileNotFoundError(
                        f"Missing vocalized Open Hadith CSV for {folder}"
                    )
                with paths[0].open(
                    "r",
                    encoding="utf-8-sig",
                    errors="strict",
                    newline="",
                ) as handle:
                    for row in csv.reader(handle):
                        if len(row) < 2:
                            continue
                        hadith_number = self._clean_hadith_number(row[0])
                        arabic_text = self._clean_sanad_text(row[1])
                        if (
                            not hadith_number
                            or len(self.normalize(arabic_text).split()) < 3
                        ):
                            continue
                        key = (
                            "openhadith_"
                            + folder.casefold().replace("-", "_")
                            + f"_{hadith_number}"
                        )
                        arabic_matn = self._extract_arabic_matn(arabic_text)
                        db.execute(
                            """
                            INSERT INTO hadiths
                            (hadith_key, collection, hadith_number,
                             arabic_text, normalized_text, arabic_matn,
                             normalized_matn, english_text, grade,
                             source_name, source_url)
                            VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                            ON CONFLICT(hadith_key) DO UPDATE SET
                                collection = excluded.collection,
                                hadith_number = excluded.hadith_number,
                                arabic_text = excluded.arabic_text,
                                normalized_text = excluded.normalized_text,
                                arabic_matn = excluded.arabic_matn,
                                normalized_matn = excluded.normalized_matn,
                                source_name = excluded.source_name,
                                source_url = excluded.source_url
                            """,
                            (
                                key,
                                collection,
                                hadith_number,
                                arabic_text,
                                self.normalize(arabic_text),
                                arabic_matn,
                                self.normalize(arabic_matn),
                                f"Open Hadith Data ODbL · {collection}",
                                (
                                    "https://github.com/mhashim6/"
                                    "Open-Hadith-Data/tree/"
                                    f"{corpus_version}/{folder}"
                                ),
                            ),
                        )
                        inserted += 1
            db.execute(
                """
                INSERT OR REPLACE INTO reference_meta (key, value)
                VALUES ('open_hadith_data_revision', ?)
                """,
                (corpus_version,),
            )
            db.execute(
                """
                INSERT OR REPLACE INTO reference_meta (key, value)
                VALUES ('open_hadith_data_license', 'ODbL-1.0 / DbCL-1.0')
                """
            )
        return inserted

    def import_hadeethenc_hadith(
        self, rows: Iterable[dict[str, Any]]
    ) -> int:
        """Import aligned, verbatim HadeethEnc Arabic and reviewed renderings."""
        inserted = 0
        with self._connect() as db:
            for row in rows:
                arabic_text = str(row.get("text") or "").strip()
                hadith_number = self._clean_hadith_number(
                    str(row.get("hadeethenc_id") or "")
                )
                translations = {
                    str(locale): str(text).strip()
                    for locale, text in (
                        row.get("reviewed_translations") or {}
                    ).items()
                    if locale in {"en", "de"} and str(text).strip()
                }
                translation_titles = {
                    str(locale): str(text).strip()
                    for locale, text in (
                        row.get("reviewed_translation_titles") or {}
                    ).items()
                    if locale in {"en", "de"} and str(text).strip()
                }
                if (
                    row.get("language") != "ar"
                    or not arabic_text
                    or not hadith_number
                    or len(self.normalize(arabic_text).split()) < 2
                ):
                    continue
                translation_sources = {
                    locale: "HadeethEnc.com · reviewed verbatim edition"
                    for locale in translations
                }
                clause_alignments = self._reviewed_clause_alignments(
                    arabic_text,
                    str(row.get("title") or "").strip() or None,
                    translations,
                    translation_titles,
                )
                db.execute(
                    """
                    INSERT INTO hadiths
                    (hadith_key, collection, hadith_number, arabic_text,
                     normalized_text, english_text, grade, source_name,
                     source_url, arabic_title, translations_json,
                     translation_titles_json, translation_sources_json,
                     source_attribution, clause_alignments_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(hadith_key) DO UPDATE SET
                        collection = excluded.collection,
                        hadith_number = excluded.hadith_number,
                        arabic_text = excluded.arabic_text,
                        normalized_text = excluded.normalized_text,
                        english_text = excluded.english_text,
                        grade = excluded.grade,
                        source_name = excluded.source_name,
                        source_url = excluded.source_url,
                        arabic_title = excluded.arabic_title,
                        translations_json = excluded.translations_json,
                        translation_titles_json =
                            excluded.translation_titles_json,
                        translation_sources_json =
                            excluded.translation_sources_json,
                        source_attribution = excluded.source_attribution
                        , clause_alignments_json = excluded.clause_alignments_json
                    """,
                    (
                        f"hadeethenc_{hadith_number}",
                        "HadeethEnc",
                        hadith_number,
                        arabic_text,
                        self.normalize(arabic_text),
                        translations.get("en"),
                        str(row.get("grade") or "").strip() or None,
                        "HadeethEnc reviewed multilingual",
                        (
                            "https://hadeethenc.com/ar/browse/hadith/"
                            f"{hadith_number}"
                        ),
                        str(row.get("title") or "").strip() or None,
                        json.dumps(translations, ensure_ascii=False),
                        json.dumps(translation_titles, ensure_ascii=False),
                        json.dumps(translation_sources, ensure_ascii=False),
                        (
                            str(row.get("attribution_text") or "").strip()
                            or None
                        ),
                        json.dumps(clause_alignments, ensure_ascii=False),
                    ),
                )
                inserted += 1
        return inserted

    def merge_hadeethenc_translation(
        self,
        rows: Iterable[dict[str, Any]],
        locale: str,
        *,
        edition: str,
    ) -> tuple[int, int]:
        """Merge one current HadeethEnc locale without replacing other text.

        The pinned research snapshot can lag behind HadeethEnc's published
        translation feed. This narrow merge keeps the Arabic source row and
        all other locales intact while refreshing the selected reviewed
        translation by stable HadeethEnc ID.
        """
        if locale not in {"en", "de"}:
            raise ValueError(f"Unsupported HadeethEnc locale: {locale}")
        updated = 0
        missing = 0
        with self._connect() as db:
            for row in rows:
                hadith_number = self._clean_hadith_number(
                    str(row.get("id") or "")
                )
                translation = str(row.get("hadeeth") or "").strip()
                title = str(row.get("title") or "").strip()
                if not hadith_number or not translation:
                    continue
                existing = db.execute(
                    """
                    SELECT arabic_text, arabic_title, translations_json,
                           translation_titles_json,
                           translation_sources_json
                    FROM hadiths
                    WHERE hadith_key = ?
                    """,
                    (f"hadeethenc_{hadith_number}",),
                ).fetchone()
                if existing is None:
                    missing += 1
                    continue
                translations = json.loads(
                    existing["translations_json"] or "{}"
                )
                translation_titles = json.loads(
                    existing["translation_titles_json"] or "{}"
                )
                translation_sources = json.loads(
                    existing["translation_sources_json"] or "{}"
                )
                translations[locale] = translation
                if title:
                    translation_titles[locale] = title
                translation_sources[locale] = (
                    f"HadeethEnc.com · reviewed verbatim edition {edition}"
                )
                clause_alignments = self._reviewed_clause_alignments(
                    existing["arabic_text"],
                    existing["arabic_title"],
                    translations,
                    translation_titles,
                )
                db.execute(
                    """
                    UPDATE hadiths
                    SET english_text = CASE
                            WHEN ? = 'en' THEN ? ELSE english_text END,
                        translations_json = ?,
                        translation_titles_json = ?,
                        translation_sources_json = ?,
                        clause_alignments_json = ?
                    WHERE hadith_key = ?
                    """,
                    (
                        locale,
                        translation,
                        json.dumps(translations, ensure_ascii=False),
                        json.dumps(
                            translation_titles, ensure_ascii=False
                        ),
                        json.dumps(
                            translation_sources, ensure_ascii=False
                        ),
                        json.dumps(
                            clause_alignments, ensure_ascii=False
                        ),
                        f"hadeethenc_{hadith_number}",
                    ),
                )
                updated += 1
            db.execute(
                """
                INSERT OR REPLACE INTO reference_meta (key, value)
                VALUES (?, ?)
                """,
                (f"hadeethenc_{locale}_edition", edition),
            )
        return updated, missing

    def import_reviewed_hadith_rows(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        corpus_id: str,
        corpus_version: str,
        source_name: str,
        source_url: str,
        rebuild_fts: bool = False,
    ) -> int:
        """Import a verified, signed bilingual corpus without source rewriting."""
        inserted = 0
        safe_corpus_id = re.sub(r"[^a-z0-9_]+", "_", corpus_id.casefold())
        with self._connect() as db:
            if rebuild_fts:
                db.execute("DROP TRIGGER IF EXISTS hadiths_ai")
                db.execute("DROP TRIGGER IF EXISTS hadiths_ad")
                db.execute("DROP TRIGGER IF EXISTS hadiths_au")
            for row in rows:
                row_id = str(row.get("id") or "").strip()
                arabic_text = str(row.get("arabic_text") or "").strip()
                arabic_matn = str(
                    row.get("arabic_matn")
                    or row.get("arabic_title")
                    or self._extract_arabic_matn(arabic_text)
                    or arabic_text
                ).strip()
                collection = str(row.get("collection") or "Hadith").strip()
                hadith_number = self._clean_hadith_number(
                    str(row.get("hadith_number") or row_id)
                )
                translations = {
                    locale: str(text).strip()
                    for locale, text in (row.get("translations") or {}).items()
                    if locale in {"en", "de"} and str(text).strip()
                }
                if (
                    not row_id
                    or not arabic_text
                    or not hadith_number
                    or not translations
                    or len(self.normalize(arabic_text).split()) < 2
                ):
                    continue
                translation_sources = {
                    locale: f"{source_name} · {corpus_version}"
                    for locale in translations
                }
                clause_alignments = self._reviewed_clause_alignments(
                    arabic_text,
                    str(row.get("arabic_title") or "").strip() or None,
                    translations,
                    row.get("translation_titles") or {},
                )
                references = [
                    str(value).strip()
                    for value in row.get("references", [])
                    if str(value).strip()
                ]
                db.execute(
                    """
                    INSERT INTO hadiths
                    (hadith_key, collection, hadith_number, arabic_text,
                     normalized_text, arabic_matn, normalized_matn,
                     english_text, grade, source_name,
                     source_url, arabic_title, translations_json,
                     translation_titles_json, translation_sources_json,
                     bibliographic_references_json, source_attribution,
                     clause_alignments_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(hadith_key) DO UPDATE SET
                        collection = excluded.collection,
                        hadith_number = excluded.hadith_number,
                        arabic_text = excluded.arabic_text,
                        normalized_text = excluded.normalized_text,
                        arabic_matn = excluded.arabic_matn,
                        normalized_matn = excluded.normalized_matn,
                        english_text = excluded.english_text,
                        grade = excluded.grade,
                        source_name = excluded.source_name,
                        source_url = excluded.source_url,
                        arabic_title = excluded.arabic_title,
                        translations_json = excluded.translations_json,
                        translation_titles_json = excluded.translation_titles_json,
                        translation_sources_json = excluded.translation_sources_json,
                        bibliographic_references_json = excluded.bibliographic_references_json,
                        source_attribution = excluded.source_attribution
                        , clause_alignments_json = excluded.clause_alignments_json
                    """,
                    (
                        f"reviewed_{safe_corpus_id}_{row_id}",
                        collection,
                        hadith_number,
                        arabic_text,
                        self.normalize(arabic_text),
                        arabic_matn,
                        self.normalize(arabic_matn),
                        translations.get("en"),
                        str(row.get("grade") or "").strip() or None,
                        f"Reviewed corpus · {source_name}",
                        source_url,
                        str(row.get("arabic_title") or "").strip() or None,
                        json.dumps(translations, ensure_ascii=False),
                        json.dumps(
                            row.get("translation_titles") or {},
                            ensure_ascii=False,
                        ),
                        json.dumps(translation_sources, ensure_ascii=False),
                        json.dumps(references, ensure_ascii=False),
                        str(row.get("attribution") or "").strip() or None,
                        json.dumps(clause_alignments, ensure_ascii=False),
                    ),
                )
                inserted += 1
            if rebuild_fts:
                db.execute(
                    "INSERT INTO hadiths_fts(hadiths_fts) VALUES ('rebuild')"
                )
                db.execute(
                    """
                    CREATE TRIGGER hadiths_ai AFTER INSERT ON hadiths BEGIN
                        INSERT INTO hadiths_fts(rowid, normalized_text)
                        VALUES (new.rowid, new.normalized_text);
                    END
                    """
                )
                db.execute(
                    """
                    CREATE TRIGGER hadiths_ad AFTER DELETE ON hadiths BEGIN
                        INSERT INTO hadiths_fts(
                            hadiths_fts, rowid, normalized_text
                        ) VALUES ('delete', old.rowid, old.normalized_text);
                    END
                    """
                )
                db.execute(
                    """
                    CREATE TRIGGER hadiths_au AFTER UPDATE ON hadiths BEGIN
                        INSERT INTO hadiths_fts(
                            hadiths_fts, rowid, normalized_text
                        ) VALUES ('delete', old.rowid, old.normalized_text);
                        INSERT INTO hadiths_fts(rowid, normalized_text)
                        VALUES (new.rowid, new.normalized_text);
                    END
                    """
                )
            db.execute(
                """
                INSERT OR REPLACE INTO reference_meta (key, value)
                VALUES (?, ?)
                """,
                (f"reviewed_corpus_{safe_corpus_id}", corpus_version),
            )
        return inserted

    @staticmethod
    def _reviewed_clause_alignments(
        arabic_text: str,
        arabic_title: str | None,
        translations: dict[str, str],
        translation_titles: dict[str, str],
    ) -> list[dict[str, Any]]:
        """Build only boundary-safe, verbatim bilingual clause pairs."""
        alignments: list[dict[str, Any]] = []
        if arabic_title:
            title_translations = {
                locale: str(value).strip()
                for locale, value in translation_titles.items()
                if locale in {"en", "de"} and str(value).strip()
            }
            if title_translations:
                alignments.append(
                    {
                        "arabic_text": arabic_title,
                        "translations": title_translations,
                        "confidence": 1.0,
                        "kind": "reviewed_title",
                    }
                )

        quote_patterns = (
            r"«([^»]+)»",
            r'"([^"]+)"',
            r"„([^“]+)“",
            r"“([^”]+)”",
            r"‚([^‘]+)‘",
        )

        def quoted(value: str) -> list[str]:
            found: list[tuple[int, str]] = []
            for pattern in quote_patterns:
                found.extend(
                    (match.start(1), match.group(1).strip())
                    for match in re.finditer(pattern, value, flags=re.DOTALL)
                    if match.group(1).strip()
                )
            return [text for _, text in sorted(found)]

        source_quotes = quoted(arabic_text)
        target_quotes = {
            locale: quoted(value)
            for locale, value in translations.items()
        }
        for index, source_quote in enumerate(source_quotes):
            aligned_translations = {
                locale: values[index]
                for locale, values in target_quotes.items()
                if len(values) == len(source_quotes) and index < len(values)
            }
            if aligned_translations:
                alignments.append(
                    {
                        "arabic_text": source_quote,
                        "translations": aligned_translations,
                        "confidence": 0.98,
                        "kind": "reviewed_quote",
                    }
                )
                source_clauses = [
                    clause.strip()
                    for clause in re.split(r"[،؛.!؟?]+", source_quote)
                    if len(clause.split()) >= 3
                ]
                target_clauses = {
                    locale: [
                        clause.strip()
                        for clause in re.split(r"[;.!?]+", value)
                        if len(clause.split()) >= 3
                    ]
                    for locale, value in aligned_translations.items()
                }
                for clause_index, source_clause in enumerate(source_clauses):
                    clause_translations = {
                        locale: clauses[clause_index]
                        for locale, clauses in target_clauses.items()
                        if len(clauses) == len(source_clauses)
                    }
                    if clause_translations:
                        alignments.append(
                            {
                                "arabic_text": source_clause,
                                "translations": clause_translations,
                                "confidence": 0.97,
                                "kind": "reviewed_clause",
                            }
                        )
        return alignments

    def resolve_hadeethenc_bibliography(self) -> dict[str, int]:
        """Align reviewed HadeethEnc wording to numbered canonical editions.

        The alignment is deliberately conservative. A collection is attached
        only when the clean matn/title is an extremely close partial match, and
        near-tied numbers within one collection are left unresolved rather than
        guessed.
        """
        with self._connect() as db:
            canonical_rows = db.execute(
                """
                SELECT hadith_key, collection, hadith_number, arabic_text,
                       source_name
                FROM hadiths
                WHERE source_name LIKE 'QuranLab Arabic PD · %'
                   OR source_name LIKE 'Open Hadith Data ODbL · %'
                """
            ).fetchall()
            reviewed_rows = db.execute(
                """
                SELECT hadith_key, arabic_text, arabic_title,
                       source_attribution,
                       official_bibliographic_references_json
                FROM hadiths
                WHERE source_name LIKE 'HadeethEnc reviewed%'
                """
            ).fetchall()

            canonical: list[tuple[sqlite3.Row, str, set[str]]] = []
            token_index: dict[str, list[int]] = defaultdict(list)
            for row in canonical_rows:
                normalized = self._bibliographic_normalize(
                    row["arabic_text"]
                )
                tokens = {
                    token for token in normalized.split() if len(token) > 2
                }
                index = len(canonical)
                canonical.append((row, normalized, tokens))
                for token in tokens:
                    token_index[token].append(index)

            resolved = 0
            unresolved = 0
            linked_references = 0
            for reviewed in reviewed_rows:
                title = self._bibliographic_normalize(
                    reviewed["arabic_title"] or ""
                )
                full_text = self._bibliographic_normalize(
                    reviewed["arabic_text"]
                )
                query = title if len(title.split()) >= 4 else full_text
                query_tokens = {
                    token for token in query.split() if len(token) > 2
                }
                full_tokens = set(full_text.split())
                useful_tokens = sorted(
                    (
                        token
                        for token in query_tokens
                        if token in token_index
                    ),
                    key=lambda token: (
                        len(token_index[token]),
                        -len(token),
                        token,
                    ),
                )[:8]
                votes: Counter[int] = Counter()
                for token in useful_tokens:
                    votes.update(token_index[token])
                minimum_votes = min(3, max(1, len(useful_tokens)))
                candidate_indexes = [
                    index
                    for index, count in votes.most_common(100)
                    if count >= minimum_votes
                ]

                by_collection: dict[
                    str, list[tuple[int, float, sqlite3.Row]]
                ] = defaultdict(list)
                for index in candidate_indexes:
                    row, candidate_text, candidate_tokens = canonical[index]
                    title_partial = (
                        fuzz.partial_ratio(title, candidate_text) / 100
                        if title
                        else 0.0
                    )
                    title_overlap = (
                        len(query_tokens & candidate_tokens)
                        / max(1, len(query_tokens))
                    )
                    full_overlap = (
                        len(full_tokens & candidate_tokens)
                        / max(1, len(full_tokens))
                    )
                    full_partial = (
                        fuzz.partial_ratio(full_text, candidate_text) / 100
                        if (
                            full_text
                            and (not title or title_partial < 0.955)
                        )
                        else title_partial
                    )
                    score = max(
                        0.72 * title_partial + 0.28 * title_overlap,
                        0.72 * full_partial + 0.28 * full_overlap,
                    )
                    exact_window = bool(
                        title
                        and len(title.split()) >= 5
                        and (
                            title in candidate_text
                            or candidate_text in title
                        )
                    )
                    strong_fuzzy = (
                        title_partial >= 0.955
                        and title_overlap >= 0.82
                    ) or (
                        full_partial >= 0.955
                        and full_overlap >= 0.72
                    )
                    if exact_window or strong_fuzzy:
                        edition_priority = (
                            2
                            if row["source_name"].startswith(
                                "QuranLab Arabic PD"
                            )
                            else 1
                            if row["source_name"].startswith(
                                "Open Hadith Data ODbL"
                            )
                            else 0
                        )
                        by_collection[row["collection"]].append(
                            (edition_priority, score, row)
                        )

                citations: list[tuple[str, str]] = []
                for collection, candidates in by_collection.items():
                    candidates.sort(
                        key=lambda item: (item[0], item[1]),
                        reverse=True,
                    )
                    best_priority, best_score, best_row = candidates[0]
                    competing_numbers = {
                        row["hadith_number"]
                        for priority, score, row in candidates[1:]
                        if priority == best_priority
                        and best_score - score < 0.012
                    }
                    if (
                        competing_numbers
                        and best_row["hadith_number"]
                        not in competing_numbers
                    ):
                        continue
                    citations.append(
                        (
                            collection,
                            (
                                f"{collection} "
                                f"{best_row['hadith_number']}"
                            ),
                        )
                    )

                references = self._merge_hadith_citations(
                    [reference for _, reference in citations],
                    json.loads(
                        reviewed[
                            "official_bibliographic_references_json"
                        ] or "[]"
                    ),
                    reviewed["source_attribution"],
                )
                db.execute(
                    """
                    UPDATE hadiths
                    SET bibliographic_references_json = ?
                    WHERE hadith_key = ?
                    """,
                    (
                        json.dumps(references, ensure_ascii=False),
                        reviewed["hadith_key"],
                    ),
                )
                if references:
                    resolved += 1
                    linked_references += len(references)
                else:
                    unresolved += 1

        return {
            "resolved": resolved,
            "unresolved": unresolved,
            "linked_references": linked_references,
        }

    def apply_hadeethenc_official_bibliography(
        self,
        citations_by_id: dict[str, list[str]],
    ) -> dict[str, int]:
        """Prefer official HadeethEnc source numbers over aligned editions."""
        updated = 0
        exact = 0
        with self._connect() as db:
            for hadeethenc_id, official in citations_by_id.items():
                row = db.execute(
                    """
                    SELECT bibliographic_references_json,
                           source_attribution
                    FROM hadiths
                    WHERE hadith_key = ?
                    """,
                    (f"hadeethenc_{hadeethenc_id}",),
                ).fetchone()
                if row is None:
                    continue
                merged = self._merge_hadith_citations(
                    json.loads(
                        row["bibliographic_references_json"] or "[]"
                    ),
                    official,
                    row["source_attribution"],
                )
                db.execute(
                    """
                    UPDATE hadiths
                    SET bibliographic_references_json = ?,
                        official_bibliographic_references_json = ?
                    WHERE hadith_key = ?
                    """,
                    (
                        json.dumps(merged, ensure_ascii=False),
                        json.dumps(official, ensure_ascii=False),
                        f"hadeethenc_{hadeethenc_id}",
                    ),
                )
                updated += 1
                if official:
                    exact += 1
        return {"updated": updated, "official_exact": exact}

    def hadeethenc_ids(self) -> list[str]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT hadith_number
                FROM hadiths
                WHERE source_name LIKE 'HadeethEnc reviewed%'
                ORDER BY CAST(hadith_number AS INTEGER)
                """
            ).fetchall()
        return [str(row["hadith_number"]) for row in rows]

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as db:
            db.execute(
                """
                INSERT OR REPLACE INTO reference_meta (key, value)
                VALUES (?, ?)
                """,
                (key, value),
            )

    def meta(self, key: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT value FROM reference_meta WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row else None

    def _init_db(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS quran_ayahs (
                    ayah_key TEXT PRIMARY KEY,
                    surah_number INTEGER NOT NULL,
                    ayah_number INTEGER NOT NULL,
                    text_uthmani TEXT NOT NULL,
                    text_normalized TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_url TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_quran_normalized ON quran_ayahs(text_normalized);
                CREATE VIRTUAL TABLE IF NOT EXISTS quran_ayahs_fts USING fts5(
                    text_normalized,
                    content='quran_ayahs',
                    content_rowid='rowid',
                    tokenize='unicode61'
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS quran_ayahs_vocab
                USING fts5vocab(quran_ayahs_fts, 'row');
                CREATE TRIGGER IF NOT EXISTS quran_ayahs_ai AFTER INSERT ON quran_ayahs BEGIN
                    INSERT INTO quran_ayahs_fts(rowid, text_normalized)
                    VALUES (new.rowid, new.text_normalized);
                END;
                CREATE TRIGGER IF NOT EXISTS quran_ayahs_ad AFTER DELETE ON quran_ayahs BEGIN
                    INSERT INTO quran_ayahs_fts(quran_ayahs_fts, rowid, text_normalized)
                    VALUES ('delete', old.rowid, old.text_normalized);
                END;
                CREATE TRIGGER IF NOT EXISTS quran_ayahs_au AFTER UPDATE ON quran_ayahs BEGIN
                    INSERT INTO quran_ayahs_fts(quran_ayahs_fts, rowid, text_normalized)
                    VALUES ('delete', old.rowid, old.text_normalized);
                    INSERT INTO quran_ayahs_fts(rowid, text_normalized)
                    VALUES (new.rowid, new.text_normalized);
                END;
                CREATE TABLE IF NOT EXISTS quran_translations (
                    ayah_key TEXT NOT NULL,
                    language TEXT NOT NULL,
                    edition TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_url TEXT,
                    PRIMARY KEY (ayah_key, language, edition)
                );

                CREATE TABLE IF NOT EXISTS hadiths (
                    hadith_key TEXT PRIMARY KEY,
                    collection TEXT NOT NULL,
                    hadith_number TEXT NOT NULL,
                    arabic_text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    arabic_matn TEXT,
                    normalized_matn TEXT,
                    english_text TEXT,
                    grade TEXT,
                    source_name TEXT NOT NULL,
                    source_url TEXT,
                    arabic_title TEXT,
                    translations_json TEXT NOT NULL DEFAULT '{}',
                    translation_titles_json TEXT NOT NULL DEFAULT '{}',
                    translation_sources_json TEXT NOT NULL DEFAULT '{}',
                    bibliographic_references_json TEXT NOT NULL DEFAULT '[]',
                    official_bibliographic_references_json TEXT NOT NULL DEFAULT '[]',
                    source_attribution TEXT
                    , clause_alignments_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_hadith_normalized ON hadiths(normalized_text);
                CREATE TABLE IF NOT EXISTS reference_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS hadiths_fts USING fts5(
                    normalized_text,
                    content='hadiths',
                    content_rowid='rowid',
                    tokenize='unicode61'
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS hadiths_vocab
                USING fts5vocab(hadiths_fts, 'row');
                CREATE TABLE IF NOT EXISTS hadith_clusters (
                    cluster_id INTEGER PRIMARY KEY,
                    representative_key TEXT NOT NULL REFERENCES hadiths(hadith_key),
                    normalized_matn TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS hadith_cluster_members (
                    cluster_id INTEGER NOT NULL REFERENCES hadith_clusters(cluster_id),
                    hadith_key TEXT NOT NULL REFERENCES hadiths(hadith_key),
                    PRIMARY KEY (cluster_id, hadith_key)
                );
                CREATE INDEX IF NOT EXISTS idx_hadith_cluster_member_key
                    ON hadith_cluster_members(hadith_key);
                CREATE TABLE IF NOT EXISTS hadith_cluster_tokens (
                    token TEXT NOT NULL,
                    cluster_id INTEGER NOT NULL REFERENCES hadith_clusters(cluster_id),
                    weight REAL NOT NULL,
                    PRIMARY KEY (token, cluster_id)
                );
                CREATE INDEX IF NOT EXISTS idx_hadith_cluster_tokens_cluster
                    ON hadith_cluster_tokens(cluster_id);
                CREATE TABLE IF NOT EXISTS hadith_cluster_shingles (
                    shingle TEXT NOT NULL,
                    cluster_id INTEGER NOT NULL REFERENCES hadith_clusters(cluster_id),
                    PRIMARY KEY (shingle, cluster_id)
                );
                CREATE INDEX IF NOT EXISTS idx_hadith_cluster_shingles_cluster
                    ON hadith_cluster_shingles(cluster_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS hadith_clusters_fts USING fts5(
                    normalized_matn,
                    tokenize='unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS hadiths_ai AFTER INSERT ON hadiths BEGIN
                    INSERT INTO hadiths_fts(rowid, normalized_text) VALUES (new.rowid, new.normalized_text);
                END;
                CREATE TRIGGER IF NOT EXISTS hadiths_ad AFTER DELETE ON hadiths BEGIN
                    INSERT INTO hadiths_fts(hadiths_fts, rowid, normalized_text)
                    VALUES ('delete', old.rowid, old.normalized_text);
                END;
                CREATE TRIGGER IF NOT EXISTS hadiths_au AFTER UPDATE ON hadiths BEGIN
                    INSERT INTO hadiths_fts(hadiths_fts, rowid, normalized_text)
                    VALUES ('delete', old.rowid, old.normalized_text);
                    INSERT INTO hadiths_fts(rowid, normalized_text) VALUES (new.rowid, new.normalized_text);
                END;
                """
            )
            columns = {row["name"] for row in db.execute("PRAGMA table_info(hadiths)").fetchall()}
            if "english_text" not in columns:
                db.execute("ALTER TABLE hadiths ADD COLUMN english_text TEXT")
            if "arabic_matn" not in columns:
                db.execute("ALTER TABLE hadiths ADD COLUMN arabic_matn TEXT")
            if "normalized_matn" not in columns:
                db.execute(
                    "ALTER TABLE hadiths ADD COLUMN normalized_matn TEXT"
                )
            if "arabic_title" not in columns:
                db.execute("ALTER TABLE hadiths ADD COLUMN arabic_title TEXT")
            if "translations_json" not in columns:
                db.execute(
                    "ALTER TABLE hadiths "
                    "ADD COLUMN translations_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "translation_titles_json" not in columns:
                db.execute(
                    "ALTER TABLE hadiths "
                    "ADD COLUMN translation_titles_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "translation_sources_json" not in columns:
                db.execute(
                    "ALTER TABLE hadiths "
                    "ADD COLUMN translation_sources_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "bibliographic_references_json" not in columns:
                db.execute(
                    "ALTER TABLE hadiths ADD COLUMN "
                    "bibliographic_references_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "source_attribution" not in columns:
                db.execute(
                    "ALTER TABLE hadiths ADD COLUMN source_attribution TEXT"
                )
            if "official_bibliographic_references_json" not in columns:
                db.execute(
                    "ALTER TABLE hadiths ADD COLUMN "
                    "official_bibliographic_references_json "
                    "TEXT NOT NULL DEFAULT '[]'"
                )
            if "clause_alignments_json" not in columns:
                db.execute(
                    "ALTER TABLE hadiths ADD COLUMN "
                    "clause_alignments_json TEXT NOT NULL DEFAULT '[]'"
                )
            fts_version = db.execute(
                "SELECT value FROM reference_meta WHERE key = 'hadiths_fts_version'"
            ).fetchone()
            if not fts_version or fts_version["value"] != "1":
                db.execute("INSERT INTO hadiths_fts(hadiths_fts) VALUES ('rebuild')")
                db.execute(
                    """
                    INSERT OR REPLACE INTO reference_meta (key, value)
                    VALUES ('hadiths_fts_version', '1')
                    """
                )
            quran_normalization_version = db.execute(
                "SELECT value FROM reference_meta WHERE key = 'quran_normalization_version'"
            ).fetchone()
            if not quran_normalization_version or quran_normalization_version["value"] != "4":
                rows = db.execute(
                    "SELECT ayah_key, text_uthmani FROM quran_ayahs"
                ).fetchall()
                db.executemany(
                    "UPDATE quran_ayahs SET text_normalized = ? WHERE ayah_key = ?",
                    (
                        (self.normalize(row["text_uthmani"]), row["ayah_key"])
                        for row in rows
                    ),
                )
                db.execute(
                    """
                    INSERT OR REPLACE INTO reference_meta (key, value)
                    VALUES ('quran_normalization_version', '4')
                    """
                )
            quran_fts_version = db.execute(
                "SELECT value FROM reference_meta WHERE key = 'quran_fts_version'"
            ).fetchone()
            if not quran_fts_version or quran_fts_version["value"] != "1":
                db.execute("INSERT INTO quran_ayahs_fts(quran_ayahs_fts) VALUES ('rebuild')")
                db.execute(
                    """
                    INSERT OR REPLACE INTO reference_meta (key, value)
                    VALUES ('quran_fts_version', '1')
                    """
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _rare_fts_tokens(
        db: sqlite3.Connection,
        vocabulary_table: str,
        tokens: list[str],
        *,
        limit: int,
    ) -> list[str]:
        """Choose distinctive query tokens without issuing multiple searches."""
        unique = list(dict.fromkeys(tokens))
        if not unique:
            return []
        placeholders = ",".join("?" for _ in unique)
        frequencies = {
            row["term"]: int(row["doc"])
            for row in db.execute(
                f"SELECT term, doc FROM {vocabulary_table} "
                f"WHERE term IN ({placeholders})",
                unique,
            ).fetchall()
        }
        ranked = sorted(
            unique,
            key=lambda token: (
                frequencies.get(token, 1_000_000_000),
                -len(token),
                token,
            ),
        )
        return ranked[:limit]

    def _count(self, table: str) -> int:
        with self._connect() as db:
            return int(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    def _count_source(self, table: str, source_pattern: str) -> int:
        with self._connect() as db:
            return int(
                db.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE source_name LIKE ?",
                    (source_pattern,),
                ).fetchone()[0]
            )

    def _source_counts(self) -> dict[str, int]:
        with self._connect() as db:
            return {
                row["source_name"]: int(row["count"])
                for row in db.execute(
                    "SELECT source_name, COUNT(*) AS count FROM hadiths GROUP BY source_name"
                ).fetchall()
            }

    def _translation_source_counts(self) -> dict[str, int]:
        with self._connect() as db:
            return {
                row["source_name"]: int(row["count"])
                for row in db.execute(
                    "SELECT source_name, COUNT(*) AS count FROM quran_translations GROUP BY source_name"
                ).fetchall()
            }

    def _find_quran_sql(self) -> Path | None:
        configured = os.getenv("QURAN_SQL_PATH")
        candidates = [
            Path(configured) if configured else None,
            Path.cwd() / "quran-uthmani.sql",
            Path(__file__).resolve().parents[3] / "quran-uthmani.sql",
            Path(__file__).resolve().parents[3] / "datasets" / "quran" / "quran-uthmani.sql",
            Path.home() / "Downloads" / "quran-uthmani.sql",
        ]
        return next((path for path in candidates if path and path.exists()), None)

    def _find_sanad_dir(self) -> Path | None:
        configured = os.getenv("SANAD_HADITH_DIR")
        candidates = [
            Path(configured) if configured else None,
            Path(__file__).resolve().parents[3] / "datasets" / "hadith" / "sanad-hadith",
            Path("/tmp/sanad-hadith"),
        ]
        return next((path for path in candidates if path and (path / "hadith.tsv").exists()), None)

    def _find_quran_translation_json(self) -> Path | None:
        configured = os.getenv("QURAN_TRANSLATION_JSON")
        candidates = [
            Path(configured) if configured else None,
            Path(__file__).resolve().parents[3] / "datasets" / "quran" / "pickthall-en.json",
        ]
        return next((path for path in candidates if path and path.exists()), None)

    def _find_quranenc_translation_jsons(self) -> list[Path]:
        configured = os.getenv("QURANENC_TRANSLATION_JSON")
        if configured:
            configured_paths = [
                Path(value.strip())
                for value in configured.split(",")
                if value.strip()
            ]
            return [path for path in configured_paths if path.exists()]
        quran_dir = Path(__file__).resolve().parents[3] / "datasets" / "quran"
        return sorted(quran_dir.glob("quranenc-*.json"))

    def _find_lk_hadith_dir(self) -> Path | None:
        configured = os.getenv("LK_HADITH_DIR")
        candidates = [
            Path(configured) if configured else None,
            Path(__file__).resolve().parents[3] / "datasets" / "hadith" / "lk-hadith",
        ]
        return next(
            (
                path
                for path in candidates
                if path
                and (
                    (path / "LK Hadith Cropus" / "ReadMe.txt").exists()
                    or (path / "ReadMe.txt").exists()
                )
            ),
            None,
        )

    def _parse_insert_values(self, text: str) -> list[list[str]]:
        values: list[list[str]] = []
        current: list[str] = []
        token = []
        in_string = False
        escaped = False
        depth = 0
        for char in text:
            if escaped:
                token.append(char)
                escaped = False
                continue
            if in_string and char == "\\":
                escaped = True
                continue
            if char == "'":
                in_string = not in_string
                continue
            if not in_string and char == "(":
                depth = 1
                current = []
                token = []
                continue
            if not in_string and char == ")" and depth == 1:
                current.append("".join(token).strip())
                values.append(current)
                depth = 0
                continue
            if depth == 1:
                if not in_string and char == ",":
                    current.append("".join(token).strip())
                    token = []
                else:
                    token.append(char)
        return values

    def _parse_quran_values(self, values: list[str]) -> tuple[int, int, str] | None:
        if len(values) < 3:
            return None
        if len(values) >= 4 and values[0].isdigit() and values[1].isdigit() and values[2].isdigit():
            text = next((value.strip() for value in values[3:] if any("\u0600" <= char <= "\u06ff" for char in value)), None)
            if text:
                return int(values[1]), int(values[2]), text
        ints = []
        text = None
        for value in values:
            stripped = value.strip("`\" ")
            if stripped.isdigit() and len(ints) < 2:
                ints.append(int(stripped))
            elif any("\u0600" <= char <= "\u06ff" for char in stripped):
                text = stripped
                break
        if len(ints) >= 2 and text:
            return ints[0], ints[1], text
        if len(values) >= 2 and values[0].isdigit() and any("\u0600" <= char <= "\u06ff" for char in values[1]):
            ayah_id = int(values[0])
            surah, ayah = self._ayah_id_to_key(ayah_id)
            return surah, ayah, values[1].strip()
        return None

    def _ayah_id_to_key(self, ayah_id: int) -> tuple[int, int]:
        counts = [7, 286, 200, 176, 120, 165, 206, 75, 129, 109, 123, 111, 43, 52, 99, 128, 111, 110, 98, 135, 112, 78, 118, 64, 77, 227, 93, 88, 69, 60, 34, 30, 73, 54, 45, 83, 182, 88, 75, 85, 54, 53, 89, 59, 37, 35, 38, 29, 18, 45, 60, 49, 62, 55, 78, 96, 29, 22, 24, 13, 14, 11, 11, 18, 12, 12, 30, 52, 52, 44, 28, 28, 20, 56, 40, 31, 50, 40, 46, 42, 29, 19, 36, 25, 22, 17, 19, 26, 30, 20, 15, 21, 11, 8, 8, 19, 5, 8, 8, 11, 11, 8, 3, 9, 5, 4, 7, 3, 6, 3, 5, 4, 5, 6]
        remaining = ayah_id
        for surah, count in enumerate(counts, start=1):
            if remaining <= count:
                return surah, remaining
            remaining -= count
        return 114, max(1, remaining)

    def _rank_quran(self, query: str, rows: list[sqlite3.Row], limit: int) -> list[QuranAyah]:
        seen = set()
        ranked = []
        query_tokens = set(query.split())
        for row in rows:
            key = row["ayah_key"]
            if key in seen:
                continue
            seen.add(key)
            normalized = row["text_normalized"]
            overlap = len(query_tokens & set(normalized.split())) / max(1, len(query_tokens))
            similarity, window_overlap = best_window_similarity(query, normalized)
            ranked.append((max(overlap, similarity, window_overlap), row))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            QuranAyah(
                ayah_key=row["ayah_key"],
                surah_number=row["surah_number"],
                ayah_number=row["ayah_number"],
                text_uthmani=row["text_uthmani"],
                text_normalized=row["text_normalized"],
                source_name=row["source_name"],
                source_url=row["source_url"],
            )
            for _, row in ranked[:limit]
        ]

    def _rank_hadith(self, query: str, rows: list[sqlite3.Row], limit: int) -> list[HadithRecord]:
        seen = set()
        ranked = []
        for row in rows:
            if row["hadith_key"] in seen:
                continue
            seen.add(row["hadith_key"])
            normalized = row["normalized_text"]
            normalized_matn = row["normalized_matn"] or normalized
            full_similarity, full_overlap = best_window_similarity(
                query, normalized
            )
            matn_similarity, matn_overlap = best_window_similarity(
                query, normalized_matn
            )
            similarity = max(full_similarity, matn_similarity)
            overlap = max(full_overlap, matn_overlap)
            containment = 1.0 if (
                query in normalized or query in normalized_matn
            ) else 0.0
            source_quality = (
                0.06
                if row["source_name"].startswith("HadeethEnc reviewed")
                else 0.04
                if row["source_name"].startswith("Reviewed corpus · ")
                else 0.02
                if row["source_name"] == "LK Hadith Corpus (Bukhari gold)"
                or row["source_name"].startswith("QuranLab Arabic PD")
                or row["source_name"].startswith("Open Hadith Data ODbL")
                else 0.0
            )
            ranked.append((0.55 * overlap + 0.25 * similarity + 0.2 * containment + source_quality, row))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            HadithRecord(
                hadith_key=row["hadith_key"],
                collection=row["collection"],
                hadith_number=row["hadith_number"],
                arabic_text=row["arabic_text"],
                normalized_text=row["normalized_text"],
                arabic_matn=row["arabic_matn"],
                normalized_matn=row["normalized_matn"],
                english_text=row["english_text"],
                grade=row["grade"],
                source_name=row["source_name"],
                source_url=row["source_url"],
                arabic_title=row["arabic_title"],
                translations={
                    **(
                        {"en": row["english_text"]}
                        if row["english_text"]
                        else {}
                    ),
                    **json.loads(row["translations_json"] or "{}"),
                },
                translation_titles=json.loads(
                    row["translation_titles_json"] or "{}"
                ),
                translation_sources=json.loads(
                    row["translation_sources_json"] or "{}"
                ),
                bibliographic_references=tuple(
                    json.loads(
                        row["bibliographic_references_json"] or "[]"
                    )
                ),
                source_attribution=row["source_attribution"],
                clause_alignments=tuple(
                    json.loads(row["clause_alignments_json"] or "[]")
                ),
            )
            for _, row in ranked[:limit]
        ]

    def _bibliographic_normalize(self, value: str) -> str:
        normalized = self.normalize(value)
        return " ".join(
            "".join(
                character
                if unicodedata.category(character)[0] in {"L", "M", "N"}
                else " "
                for character in normalized
            ).split()
        )

    @staticmethod
    def _collection_priority(collection: str) -> int:
        priorities = {
            "Sahih al-Bukhari": 0,
            "Sahih Muslim": 1,
            "Sunan Abi Dawud": 2,
            "Jami' al-Tirmidhi": 3,
            "Sunan an-Nasa'i": 4,
            "Sunan Ibn Majah": 5,
            "Muwatta Malik": 6,
            "Sunan al-Darimi": 7,
            "Musnad Ahmad": 8,
        }
        return priorities.get(collection, 99)

    @classmethod
    def _citation_collection(cls, reference: str) -> str:
        collections = (
            "Sahih al-Bukhari",
            "Sahih Muslim",
            "Sunan Abi Dawud",
            "Jami' al-Tirmidhi",
            "Sunan an-Nasa'i",
            "Sunan an-Nasa'i (al-Mujtaba)",
            "Sunan Ibn Majah",
            "Muwatta Malik",
            "Sunan al-Darimi",
            "Musnad Ahmad",
        )
        return next(
            (
                collection
                for collection in collections
                if reference.startswith(f"{collection} ")
            ),
            reference.rpartition(" ")[0],
        )

    @staticmethod
    def _attributed_collections(attribution: str | None) -> set[str]:
        value = attribution or ""
        allowed: set[str] = set()
        if "متفق عليه" in value:
            allowed.update(("Sahih al-Bukhari", "Sahih Muslim"))
        patterns = (
            (("البخاري",), "Sahih al-Bukhari"),
            (("مسلم",), "Sahih Muslim"),
            (("أبو داود", "أبي داود"), "Sunan Abi Dawud"),
            (("الترمذي",), "Jami' al-Tirmidhi"),
            (("النسائي",), "Sunan an-Nasa'i"),
            (("ابن ماجه",), "Sunan Ibn Majah"),
            (("مالك",), "Muwatta Malik"),
            (("الدارمي",), "Sunan al-Darimi"),
            (("أحمد",), "Musnad Ahmad"),
        )
        for aliases, collection in patterns:
            if any(alias in value for alias in aliases):
                allowed.add(collection)
        return allowed

    @classmethod
    def _merge_hadith_citations(
        cls,
        aligned: list[str],
        official: list[str],
        attribution: str | None,
    ) -> list[str]:
        allowed = cls._attributed_collections(attribution)
        official_collections = {
            cls._citation_collection(reference)
            for reference in official
        }
        merged = list(dict.fromkeys(official))
        for reference in aligned:
            collection = cls._citation_collection(reference)
            comparable_collection = (
                "Sunan an-Nasa'i"
                if collection == "Sunan an-Nasa'i (al-Mujtaba)"
                else collection
            )
            if (
                allowed
                and comparable_collection not in allowed
            ) or collection in official_collections:
                continue
            merged.append(reference)
        return sorted(
            dict.fromkeys(merged),
            key=lambda reference: (
                cls._collection_priority(
                    cls._citation_collection(reference)
                ),
                reference,
            ),
        )

    def _count_hadith_bibliography(self) -> int:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT COUNT(*) AS count
                FROM hadiths
                WHERE bibliographic_references_json != '[]'
                """
            ).fetchone()
        return int(row["count"])

    def _read_sanad_collections(self, path: Path) -> dict[str, str]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8", newline="") as handle:
            return {row[0]: row[2] for row in csv.reader(handle, delimiter="\t") if len(row) >= 3}

    def _read_sanad_grades(self, path: Path) -> dict[str, str]:
        grades = {}
        if not path.exists():
            return grades
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if len(row) >= 5 and row[0].endswith("_authentic"):
                    grades[row[4]] = row[3]
        return grades

    def _extract_xz_to_temp(self, path: Path) -> Path:
        import lzma

        output = Path(tempfile.gettempdir()) / "literal-hadith.tsv"
        with lzma.open(path, "rb") as source, output.open("wb") as target:
            target.write(source.read())
        return output

    def _collection_key(self, hadith_key: str) -> str:
        marker = "_hadith_"
        return hadith_key.split(marker)[0] if marker in hadith_key else hadith_key

    def _clean_sanad_text(self, text: str) -> str:
        return " ".join(text.replace("\u200f", " ").replace("\u200e", " ").split())

    def _extract_arabic_matn(self, text: str) -> str:
        """Extract a conservative direct-speech matn while retaining the full row.

        The collection snapshot contains complete isnads.  Matching those full
        rows remains useful, but a speaker normally quotes only the matn.  We
        therefore persist both forms and use the extracted form for ranking.
        If a clear Prophet-speech boundary is not present, the complete text is
        returned rather than guessing where the isnad ends.
        """

        token_spans = [
            (self.normalize(match.group()), match.start(), match.end())
            for match in re.finditer(r"[\w\u0600-\u06ff]+", text)
            if self.normalize(match.group())
        ]
        normalized_tokens = [item[0] for item in token_spans]
        markers = (
            "قال رسول الله صلى الله عليه وسلم",
            "ان رسول الله صلى الله عليه وسلم",
            "سمعت رسول الله صلى الله عليه وسلم",
            "عن النبي صلى الله عليه وسلم",
            "قال النبي صلى الله عليه وسلم",
            "يقول النبي صلى الله عليه وسلم",
        )
        boundaries: list[int] = []
        for marker in markers:
            marker_tokens = self.normalize(marker).split()
            width = len(marker_tokens)
            for index in range(len(normalized_tokens) - width + 1):
                if normalized_tokens[index : index + width] == marker_tokens:
                    boundaries.append(index + width)
        if not boundaries:
            return text
        boundary = min(boundaries)
        while (
            boundary < len(normalized_tokens)
            and normalized_tokens[boundary] in {"قال", "يقول"}
        ):
            boundary += 1
        if boundary >= len(token_spans):
            return text
        matn = text[token_spans[boundary][1] :].strip(" ،؛:-")
        if len(self.normalize(matn).split()) < 3:
            return text
        return matn

    def _clean_lk_text(self, text: str | None) -> str | None:
        if not text or text.strip().lower() == "nan":
            return None
        return " ".join(text.replace("\u200f", " ").replace("\u200e", " ").split())

    def _clean_hadith_number(self, value: str | None) -> str | None:
        if not value or value.strip().lower() == "nan":
            return None
        value = value.strip()
        return value[:-2] if value.endswith(".0") else value

    def _is_null(self, value: str | None) -> bool:
        return value in {None, "", "N", "\\N"}
