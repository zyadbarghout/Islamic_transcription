import csv
import json
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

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
        for size in range(max(2, len(target_tokens) - 1), len(target_tokens) + 2):
            for start in range(len(search_tokens) - size + 1):
                window = search_tokens[start:start + size]
                overlap = len(target_set & set(window)) / max(1, min(len(target_set), len(set(window))))
                ranked_windows.append((overlap, window))
        ranked_windows.sort(key=lambda item: item[0], reverse=True)
        ranked_windows = ranked_windows[:6]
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
    english_text: str | None = None
    grade: str | None = None
    source_name: str = "sanad-hadith dev import"
    source_url: str = "https://github.com/ceefour/sanad-hadith"


class LocalReferenceStore:
    def __init__(self, db_path: Path, normalizer) -> None:
        self.db_path = db_path
        self.normalize = normalizer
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
        }

    def ensure_imports(self) -> None:
        quran_path = self._find_quran_sql()
        if quran_path and self._count("quran_ayahs") == 0:
            self.import_tanzil_sql(quran_path)
        translation_path = self._find_quran_translation_json()
        if translation_path and self._count("quran_translations") == 0:
            self.import_quran_translation_json(translation_path)
        quranenc_path = self._find_quranenc_translation_json()
        if quranenc_path:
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
        tokens = [token for token in query.split() if len(token) > 2][:16]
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
            if tokens:
                fts_query = " OR ".join(f'"{token}"' for token in tokens)
                rows.extend(
                    db.execute(
                        """
                        SELECT q.ayah_key, q.surah_number, q.ayah_number, q.text_uthmani,
                               q.text_normalized, q.source_name, q.source_url
                        FROM quran_ayahs_fts
                        JOIN quran_ayahs AS q ON q.rowid = quran_ayahs_fts.rowid
                        WHERE quran_ayahs_fts MATCH ?
                        ORDER BY bm25(quran_ayahs_fts)
                        LIMIT ?
                        """,
                        (fts_query, max(160, limit * 12)),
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
        tokens = [token for token in query.split() if len(token) > 2][:10]
        if not tokens:
            return []
        with self._connect() as db:
            fts_query = " OR ".join(f'"{token}"' for token in tokens)
            rows = db.execute(
                """
                SELECT h.hadith_key, h.collection, h.hadith_number, h.arabic_text, h.normalized_text,
                       h.english_text, h.grade, h.source_name, h.source_url
                FROM hadiths_fts
                JOIN hadiths AS h ON h.rowid = hadiths_fts.rowid
                WHERE hadiths_fts MATCH ?
                ORDER BY bm25(hadiths_fts),
                    CASE
                        WHEN h.source_name = 'LK Hadith Corpus (Bukhari gold)' THEN 0
                        WHEN h.source_name LIKE 'LK Hadith Corpus%' THEN 1
                        ELSE 2
                    END
                LIMIT ?
                """,
                (fts_query, max(120, limit * 16)),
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
                    english_text TEXT,
                    grade TEXT,
                    source_name TEXT NOT NULL,
                    source_url TEXT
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
                "SELECT value FROM reference_meta WHERE key = 'quran_ayahs_fts_version'"
            ).fetchone()
            if not quran_fts_version or quran_fts_version["value"] != "1":
                db.execute("INSERT INTO quran_ayahs_fts(quran_ayahs_fts) VALUES ('rebuild')")
                db.execute(
                    """
                    INSERT OR REPLACE INTO reference_meta (key, value)
                    VALUES ('quran_ayahs_fts_version', '1')
                    """
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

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

    def _find_quranenc_translation_json(self) -> Path | None:
        configured = os.getenv("QURANENC_TRANSLATION_JSON")
        candidates = [
            Path(configured) if configured else None,
            Path(__file__).resolve().parents[3] / "datasets" / "quran" / "quranenc-saheeh-en.json",
        ]
        return next((path for path in candidates if path and path.exists()), None)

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
            similarity, overlap = best_window_similarity(query, normalized)
            containment = 1.0 if query in normalized else 0.0
            source_quality = 0.02 if row["source_name"] == "LK Hadith Corpus (Bukhari gold)" else 0.0
            ranked.append((0.55 * overlap + 0.25 * similarity + 0.2 * containment + source_quality, row))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            HadithRecord(
                hadith_key=row["hadith_key"],
                collection=row["collection"],
                hadith_number=row["hadith_number"],
                arabic_text=row["arabic_text"],
                normalized_text=row["normalized_text"],
                english_text=row["english_text"],
                grade=row["grade"],
                source_name=row["source_name"],
                source_url=row["source_url"],
            )
            for _, row in ranked[:limit]
        ]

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
