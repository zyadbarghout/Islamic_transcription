#!/usr/bin/env python3
"""Import the pinned offline ``hadith`` npm English corpus."""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.references.store import LocalReferenceStore  # noqa: E402
from app.services import normalize_arabic  # noqa: E402


CORPUS_VERSION = "1.3.0"
ARCHIVE_SHA256 = (
    "be0638f9bb2009da2c80e618e5b3ec63f81b0820d4d5126d0b577e314dc274e3"
)
ARCHIVE_URL = "https://registry.npmjs.org/hadith/-/hadith-1.3.0.tgz"
SOURCE_URL = "https://github.com/faressoft/hadith"

COLLECTION_NAMES = {
    "Sahih al-Bukhari": "Sahih al-Bukhari",
    "Sahih Muslim": "Sahih Muslim",
    "Sunan an-Nasa'i": "Sunan an-Nasa'i",
    "Sunan Abi Dawud": "Sunan Abi Dawud",
    "Jami` at-Tirmidhi": "Jami' al-Tirmidhi",
    "Sunan Ibn Majah": "Sunan Ibn Majah",
    "Muwatta Malik": "Muwatta Malik",
    "Musnad Ahmad": "Musnad Ahmad",
}


def source_rows(source_database: Path) -> list[dict]:
    """Read aligned Arabic matn and human English rows from the source DB."""
    connection = sqlite3.connect(source_database)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT h.urn, c.title_en AS collection,
                   h.display_number, h.order_in_book,
                   h.content AS arabic_text, h.grades,
                   e.content AS english_text, e.reference
            FROM hadith AS h
            JOIN collection AS c ON c.id = h.collection_id
            JOIN hadith_en AS e ON e.arabic_urn = h.urn
            WHERE trim(h.content) != '' AND trim(e.content) != ''
            ORDER BY h.collection_id, h.order_in_book, h.urn
            """
        ).fetchall()
    finally:
        connection.close()

    output: list[dict] = []
    for row in rows:
        collection = COLLECTION_NAMES.get(
            str(row["collection"]), str(row["collection"])
        )
        number = str(
            row["display_number"] or row["order_in_book"] or row["urn"]
        ).strip()
        arabic = " ".join(str(row["arabic_text"]).split())
        english = " ".join(str(row["english_text"]).split())
        if not number or not arabic or not english:
            continue
        citation = f"{collection} {number}"
        output.append(
            {
                "id": str(row["urn"]),
                "collection": collection,
                "hadith_number": number,
                "arabic_text": arabic,
                "arabic_matn": arabic,
                "arabic_title": arabic,
                "translations": {"en": english},
                "translation_titles": {"en": english},
                "grade": str(row["grades"] or "").strip() or None,
                "references": [citation],
                "attribution": (
                    "Human English edition in the pinned hadith npm corpus. "
                    + str(row["reference"] or citation).strip()
                ),
            }
        )
    return output


def download_archive(destination: Path) -> None:
    with httpx.stream(
        "GET",
        ARCHIVE_URL,
        follow_redirects=True,
        timeout=120,
        headers={"User-Agent": "Bayan-Hadith-import/2.0"},
    ) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            for chunk in response.iter_bytes():
                output.write(chunk)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise RuntimeError(f"Pinned hadith archive hash mismatch: {digest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/references.sqlite"),
    )
    parser.add_argument("--source-database", type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="bayan-hadith-en-") as temp_dir:
        if args.source_database:
            source_database = args.source_database.resolve()
        else:
            temp = Path(temp_dir)
            archive = temp / "hadith.tgz"
            download_archive(archive)
            with tarfile.open(archive, "r:gz") as package:
                package.extractall(temp, filter="data")
            source_database = temp / "package" / "data" / "hadith.db"
        if not source_database.is_file():
            raise FileNotFoundError(source_database)
        rows = source_rows(source_database)

    store = LocalReferenceStore(args.database.resolve(), normalize_arabic)
    imported = store.import_reviewed_hadith_rows(
        rows,
        corpus_id="faressoft_hadith_en",
        corpus_version=CORPUS_VERSION,
        source_name="hadith npm offline English",
        source_url=SOURCE_URL,
        rebuild_fts=True,
    )
    store.set_meta(
        "faressoft_hadith_imported_at",
        datetime.now(timezone.utc).isoformat(),
    )
    store.set_meta("faressoft_hadith_archive_sha256", ARCHIVE_SHA256)
    print(
        f"Imported or refreshed {imported} human English Hadith rows "
        f"from hadith npm {CORPUS_VERSION}."
    )


if __name__ == "__main__":
    main()
