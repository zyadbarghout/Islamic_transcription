from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from app.references.store import LocalReferenceStore
from app.services import normalize_arabic

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.import_hadith_npm_english import source_rows


def test_hadith_npm_rows_import_aligned_human_english(tmp_path):
    source = tmp_path / "source.sqlite"
    with sqlite3.connect(source) as database:
        database.executescript(
            """
            CREATE TABLE collection (id INTEGER PRIMARY KEY, title_en TEXT);
            CREATE TABLE hadith (
                urn INTEGER PRIMARY KEY,
                collection_id INTEGER,
                display_number TEXT,
                order_in_book INTEGER,
                content TEXT,
                grades TEXT
            );
            CREATE TABLE hadith_en (
                arabic_urn INTEGER,
                content TEXT,
                reference TEXT
            );
            INSERT INTO collection VALUES (30, 'Jami` at-Tirmidhi');
            INSERT INTO hadith VALUES (
                300010, 30, '1', 1,
                'إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ', 'Sahih'
            );
            INSERT INTO hadith_en VALUES (
                300010, 'Actions are judged by intentions.',
                'Jami at-Tirmidhi 1'
            );
            """
        )

    rows = source_rows(source)

    assert rows == [
        {
            "id": "300010",
            "collection": "Jami' al-Tirmidhi",
            "hadith_number": "1",
            "arabic_text": "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ",
            "arabic_matn": "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ",
            "arabic_title": "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ",
            "translations": {"en": "Actions are judged by intentions."},
            "translation_titles": {
                "en": "Actions are judged by intentions."
            },
            "grade": "Sahih",
            "references": ["Jami' al-Tirmidhi 1"],
            "attribution": (
                "Human English edition in the pinned hadith npm corpus. "
                "Jami at-Tirmidhi 1"
            ),
        }
    ]

    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)
    assert store.import_reviewed_hadith_rows(
        rows,
        corpus_id="faressoft_hadith_en",
        corpus_version="1.3.0",
        source_name="hadith npm offline English",
        source_url="https://github.com/faressoft/hadith",
        rebuild_fts=True,
    ) == 1

    matches = store.search_hadith("إنما الأعمال بالنيات", limit=3)
    assert matches[0].collection == "Jami' al-Tirmidhi"
    assert matches[0].translations["en"] == (
        "Actions are judged by intentions."
    )
    assert matches[0].arabic_matn == "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ"


def test_hadeethenc_locale_sync_preserves_existing_reviewed_languages(tmp_path):
    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)
    assert store.import_hadeethenc_hadith(
        [
            {
                "language": "ar",
                "hadeethenc_id": "4560",
                "text": "إنما الأعمال بالنيات",
                "title": "إنما الأعمال بالنيات",
                "reviewed_translations": {
                    "en": "Actions are only according to intentions."
                },
                "reviewed_translation_titles": {
                    "en": "Actions are only according to intentions."
                },
            }
        ]
    ) == 1

    assert store.merge_hadeethenc_translation(
        [
            {
                "id": "4560",
                "title": "Die Taten sind entsprechend den Absichten.",
                "hadeeth": "Die Taten sind nur entsprechend den Absichten.",
            }
        ],
        "de",
        edition="v1.52.0",
    ) == (1, 0)

    match = store.search_hadith("إنما الأعمال بالنيات", limit=1)[0]
    assert match.translations == {
        "en": "Actions are only according to intentions.",
        "de": "Die Taten sind nur entsprechend den Absichten.",
    }
    assert match.translation_sources["de"].endswith("v1.52.0")
