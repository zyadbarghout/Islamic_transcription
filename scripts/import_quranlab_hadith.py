#!/usr/bin/env python3
"""Import pinned Arabic Hadith and reviewed HadeethEnc translations."""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx

try:
    import pyarrow.parquet as parquet
except ImportError as exc:  # pragma: no cover - operator setup message
    raise SystemExit(
        "PyArrow is required only for this import. Run: uv sync --group data"
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.references.store import LocalReferenceStore  # noqa: E402
from app.services import normalize_arabic  # noqa: E402
from migrate_legacy_hadith_references import migrate  # noqa: E402
from sync_hadeethenc_citations import (  # noqa: E402
    PINNED_OFFICIAL_CITATIONS,
    sync_citations,
)


DATASET = "quranlab/hadith"
DATASET_REVISION = "1e913787239e31e925377c0a461551d290a67a1a"
CANONICAL_CONFIGS = (
    "abudawud-ar",
    "ahmad-ar",
    "bukhari-ar",
    "darimi-ar",
    "ibnmajah-ar",
    "malik-ar",
    "muslim-ar",
    "nasai-ar",
    "tirmidhi-ar",
)
REVIEWED_CONFIGS = (
    "hadeethenc-ar",
    "hadeethenc-en",
    "hadeethenc-de",
)
CONFIGS = CANONICAL_CONFIGS + REVIEWED_CONFIGS


def download_config(
    client: httpx.Client,
    config: str,
    destination: Path,
) -> None:
    url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/"
        f"{DATASET_REVISION}/{config}/train-00000-of-00001.parquet"
    )
    with client.stream("GET", url, follow_redirects=True) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            for chunk in response.iter_bytes():
                output.write(chunk)
    print(f"Downloaded pinned {config}", flush=True)


def parquet_rows(path: Path) -> list[dict]:
    return parquet.read_table(path).to_pylist()


def aligned_hadeethenc_rows(
    arabic_rows: list[dict],
    english_rows: list[dict],
    german_rows: list[dict],
) -> list[dict]:
    translations = {
        "en": {str(row["hadith_key"]): row for row in english_rows},
        "de": {str(row["hadith_key"]): row for row in german_rows},
    }
    aligned = []
    for arabic in arabic_rows:
        key = str(arabic["hadith_key"])
        row = dict(arabic)
        row["reviewed_translations"] = {
            locale: item[key]["text"]
            for locale, item in translations.items()
            if key in item and item[key].get("text")
        }
        row["reviewed_translation_titles"] = {
            locale: item[key]["title"]
            for locale, item in translations.items()
            if key in item and item[key].get("title")
        }
        aligned.append(row)
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/references.sqlite"),
    )
    parser.add_argument(
        "--skip-official-citations",
        action="store_true",
        help=(
            "Skip the optional HadeethEnc page crawl; canonical corpus "
            "alignment still runs and the crawl can be resumed separately"
        ),
    )
    args = parser.parse_args()
    store = LocalReferenceStore(args.database.resolve(), normalize_arabic)
    with tempfile.TemporaryDirectory(prefix="iltp-hadith-") as temp_dir:
        temp = Path(temp_dir)
        paths = {config: temp / f"{config}.parquet" for config in CONFIGS}
        with httpx.Client(
            timeout=60,
            headers={"User-Agent": "ILTP-reference-import/2.0"},
        ) as client:
            for config, path in paths.items():
                download_config(client, config, path)

        collection_count = sum(
            store.import_quranlab_hadith(parquet_rows(paths[config]))
            for config in CANONICAL_CONFIGS
        )
        reviewed_rows = aligned_hadeethenc_rows(
            parquet_rows(paths["hadeethenc-ar"]),
            parquet_rows(paths["hadeethenc-en"]),
            parquet_rows(paths["hadeethenc-de"]),
        )
        reviewed_count = store.import_hadeethenc_hadith(reviewed_rows)
        bibliography = store.resolve_hadeethenc_bibliography()

    pinned_bibliography = store.apply_hadeethenc_official_bibliography(
        PINNED_OFFICIAL_CITATIONS
    )
    official_bibliography = (
        pinned_bibliography
        if args.skip_official_citations
        else sync_citations(
            store,
            ROOT / "data" / "hadeethenc_citations.json",
        )
    )
    migration = migrate(
        ROOT / "data" / "live.sqlite3",
        args.database.resolve(),
    )
    store.set_meta("quranlab_hadith_revision", DATASET_REVISION)
    store.set_meta(
        "quranlab_hadith_imported_at",
        datetime.now(timezone.utc).isoformat(),
    )
    store.set_meta(
        "quranlab_hadith_license",
        (
            "Bukhari/Muslim Arabic matn: public domain with attribution; "
            "HadeethEnc reviewed translations: verbatim open-with-attribution"
        ),
    )
    status = store.status()
    print(
        f"Imported or refreshed {collection_count} Arabic collection rows and "
        f"{reviewed_count} HadeethEnc rows. Database now contains "
        f"{status['hadiths']} Hadith rows. Resolved original collection "
        f"and number for {bibliography['resolved']} reviewed records "
        f"({bibliography['linked_references']} linked citations; "
        f"{bibliography['unresolved']} remain explicitly unresolved). "
        f"Official source-number overrides were available for "
        f"{official_bibliography['official_exact']} records. Migrated "
        f"{migration['segments']} stored live segments from legacy IDs."
    )


if __name__ == "__main__":
    main()
