#!/usr/bin/env python3
"""Synchronize one reviewed HadeethEnc translation through its official API."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.references.store import LocalReferenceStore  # noqa: E402
from app.services import normalize_arabic  # noqa: E402


API = "https://hadeethenc.com/api/v1"
ROOT_CATEGORIES = tuple(str(value) for value in range(1, 8))


async def fetch_translation(locale: str) -> list[dict]:
    limits = httpx.Limits(max_connections=8, max_keepalive_connections=8)
    async with httpx.AsyncClient(
        timeout=45,
        limits=limits,
        headers={"User-Agent": "ILTP-reference-import/2.0"},
    ) as client:
        ids: set[str] = set()
        for category_id in ROOT_CATEGORIES:
            response = await client.get(
                f"{API}/hadeeths/list/",
                params={
                    "language": locale,
                    "category_id": category_id,
                    "page": 1,
                    "per_page": 1000,
                },
            )
            response.raise_for_status()
            ids.update(str(item["id"]) for item in response.json()["data"])

        semaphore = asyncio.Semaphore(8)

        async def one(hadith_id: str) -> dict:
            async with semaphore:
                response = await client.get(
                    f"{API}/hadeeths/one/",
                    params={"language": locale, "id": hadith_id},
                )
                response.raise_for_status()
                return response.json()

        return await asyncio.gather(*(one(hadith_id) for hadith_id in ids))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locale", choices=("en", "de"), default="de")
    parser.add_argument(
        "--database", type=Path, default=Path("data/references.sqlite")
    )
    parser.add_argument(
        "--edition",
        default=None,
        help="Published edition/version label; defaults to the sync date.",
    )
    args = parser.parse_args()
    edition = args.edition or datetime.now(timezone.utc).date().isoformat()
    rows = asyncio.run(fetch_translation(args.locale))
    store = LocalReferenceStore(args.database.resolve(), normalize_arabic)
    updated, missing = store.merge_hadeethenc_translation(
        rows, args.locale, edition=edition
    )
    store.set_meta(
        f"hadeethenc_{args.locale}_synced_at",
        datetime.now(timezone.utc).isoformat(),
    )
    print(
        f"Synchronized {updated} reviewed {args.locale} translations "
        f"from the official HadeethEnc API; {missing} IDs had no local "
        "Arabic source row."
    )


if __name__ == "__main__":
    main()
