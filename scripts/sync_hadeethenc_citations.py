#!/usr/bin/env python3
"""Cache original collection citations from HadeethEnc structured pages."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.references.store import LocalReferenceStore  # noqa: E402
from app.services import normalize_arabic  # noqa: E402


SOURCE_PAIR = re.compile(
    r"\[([^\[\]]+?)\s+-\s+([0-9٠-٩][^\[\]]*?)\]"
)

# A tiny pinned seed covers a known edition-number ambiguity that cannot be
# resolved from Arabic alignment alone. The value was verified from the
# HadeethEnc structured source page; the optional full crawl extends this map.
PINNED_OFFICIAL_CITATIONS = {
    "5907": ["Sahih Muslim 791"],
}


class StructuredDataParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._capturing = False
        self._parts: list[str] = []
        self.scripts: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        attributes = dict(attrs)
        if (
            tag.casefold() == "script"
            and attributes.get("type") == "application/ld+json"
        ):
            self._capturing = True
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._capturing:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "script" and self._capturing:
            self.scripts.append("".join(self._parts))
            self._capturing = False
            self._parts = []


def canonical_collection(value: str) -> str | None:
    folded = "".join(
        character
        for character in unicodedata.normalize("NFKD", value)
        if not unicodedata.combining(character)
    ).casefold()
    folded = folded.replace("’", "'").replace("‘", "'")
    patterns = (
        (("bukhari", "البخاري"), "Sahih al-Bukhari"),
        (("muslim", "مسلم"), "Sahih Muslim"),
        (("abu dawud", "abi dawud", "أبو داود"), "Sunan Abi Dawud"),
        (("tirmidhi", "termedhy", "الترمذي"), "Jami' al-Tirmidhi"),
        (("nasa'i", "nasai", "النسائي"), "Sunan an-Nasa'i"),
        (("ibn majah", "ابن ماجه"), "Sunan Ibn Majah"),
        (("muwatta", "malik", "مالك"), "Muwatta Malik"),
        (("darimi", "الدارمي"), "Sunan al-Darimi"),
        (("ahmad", "أحمد"), "Musnad Ahmad"),
    )
    return next(
        (
            canonical
            for aliases, canonical in patterns
            if any(alias in folded for alias in aliases)
        ),
        None,
    )


def extract_official_citations(page: str) -> list[str]:
    parser = StructuredDataParser()
    parser.feed(page)
    source_value = ""
    for script in parser.scripts:
        try:
            payload = json.loads(script)
        except json.JSONDecodeError:
            continue
        nodes = (
            payload.get("@graph", [])
            if isinstance(payload, dict)
            else []
        )
        for node in nodes:
            if not isinstance(node, dict) or node.get("@type") != "Article":
                continue
            for property_value in node.get("additionalProperty", []):
                if (
                    isinstance(property_value, dict)
                    and property_value.get("name") == "Hadith source"
                ):
                    source_value = str(property_value.get("value") or "")
                    break
    citations = []
    for collection_text, number in SOURCE_PAIR.findall(source_value):
        collection = canonical_collection(collection_text)
        clean_number = " ".join(number.strip().split()).translate(
            str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        )
        if collection and clean_number:
            citations.append(f"{collection} {clean_number}")
    return list(dict.fromkeys(citations))


async def fetch_missing_citations(
    ids: list[str],
    *,
    concurrency: int,
) -> tuple[dict[str, list[str]], list[str]]:
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results: dict[str, list[str]] = {}
    failures: list[str] = []
    completed = 0

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20),
        follow_redirects=True,
        limits=httpx.Limits(
            max_connections=max(2, concurrency),
            max_keepalive_connections=max(2, concurrency),
        ),
        headers={
            "User-Agent": (
                "Bayan-HadeethEnc-bibliography-sync/2.0 "
                "(offline reference import)"
            )
        },
    ) as client:

        async def fetch(hadeethenc_id: str) -> None:
            nonlocal completed
            async with semaphore:
                for attempt in range(3):
                    try:
                        response = await client.get(
                            "https://hadeethenc.com/en/browse/hadith/"
                            f"{hadeethenc_id}"
                        )
                        if response.status_code == 404:
                            response = await client.get(
                                "https://hadeethenc.com/ar/browse/hadith/"
                                f"{hadeethenc_id}"
                            )
                        if response.status_code == 404:
                            results[hadeethenc_id] = []
                            break
                        response.raise_for_status()
                        results[hadeethenc_id] = (
                            extract_official_citations(response.text)
                        )
                        break
                    except (httpx.HTTPError, ValueError):
                        if attempt == 2:
                            failures.append(hadeethenc_id)
                        else:
                            await asyncio.sleep(0.4 * (2**attempt))
                completed += 1
                if completed % 100 == 0 or completed == len(ids):
                    print(
                        f"Checked {completed}/{len(ids)} official pages",
                        flush=True,
                    )

        await asyncio.gather(*(fetch(hadeethenc_id) for hadeethenc_id in ids))
    return results, failures


def sync_citations(
    store: LocalReferenceStore,
    cache_path: Path,
    *,
    concurrency: int = 8,
) -> dict[str, int]:
    cached: dict[str, list[str]] = dict(PINNED_OFFICIAL_CITATIONS)
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        cached = {
            str(key): list(value)
            for key, value in payload.get("citations", {}).items()
        }
    ids = store.hadeethenc_ids()
    missing = [hadeethenc_id for hadeethenc_id in ids if hadeethenc_id not in cached]
    failures: list[str] = []
    if missing:
        fetched, failures = asyncio.run(
            fetch_missing_citations(
                missing,
                concurrency=concurrency,
            )
        )
        cached.update(fetched)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "citations": cached,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    applied = store.apply_hadeethenc_official_bibliography(cached)
    store.set_meta(
        "hadeethenc_bibliography_synced_at",
        datetime.now(timezone.utc).isoformat(),
    )
    store.set_meta(
        "hadeethenc_bibliography_official_exact",
        str(applied["official_exact"]),
    )
    return {
        **applied,
        "cached": len(cached),
        "failed": len(failures),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/references.sqlite"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/hadeethenc_citations.json"),
    )
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    store = LocalReferenceStore(
        args.database.resolve(),
        normalize_arabic,
    )
    result = sync_citations(
        store,
        args.cache.resolve(),
        concurrency=args.concurrency,
    )
    print(
        "Applied official collection numbers to "
        f"{result['official_exact']} reviewed records; "
        f"{result['failed']} pages will retry on the next sync."
    )


if __name__ == "__main__":
    main()
