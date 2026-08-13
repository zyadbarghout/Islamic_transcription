#!/usr/bin/env python3
"""Download a complete, versioned QuranEnc translation for local use."""

from argparse import ArgumentParser
import json
from pathlib import Path
from urllib.request import Request, urlopen


API_ROOT = "https://quranenc.com/api/v1"


def fetch_json(url: str):
    request = Request(url, headers={"User-Agent": "ILTP reference data importer/1.0"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--translation", default="english_saheeh")
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/quran/quranenc-saheeh-en.json"),
    )
    args = parser.parse_args()

    catalog = fetch_json(
        f"{API_ROOT}/translations/list/{args.language}"
        f"?localization={args.language}"
    )["translations"]
    resource = next(item for item in catalog if item["key"] == args.translation)
    verses = []
    for chapter in range(1, 115):
        payload = fetch_json(
            f"{API_ROOT}/translation/sura/{args.translation}/{chapter}"
        )
        verses.extend(
            {
                "chapter": int(item["sura"]),
                "verse": int(item["aya"]),
                "text": item["translation"],
            }
            for item in payload["result"]
        )

    output = {
        "metadata": {
            "language": resource.get("language_iso_code", args.language),
            "edition": f'{resource["title"]} v{resource["version"]}',
            "translation_key": resource["key"],
            "version": resource["version"],
            "last_update": resource["last_update"],
            "source_name": "QuranEnc.com",
            "source_url": f"https://quranenc.com/{args.language}/home/api/",
        },
        "quran": verses,
    }
    if len(verses) != 6236:
        raise RuntimeError(f"Expected 6236 verses, received {len(verses)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(verses)} verses to {args.output}")


if __name__ == "__main__":
    main()
