#!/usr/bin/env python3
"""Import a pinned, complete Open-Hadith-Data snapshot into the local index."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.references.store import LocalReferenceStore  # noqa: E402
from app.services import normalize_arabic  # noqa: E402


REPOSITORY = "https://github.com/mhashim6/Open-Hadith-Data"
REVISION = "1515f6cba21efed20d8916bf55acef1dffa0d2d5"
COLLECTION_FOLDERS = (
    "Maliks_Muwataa",
    "Musnad_Ahmad_Ibn-Hanbal",
    "Sahih_Al-Bukhari",
    "Sahih_Muslim",
    "Sunan_Abu-Dawud",
    "Sunan_Al-Darimi",
    "Sunan_Al-Nasai",
    "Sunan_Al-Tirmidhi",
    "Sunan_Ibn-Maja",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_snapshot(source: Path) -> list[Path]:
    license_text = (source / "LICENSE").read_text(encoding="utf-8")
    if "Open Database License" not in license_text or "Database Contents License" not in license_text:
        raise SystemExit("Open Hadith license metadata is missing or unexpected")
    files: list[Path] = []
    for folder in COLLECTION_FOLDERS:
        matches = sorted(
            (source / folder).glob("*_mushakkala*.utf8.csv")
        )
        if len(matches) != 1:
            raise SystemExit(
                f"Expected one vocalized CSV for {folder}; found {len(matches)}"
            )
        files.append(matches[0])
    return files


def download_snapshot(destination: Path) -> Path:
    archive = destination / "open-hadith-data.tar.gz"
    request = Request(
        f"{REPOSITORY}/archive/{REVISION}.tar.gz",
        headers={"User-Agent": "ILTP-reference-import/2.0"},
    )
    with urlopen(request, timeout=120) as response, archive.open("wb") as output:
        while block := response.read(1024 * 1024):
            output.write(block)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(destination, filter="data")
    roots = [
        path
        for path in destination.iterdir()
        if path.is_dir() and path.name.startswith("Open-Hadith-Data-")
    ]
    if len(roots) != 1:
        raise SystemExit("Downloaded Open Hadith archive has an unexpected layout")
    return roots[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--database",
        type=Path,
        default=ROOT / "data" / "references.sqlite",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=(
            ROOT
            / "data"
            / "corpora"
            / f"open-hadith-{REVISION[:12]}.manifest.json"
        ),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    store = LocalReferenceStore(args.database.resolve(), normalize_arabic)
    if (
        not args.force
        and not args.source
        and store.meta("open_hadith_data_revision") == REVISION
    ):
        print(f"Open Hadith snapshot {REVISION[:12]} is already imported")
        return

    with tempfile.TemporaryDirectory(prefix="iltp-open-hadith-") as temp:
        source = (
            args.source.resolve()
            if args.source
            else download_snapshot(Path(temp))
        )
        files = validate_snapshot(source)
        imported = store.import_open_hadith_data(
            source,
            corpus_version=REVISION,
        )
        manifest = {
            "schema_version": 1,
            "corpus": "Open-Hadith-Data",
            "repository": REPOSITORY,
            "revision": REVISION,
            "database_license": "ODbL-1.0",
            "contents_license": "DbCL-1.0",
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "imported_rows": imported,
            "files": [
                {
                    "path": str(path.relative_to(source)),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
                for path in files
            ],
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"Imported {imported} Open Hadith rows at {REVISION[:12]}; "
        f"integrity manifest: {args.manifest}"
    )


if __name__ == "__main__":
    main()
