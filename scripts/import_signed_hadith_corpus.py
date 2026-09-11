#!/usr/bin/env python3
"""Verify and import a future reviewed bilingual Hadith corpus snapshot."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.references.store import LocalReferenceStore  # noqa: E402
from app.services import normalize_arabic  # noqa: E402


def canonical_manifest(payload: dict) -> bytes:
    unsigned = {key: value for key, value in payload.items() if key != "signature"}
    return json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def verify_signature(manifest: dict, trusted_key: Path) -> None:
    signature = manifest.get("signature") or {}
    if signature.get("algorithm") != "ed25519":
        raise SystemExit("The corpus manifest must use an Ed25519 signature")
    try:
        decoded = base64.b64decode(signature["value"], validate=True)
    except (KeyError, ValueError) as exc:
        raise SystemExit("The corpus manifest signature is invalid") from exc
    with tempfile.TemporaryDirectory(prefix="iltp-corpus-signature-") as temp:
        message_path = Path(temp) / "manifest.json"
        signature_path = Path(temp) / "manifest.sig"
        message_path.write_bytes(canonical_manifest(manifest))
        signature_path.write_bytes(decoded)
        result = subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                str(trusted_key.resolve()),
                "-rawin",
                "-in",
                str(message_path),
                "-sigfile",
                str(signature_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    if result.returncode != 0:
        raise SystemExit("Corpus signature verification failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--trusted-key", type=Path, required=True)
    parser.add_argument(
        "--database",
        type=Path,
        default=ROOT / "data" / "references.sqlite",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise SystemExit("Unsupported corpus manifest schema")
    verify_signature(manifest, args.trusted_key)
    data_path = (manifest_path.parent / manifest["data_file"]).resolve()
    if data_path.parent != manifest_path.parent:
        raise SystemExit("Corpus data_file must remain beside its manifest")
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if digest != manifest.get("sha256"):
        raise SystemExit("Corpus data hash does not match its signed manifest")
    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    store = LocalReferenceStore(args.database.resolve(), normalize_arabic)
    imported = store.import_reviewed_hadith_rows(
        rows,
        corpus_id=str(manifest["corpus_id"]),
        corpus_version=str(manifest["version"]),
        source_name=str(manifest["source_name"]),
        source_url=str(manifest["source_url"]),
    )
    print(f"Verified and imported {imported} reviewed Hadith rows")


if __name__ == "__main__":
    main()
