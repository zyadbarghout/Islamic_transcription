#!/usr/bin/env python3
"""Build sermon-disjoint NeMo manifests from the CC BY 4.0 SAT corpus.

Every sermon used by the locked evaluation suite is excluded before any row is
downloaded. Splitting is by sermon, never by clip, to prevent speaker leakage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_sermon_evaluation import (  # noqa: E402
    api_json,
    download_file,
    files,
    find_named,
)


EVALUATION_MANIFEST = ROOT / "benchmarks" / "sermon-v1" / "manifest.json"


def excluded_sermons(manifest: dict) -> set[str]:
    return {str(row["sermon"]) for row in manifest["windows"]}


def split_for_sermon(sermon: str, validation_percent: int) -> str:
    bucket = int(hashlib.sha256(sermon.encode()).hexdigest()[:8], 16) % 100
    return "validation" if bucket < validation_percent else "train"


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as source:
        params = (source.getnchannels(), source.getsampwidth(), source.getframerate())
        if params != (1, 2, 16_000):
            raise RuntimeError(f"Expected mono PCM16 16 kHz, got {params}: {path}")
        return source.getnframes() / source.getframerate()


def resolve_audio(row: dict[str, str], by_name: dict[str, dict]) -> dict:
    chunk_id = row["Chunk ID"]
    direct = (chunk_id, f"{chunk_id}.wav")
    for name in direct:
        if name in by_name:
            return by_name[name]
    for name, item in by_name.items():
        stem = Path(name).stem
        if stem == chunk_id or stem.startswith(f"{chunk_id}_"):
            return item
    raise RuntimeError(f"Audio chunk not found: {chunk_id}")


def csv_rows(source: dict, destination: Path) -> list[dict[str, str]]:
    download_file(source, destination, False)
    with destination.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "training" / "sat-sermons",
    )
    parser.add_argument("--sermons", nargs="*")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--validation-percent", type=int, default=15)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.validation_percent <= 40:
        parser.error("--validation-percent must be between 5 and 40")

    evaluation = json.loads(EVALUATION_MANIFEST.read_text(encoding="utf-8"))
    excluded = excluded_sermons(evaluation)
    folders = list(api_json("/folders/1"))
    folder_ids = {row["id"] for row in folders}
    roots = [row for row in folders if row.get("parent_id") not in folder_ids]
    audio_root = find_named(roots, "audio dataset")
    metadata_root = find_named(roots, "low-level sermon metadata")
    audio_sermons = {
        row["name"]: row
        for row in folders
        if row.get("parent_id") == audio_root["id"]
    }
    metadata_files = {
        row["filename"]: row for row in files(metadata_root["id"])
    }
    requested = set(args.sermons or [])
    candidates = sorted(
        sermon
        for sermon in audio_sermons
        if sermon.startswith("sermon_")
        and sermon not in excluded
        and (not requested or sermon in requested)
    )
    if requested - set(candidates):
        forbidden = sorted(requested & excluded)
        missing = sorted(requested - set(audio_sermons))
        raise SystemExit(
            f"Refusing unavailable/evaluation sermons; excluded={forbidden}, missing={missing}"
        )
    if len(candidates) < 2:
        raise SystemExit("At least two eligible sermons are required for train/validation")

    manifests: dict[str, list[dict]] = {"train": [], "validation": []}
    selected_by_split: dict[str, list[str]] = {"train": [], "validation": []}
    for position, sermon in enumerate(candidates, 1):
        metadata_name = f"{sermon} metadata low_level_updated.csv"
        metadata = metadata_files.get(metadata_name)
        if metadata is None:
            raise RuntimeError(f"Missing metadata: {metadata_name}")
        rows = csv_rows(
            metadata,
            args.output_root / "metadata" / metadata_name,
        )
        sources = files(audio_sermons[sermon]["id"])
        by_name = {row["filename"]: row for row in sources}
        selected: list[tuple[dict, Path, dict[str, str]]] = []
        for row in rows:
            text = " ".join((row.get("Transcript") or "").split())
            if not text:
                continue
            source = resolve_audio(row, by_name)
            selected.append(
                (
                    source,
                    args.output_root / "audio" / sermon / source["filename"],
                    row,
                )
            )
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            paths = list(
                pool.map(
                    lambda item: download_file(item[0], item[1], args.force),
                    selected,
                )
            )
        split = split_for_sermon(sermon, args.validation_percent)
        selected_by_split[split].append(sermon)
        for path, (_, _, row) in zip(paths, selected, strict=True):
            manifests[split].append(
                {
                    "audio_filepath": str(path.resolve()),
                    "duration": round(wav_duration(path), 6),
                    "text": " ".join(row["Transcript"].split()),
                    "target_lang": "ar-AR",
                    "sermon_id": sermon,
                    "chunk_id": row["Chunk ID"],
                }
            )
        print(f"[{position}/{len(candidates)}] {sermon}: {len(selected)} clips ({split})")

    if not manifests["train"] or not manifests["validation"]:
        raise SystemExit(
            "Deterministic split produced an empty partition; select more sermons "
            "or change --validation-percent"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    for split, rows in manifests.items():
        path = args.output_root / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    overlap = set(selected_by_split["train"] + selected_by_split["validation"]) & excluded
    metadata = {
        "schema_version": 1,
        "source": evaluation["source"],
        "evaluation_suite": evaluation["suite_id"],
        "evaluation_sermons_excluded": sorted(excluded),
        "benchmark_overlap_count": len(overlap),
        "split_unit": "sermon",
        "splits": {
            split: {
                "sermons": selected_by_split[split],
                "clips": len(manifests[split]),
                "hours": round(
                    sum(row["duration"] for row in manifests[split]) / 3600,
                    4,
                ),
            }
            for split in manifests
        },
    }
    (args.output_root / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if overlap:
        raise RuntimeError(f"Benchmark contamination detected: {sorted(overlap)}")
    print(json.dumps(metadata["splits"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
