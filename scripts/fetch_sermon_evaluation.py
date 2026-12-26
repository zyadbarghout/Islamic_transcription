#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "benchmarks" / "sermon-v1" / "manifest.json"
DATA_ROOT = ROOT / "benchmarks" / "data" / "sermon-v1"
API_ROOT = "https://data.mendeley.com/public-api/datasets/fnz5bt24st"
ACCEPT = "application/vnd.mendeley-public-dataset.1+json"
USER_AGENT = "Bayan-Sermon-Evaluation/1.0"


def request_bytes(url: str, *, accept: str | None = None) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    error: BaseException | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=60
            ) as response:
                return response.read()
        except Exception as exc:
            error = exc
            if attempt < 4:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Download failed after retries: {url}") from error


def api_json(path: str) -> dict | list:
    return json.loads(request_bytes(f"{API_ROOT}{path}", accept=ACCEPT))


def files(folder_id: str) -> list[dict]:
    payload = api_json(f"/files?folder_id={folder_id}&version=1")
    return list(payload)


def find_named(rows: list[dict], name: str) -> dict:
    for row in rows:
        if (row.get("name") or row.get("filename")) == name:
            return row
    raise RuntimeError(f"Dataset entry not found: {name}")


def download_file(row: dict, destination: Path, force: bool) -> Path:
    if destination.exists() and not force:
        return destination
    url = row.get("download_url") or row.get("content_details", {}).get("download_url")
    if not url:
        raise RuntimeError(f"No download URL for {row.get('name')}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = request_bytes(url)
    destination.write_bytes(payload)
    return destination


def load_rows(text_file: dict) -> list[dict[str, str]]:
    url = text_file.get("download_url") or text_file.get("content_details", {}).get("download_url")
    if not url:
        raise RuntimeError("Transcript metadata has no download URL")
    decoded = request_bytes(url).decode("utf-8-sig")
    return list(csv.DictReader(StringIO(decoded)))


def concatenate_wavs(
    paths: list[Path], destination: Path, *, separator_silence_ms: int = 0
) -> tuple[float, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    digest = hashlib.sha256()
    with wave.open(str(destination), "wb") as output:
        output.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        separator = b"\0" * (int(16_000 * separator_silence_ms / 1000) * 2)
        for index, path in enumerate(paths):
            if index and separator:
                frames += len(separator) // 2
                digest.update(separator)
                output.writeframes(separator)
            with wave.open(str(path), "rb") as source:
                params = (source.getnchannels(), source.getsampwidth(), source.getframerate())
                if params != (1, 2, 16_000):
                    raise RuntimeError(f"Unexpected WAV format {params} in {path}")
                payload = source.readframes(source.getnframes())
                frames += source.getnframes()
                digest.update(payload)
                output.writeframes(payload)
    return frames / 16_000, digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch the SAT sermon evaluation suite")
    parser.add_argument("--split", choices=("dev", "test", "extra", "all"), default="dev")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    separator_silence_ms = int(
        manifest.get("audio_reconstruction", {}).get("separator_silence_ms", 0)
    )
    windows = [row for row in manifest["windows"] if args.split == "all" or row["split"] == args.split]

    # The current public API returns a flat folder list for a dataset version.
    # Rebuild its hierarchy from parent_id instead of relying on display order.
    folders = list(api_json("/folders/1"))
    folder_ids = {row["id"] for row in folders}
    roots = [row for row in folders if row.get("parent_id") not in folder_ids]
    audio_root = find_named(roots, "audio dataset")
    text_root = find_named(roots, "text dataset")
    metadata_root = find_named(roots, "low-level sermon metadata")
    audio_sermons = {
        row["name"]: row for row in folders if row.get("parent_id") == audio_root["id"]
    }
    text_sermons = {
        row["name"]: row for row in folders if row.get("parent_id") == text_root["id"]
    }
    metadata_files = {
        row["filename"]: row for row in files(metadata_root["id"])
    }
    resolved = []

    for position, window in enumerate(windows, 1):
        sermon = window["sermon"]
        # Low-level CSVs contain the authoritative timing and normalized text
        # used to define deterministic windows. The per-chunk text files are
        # not needed for assembly.
        csv_file = metadata_files[f"{sermon} metadata low_level_updated.csv"]
        rows = load_rows(csv_file)
        selected = rows[window["start_index"] : window["end_index"] + 1]
        if len(selected) != window["end_index"] - window["start_index"] + 1:
            raise RuntimeError(f"Invalid chunk range for {window['id']}")
        transcript = " ".join(row["Transcript"].strip() for row in selected if row["Transcript"].strip())
        if len(transcript.split()) != window["reference_words"]:
            raise RuntimeError(f"Reference word count changed for {window['id']}")

        audio_files = files(audio_sermons[sermon]["id"])
        by_name = {row["filename"]: row for row in audio_files}
        chosen: list[tuple[dict, Path]] = []
        for row in selected:
            chunk_id = row["Chunk ID"]
            candidates = [
                f"{chunk_id}.wav",
                f"{chunk_id}_{sermon}.wav",
                chunk_id,
            ]
            source = next((by_name[name] for name in candidates if name in by_name), None)
            if source is None:
                source = next(
                    (
                        item
                        for name, item in by_name.items()
                        if Path(name).stem == chunk_id
                        or Path(name).stem.startswith(f"{chunk_id}_")
                    ),
                    None,
                )
            if source is None:
                raise RuntimeError(f"Missing {sermon}/{chunk_id}.wav")
            chosen.append((source, DATA_ROOT / "cache" / sermon / source["filename"]))
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            paths = list(pool.map(lambda pair: download_file(pair[0], pair[1], args.force), chosen))
        audio_path = DATA_ROOT / "audio" / f"{window['id']}.wav"
        duration, sha256 = concatenate_wavs(
            paths,
            audio_path,
            separator_silence_ms=separator_silence_ms,
        )
        expected_playback = window["duration_seconds"] + (
            max(0, len(paths) - 1) * separator_silence_ms / 1000
        )
        if abs(duration - expected_playback) > 1.5:
            raise RuntimeError(f"Duration drift for {window['id']}: {duration:.3f}s")
        transcript_path = DATA_ROOT / "transcripts" / f"{window['id']}.txt"
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(transcript + "\n", encoding="utf-8")
        resolved.append(
            {
                **window,
                "playback_duration_seconds": duration,
                "separator_silence_ms": separator_silence_ms,
                "pcm_sha256": sha256,
            }
        )
        print(
            f"[{position}/{len(windows)}] {window['id']}: "
            f"{window['duration_seconds'] / 60:.2f} speech min, "
            f"{duration / 60:.2f} playback min",
            flush=True,
        )

    qa_path = DATA_ROOT / f"resolved-{args.split}.json"
    qa_path.write_text(json.dumps(resolved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "Ready: "
        f"{sum(row['duration_seconds'] for row in resolved) / 60:.2f} speech minutes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
