#!/usr/bin/env python3
"""Add one 5-minute window from every SAT sermon not yet in the suite.

The windows form the `extra` split: 32 more speakers/sermons for a steadier
aggregate. Positions are seeded by sermon name, so the split is reproducible.
Adding sermons here also excludes them from build_sat_training_manifest.py.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_sermon_evaluation import MANIFEST_PATH, api_json, files, find_named, load_rows  # noqa: E402

WINDOW_SECONDS = 300.0


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    used = {row["sermon"] for row in manifest["windows"]}
    folders = list(api_json("/folders/1"))
    folder_ids = {row["id"] for row in folders}
    roots = [row for row in folders if row.get("parent_id") not in folder_ids]
    metadata = {row["filename"]: row for row in files(find_named(roots, "low-level sermon metadata")["id"])}
    added = []
    for name in sorted(metadata, key=lambda n: int(n.split()[0].split("_")[1])):
        sermon = name.split()[0]
        if sermon in used:
            continue
        rows = load_rows(metadata[name])
        durations = [(int(r["End Time (ms)"]) - int(r["Start Time (ms)"])) / 1000 for r in rows]
        # Skip the opening formula (first 5%) and leave room for a full window.
        candidates = []
        for start in range(int(len(rows) * 0.05), len(rows)):
            total, end = 0.0, start
            while end < len(rows) and total < WINDOW_SECONDS:
                total += durations[end]
                end += 1
            if total >= WINDOW_SECONDS - 2:
                candidates.append((start, end - 1, total))
        if not candidates:
            print(f"skip {sermon}: shorter than {WINDOW_SECONDS:.0f} s")
            continue
        start, end, total = random.Random(sermon).choice(candidates)
        words = len(" ".join(r["Transcript"].strip() for r in rows[start : end + 1] if r["Transcript"].strip()).split())
        added.append({
            "id": f"sat_{sermon}_extra", "split": "extra", "sermon": sermon,
            "start_index": start, "end_index": end,
            "duration_seconds": round(total, 3), "reference_words": words,
        })
        print(added[-1]["id"], start, end, round(total, 1), words)
    manifest["windows"].extend(added)
    manifest["splits"]["extra"] = {
        "target_minutes": round(sum(w["duration_seconds"] for w in added) / 60),
        "locked": False,
        "note": "One window from each remaining SAT sermon. Never used for tuning.",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
