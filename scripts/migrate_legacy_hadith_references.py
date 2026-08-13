#!/usr/bin/env python3
"""Replace legacy HadeethEnc IDs in persisted live caption metadata."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def citation_map(reference_database: Path) -> dict[str, tuple[str, str]]:
    with sqlite3.connect(reference_database) as db:
        rows = db.execute(
            """
            SELECT hadith_number, bibliographic_references_json
            FROM hadiths
            WHERE source_name LIKE 'HadeethEnc reviewed%'
              AND bibliographic_references_json != '[]'
            """
        ).fetchall()
    result = {}
    for hadeethenc_id, payload in rows:
        references = json.loads(payload or "[]")
        if not references:
            continue
        reference = " · ".join(references)
        title = references[0].rpartition(" ")[0] or "Hadith"
        result[f"HadeethEnc {hadeethenc_id}"] = (title, reference)
    return result


def replace_legacy_references(
    value: Any,
    replacements: dict[str, tuple[str, str]],
) -> tuple[Any, int]:
    changed = 0
    if isinstance(value, list):
        result = []
        for item in value:
            replaced, count = replace_legacy_references(item, replacements)
            result.append(replaced)
            changed += count
        return result, changed
    if not isinstance(value, dict):
        return value, 0

    result = dict(value)
    legacy_reference = (
        str(result.get("reference") or "")
        if result.get("kind") == "hadith"
        else ""
    )
    if legacy_reference in replacements:
        title, reference = replacements[legacy_reference]
        result["title"] = title
        result["reference"] = reference
        changed += 1
    for key, item in tuple(result.items()):
        if key in {"title", "reference"}:
            continue
        replaced, count = replace_legacy_references(item, replacements)
        result[key] = replaced
        changed += count
    return result, changed


def migrate(
    live_database: Path,
    reference_database: Path,
) -> dict[str, int]:
    replacements = citation_map(reference_database)
    if not live_database.exists() or not replacements:
        return {"segments": 0, "events": 0, "references": 0}

    segment_count = 0
    event_count = 0
    reference_count = 0
    affected_sessions: set[str] = set()
    with sqlite3.connect(live_database, timeout=30) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(
            """
            SELECT id, session_id, references_json
            FROM live_segments
            WHERE references_json LIKE '%HadeethEnc %'
            """
        ).fetchall():
            payload, changed = replace_legacy_references(
                json.loads(row["references_json"]),
                replacements,
            )
            if not changed:
                continue
            db.execute(
                "UPDATE live_segments SET references_json = ? WHERE id = ?",
                (
                    json.dumps(payload, ensure_ascii=False),
                    row["id"],
                ),
            )
            segment_count += 1
            reference_count += changed
            affected_sessions.add(row["session_id"])

        for row in db.execute(
            """
            SELECT session_id, seq, payload_json
            FROM live_events
            WHERE payload_json LIKE '%HadeethEnc %'
            """
        ).fetchall():
            payload, changed = replace_legacy_references(
                json.loads(row["payload_json"]),
                replacements,
            )
            if not changed:
                continue
            db.execute(
                """
                UPDATE live_events
                SET payload_json = ?
                WHERE session_id = ? AND seq = ?
                """,
                (
                    json.dumps(payload, ensure_ascii=False),
                    row["session_id"],
                    row["seq"],
                ),
            )
            event_count += 1
            reference_count += changed
            affected_sessions.add(row["session_id"])

        occurred_at = datetime.now(timezone.utc).isoformat()
        for session_id in affected_sessions:
            db.execute(
                """
                INSERT INTO live_audit (
                    session_id, action, actor, occurred_at, details_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    "references.bibliography_migrated",
                    "system",
                    occurred_at,
                    json.dumps(
                        {
                            "reason": (
                                "Replaced internal HadeethEnc identifiers "
                                "with original collection citations"
                            )
                        }
                    ),
                ),
            )

    return {
        "segments": segment_count,
        "events": event_count,
        "references": reference_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live-database",
        type=Path,
        default=Path("data/live.sqlite3"),
    )
    parser.add_argument(
        "--reference-database",
        type=Path,
        default=Path("data/references.sqlite"),
    )
    args = parser.parse_args()
    result = migrate(
        args.live_database.resolve(),
        args.reference_database.resolve(),
    )
    print(
        f"Migrated {result['segments']} segments and "
        f"{result['events']} replay events "
        f"({result['references']} reference occurrences)."
    )


if __name__ == "__main__":
    main()
