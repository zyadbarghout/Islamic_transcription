#!/usr/bin/env python3
"""Compare audience-facing caption latency across sermon-evaluation reports.

Use reports from ``run_sermon_evaluation.py --pace realtime --translation ...``.
For every published caption it reports:

* ``after last word``  last spoken word -> caption on the audience screen
* ``after first word`` first spoken word -> caption on screen (what the
                       audience actually waits for the start of a sentence)
* ``behind hold``      after-last-word latency of a caption that follows a held
                       one (the audience waits while the hold blocks the feed)
* caption length in Arabic words and in seconds of speech
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def summarize(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    after_last, after_first, words, seconds, held = [], [], [], [], 0
    behind_hold = []
    for result in report["results"]:
        previous_held = False
        for segment in result["segments"]:
            published = (segment.get("latency_s") or {}).get("published")
            if published is None:
                held += 1
                previous_held = True
                continue
            if previous_held:
                behind_hold.append(published)
            previous_held = False
            duration = segment["end_seconds"] - segment["start_seconds"]
            after_last.append(published)
            after_first.append(published + duration)
            words.append(len(segment["text"].split()))
            seconds.append(duration)
    wer = (report.get("aggregate_score") or {}).get("wer")
    if wer is None and report["results"]:
        wer = report["results"][0]["score"]["wer"]
    return {
        "report": path.name,
        "captions": len(after_last),
        "held": held,
        "after_last_p50": percentile(after_last, 0.5),
        "after_last_p90": percentile(after_last, 0.9),
        "after_first_p50": percentile(after_first, 0.5),
        "after_first_p90": percentile(after_first, 0.9),
        "behind_hold_p50": percentile(behind_hold, 0.5),
        "words_p50": percentile(words, 0.5),
        "speech_s_p50": percentile(seconds, 0.5),
        "wer": wer,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rows = [summarize(Path(arg)) for arg in sys.argv[1:]]
    header = ("report", "captions", "held", "after_last_p50", "after_last_p90",
              "after_first_p50", "after_first_p90", "behind_hold_p50", "words_p50",
              "speech_s_p50", "wer")
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(
            f"{row[key]:.2f}" if isinstance(row[key], float) else str(row[key])
            for key in header
        ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
