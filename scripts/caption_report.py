#!/usr/bin/env python3
"""Per-caption view of a sermon-evaluation report.

Word errors are attributed to the caption that produced them (deletions to
the caption before the gap), so the report can answer questions a single WER
cannot: are held captions actually worse than published ones, how long are
captions, and which hold reasons fire most. "On air" counts only what the
audience saw; the overall WER also scores held captions' live text, which
varies from run to run and is the main source of run-to-run noise.

    scripts/caption_report.py benchmarks/results/sermon-v1/dev-latest.json [more.json ...]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from jiwer import process_words  # noqa: E402

from app.sermon_evaluation import normalize_evaluation_text as norm, score_transcript  # noqa: E402


def caption_errors(reference: str, texts: list[str]) -> list[int]:
    owners: list[int] = []
    for index, text in enumerate(texts):
        owners += [index] * len(norm(text).split())
    errors = [0] * len(texts)
    if not owners:
        return errors
    hypothesis = " ".join(norm(text) for text in texts)
    for chunk in process_words(norm(reference), hypothesis).alignments[0]:
        if chunk.type in ("substitute", "insert"):
            for word in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                errors[owners[word]] += 1
        elif chunk.type == "delete":
            owner = owners[min(max(0, chunk.hyp_start_idx - 1), len(owners) - 1)]
            errors[owner] += chunk.ref_end_idx - chunk.ref_start_idx
    return errors


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))] if ordered else 0.0


def summarize(path: Path) -> None:
    report = json.loads(path.read_text(encoding="utf-8"))
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    totals = [0, 0]
    durations: list[float] = []
    for result in report["results"]:
        reference = result.get("reference_text") or ""
        segments = result["segments"]
        if reference:
            # Re-score with the current scorer so old and new reports compare.
            score = score_transcript(reference, " ".join(s["text"] for s in segments))
            totals[0] += score.substitutions + score.deletions + score.insertions
            totals[1] += score.reference_words
        errors = caption_errors(reference, [s["text"] for s in segments]) if reference else [0] * len(segments)
        for segment, error in zip(segments, errors):
            durations.append(segment["end_seconds"] - segment["start_seconds"])
            if segment["stage"] == "published":
                key = "published"
            else:
                key = f"{segment['stage']}: {', '.join(segment['review_reasons']) or segment['verification_status']}"
            words = max(1, len(norm(segment["text"]).split()))
            group = groups[key]
            group[0] += 1
            group[1] += words
            group[2] += error
            group[3] += error / words >= 0.25
    captions = sum(group[0] for group in groups.values())
    published = groups.get("published", [0])[0]
    on_air = groups.get("published", [0, 0, 0, 0])
    all_words = sum(group[1] for group in groups.values())
    print(f"\n{path.name}")
    print(f"  WER {totals[0] / max(1, totals[1]):.1%} over all sermons; {captions} captions, "
          f"{captions - published} not published ({(captions - published) / max(1, captions):.0%})")
    # What the audience actually saw: held captions never reach the screen,
    # so they lower coverage instead of adding errors on air.
    print(f"  on air: WER {on_air[2] / max(1, on_air[1]):.1%} of published words; "
          f"coverage {on_air[1] / max(1, all_words):.0%} of transcribed words reached the audience")
    print(f"  caption length p10/p50/p90: {percentile(durations, .1):.1f} / "
          f"{percentile(durations, .5):.1f} / {percentile(durations, .9):.1f} s")
    print(f"  {'group':58s} {'captions':>8s} {'WER':>7s} {'>=25% wrong':>12s}")
    for key, (count, words, error, bad) in sorted(groups.items(), key=lambda item: -item[1][0]):
        print(f"  {key[:58]:58s} {count:8d} {error / words:7.1%} {bad:12d}")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    for argument in sys.argv[1:]:
        summarize(Path(argument))
    return 0


if __name__ == "__main__":
    sys.exit(main())
