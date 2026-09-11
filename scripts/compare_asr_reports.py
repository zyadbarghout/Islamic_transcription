#!/usr/bin/env python3
"""Gate an ASR candidate against a comparable baseline and a WER ceiling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def windows(report: dict) -> dict[str, dict]:
    return {str(row["id"]): row for row in report.get("results", [])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--maximum-wer", type=float, default=0.15)
    parser.add_argument("--aggregate-regression", type=float, default=0.005)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    base_rows = windows(baseline)
    candidate_rows = windows(candidate)
    reasons: list[str] = []
    if set(base_rows) != set(candidate_rows):
        reasons.append("window_sets_differ")
    if not baseline.get("scores_comparable") or not candidate.get("scores_comparable"):
        reasons.append("report_not_comparable")
    if baseline.get("invalid_runs") or candidate.get("invalid_runs"):
        reasons.append("invalid_audio_run_present")
    base_aggregate = (baseline.get("aggregate_score") or {}).get("wer")
    candidate_aggregate = (candidate.get("aggregate_score") or {}).get("wer")
    if base_aggregate is None or candidate_aggregate is None:
        reasons.append("aggregate_score_missing")
    elif candidate_aggregate > base_aggregate + args.aggregate_regression:
        reasons.append("aggregate_regression")
    failures = []
    for identifier in sorted(set(base_rows) & set(candidate_rows)):
        base_wer = float(base_rows[identifier]["score"]["wer"])
        candidate_wer = float(candidate_rows[identifier]["score"]["wer"])
        if candidate_wer > args.maximum_wer:
            failures.append(
                {
                    "id": identifier,
                    "baseline_wer": base_wer,
                    "candidate_wer": candidate_wer,
                }
            )
    if failures:
        reasons.append("per_window_wer_ceiling_exceeded")
    payload = {
        "accepted": not reasons,
        "maximum_wer": args.maximum_wer,
        "aggregate_regression_tolerance": args.aggregate_regression,
        "baseline_aggregate_wer": base_aggregate,
        "candidate_aggregate_wer": candidate_aggregate,
        "reasons": reasons,
        "window_failures": failures,
    }
    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if payload["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
