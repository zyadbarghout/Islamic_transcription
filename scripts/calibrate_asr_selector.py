#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.sermon_evaluation import normalize_evaluation_text, score_transcript  # noqa: E402
from jiwer import process_words  # noqa: E402


def reference_spans(reference: str, selected_segments: list[str]) -> list[str]:
    ref_words = normalize_evaluation_text(reference).split()
    segment_words = [normalize_evaluation_text(text).split() for text in selected_segments]
    hypothesis_words = [word for words in segment_words for word in words]
    alignment = process_words(" ".join(ref_words), " ".join(hypothesis_words))
    chunks = alignment.alignments[0]
    spans: list[str] = []
    hyp_cursor = 0
    for words in segment_words:
        hyp_end = hyp_cursor + len(words)
        overlapping = [
            chunk
            for chunk in chunks
            if (
                chunk.hyp_start < hyp_end and chunk.hyp_end > hyp_cursor
            )
            or (
                chunk.hyp_start == chunk.hyp_end
                and hyp_cursor <= chunk.hyp_start <= hyp_end
            )
        ]
        if overlapping:
            start = min(chunk.ref_start for chunk in overlapping)
            end = max(chunk.ref_end for chunk in overlapping)
        else:
            start = end = 0
        spans.append(" ".join(ref_words[start:end]))
        hyp_cursor = hyp_end
    return spans


def candidate(segment: dict, prefix: str) -> str | None:
    if str(segment.get("asr_provider", "")).startswith(prefix):
        return str(segment.get("text") or "")
    for item in segment.get("asr_candidates", []):
        if str(item.get("provider", "")).startswith(prefix):
            return str(item.get("text") or "")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate the local Nemotron/Cohere selector from paired dev runs"
    )
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets" / "terminology" / "asr-selector-v1.json",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    report_ids: list[str] = []
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("split") != "dev":
            raise SystemExit(f"Calibration accepts dev reports only: {path}")
        if not report.get("verify_all", False):
            raise SystemExit(
                f"Calibration requires an unbiased paired --verify-all report: {path}"
            )
        report_ids.append(path.name)
        for result in report.get("results", []):
            if not result.get("valid_run", False):
                continue
            segments = result.get("segments", [])
            refs = reference_spans(
                result["reference_text"],
                [str(segment.get("text") or "") for segment in segments],
            )
            for segment, reference in zip(segments, refs, strict=True):
                nemo = candidate(segment, "nemotron")
                cohere = candidate(segment, "cohere")
                if not reference or not nemo or not cohere:
                    continue
                nemo_score = score_transcript(reference, nemo)
                cohere_score = score_transcript(reference, cohere)
                signals = segment.get("asr_risk_signals", {})
                rows.append(
                    {
                        "reference_words": nemo_score.reference_words,
                        "nemo_errors": (
                            nemo_score.substitutions
                            + nemo_score.deletions
                            + nemo_score.insertions
                        ),
                        "cohere_errors": (
                            cohere_score.substitutions
                            + cohere_score.deletions
                            + cohere_score.insertions
                        ),
                        "gain": nemo_score.wer - cohere_score.wer,
                        "risk": signals.get("asr_risk_score_milli", 0) / 1000,
                        "advantage": signals.get(
                            "asr_candidate_advantage_milli", -10000
                        )
                        / 1000,
                    }
                )
    if len(rows) < 20:
        raise SystemExit(
            "Need at least 20 valid paired semantic units; run the full dev "
            "suite with --mode adaptive --verify-all --pace realtime"
        )

    meaningful = [row for row in rows if row["gain"] >= 0.03]
    if meaningful:
        ranked_risks = sorted(row["risk"] for row in meaningful)
        # At most five percent of meaningful Cohere gains may fall below the
        # invocation threshold.
        risk_index = max(0, int(len(ranked_risks) * 0.05) - 1)
        risk_threshold = ranked_risks[risk_index]
    else:
        risk_threshold = 1.0

    candidates = sorted({row["advantage"] for row in rows})
    candidates.extend([0.0, max(candidates, default=0.0) + 0.001])
    best = None
    for threshold in sorted(set(candidates)):
        errors = sum(
            row["cohere_errors"]
            if row["advantage"] >= threshold
            else row["nemo_errors"]
            for row in rows
        )
        invocations = sum(row["risk"] >= risk_threshold for row in rows)
        key = (errors, invocations, -threshold)
        if best is None or key < best[0]:
            best = (key, threshold)
    assert best is not None

    beneficial_recalled = sum(
        row["risk"] >= risk_threshold for row in meaningful
    )
    payload = {
        "version": "asr-selector-v1",
        "calibration_status": "calibrated_on_sat_dev",
        "risk_threshold": round(risk_threshold, 4),
        "cohere_advantage_threshold": round(best[1], 4),
        "material_disagreement_similarity": 0.65,
        "targets": {
            "risk_recall_for_three_point_cohere_gain": 0.95,
            "maximum_final_verification_seconds": 2.0,
        },
        "calibration": {
            "reports": report_ids,
            "paired_units": len(rows),
            "meaningful_cohere_gains": len(meaningful),
            "risk_recall": (
                beneficial_recalled / len(meaningful) if meaningful else None
            ),
            "selected_error_rate": best[0][0]
            / max(1, sum(row["reference_words"] for row in rows)),
        },
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
