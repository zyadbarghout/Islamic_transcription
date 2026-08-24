#!/usr/bin/env python3
import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation import reference_metrics  # noqa: E402
from app.services import references  # noqa: E402


def latency_stats(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        "mean_ms": statistics.fmean(ordered),
        "p50_ms": statistics.median(ordered),
        "p95_ms": ordered[max(0, int(len(ordered) * 0.95 + 0.999) - 1)],
        "max_ms": ordered[-1],
    }


def summarize(rows: list[dict]) -> dict:
    positives = [row for row in rows if row["expected_kind"] != "none"]
    negatives = [row for row in rows if row["expected_kind"] == "none"]
    return {
        "items": len(rows),
        "positive_items": len(positives),
        "positive_reference_recall": statistics.fmean(
            row["metrics"]["reference_recall"] for row in positives
        ) if positives else 1.0,
        "positive_all_references_hit": statistics.fmean(
            row["metrics"]["all_references_hit"] for row in positives
        ) if positives else 1.0,
        "negative_items": len(negatives),
        "negative_false_positives": sum(
            row["metrics"]["false_positive"] for row in negatives
        ),
        "latency": latency_stats([row["latency_ms"] for row in rows]),
    }


def evaluate(label: str, items: list[dict], hypotheses: dict[str, str] | None = None) -> dict:
    rows = []
    for item in items:
        text = hypotheses.get(item["id"], item["transcript_ar"]) if hypotheses else item["transcript_ar"]
        started = time.perf_counter()
        detected = references.detect(text)
        latency_ms = (time.perf_counter() - started) * 1000
        metrics = reference_metrics(
            item["reference_kind"],
            item["accepted_references"],
            detected,
            item.get("reference_groups"),
        )
        rows.append({
            "id": item["id"],
            "expected_kind": item["reference_kind"],
            "detected_references": [
                {"kind": match.kind, "reference": match.reference, "confidence": match.confidence}
                for match in detected
            ],
            "metrics": metrics,
            "latency_ms": latency_ms,
        })
    return {"label": label, "summary": summarize(rows), "items": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "manifest.json")
    parser.add_argument("--asr-report", type=Path, action="append", default=[])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "citation-recall-latest.json",
    )
    parser.add_argument("--required-positive-recall", type=float, default=1.0)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest["items"]
    evaluations = [evaluate("gold-transcript", items)]
    for report_path in args.asr_report:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        hypotheses = {row["id"]: row["transcript_hypothesis"] for row in report["items"]}
        selected = [item for item in items if item["id"] in hypotheses]
        evaluations.append(evaluate(report_path.stem, selected, hypotheses))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_version": manifest["version"],
        "evaluations": evaluations,
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({item["label"]: item["summary"] for item in evaluations}, indent=2))
    print(f"Report: {output}")
    misses = [
        item
        for evaluation in evaluations
        if evaluation["summary"]["positive_reference_recall"] < args.required_positive_recall
        for item in [evaluation["label"]]
    ]
    if misses:
        raise SystemExit(f"Positive citation recall target missed: {', '.join(misses)}")


if __name__ == "__main__":
    main()
