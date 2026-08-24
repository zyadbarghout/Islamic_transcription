#!/usr/bin/env python3
import argparse
import json
import math
import statistics
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation import asr_metrics, mean_metrics, reference_metrics, translation_metrics  # noqa: E402
from app.asr import cohere_arabic, huggingface_whisper, speechmatics  # noqa: E402
from app.services import references, translator, whisper  # noqa: E402


def audio_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def correction_context(previous: list[str]) -> str:
    lines = [
        "Context: Islamic lecture, khutbah, mosque talk, or live lesson.",
        "Source language: ar.",
    ]
    if previous:
        lines.append("Previous transcript segments:")
        lines.extend(f"{index}. {text}" for index, text in enumerate(previous[-2:], start=1))
    return "\n".join(lines)


def translate(provider: str, text: str, reference: str) -> dict:
    started = time.perf_counter()
    try:
        result = translator.translate(text, ["en"], "ar", provider)[0]
        return {
            "provider_requested": provider,
            "provider_actual": result.provider,
            "hypothesis": result.text,
            "metrics": translation_metrics(reference, result.text),
            "latency_seconds": time.perf_counter() - started,
            "used_placeholders": result.used_placeholders,
        }
    except Exception as exc:
        return {
            "provider_requested": provider,
            "error": f"{type(exc).__name__}: {exc}",
            "latency_seconds": time.perf_counter() - started,
        }


def reuse_translations(reused: dict | None, key: str, providers: list[str]) -> list[dict] | None:
    if not reused:
        return None
    translations = reused.get(key) or []
    by_provider = {item.get("provider_requested"): item for item in translations}
    if not all(provider in by_provider for provider in providers):
        return None
    return [by_provider[provider] for provider in providers]


def latency_stats(values: list[float]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "samples": len(ordered),
        "total": sum(ordered),
        "mean": statistics.fmean(ordered),
        "p50": statistics.median(ordered),
        "p95": ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)],
        "min": ordered[0],
        "max": ordered[-1],
    }


def summarize(rows: list[dict], providers: list[str]) -> dict:
    summary = {
        "items": len(rows),
        "asr": mean_metrics(rows, "asr_metrics"),
        "asr_latency_seconds": latency_stats(
            [row["asr_latency_seconds"] for row in rows]
        ),
        "real_time_factor": latency_stats(
            [row["real_time_factor"] for row in rows]
        ),
        "asr_corrected": mean_metrics(rows, "corrected_asr_metrics"),
        "references_gold": mean_metrics(rows, "references_gold_metrics"),
        "references_asr": mean_metrics(rows, "references_asr_metrics"),
        "references_corrected": mean_metrics(rows, "references_corrected_metrics"),
        "translation_gold": {},
        "translation_gold_latency_seconds": {},
        "translation_end_to_end": {},
        "translation_end_to_end_latency_seconds": {},
        "translation_corrected": {},
        "translation_corrected_latency_seconds": {},
    }
    for provider in providers:
        gold_metrics = [
            item["metrics"]
            for row in rows
            for item in row["translation_gold"]
            if item["provider_requested"] == provider and item.get("metrics")
        ]
        e2e_metrics = [
            item["metrics"]
            for row in rows
            for item in row["translation_end_to_end"]
            if item["provider_requested"] == provider and item.get("metrics")
        ]
        corrected_metrics = [
            item["metrics"]
            for row in rows
            for item in row["translation_corrected"]
            if item["provider_requested"] == provider and item.get("metrics")
        ]
        if gold_metrics:
            summary["translation_gold"][provider] = {
                name: sum(item[name] for item in gold_metrics) / len(gold_metrics)
                for name in gold_metrics[0]
            }
        summary["translation_gold_latency_seconds"][provider] = latency_stats([
            item["latency_seconds"]
            for row in rows
            for item in row["translation_gold"]
            if item["provider_requested"] == provider
        ])
        if e2e_metrics:
            summary["translation_end_to_end"][provider] = {
                name: sum(item[name] for item in e2e_metrics) / len(e2e_metrics)
                for name in e2e_metrics[0]
            }
        summary["translation_end_to_end_latency_seconds"][provider] = latency_stats([
            item["latency_seconds"]
            for row in rows
            for item in row["translation_end_to_end"]
            if item["provider_requested"] == provider
        ])
        if corrected_metrics:
            summary["translation_corrected"][provider] = {
                name: sum(item[name] for item in corrected_metrics) / len(corrected_metrics)
                for name in corrected_metrics[0]
            }
        summary["translation_corrected_latency_seconds"][provider] = latency_stats([
            item["latency_seconds"]
            for row in rows
            for item in row["translation_corrected"]
            if item["provider_requested"] == provider
        ])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="large-v3")
    parser.add_argument(
        "--asr-provider",
        choices=["local", "huggingface", "cohere", "speechmatics"],
        default="local",
    )
    parser.add_argument("--providers", default="local,nllb,gemma,auto")
    parser.add_argument("--correction", choices=["none", "gemma"], default="none")
    parser.add_argument(
        "--reuse-asr-report",
        type=Path,
        help="Reuse transcript hypotheses from a prior report while testing correction or translation.",
    )
    parser.add_argument(
        "--skip-asr-warmup",
        action="store_true",
        help="Include provider/model initialization in the first ASR sample instead of timing it separately.",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/latest.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--ids",
        help="Comma-separated benchmark item IDs to run, preserving manifest order.",
    )
    args = parser.parse_args()

    manifest_path = ROOT / "benchmarks" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["items"]
    if args.ids:
        selected_ids = {value.strip() for value in args.ids.split(",") if value.strip()}
        items = [item for item in items if item["id"] in selected_ids]
        missing_ids = selected_ids - {item["id"] for item in items}
        if missing_ids:
            raise SystemExit(f"Unknown benchmark IDs: {', '.join(sorted(missing_ids))}")
    if args.limit:
        items = items[: args.limit]
    providers = [value.strip() for value in args.providers.split(",") if value.strip()]
    asr_services = {
        "local": whisper,
        "huggingface": huggingface_whisper,
        "cohere": cohere_arabic,
        "speechmatics": speechmatics,
    }
    asr_service = asr_services[args.asr_provider]
    reused_rows = {}
    if args.reuse_asr_report:
        reused_report = json.loads(args.reuse_asr_report.read_text(encoding="utf-8"))
        reused_rows = {row["id"]: row for row in reused_report["items"]}
    missing = [
        item["audio_path"]
        for item in items
        if not (ROOT / "benchmarks" / item["audio_path"]).exists()
    ]
    if missing:
        raise SystemExit("Missing benchmark media. Run scripts/fetch_benchmark_data.py first.")

    asr_warmup_seconds = None
    if not args.reuse_asr_report and not args.skip_asr_warmup:
        started = time.perf_counter()
        if args.asr_provider == "local":
            asr_service.load_model(args.model)
        else:
            asr_service.warmup(args.model)
        asr_warmup_seconds = time.perf_counter() - started
        print(f"ASR warmup ({args.asr_provider}): {asr_warmup_seconds:.3f}s")

    histories: dict[str, list[str]] = {}
    rows = []
    for index, item in enumerate(items, start=1):
        audio_path = ROOT / "benchmarks" / item["audio_path"]
        group_history = histories.setdefault(item["group"], [])
        context = correction_context(group_history)
        whisper_prompt = "\n".join(group_history[-2:]) or None
        reused = reused_rows.get(item["id"])
        if reused:
            hypothesis = reused["transcript_hypothesis"]
            asr_latency = reused["asr_latency_seconds"]
            result = {
                "text": hypothesis,
                "confidence": 0.85,
            }
        else:
            started = time.perf_counter()
            result = asr_service.transcribe(audio_path, "ar", args.model, whisper_prompt)
            asr_latency = time.perf_counter() - started
            hypothesis = result["text"]
        corrected = None
        corrected_metrics = None
        correction_error = None
        correction_latency = None
        if args.correction == "gemma":
            started = time.perf_counter()
            try:
                corrected = translator.refine_transcript(hypothesis, "ar", context).strip()
                corrected_metrics = asr_metrics(item["transcript_ar"], corrected)
            except Exception as exc:
                correction_error = f"{type(exc).__name__}: {exc}"
            correction_latency = time.perf_counter() - started
        group_history.append(hypothesis)

        gold_refs = references.detect(item["transcript_ar"])
        asr_refs = references.detect(hypothesis, result["confidence"])
        corrected_refs = references.detect(corrected, result["confidence"]) if corrected else []
        gold_translations = reuse_translations(reused, "translation_gold", providers)
        if gold_translations is None:
            gold_translations = [
                translate(provider, item["transcript_ar"], item["translation_en"])
                for provider in providers
            ]
        e2e_translations = reuse_translations(reused, "translation_end_to_end", providers)
        if e2e_translations is None:
            e2e_translations = [
                translate(provider, hypothesis, item["translation_en"])
                for provider in providers
            ]
        corrected_translations = reuse_translations(reused, "translation_corrected", providers)
        if corrected and corrected_translations is None:
            corrected_translations = [
                translate(provider, corrected, item["translation_en"])
                for provider in providers
            ]
        row = {
            "id": item["id"],
            "group": item["group"],
            "sequence": item["sequence"],
            "category": item["category"],
            "audio_path": item["audio_path"],
            "source": item["source"],
            "translation_reference": item.get("translation_reference", {
                "quality": "gold",
                "origin": "dataset_or_publisher",
                "review_status": "source_supplied",
            }),
            "translation_reference_text": item["translation_en"],
            "reference_kind": item["reference_kind"],
            "accepted_references": item["accepted_references"],
            "reference_groups": item.get("reference_groups"),
            "reference_annotations": item.get("reference_annotations", []),
            "duration_seconds": audio_duration(audio_path),
            "transcript_reference": item["transcript_ar"],
            "transcript_hypothesis": hypothesis,
            "transcript_corrected": corrected,
            "asr_metrics": asr_metrics(item["transcript_ar"], hypothesis),
            "corrected_asr_metrics": corrected_metrics,
            "correction_error": correction_error,
            "correction_latency_seconds": correction_latency,
            "asr_latency_seconds": asr_latency,
            "real_time_factor": asr_latency / max(0.001, audio_duration(audio_path)),
            "references_gold": [match.model_dump() for match in gold_refs],
            "references_asr": [match.model_dump() for match in asr_refs],
            "references_corrected": [match.model_dump() for match in corrected_refs],
            "references_gold_metrics": reference_metrics(
                item["reference_kind"],
                item["accepted_references"],
                gold_refs,
                item.get("reference_groups"),
            ),
            "references_asr_metrics": reference_metrics(
                item["reference_kind"],
                item["accepted_references"],
                asr_refs,
                item.get("reference_groups"),
            ),
            "references_corrected_metrics": (
                reference_metrics(
                    item["reference_kind"],
                    item["accepted_references"],
                    corrected_refs,
                    item.get("reference_groups"),
                )
                if corrected
                else None
            ),
            "translation_gold": gold_translations,
            "translation_end_to_end": e2e_translations,
            "translation_corrected": corrected_translations if corrected else [],
        }
        rows.append(row)
        print(
            f"[{index}/{len(items)}] {item['id']}: "
            f"WER={row['asr_metrics']['wer']:.3f} "
            f"ref-kind={row['references_asr_metrics']['kind_hit']:.0f} "
            f"ref-exact={row['references_asr_metrics']['exact_hit']:.0f}"
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_version": manifest["version"],
        "model": args.model,
        "asr_provider": args.asr_provider,
        "asr_warmup_seconds": asr_warmup_seconds,
        "correction": args.correction,
        "providers": providers,
        "summary": summarize(rows, providers),
        "items": rows,
    }
    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
