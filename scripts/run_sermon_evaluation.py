#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
import sys
import tempfile
import time
import wave
from dataclasses import asdict
from pathlib import Path
from uuid import UUID


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.live_broker import LiveEventBroker  # noqa: E402
from app.live_models import LiveSessionCreate  # noqa: E402
from app.live_providers import (  # noqa: E402
    CohereArabicClient,
    LocalNemotronClient,
    LocalWhisperKitClient,
    SpeechProviderFactory,
    TranslationBatchResult,
)
from app.live_service import LiveAudioStream, LivePipeline, TextRelay  # noqa: E402
from app.live_store import LiveStore  # noqa: E402
from app.sermon_evaluation import (  # noqa: E402
    boundary_metrics,
    load_boundary_annotations,
    normalize_evaluation_text,
    score_transcript,
)
from app.services import references  # noqa: E402


MANIFEST_PATH = ROOT / "benchmarks" / "sermon-v1" / "manifest.json"
DATA_ROOT = ROOT / "benchmarks" / "data" / "sermon-v1"
MECCA_MANIFEST_PATH = ROOT / "benchmarks" / "mecca-v1" / "manifest.json"
MECCA_DATA_ROOT = ROOT / "benchmarks" / "data" / "mecca-v1"
DEFAULT_RESULTS = ROOT / "benchmarks" / "results" / "sermon-v1"


class EvaluationTranslations:
    """Keep production enrichment intact without spending time on translation.

    With ``agreement=True`` the production engine-disagreement check still
    translates both Arabic readings with DeepL (English only, disputed
    captions only), so coverage matches a DeepL session at a fraction of the
    quota a fully translated run would use.
    """

    def __init__(self, agreement: bool = False) -> None:
        self.agreement = agreement
        if agreement:
            from app.translation.router import TranslationRouter

            self.cloud_router = TranslationRouter()

    def _resolved_engine(self, session) -> str:
        return "deepl" if self.agreement else "local"

    async def translate_many(self, _text, session, *args, **kwargs):
        translations = {
            locale: "[translation excluded from this evaluation]"
            for locale in session.target_locales
        }
        return TranslationBatchResult(
            translations=translations,
            providers={locale: "evaluation-disabled" for locale in translations},
            latencies_ms={locale: 0 for locale in translations},
            errors={},
        )

    @staticmethod
    def _translation_error(exc: BaseException) -> str:
        return f"evaluation:{type(exc).__name__}"


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as source:
        params = (source.getnchannels(), source.getsampwidth(), source.getframerate())
        if params != (1, 2, 16_000):
            raise RuntimeError(f"Expected mono PCM16 16 kHz, got {params}: {path}")
        return source.readframes(source.getnframes())


async def settle_pipeline(pipeline: LivePipeline, session_id: UUID) -> None:
    await pipeline.flush_semantic_units(session_id)
    for _ in range(4):
        tasks = [
            task
            for task in pipeline._enrichment_tasks
            if pipeline._task_sessions.get(task) == session_id
        ]
        if not tasks:
            break
        await asyncio.gather(*tasks, return_exceptions=True)
        await pipeline.flush_semantic_units(session_id)
    # Deep reference discovery is metadata-only and never blocks live
    # publication. Evaluation waits for its bounded FIFO so recall includes
    # late citations instead of measuring only the fast path.
    background = [
        task for task in pipeline._background_reference_tasks if not task.done()
    ]
    if background:
        await asyncio.gather(*background, return_exceptions=True)


async def gold_references(text: str) -> set[tuple[str, str]]:
    matches = await asyncio.to_thread(
        references.detect_local,
        normalize_evaluation_text(text),
        0.99,
        deadline_seconds=3.0,
    )
    return {
        (match.kind, match.reference)
        for match in matches
        if match.status in {"verified", "auto_applied"}
    }


async def evaluate_window(window: dict, args, boundary_annotations: dict) -> dict:
    data_root = Path(window.get("data_root") or DATA_ROOT)
    audio_path = Path(window["wav"]) if window.get("wav") else data_root / "audio" / f"{window['id']}.wav"
    transcript_path = data_root / "transcripts" / f"{window['id']}.txt"
    if not audio_path.exists() or (not window.get("wav") and not transcript_path.exists()):
        raise RuntimeError(
            f"Missing {window['id']}; run scripts/fetch_sermon_evaluation.py first"
        )
    # A --wav recording has no human transcript: WER is meaningless there, but
    # latency, boundaries and stability are measured exactly the same way.
    reference_text = (
        transcript_path.read_text(encoding="utf-8").strip() if not window.get("wav") else ""
    )
    pcm = read_wav(audio_path)
    if args.max_audio_seconds:
        pcm = pcm[: int(args.max_audio_seconds * 32_000)]
    audio_seconds = len(pcm) / 32_000

    with tempfile.TemporaryDirectory(prefix="bayan-sermon-eval-") as temp:
        store = LiveStore(Path(temp) / "live.sqlite3")
        broker = LiveEventBroker(store)
        nemotron = LocalNemotronClient()
        whisper = LocalWhisperKitClient()
        cohere = shared_cohere()
        factory = SpeechProviderFactory(
            whisper,
            cohere,
            nemotron_client=nemotron,
            semantic_completion_probe=references.has_complete_quran_ending,
            semantic_continuation_probe=references.has_likely_quran_continuation,
        )
        if args.translation in {"none", "agreement"}:
            translations = EvaluationTranslations(agreement=args.translation == "agreement")
        else:
            from app.live_providers import TranslationProviderSet

            translations = TranslationProviderSet()
        locales = ["en"] if args.translation in {"none", "agreement"} else ["en", "de"]
        pipeline = LivePipeline(
            store,
            broker,
            translations,
            TextRelay(),
            adaptive_finalizer=cohere,
        )
        session = store.create_session(
            LiveSessionCreate(
                title=f"Evaluation {window['id']}",
                speaker="SAT benchmark",
                mode="cloud_allowed" if args.translation in {"deepl", "agreement"} else "local_only",
                asr_engine=args.mode,
                translation_engine="deepl" if args.translation == "deepl" else "local",
                source_locale="ar-SA",
                target_locale="en",
                target_locales=locales,
                input_profile="line",
                # Same default as the studio, so the report shows how many
                # captions would wait for a moderator at a real venue.
                review_policy=args.review_policy,
                **({"caption_delivery": args.caption_delivery} if args.caption_delivery else {}),
                auto_publish_delay_seconds=0,
                phrase_hints=[],
            ),
            selected_asr=args.mode,
            selected_translation=(
                "evaluation-disabled" if args.translation == "none" else args.translation
            ),
        )
        if args.mode == "adaptive":
            await cohere.warm_for_session(str(session.id))
        # Record each caption's first event of every type as it is published.
        # The store prunes old events during long sessions, so reading them
        # back afterwards lost latency for all but the last ~12 minutes.
        first_event: dict[tuple[str, str], float] = {}
        recorded_incidents: list = []
        event_counts: dict[str, int] = {}
        original_publish = broker.publish

        def recording_publish(*args, **kwargs):
            event = original_publish(*args, **kwargs)
            event_type = getattr(event, "type", None)
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
            if event_type in {"audio.gap", "pipeline.degraded"}:
                recorded_incidents.append(event)
            if getattr(event, "segment_id", None) is not None:
                first_event.setdefault(
                    (str(event.segment_id), event.type), event.occurred_at.timestamp()
                )
            return event

        broker.publish = recording_publish
        stream = LiveAudioStream(session, pipeline, broker, factory)
        started = time.perf_counter()
        await stream.start()
        engine_status = await nemotron.status()
        packet_size = 3_200
        # Wall time each 100 ms packet entered the pipeline: the moment the
        # audience would have heard it. Caption latency is measured from here.
        push_times: list[float] = []
        for seq, offset in enumerate(range(0, len(pcm), packet_size)):
            while stream.buffered_seconds > 2.0:
                await asyncio.sleep(0.01)
            push_times.append(time.time())
            await stream.push(seq, pcm[offset : offset + packet_size])
            # The native streaming sidecar acknowledges transport before its
            # decoder has necessarily emitted callbacks. Preserve enough
            # cadence for VAD/final events and the bounded reconnect buffer;
            # an instantaneous five-minute burst is not a valid live test.
            if args.pace == "realtime":
                await asyncio.sleep(0.1)
            else:
                await asyncio.sleep(0.1 / args.speed)
        await stream.close(drain=True)
        audio_metrics = stream.audio_metrics
        await settle_pipeline(pipeline, session.id)
        wall_seconds = time.perf_counter() - started
        segments = store.segments(session.id)
        events = store.events_after(session.id, 0)
        for event in events:
            if event.segment_id is not None:
                first_event.setdefault(
                    (str(event.segment_id), event.type), event.occurred_at.timestamp()
                )

        if args.timeline:
            # Raw event timeline for latency forensics: wall time of every
            # event plus the wall time each 100 ms packet was fed in.
            timeline = []
            for event in events:
                segment_payload = event.payload.get("segment") or {}
                timeline.append({
                    "type": event.type,
                    "at": event.occurred_at.timestamp(),
                    "segment_id": str(event.segment_id) if event.segment_id else None,
                    "start_seconds": segment_payload.get("start_seconds"),
                    "end_seconds": segment_payload.get("end_seconds"),
                    "stage": segment_payload.get("stage"),
                    "payload_keys": sorted(event.payload)[:12],
                    "status": event.payload.get("status"),
                    "reason": event.payload.get("reason"),
                    # Decoder end of audio and newest *stable* word (asr.partial).
                    "partial_end": event.payload.get("end_seconds") if event.type == "asr.partial" else None,
                    "last_stable_end": max(
                        (token.get("end_seconds") or 0 for token in event.payload.get("stable_tokens") or []),
                        default=None,
                    ) if event.type == "asr.partial" else None,
                    "boundary": event.payload.get("boundary") if event.type == "semantic.unit_ready" else None,
                })
            Path(args.timeline).write_text(
                json.dumps({"push_times": push_times, "events": timeline}),
                encoding="utf-8",
            )

        def latency(segment, event_type: str) -> float | None:
            at = first_event.get((str(segment.id), event_type))
            if at is None or not push_times:
                return None
            spoken = push_times[min(len(push_times) - 1, int(segment.end_seconds * 10))]
            return round(at - spoken, 2)
        speculative_translations = dict(pipeline._speculative_translation_stats)
        if args.mode == "adaptive":
            await cohere.release_session(str(session.id))

    hypothesis_text = " ".join(segment.arabic_text for segment in segments)
    # No human transcript for --wav runs: score against itself (WER 0, n/a).
    score = score_transcript(reference_text or hypothesis_text or "-", hypothesis_text or "-")
    cumulative = 0
    predicted_boundaries = []
    for segment in segments[:-1]:
        cumulative += len(normalize_evaluation_text(segment.arabic_text).split())
        predicted_boundaries.append(cumulative)
    expected_boundaries = boundary_annotations.get(window["id"])
    live_refs = {
        (reference.kind, reference.reference)
        for segment in segments
        for reference in segment.references
        if reference.accepted or reference.display_verified
    }
    expected_refs = await gold_references(reference_text) if args.references else set()
    matched_refs = live_refs & expected_refs
    stage_keys = {
        key
        for segment in segments
        for key in segment.stage_timings_ms
    }
    stage_timings = {
        key: [
            segment.stage_timings_ms[key]
            for segment in segments
            if key in segment.stage_timings_ms
        ]
        for key in stage_keys
    }
    incidents = [
        {"type": event.type, "payload": event.payload}
        for event in recorded_incidents
    ]
    # A verifier hiccup degrades accuracy, which WER already measures; it does
    # not lose audio, so it does not make the run incomparable.
    audio_incidents = [
        incident for incident in incidents
        if incident["payload"].get("component") != "asr_verification"
    ]
    valid_run = bool(
        not audio_incidents
        and float(audio_metrics["coverage_ratio"]) >= 0.999
        and int(audio_metrics["dropped_bytes"]) == 0
    )
    invalid_reasons = []
    if audio_incidents:
        invalid_reasons.append("pipeline_incident")
    if float(audio_metrics["coverage_ratio"]) < 0.999:
        invalid_reasons.append("audio_coverage_below_99_9_percent")
    if int(audio_metrics["dropped_bytes"]):
        invalid_reasons.append("dropped_audio")
    return {
        "id": window["id"],
        "split": window["split"],
        "speculative_translations": speculative_translations,
        "audio_path": str(audio_path),
        "audio_seconds": audio_seconds,
        "speech_seconds": window.get("duration_seconds", audio_seconds),
        "wall_seconds": wall_seconds,
        "real_time_factor": wall_seconds / audio_seconds,
        "valid_run": valid_run,
        "invalid_reasons": invalid_reasons,
        "audio_metrics": audio_metrics,
        "engine_status": engine_status,
        "score": asdict(score),
        "reference_text": reference_text,
        "hypothesis_text": hypothesis_text,
        "segments": [
            {
                "text": segment.arabic_text,
                "boundary_kind": segment.boundary_kind,
                "boundary_reason": segment.boundary_reason,
                "verification_status": segment.verification_status,
                # Publication outcome: how often a human would be needed.
                "stage": segment.stage,
                "published": segment.published,
                "review_reasons": list(segment.review_reasons),
                "translation_errors": dict(segment.translation_errors),
                "translation_warnings": {
                    locale: [warning.model_dump(mode="json") for warning in warnings]
                    for locale, warnings in (getattr(segment, "translation_warnings", None) or {}).items()
                },
                "translation_drafts": dict(getattr(segment, "translation_drafts", {}) or {}),
                "start_seconds": segment.start_seconds,
                "end_seconds": segment.end_seconds,
                # Seconds from the caption's last spoken word to each stage.
                "latency_s": {
                    "committed": latency(segment, "semantic.unit_ready"),
                    "translated": latency(segment, "segment.bundle_ready"),
                    "published": latency(segment, "segment.published"),
                },
                "asr_provider": segment.asr_provider,
                "asr_candidates": [
                    candidate.model_dump(mode="json")
                    for candidate in segment.asr_candidates
                ],
                "asr_risk_signals": {
                    key: value
                    for key, value in segment.stage_timings_ms.items()
                    if key.startswith("asr_")
                    and (
                        key.endswith("_milli")
                        or key in {
                            "asr_risk_score_milli",
                            "asr_candidate_advantage_milli",
                        }
                    )
                },
                "references": [
                    {
                        "kind": reference.kind,
                        "reference": reference.reference,
                        "confidence": reference.confidence,
                        "accepted": reference.accepted,
                        "display_verified": reference.display_verified,
                        "decision": reference.decision,
                    }
                    for reference in segment.references
                ],
            }
            for segment in segments
        ],
        "boundary_metrics": boundary_metrics(expected_boundaries, predicted_boundaries),
        "reference_metrics": {
            "provenance": "gold_derived_from_reference_transcript",
            "expected": len(expected_refs),
            "detected": len(live_refs),
            "matched": len(matched_refs),
            "expected_references": [
                {"kind": kind, "reference": reference}
                for kind, reference in sorted(expected_refs)
            ],
            "detected_references": [
                {"kind": kind, "reference": reference}
                for kind, reference in sorted(live_refs)
            ],
            "precision": len(matched_refs) / len(live_refs) if live_refs else None,
            "recall": len(matched_refs) / len(expected_refs) if expected_refs else None,
        }
        if args.references
        else None,
        "stage_timings_ms": stage_timings,
        "event_counts": dict(sorted(event_counts.items())),
        "pipeline_incidents": incidents,
    }


def write_html(results: list[dict], path: Path) -> None:
    cards = []
    for result in results:
        segment_rows = "".join(
            f"<li dir='rtl'>{html.escape(row['text'])}</li>"
            for row in result["segments"]
        )
        cards.append(
            f"""
            <article>
              <h2>{html.escape(result['id'])} · WER {result['score']['wer']:.1%}</h2>
              <audio controls preload="none" src="{Path(result['audio_path']).as_uri()}"></audio>
              <h3>Reference</h3><p dir="rtl">{html.escape(result['reference_text'])}</p>
              <h3>Pipeline output</h3><p dir="rtl">{html.escape(result['hypothesis_text'])}</p>
              <details><summary>{len(result['segments'])} semantic units</summary><ol>{segment_rows}</ol></details>
            </article>
            """
        )
    path.write_text(
        """<!doctype html><meta charset='utf-8'><title>Bayān sermon evaluation</title>
        <style>body{font:16px system-ui;max-width:1100px;margin:auto;padding:24px;background:#f7f3ea;color:#183b31}article{background:white;padding:24px;margin:20px 0;border-radius:14px}p[dir=rtl],li{font-size:1.3rem;line-height:2}audio{width:100%}</style>"""
        + "".join(cards),
        encoding="utf-8",
    )


_COHERE: CohereArabicClient | None = None
RUN_LEASE = "evaluation-run"


def shared_cohere() -> CohereArabicClient:
    """One Cohere client per run, like the production service.

    A fresh client per sermon stopped and restarted the sidecar at every
    sermon boundary and let a late warm-up from one sermon race the next,
    which showed up as verifier outages in the middle of sermons.
    """

    global _COHERE
    if _COHERE is None:
        _COHERE = CohereArabicClient()
    return _COHERE


async def main_async(args) -> int:
    if args.suite == "mecca":
        # Natural-audio Mecca khutbahs scored against their published text.
        manifest = json.loads(MECCA_MANIFEST_PATH.read_text(encoding="utf-8"))
        for row in manifest["windows"]:
            row["data_root"] = str(MECCA_DATA_ROOT)
        args.split = "mecca"
    else:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if args.split in {"test", "all"} and not args.unlock_test:
        raise SystemExit("The held-out test split requires --unlock-test")
    requested_ids = set(args.ids or [])
    if args.wav:
        windows = [{"id": Path(args.wav).stem, "split": "adhoc", "wav": args.wav}]
    else:
        windows = [
        row
        for row in manifest["windows"]
        if (args.split == "all" or row["split"] == args.split)
        and (args.split != "all" or row["split"] != "test" or args.unlock_test)
        and (not requested_ids or row["id"] in requested_ids)
        ]
    annotations = load_boundary_annotations(
        ROOT / "benchmarks" / "sermon-v1" / "boundaries.jsonl"
    )
    results = []
    if args.mode == "adaptive":
        # Keeps the sidecar loaded between sermons; released after the run.
        await shared_cohere().warm_for_session(RUN_LEASE)
    for index, window in enumerate(windows, 1):
        print(f"[{index}/{len(windows)}] Evaluating {window['id']}...", flush=True)
        results.append(await evaluate_window(window, args, annotations))
        validity = "valid" if results[-1]["valid_run"] else "INVALID"
        wer = f"WER {results[-1]['score']['wer']:.1%}" if results[-1]["reference_text"] else "no transcript"
        print(f"  {wer}, RTF {results[-1]['real_time_factor']:.2f}, {validity}", flush=True)
    if args.mode == "adaptive":
        await shared_cohere().release_session(RUN_LEASE)
    output = Path(args.output) if args.output else DEFAULT_RESULTS / f"{args.split}-{args.mode}-{args.pace}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    # --wav recordings have no human transcript and cannot be scored.
    valid_results = [row for row in results if row["valid_run"] and row["reference_text"]]
    total_reference = " ".join(row["reference_text"] for row in valid_results)
    total_hypothesis = " ".join(row["hypothesis_text"] for row in valid_results)
    report = {
        "suite_id": manifest["suite_id"],
        "split": args.split,
        "mode": args.mode,
        "verify_all": args.verify_all,
        "pace": args.pace,
        "boundary_ground_truth_available": bool(annotations),
        "aggregate_score": (
            asdict(score_transcript(total_reference, total_hypothesis))
            if valid_results
            else None
        ),
        "valid_runs": len(valid_results),
        "invalid_runs": len(results) - len(valid_results),
        "audio_minutes": sum(row["audio_seconds"] for row in results) / 60,
        "speech_minutes": sum(row["speech_seconds"] for row in results) / 60,
        "scores_comparable": bool(
            args.max_audio_seconds is None and len(valid_results) == len(results)
        ),
        "results": results,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_html(results, output.with_suffix(".html"))
    if report["aggregate_score"] is not None:
        print(f"Aggregate WER: {report['aggregate_score']['wer']:.1%}")
    else:
        print("Aggregate WER: unavailable (no valid run with a human transcript)")
    print(f"Report: {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the production live pipeline on SAT sermons")
    parser.add_argument("--split", choices=("dev", "test", "extra", "all"), default="dev")
    parser.add_argument(
        "--suite",
        choices=("sat", "mecca"),
        default="sat",
        help="sat: SAT sermon windows (by --split); mecca: complete natural-audio Mecca khutbahs",
    )
    parser.add_argument("--mode", choices=("nemotron", "adaptive"), default="nemotron")
    parser.add_argument("--pace", choices=("accelerated", "realtime"), default="accelerated")
    parser.add_argument(
        "--speed",
        type=float,
        default=4.0,
        help="Audio speed-up in accelerated mode (default: 4x)",
    )
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--timeline", help="Write the raw event timeline JSON here")
    parser.add_argument("--caption-delivery", choices=("early", "verified"))
    parser.add_argument("--wav", help="Evaluate any 16 kHz mono WAV (latency only, no WER)")
    parser.add_argument(
        "--translation",
        choices=("none", "agreement", "local", "deepl"),
        default="none",
        help="none: no translation; agreement: no caption translation, but the engine-"
             "disagreement check uses DeepL as in production; local/deepl: translate "
             "every caption (EN+DE) to measure end-to-end latency",
    )
    parser.add_argument(
        "--review-policy",
        choices=("fast_safe_auto", "review_all"),
        default="fast_safe_auto",
    )
    parser.add_argument("--references", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Run Cohere on every unit to collect paired selector calibration data",
    )
    parser.add_argument("--output")
    parser.add_argument(
        "--max-audio-seconds",
        type=float,
        help="Diagnostic truncation; transcript scores are not comparable when set",
    )
    args = parser.parse_args()
    if args.verify_all:
        os.environ["ASR_VERIFY_ALL"] = "1"
    if args.speed < 1 or args.speed > 8:
        parser.error("--speed must be between 1 and 8")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
