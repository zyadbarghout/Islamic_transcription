#!/usr/bin/env python3
"""Attribute caption translation errors to ASR or to translation.

Reads a sermon-evaluation report (``run_sermon_evaluation.py`` output), aligns
every captioned segment to the human reference Arabic for the same words, and
translates both versions with the production local translator. A strong
cloud translation of the *reference* Arabic is the comparison target:

* ``mt_only``    local MT of the human Arabic       -> translation's own gap
* ``end_to_end`` local MT of the ASR Arabic         -> what the audience reads
* ``asr_loss``   ``mt_only - end_to_end``            -> damage caused by ASR

chrF++ against a machine reference is a relative signal, not an absolute
quality score; use it to compare runs and to decide where to invest. The
worst units are written to a Markdown file for human review.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from sacrebleu.metrics import CHRF  # noqa: E402

from app.live_models import LiveSessionCreate  # noqa: E402
from app.live_providers import TranslationProviderSet  # noqa: E402
from app.live_store import LiveStore  # noqa: E402
from app.services import normalize_arabic  # noqa: E402

LOCALES = ("en", "de")


def align_segments(reference_text: str, segments: list[str]) -> list[tuple[str, str]]:
    """Return (reference_arabic, asr_arabic) for each captioned segment."""

    ref_words = reference_text.split()
    hyp_words = [word for segment in segments for word in segment.split()]
    ref_norm = [normalize_arabic(word) for word in ref_words]
    hyp_norm = [normalize_arabic(word) for word in hyp_words]
    # hyp index -> reference index at the same position (inclusive start).
    hyp_to_ref = [0] * (len(hyp_words) + 1)
    matcher = SequenceMatcher(None, ref_norm, hyp_norm, autojunk=False)
    for _tag, r1, r2, h1, h2 in matcher.get_opcodes():
        span = max(1, h2 - h1)
        for offset in range(h2 - h1):
            hyp_to_ref[h1 + offset] = r1 + round(offset * (r2 - r1) / span)
        hyp_to_ref[h2] = r2
    pairs = []
    cursor = 0
    for segment in segments:
        count = len(segment.split())
        start, end = hyp_to_ref[cursor], hyp_to_ref[cursor + count]
        cursor += count
        # Some corpus transcripts use Arabic presentation forms (U+FExx
        # glyphs). Translators hallucinate on them; ASR emits plain letters.
        pairs.append((unicodedata.normalize("NFKC", " ".join(ref_words[start:end])), segment))
    return pairs


_cache: dict[tuple[str, str], dict] = {}


async def translate(provider: TranslationProviderSet, session, text: str) -> tuple[dict, dict]:
    key = (session.translation_engine, text)
    if key in _cache:
        return _cache[key], {"ms": None, "errors": {}, "cached": True}
    started = time.perf_counter()
    result = await provider.translate_many(text, session)
    elapsed = int((time.perf_counter() - started) * 1000)
    if not result.errors:
        _cache[key] = result.translations
    return result.translations, {"ms": elapsed, "errors": result.errors}


async def main_async(args) -> int:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    store = LiveStore(Path(tempfile.mkdtemp()) / "attribution.sqlite3")
    local = store.create_session(
        LiveSessionCreate(
            title="attribution", speaker="eval", translation_engine="local",
            target_locales=list(LOCALES),
        ),
        selected_asr="evaluation", selected_translation="local",
    )
    cloud = store.create_session(
        LiveSessionCreate(
            title="attribution-ref", speaker="eval",
            translation_engine=args.reference_engine, mode="cloud_allowed",
            target_locales=list(LOCALES),
        ),
        selected_asr="evaluation", selected_translation=args.reference_engine,
    )
    provider = TranslationProviderSet()
    output = Path(args.output or Path(args.report).with_suffix(".attribution.json"))
    if output.exists() and not args.fresh:
        # Re-running is cheap: reuse every translation already produced.
        for unit in json.loads(output.read_text(encoding="utf-8")).get("units", []):
            for engine, text_key, mt_key in (
                (args.reference_engine, "reference_ar", "reference_mt"),
                ("local", "reference_ar", "local_mt_of_reference"),
                ("local", "asr_ar", "local_mt_of_asr"),
            ):
                if unit.get(mt_key) and len(unit[mt_key]) == len(LOCALES):
                    _cache[(engine, unit[text_key])] = unit[mt_key]

    units = []
    for item in report["results"]:
        if args.ids and item["id"] not in args.ids:
            continue
        segments = [s["text"] for s in item.get("segments", []) if s.get("text", "").strip()]
        for ref_ar, asr_ar in align_segments(item["reference_text"], segments):
            if len(ref_ar.split()) >= 3 and len(asr_ar.split()) >= 3:
                units.append({"sermon": item["id"], "reference_ar": ref_ar, "asr_ar": asr_ar})
    if args.max_units:
        # Spread the sample across sermons instead of taking the first few.
        step = max(1, len(units) // args.max_units)
        units = units[::step][: args.max_units]
    print(f"{len(units)} units from {len({u['sermon'] for u in units})} sermons", flush=True)

    for index, unit in enumerate(units, 1):
        unit["reference_mt"], _ = await translate(provider, cloud, unit["reference_ar"])
        unit["local_mt_of_reference"], timing_ref = await translate(provider, local, unit["reference_ar"])
        unit["local_mt_of_asr"], timing_asr = await translate(provider, local, unit["asr_ar"])
        unit["local_ms"] = timing_asr["ms"] if timing_asr["ms"] is not None else unit.get("local_ms")
        unit["errors"] = {**timing_ref["errors"], **timing_asr["errors"]}
        if index % 10 == 0:
            print(f"  {index}/{len(units)}", flush=True)

    # Save the expensive translations before scoring so a scoring problem
    # never costs a re-run.
    output.write_text(json.dumps({"units": units}, ensure_ascii=False, indent=2), encoding="utf-8")

    chrf = CHRF(word_order=2)
    summary: dict[str, dict] = {}
    for locale in LOCALES:
        scored = [
            u for u in units
            if u["reference_mt"].get(locale)
            and u["local_mt_of_reference"].get(locale)
            and u["local_mt_of_asr"].get(locale)
        ]
        if not scored:
            summary[locale] = {"units": 0}
            continue
        refs = [[u["reference_mt"][locale] for u in scored]]
        mt_only = chrf.corpus_score([u["local_mt_of_reference"][locale] for u in scored], refs).score
        end_to_end = chrf.corpus_score([u["local_mt_of_asr"][locale] for u in scored], refs).score
        for u in scored:
            u.setdefault("unit_scores", {})[locale] = {
                "mt_only": chrf.sentence_score(u["local_mt_of_reference"][locale], [u["reference_mt"][locale]]).score,
                "end_to_end": chrf.sentence_score(u["local_mt_of_asr"][locale], [u["reference_mt"][locale]]).score,
            }
        summary[locale] = {
            "units": len(scored),
            "mt_only_chrf": round(mt_only, 1),
            "end_to_end_chrf": round(end_to_end, 1),
            "asr_loss_chrf": round(mt_only - end_to_end, 1),
        }
    latencies = sorted(u["local_ms"] for u in units if u.get("local_ms") is not None)
    summary["local_translation_ms"] = {
        "p50": latencies[len(latencies) // 2] if latencies else None,
        "p90": latencies[int(len(latencies) * 0.9)] if latencies else None,
    }
    summary["asr_wer_of_report"] = report.get("aggregate_score", {}).get("wer")
    summary["unit_failures"] = sum(1 for u in units if u["errors"])

    output.write_text(json.dumps({"summary": summary, "units": units}, ensure_ascii=False, indent=2), encoding="utf-8")
    review = output.with_suffix(".md")
    lines = ["# Worst captions (English)", ""]
    worst = sorted(
        (u for u in units if "en" in u.get("unit_scores", {})),
        key=lambda u: u["unit_scores"]["en"]["end_to_end"],
    )[: args.review_count]
    for u in worst:
        s = u["unit_scores"]["en"]
        cause = "ASR" if s["mt_only"] - s["end_to_end"] >= 15 else "translation"
        lines += [
            f"## {u['sermon']} · likely cause: {cause} (mt_only {s['mt_only']:.0f}, end_to_end {s['end_to_end']:.0f})",
            f"- Reference Arabic: {u['reference_ar']}",
            f"- ASR Arabic: {u['asr_ar']}",
            f"- Reference translation: {u['reference_mt'].get('en', '')}",
            f"- Local MT of reference: {u['local_mt_of_reference'].get('en', '')}",
            f"- Audience saw: {u['local_mt_of_asr'].get('en', '')}",
            "",
        ]
    review.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"report: {output}\nreview: {review}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", help="run_sermon_evaluation.py JSON report")
    parser.add_argument("--reference-engine", default="deepl")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--max-units", type=int, default=80)
    parser.add_argument("--review-count", type=int, default=15)
    parser.add_argument("--output")
    parser.add_argument("--fresh", action="store_true", help="Ignore cached translations")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
