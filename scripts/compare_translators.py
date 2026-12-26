#!/usr/bin/env python3
"""Compare caption translators on the same real ASR captions.

Takes captions from a sermon-evaluation report and translates each one with
every candidate, the way production does: local Hy-MT models receive the
previous caption and its translation as context plus the Islamic glossary,
and DeepL optionally receives the previous Arabic as `context`.

It writes the raw outputs with latencies, and a blind review sheet: for every
caption the speaker's (human-reference) Arabic followed by the candidate
translations under shuffled letters. Score them for meaning, then reveal
the key with ``--score``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.live_providers import TranslationProviderSet  # noqa: E402
from app.translation.base import TranslationRequest  # noqa: E402
from app.translation.providers import DeepLTranslatorProvider  # noqa: E402
from run_translation_attribution import align_segments  # noqa: E402

LOCALES = ("en", "de")


def local_candidate(url: str, model: str) -> TranslationProviderSet:
    provider = TranslationProviderSet()
    provider.local_url = url
    provider.local_model = model
    return provider


async def run_local(provider: TranslationProviderSet, previous: str, current: str, locale: str, use_context: bool):
    context = None
    if use_context:
        prior = await provider._local_translate(previous, locale, None)
        context = f"Previous Arabic: {previous}\nPrevious {locale} translation: {prior}"
    started = time.perf_counter()
    text = await provider._local_translate(current, locale, context)
    return text, int((time.perf_counter() - started) * 1000)


async def run_deepl(previous: str, current: str, locale: str, use_context: bool):
    deepl = DeepLTranslatorProvider()
    request = TranslationRequest(
        text=current, source_lang="ar", target_lang=locale,
        metadata={"context": previous} if use_context else None,
    )
    started = time.perf_counter()
    text = await asyncio.to_thread(deepl.translate, request)
    return text, int((time.perf_counter() - started) * 1000)


def pick_items(report: dict, count: int, seed: int) -> list[dict]:
    items = []
    for result in report["results"]:
        segments = [s["text"] for s in result["segments"] if s.get("text", "").strip()]
        pairs = align_segments(result["reference_text"], segments)
        for index in range(1, len(segments)):
            reference, asr = pairs[index]
            if len(asr.split()) >= 6 and len(reference.split()) >= 6:
                items.append({
                    "sermon": result["id"],
                    "previous_ar": unicodedata.normalize("NFKC", segments[index - 1]),
                    "asr_ar": unicodedata.normalize("NFKC", asr),
                    "reference_ar": reference,
                })
    random.Random(seed).shuffle(items)
    # Round-robin across sermons so no single speaker dominates the sample.
    by_sermon: dict[str, list[dict]] = {}
    for item in items:
        by_sermon.setdefault(item["sermon"], []).append(item)
    chosen: list[dict] = []
    while len(chosen) < count and any(by_sermon.values()):
        for queue in by_sermon.values():
            if queue and len(chosen) < count:
                chosen.append(queue.pop())
    return chosen


async def main_async(args) -> int:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    output = Path(args.output)
    previous = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    items = previous.get("items") or pick_items(report, args.count, args.seed)
    candidates = {
        "hy18_ctx": ("local", local_candidate(args.hy18_url, "tencent/Hy-MT2-1.8B-GGUF"), True),
        "deepl": ("deepl", None, False),
        "deepl_ctx": ("deepl", None, True),
    }
    if args.hy7_url:
        candidates["hy7_ctx"] = ("local", local_candidate(args.hy7_url, "tencent/Hy-MT2-7B-GGUF"), True)
    done = {name for item in items for name in item.get("outputs", {}).get("en", {})}
    for name, (kind, provider, use_context) in candidates.items():
        if name in done:
            print(f"{name}: reusing earlier outputs", flush=True)
            continue
        print(f"{name}: translating {len(items)} captions", flush=True)
        for item in items:
            for locale in LOCALES:
                try:
                    if kind == "local":
                        text, ms = await run_local(provider, item["previous_ar"], item["asr_ar"], locale, use_context)
                    else:
                        text, ms = await run_deepl(item["previous_ar"], item["asr_ar"], locale, use_context)
                except Exception as exc:  # keep comparing; record the failure
                    text, ms = f"[failed: {type(exc).__name__}]", None
                item.setdefault("outputs", {}).setdefault(locale, {})[name] = text
                item.setdefault("latency_ms", {}).setdefault(name, []).append(ms)

    names_present = sorted({n for item in items for n in item["outputs"]["en"]})
    latency = {}
    for name in names_present:
        values = sorted(v for item in items for v in item["latency_ms"][name] if v is not None)
        latency[name] = {
            "p50": values[len(values) // 2] if values else None,
            "p90": values[int(len(values) * 0.9)] if values else None,
            "failures": sum(1 for item in items for v in item["latency_ms"][name] if v is None),
        }
    rng = random.Random(args.seed + 1)
    sheet = ["# Blind translation review", "", "Score each letter 0-3 for meaning: "
             "0 wrong/opposite, 1 major error, 2 minor error, 3 correct.", ""]
    for number, item in enumerate(items, 1):
        item["blind"] = {}
        sheet += [f"## {number} · {item['sermon']}", f"Speaker said: {item['reference_ar']}", f"ASR heard: {item['asr_ar']}", ""]
        for locale in LOCALES:
            names = list(names_present)
            rng.shuffle(names)
            item["blind"][locale] = {chr(65 + i): name for i, name in enumerate(names)}
            sheet.append(f"**{locale}**")
            for letter, name in item["blind"][locale].items():
                sheet.append(f"- {letter}: {item['outputs'][locale][name]}")
            sheet.append("")
    output.write_text(json.dumps({"latency": latency, "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    output.with_suffix(".review.md").write_text("\n".join(sheet), encoding="utf-8")
    print(json.dumps(latency, indent=2))
    print(f"outputs: {output}\nblind sheet: {output.with_suffix('.review.md')}")
    return 0


def score(args) -> int:
    data = json.loads(Path(args.output).read_text(encoding="utf-8"))
    scores = json.loads(Path(args.score).read_text(encoding="utf-8"))
    totals: dict[str, dict[str, list[int]]] = {}
    for number, item in enumerate(data["items"], 1):
        for locale, letters in scores.get(str(number), {}).items():
            for letter, value in letters.items():
                name = item["blind"][locale][letter]
                totals.setdefault(locale, {}).setdefault(name, []).append(value)
    for locale, by_name in totals.items():
        print(f"[{locale}]")
        for name, values in sorted(by_name.items(), key=lambda kv: -statistics.mean(kv[1])):
            wrong = sum(1 for v in values if v <= 1)
            print(f"  {name:10} mean {statistics.mean(values):.2f}/3  "
                  f"correct {sum(1 for v in values if v == 3)}/{len(values)}  "
                  f"major-or-wrong {wrong}/{len(values)}  latency {data['latency'][name]}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", nargs="?")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hy18-url", default="http://127.0.0.1:8081")
    parser.add_argument("--hy7-url")
    parser.add_argument("--output", default=str(ROOT / "benchmarks/results/sermon-v1/translators.json"))
    parser.add_argument("--score", help="JSON {item: {locale: {letter: 0-3}}} to reveal and aggregate")
    args = parser.parse_args()
    if args.score:
        return score(args)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
