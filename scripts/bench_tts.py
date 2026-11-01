#!/usr/bin/env python3
"""Phase 0 of spoken translation: can this machine speak both languages live?

Synthesizes typical khutbah captions in English and German, one after another
as the live scheduler would, and reports per language:
- time to first audio (what a listener waits after a caption is published),
- real-time factor (synthesis seconds per audio second; below 0.5 means both
  languages keep up, since each caption is spoken in two languages),
- peak memory of this process.
Writes the audio to --out for a listening check.

    models/tts-runtime/bin/python scripts/bench_tts.py --out /tmp/tts-bench [--voice ref.wav]
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.tts_runtime import load_tts  # noqa: E402

CAPTIONS = {
    "en": [
        "Praise be to Allah, Lord of the worlds, and may peace and blessings be upon Muhammad.",
        "O servants of Allah, fear Allah as He should be feared, and hold fast to Islam.",
        "The Prophet, peace be upon him, said: none of you truly believes until he loves for his brother what he loves for himself.",
        "Allah the Exalted says in the Quran: indeed, with hardship comes ease.",
        "So make use of your health before your sickness, and your free time before you become busy.",
        "O Allah, forgive us, have mercy on us, and grant us good in this world and the Hereafter.",
    ],
    "de": [
        "Alles Lob gebührt Allah, dem Herrn der Welten, und Frieden und Segen seien auf Muhammad.",
        "O Diener Allahs, fürchtet Allah, wie Er gefürchtet werden soll, und haltet fest am Islam.",
        "Der Prophet, Frieden sei auf ihm, sagte: Keiner von euch glaubt wirklich, bis er seinem Bruder wünscht, was er sich selbst wünscht.",
        "Allah, der Erhabene, sagt im Koran: Wahrlich, mit der Erschwernis kommt die Erleichterung.",
        "Nutzt also eure Gesundheit vor eurer Krankheit und eure freie Zeit, bevor ihr beschäftigt seid.",
        "O Allah, vergib uns, erbarme Dich unser und gewähre uns Gutes im Diesseits und im Jenseits.",
    ],
}


def peak_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**3 if sys.platform == "darwin" else peak / 1024**2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="Defaults to the installed default (scripts/tts_runtime.py)")
    parser.add_argument("--voice", type=Path, help="A consented reference WAV to clone (optional)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import os

    import soundfile

    from scripts.tts_runtime import default_model

    model = args.model or default_model()
    started = time.perf_counter()
    engine = load_tts(model)
    load_seconds = time.perf_counter() - started
    voice_id = None
    if args.voice:
        engine.register_voice("bench", args.voice)
        voice_id = "bench"
    list(engine.stream("Peace be upon you.", "en", voice_id))  # warm-up

    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {"model": model, "backend": engine.backend, "load_seconds": round(load_seconds, 1),
                    "voice": "cloned" if voice_id else "neutral reference", "languages": {}}
    total_synth = total_audio = 0.0
    for language, captions in CAPTIONS.items():
        if language not in engine.languages:
            report["languages"][language] = "unsupported"
            continue
        firsts, factors = [], []
        for index, text in enumerate(captions):
            begin = time.perf_counter()
            first = None
            pieces = []
            for chunk in engine.stream(text, language, voice_id):
                if first is None:
                    first = time.perf_counter() - begin
                pieces.append(chunk)
            elapsed = time.perf_counter() - begin
            audio = np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)
            seconds = len(audio) / engine.sample_rate
            firsts.append(first or elapsed)
            factors.append(elapsed / seconds if seconds else 0.0)
            total_synth += elapsed
            total_audio += seconds
            soundfile.write(args.out / f"{language}-{index + 1}.wav", audio, engine.sample_rate)
        report["languages"][language] = {
            "first_audio_s_median": round(statistics.median(firsts), 2),
            "first_audio_s_max": round(max(firsts), 2),
            "realtime_factor_median": round(statistics.median(factors), 2),
        }
    report["realtime_factor_overall"] = round(total_synth / total_audio, 2) if total_audio else None
    report["both_languages_keep_up"] = bool(total_audio and total_synth / total_audio < 0.5)
    report["peak_memory_gb"] = round(peak_gb(), 2)
    print(json.dumps(report, indent=2))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
