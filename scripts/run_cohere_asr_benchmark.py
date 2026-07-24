#!/usr/bin/env python3
import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from jiwer import cer, wer
from transformers import AutoProcessor, CohereAsrForConditionalGeneration
from transformers.audio_utils import load_audio


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "CohereLabs/cohere-transcribe-arabic-07-2026"
ARABIC_MARKS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
NON_WORD = re.compile(r"[^\w\s\u0600-\u06ff]")


def normalize_arabic(text: str) -> str:
    text = ARABIC_MARKS.sub("", text).replace("ـ", "")
    text = text.translate(
        str.maketrans(
            {
                "أ": "ا",
                "إ": "ا",
                "آ": "ا",
                "ٱ": "ا",
                "ى": "ي",
                "ؤ": "و",
                "ئ": "ي",
                "ة": "ه",
            }
        )
    )
    return " ".join(NON_WORD.sub(" ", text).split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", help="Comma-separated benchmark item IDs")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/cohere-arabic.json"),
    )
    args = parser.parse_args()

    manifest = json.loads(
        (ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8")
    )
    items = manifest["items"]
    if args.ids:
        selected = {value.strip() for value in args.ids.split(",") if value.strip()}
        items = [item for item in items if item["id"] in selected]
    if args.limit:
        items = items[: args.limit]

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    dtype = torch.float16 if device == "mps" else torch.float32
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = CohereAsrForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    rows = []
    for index, item in enumerate(items, start=1):
        audio_path = ROOT / "benchmarks" / item["audio_path"]
        audio = load_audio(str(audio_path), sampling_rate=16000)
        inputs = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            language="ar",
        )
        inputs.to(device, dtype=dtype)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=512)
        latency = time.perf_counter() - started
        hypothesis = processor.decode(output, skip_special_tokens=True)
        if isinstance(hypothesis, list):
            hypothesis = " ".join(hypothesis)
        reference = normalize_arabic(item["transcript_ar"])
        normalized_hypothesis = normalize_arabic(hypothesis)
        row = {
            "id": item["id"],
            "transcript_reference": item["transcript_ar"],
            "transcript_hypothesis": hypothesis,
            "asr_metrics": {
                "wer": wer(reference, normalized_hypothesis),
                "cer": cer(reference, normalized_hypothesis),
            },
            "latency_seconds": latency,
        }
        rows.append(row)
        print(
            f"[{index}/{len(items)}] {item['id']}: "
            f"WER={row['asr_metrics']['wer']:.3f}",
            flush=True,
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_version": manifest["version"],
        "model": MODEL_ID,
        "device": device,
        "summary": {
            "items": len(rows),
            "wer": sum(row["asr_metrics"]["wer"] for row in rows) / len(rows),
            "cer": sum(row["asr_metrics"]["cer"] for row in rows) / len(rows),
            "latency_seconds": sum(row["latency_seconds"] for row in rows) / len(rows),
        },
        "items": rows,
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
