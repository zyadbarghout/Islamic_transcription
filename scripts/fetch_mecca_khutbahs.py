#!/usr/bin/env python3
"""Fetch the natural-audio Mecca khutbah suite (benchmarks/mecca-v1).

Audio: the official YouTube channel of the General Authority for the Affairs
of the Two Holy Mosques, converted to 16 kHz mono WAV. Reference: the
published written khutbah on alukah.net, with spoken-text clean-up (section
headings and bracketed Quran citations such as "[البقرة: 201]" removed).

Everything is written to the gitignored benchmarks/data/mecca-v1 folder for
local evaluation only. Existing files are kept unless --force is given.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks" / "mecca-v1" / "manifest.json"
DATA = ROOT / "benchmarks" / "data" / "mecca-v1"


def spoken_text(page: str) -> str:
    start = page.find("الخطبة الأولى")
    if start < 0:
        start = page.find("إن الحمد لله")
    body = page[start:]
    ends = [index for index in (body.find("<style"), body.find("<script"), body.find("/*")) if index > 0]
    body = body[: min(ends) if ends else len(body)]
    body = html.unescape(re.sub(r"<[^>]+>", " ", body))
    body = re.sub(r"\[[^\]]{1,80}\]", " ", body)
    body = body.replace("الخطبة الأولى", " ").replace("الخطبة الثانية", " ")
    return re.sub(r"\s+", " ", body).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    import yt_dlp

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    (DATA / "audio").mkdir(parents=True, exist_ok=True)
    (DATA / "transcripts").mkdir(parents=True, exist_ok=True)
    for window in manifest["windows"]:
        audio = DATA / "audio" / f"{window['id']}.wav"
        transcript = DATA / "transcripts" / f"{window['id']}.txt"
        if args.force or not transcript.exists():
            request = urllib.request.Request(window["text_url"], headers={"User-Agent": "Mozilla/5.0"})
            page = urllib.request.urlopen(request, timeout=30).read().decode("utf-8", "ignore")
            transcript.write_text(spoken_text(page) + "\n", encoding="utf-8")
            time.sleep(2)
        if args.force or not audio.exists():
            options = {
                "quiet": True, "no_warnings": True, "noprogress": True, "format": "bestaudio",
                "outtmpl": str(DATA / "audio" / f"{window['id']}.%(ext)s"),
                "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
                "postprocessor_args": {"extractaudio": ["-ar", "16000", "-ac", "1"]},
            }
            with yt_dlp.YoutubeDL(options) as ydl:
                ydl.download([f"https://www.youtube.com/watch?v={window['youtube_id']}"])
            time.sleep(8)
        words = len(transcript.read_text(encoding="utf-8").split())
        print(f"{window['id']}: {window['imam']} · {window['title']} · {words} words")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
