import html
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from .schemas import Lecture, Segment


LANGUAGE_NAMES = {
    "ar": "Arabic",
    "de": "German",
    "en": "English",
    "fr": "French",
    "id": "Indonesian",
    "ms": "Malay",
    "tr": "Turkish",
    "ur": "Urdu",
}


def safe_filename(value: str, fallback: str = "lecture") -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._")
    return value[:80] or fallback


def srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def _srt(segments: list[Segment], language: str | None = None) -> str:
    blocks = []
    for index, segment in enumerate(segments, start=1):
        if language is None:
            text = segment.arabic_text
        else:
            translation = next((item for item in segment.translations if item.language == language), None)
            text = translation.text if translation else "[Translation unavailable]"
        blocks.append(
            f"{index}\n{srt_timestamp(segment.start_seconds)} --> {srt_timestamp(segment.end_seconds)}\n{text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _plain_text(lecture: Lecture, segments: list[Segment]) -> str:
    lines = [lecture.title, f"Speaker: {lecture.speaker}", ""]
    for segment in segments:
        lines.extend(
            [
                f"[{srt_timestamp(segment.start_seconds)[:-4]} - {srt_timestamp(segment.end_seconds)[:-4]}] [{segment.status.value}]",
                segment.arabic_text,
            ]
        )
        for translation in segment.translations:
            lines.append(f"{LANGUAGE_NAMES.get(translation.language, translation.language)}: {translation.text}")
        for reference in segment.references:
            if reference.suggestion_accepted or reference.status in {"admin_approved", "auto_applied"}:
                lines.append(
                    f"Reference: {reference.kind.title()} {reference.reference} - {reference.title} "
                    f"({reference.confidence:.0%}, {reference.source_name})"
                )
        lines.append("")
    return "\n".join(lines)


def _html_document(lecture: Lecture, segments: list[Segment]) -> str:
    segment_markup = []
    for segment in segments:
        translations = "".join(
            f'<div class="translation"><strong>{html.escape(LANGUAGE_NAMES.get(item.language, item.language))}</strong>'
            f'<p>{html.escape(item.text)}</p></div>'
            for item in segment.translations
        )
        accepted = [
            item for item in segment.references
            if item.suggestion_accepted or item.status in {"admin_approved", "auto_applied"}
        ]
        references = "".join(
            f'<div class="reference {html.escape(item.kind)}"><strong>{html.escape(item.kind.upper())}: '
            f'{html.escape(item.title)} {html.escape(item.reference)}</strong><span>{item.confidence:.0%} match · '
            f'{html.escape(item.source_name)}</span></div>'
            for item in accepted
        )
        segment_markup.append(
            f'<article><header><time>{html.escape(srt_timestamp(segment.start_seconds)[:-4])} - '
            f'{html.escape(srt_timestamp(segment.end_seconds)[:-4])}</time>'
            f'<span class="status">{html.escape(segment.status.value)}</span></header>{references}'
            f'<p class="arabic" dir="rtl">{html.escape(segment.arabic_text)}</p>{translations}</article>'
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(lecture.title)} transcript</title>
<style>
:root{{--ink:#17201d;--muted:#65706c;--paper:#f4f6f3;--green:#176b52;--gold:#b4862e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,sans-serif}}
main{{width:min(920px,calc(100% - 32px));margin:40px auto 80px}}.masthead{{border-top:6px solid var(--green);padding:24px 0;border-bottom:1px solid #cfd8d3}}
h1{{font-size:clamp(26px,4vw,42px);margin:0}}.meta,time,.status,.reference span{{color:var(--muted);font-size:13px}}
article{{background:#fff;border:1px solid #d8dfdb;border-radius:8px;margin:18px 0;padding:22px}}article header{{display:flex;justify-content:space-between}}
.arabic{{font:26px/1.9 serif;text-align:right;margin:22px 0}}.translation{{border-top:1px solid #e2e7e4;padding-top:14px;margin-top:14px}}
.translation p{{margin:5px 0}}.reference{{border-left:4px solid var(--gold);padding:9px 12px;margin-top:15px;background:#fff8e9}}
.reference.quran{{border-color:var(--green);background:#edf7f1}}.reference span{{display:block;margin-top:3px}}.status{{text-transform:uppercase}}
@media print{{body{{background:#fff}}main{{width:100%;margin:0}}article{{break-inside:avoid}}}}
</style></head><body><main><section class="masthead"><h1>{html.escape(lecture.title)}</h1>
<p class="meta">{html.escape(lecture.speaker)} · {len(segments)} segments · Exported from ILTP</p></section>
{''.join(segment_markup) or '<p>No transcript segments were available when this package was created.</p>'}
</main></body></html>"""


def build_lecture_export(lecture: Lecture, segments: list[Segment], audio_files: list[dict]) -> tuple[Path, str]:
    temporary = NamedTemporaryFile(prefix="iltp-export-", suffix=".zip", delete=False)
    temporary.close()
    output_path = Path(temporary.name)
    prepared_audio = []
    used_names: set[str] = set()
    for index, item in enumerate(audio_files, start=1):
        path = Path(item["path"])
        public = {key: value for key, value in item.items() if key != "path"}
        public["archive_path"] = None
        if path.is_file():
            name = safe_filename(item.get("original_name") or path.name, f"audio-{index}{path.suffix}")
            if name in used_names:
                name = f"{index}-{name}"
            used_names.add(name)
            public["archive_path"] = f"audio/{name}"
        prepared_audio.append((public, path))
    public_audio = [item for item, _ in prepared_audio]
    manifest = {
        "schema_version": 1,
        "lecture": lecture.model_dump(mode="json"),
        "segments": [segment.model_dump(mode="json") for segment in segments],
        "audio": public_audio,
    }
    try:
        with ZipFile(output_path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("README.txt", "Open transcript.html for the reviewable transcript. JSON and SRT files are included for reuse. Original uploaded audio fragments are in audio/.\n")
            archive.writestr("lecture.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            archive.writestr("transcript.html", _html_document(lecture, segments))
            archive.writestr("transcript.txt", _plain_text(lecture, segments))
            archive.writestr("subtitles/transcript_ar.srt", _srt(segments))
            for language in lecture.languages:
                archive.writestr(f"subtitles/translation_{safe_filename(language)}.srt", _srt(segments, language))
            archive.writestr("audio/manifest.json", json.dumps(public_audio, ensure_ascii=False, indent=2))
            for item, path in prepared_audio:
                if item["archive_path"]:
                    archive.write(path, item["archive_path"])
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    return output_path, f"{safe_filename(lecture.title)}-transcript.zip"
