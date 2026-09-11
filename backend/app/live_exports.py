from __future__ import annotations

import html
import io
import json
from bisect import bisect_right
from .caption_outputs import MediaClockAnchor
from zipfile import ZIP_DEFLATED, ZipFile

from .live_models import LiveSegment, LiveSession


def transcript_text(session: LiveSession, segments: list[LiveSegment]) -> str:
    lines = [session.title, session.speaker, ""]
    for segment in segments:
        lines.append(segment.arabic_text)
        for locale in session.target_locales:
            translation = segment.translations.get(locale)
            if translation:
                lines.append(f"[{locale.upper()}] {translation}")
        accepted = [item for item in segment.references if item.accepted]
        for reference in accepted:
            lines.append(f"[{reference.kind.title()}: {reference.reference}]")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def transcript_html(session: LiveSession, segments: list[LiveSegment]) -> str:
    captions = []
    for segment in segments:
        references = " ".join(
            f"<span>{html.escape(item.kind.title())}: "
            f"{html.escape(item.reference)}</span>"
            for item in segment.references
            if item.accepted
        )
        captions.append(
            "<article>"
            f'<p lang="ar" dir="rtl">{html.escape(segment.arabic_text)}</p>'
            + "".join(
                f'<p lang="{locale}"><b>{locale.upper()}</b> '
                f"{html.escape(segment.translations.get(locale, ''))}</p>"
                for locale in session.target_locales
                if segment.translations.get(locale)
            )
            + f"<small>{references}</small>"
            + "</article>"
        )
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(session.title)}</title>
<style>
body{{max-width:850px;margin:3rem auto;padding:0 1rem;font:17px/1.6 system-ui}}
article{{padding:1rem 0;border-bottom:1px solid #ddd}}
[lang=ar]{{font-size:1.35em}} small{{color:#555}} small span{{margin-right:.7rem}}
</style>
<h1>{html.escape(session.title)}</h1>
<p>{html.escape(session.speaker)}</p>
{''.join(captions)}
</html>
"""


def export_zip(session: LiveSession, segments: list[LiveSegment], *, anchors: list[MediaClockAnchor] | None = None) -> bytes:
    output = io.BytesIO()
    manifest = {
        "format": "iltp-live-v2",
        "privacy": "No audio is included or retained by the v2 live pipeline.",
        "session": session.model_dump(mode="json", exclude={"audience_token"}),
        "segments": [item.model_dump(mode="json") for item in segments],
        "media_clock_anchors": [anchor.model_dump(mode="json") for anchor in anchors or []],
        "subtitle_timing": "Session-audio seconds; coarse semantic-caption intervals, not word-level alignment.",
    }
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "README.txt",
            "Bayān live transcript export\nNo audio is present in this package.\n",
        )
        archive.writestr(
            "session.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )
        archive.writestr("transcript.txt", transcript_text(session, segments))
        archive.writestr("transcript.html", transcript_html(session, segments))
        for locale in ["ar", *session.target_locales]:
            archive.writestr(f"captions-{locale}.srt", subtitle_text(segments, locale, "srt"))
            archive.writestr(f"captions-{locale}.vtt", subtitle_text(segments, locale, "vtt"))
    return output.getvalue()


def _media_time(seconds: float, anchors: list[MediaClockAnchor]) -> float:
    ordered = sorted(anchors, key=lambda item: item.session_seconds)
    if not ordered:
        return seconds
    index = max(0, bisect_right([a.session_seconds for a in ordered], seconds) - 1)
    anchor = ordered[index]
    following = ordered[index + 1] if index + 1 < len(ordered) else None
    # Drift interpolation is valid only within one uninterrupted clock epoch.
    # A seek/restart is a discontinuity, never a slope through missing video.
    if following and following.epoch == anchor.epoch and following.session_seconds > anchor.session_seconds:
        ratio = (following.media_seconds - anchor.media_seconds) / (following.session_seconds - anchor.session_seconds)
        if ratio > 0:
            return anchor.media_seconds + (seconds - anchor.session_seconds) * ratio
    return anchor.media_seconds + seconds - anchor.session_seconds


def subtitle_text(segments: list[LiveSegment], locale: str, format: str,
                  *, anchors: list[MediaClockAnchor] | None = None, offset_seconds: float = 0) -> str:
    """Coarse, honest speech intervals; never publication/translation times."""
    def stamp(value: float) -> str:
        milliseconds = max(0, round(value * 1000))
        seconds, ms = divmod(milliseconds, 1000)
        minutes, sec = divmod(seconds, 60)
        hours, minute = divmod(minutes, 60)
        return f"{hours:02}:{minute:02}:{sec:02}{',' if format == 'srt' else '.'}{ms:03}"
    cues = []
    for segment in segments:
        text = segment.arabic_text if locale == "ar" else segment.translations.get(locale, "")
        if not text.strip() or segment.stage == "assembling":
            continue
        ordered_anchors = sorted(anchors or [], key=lambda anchor: anchor.session_seconds)
        for earlier, later in zip(ordered_anchors, ordered_anchors[1:]):
            if (earlier.epoch != later.epoch and segment.start_seconds < later.session_seconds < segment.end_seconds):
                raise ValueError("A caption crosses a video seek or pause. Export using Session audio timing, or split that caption before using recording timing.")
        start = _media_time(segment.start_seconds, anchors or []) + offset_seconds
        end = _media_time(segment.end_seconds, anchors or []) + offset_seconds
        if end <= 0 or end <= start:
            continue
        cues.append((max(0, start), end, text.strip()))
    cues.sort(key=lambda cue: cue[0])
    lines = ["WEBVTT", ""] if format == "vtt" else []
    for index, (start, end, text) in enumerate(cues, 1):
        # Cue markup must not turn spoken text into HTML or VTT directives.
        if format == "vtt":
            text = html.escape(text)
        lines.extend([str(index), f"{stamp(start)} --> {stamp(end)}", text, ""])
    return "\n".join(lines) + "\n"
