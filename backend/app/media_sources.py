from __future__ import annotations

import asyncio
import ipaddress
import re
import shutil
import socket
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import UUID, uuid4

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, HttpUrl


MEDIA_SOURCE_TTL = timedelta(hours=6)
MAX_MEDIA_SOURCES = 8
# Browsers ask for the next interval after a short 206, so ranges are bounded.
# 1 MiB keeps request overhead well below the bitrate of a progressive stream.
MAX_VIDEO_RANGE_BYTES = 1024 * 1024
# YouTube's signed progressive endpoints sometimes reject otherwise-valid
# range requests above 64 KiB at particular offsets. A source whose upstream
# rejects a larger range falls back to this size for the rest of its life.
SAFE_VIDEO_RANGE_BYTES = 64 * 1024
# Host validation is repeated per request; cache a passing result briefly so
# every range does not wait on getaddrinfo in a worker thread.
VALIDATED_HOST_TTL_SECONDS = 60.0
# Signed YouTube URLs carry an ``expire`` timestamp. Refresh in the background
# this long before expiry so a range request never waits on extraction.
PROACTIVE_REFRESH_SECONDS = 15 * 60
# Prefer one progressive file (audio and video in one element). YouTube now
# often serves only split DASH tracks; then a muted video-only track is shown
# while a separate audio-only track drives capture.
MEDIA_FORMAT = (
    "best[protocol^=http][vcodec!=none][acodec!=none][height<=720]"
    "/best[protocol^=http][vcodec!=none][acodec!=none]"
    "/bv*[protocol^=http][ext=mp4][vcodec^=avc1][height<=720]+ba[protocol^=http][ext=m4a]"
    "/bv*[protocol^=http][height<=720]+ba[protocol^=http]"
    "/ba[protocol^=http]"
)

MediaTrackName = Literal["main", "audio"]


def _bounded_video_range(
    value: str | None,
    total_bytes: int | None = None,
    max_bytes: int = MAX_VIDEO_RANGE_BYTES,
) -> str:
    """Serve progressive video incrementally, including open-ended seeks.

    Some video CDNs reject open-ended or large ranges while accepting small
    ranges. A shorter 206 response lets the browser request the next interval
    normally; the Content-Range still reports the complete media length.
    """
    if not value:
        value = "bytes=0-"
    match = re.fullmatch(r"bytes=(\d+)-(\d*)", value.strip())
    if not match:
        return value
    start = int(match[1])
    end = min(int(match[2]), start + max_bytes - 1) if match[2] else start + max_bytes - 1
    if total_bytes is not None:
        end = min(end, total_bytes - 1)
    return f"bytes={start}-{end}"


def _javascript_runtimes() -> dict[str, dict[str, str]]:
    runtimes = {}
    for name in ("deno", "node"):
        binary = shutil.which(name)
        if not binary:
            binary = next((str(path) for root in ("/opt/homebrew/bin", "/usr/local/bin")
                           if (path := Path(root) / name).is_file()), None)
        if binary:
            runtimes[name] = {"path": binary}
    return runtimes


class MediaSourceRequest(BaseModel):
    url: HttpUrl


class MediaSourceInfo(BaseModel):
    id: UUID
    title: str
    duration_seconds: float | None = Field(default=None, ge=0)
    uploader: str | None = None
    webpage_url: str
    extractor: str | None = None
    content_url: str
    # Set when the provider serves split tracks: ``content_url`` is then a
    # video-only stream and this audio-only stream must drive capture.
    audio_url: str | None = None
    has_video: bool = True


@dataclass(slots=True)
class MediaTrack:
    url: str
    http_headers: dict[str, str]
    total_bytes: int | None = None
    format_id: str | None = None
    range_bytes: int = MAX_VIDEO_RANGE_BYTES


@dataclass(slots=True)
class ResolvedMediaSource:
    id: UUID
    title: str
    duration_seconds: float | None
    uploader: str | None
    webpage_url: str
    extractor: str | None
    main: MediaTrack
    created_at: datetime
    audio: MediaTrack | None = None
    has_video: bool = True
    generation: int = 0
    refresh_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    refresh_task: asyncio.Task | None = field(default=None, repr=False)

    def track(self, name: MediaTrackName) -> MediaTrack:
        if name == "audio":
            if self.audio is None:
                raise KeyError(name)
            return self.audio
        return self.main

    def public(self) -> MediaSourceInfo:
        return MediaSourceInfo(
            id=self.id,
            title=self.title,
            duration_seconds=self.duration_seconds,
            uploader=self.uploader,
            webpage_url=self.webpage_url,
            extractor=self.extractor,
            content_url=f"/api/v2/media-sources/{self.id}/content",
            audio_url=(
                f"/api/v2/media-sources/{self.id}/audio" if self.audio is not None else None
            ),
            has_video=self.has_video,
        )


def _url_expires_at(url: str) -> float | None:
    try:
        values = parse_qs(urlparse(url).query).get("expire")
        return float(values[0]) if values else None
    except (TypeError, ValueError):
        return None


def _public_http_url(raw_url: str) -> tuple[str, int]:
    parsed = urlparse(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only public HTTP or HTTPS video URLs are supported")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".local"):
        raise ValueError("Local and private network video URLs are not allowed")
    return hostname, parsed.port or (443 if parsed.scheme == "https" else 80)


def _validate_public_network_url(raw_url: str) -> None:
    hostname, port = _public_http_url(raw_url)
    try:
        addresses = socket.getaddrinfo(
            hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError("The video host could not be resolved") from exc
    if not addresses:
        raise ValueError("The video host could not be resolved")
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if not ip.is_global:
            raise ValueError("Local and private network video URLs are not allowed")


class MediaSourceRegistry:
    """Transient public-video resolver; media is proxied and never stored."""

    def __init__(self) -> None:
        self._sources: OrderedDict[UUID, ResolvedMediaSource] = OrderedDict()
        self._lock = asyncio.Lock()
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._validated_hosts: dict[tuple[str, int], float] = {}

    def _http_client(self) -> httpx.AsyncClient:
        # One keep-alive client per event loop. A fresh client per range
        # request paid a full TCP+TLS handshake for every interval of video.
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            # A dead upstream must not leave the player waiting forever. The
            # read guard is inactivity-based, not a limit on video duration.
            self._client = httpx.AsyncClient(
                follow_redirects=False,
                timeout=httpx.Timeout(30.0, connect=12.0),
                limits=httpx.Limits(
                    max_connections=32,
                    max_keepalive_connections=8,
                    keepalive_expiry=30.0,
                ),
            )
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    async def _validate_stream_url(self, url: str) -> None:
        key = _public_http_url(url)
        now = time.monotonic()
        if self._validated_hosts.get(key, 0.0) > now:
            return
        await asyncio.to_thread(_validate_public_network_url, url)
        if len(self._validated_hosts) > 256:
            self._validated_hosts.clear()
        self._validated_hosts[key] = now + VALIDATED_HOST_TTL_SECONDS

    @staticmethod
    def _extract_sync(url: str, format_selector: str = MEDIA_FORMAT) -> dict[str, Any]:
        try:
            import yt_dlp
        except ImportError as exc:  # pragma: no cover - packaging guard
            raise RuntimeError(
                "Video URL support is not installed; run uv sync"
            ) from exc

        options: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
            "cachedir": False,
            "socket_timeout": 12,
            "retries": 1,
            "extractor_retries": 1,
            # yt-dlp only enables Deno by default. The native installation
            # already needs Node 22+, including when launchd has a short PATH.
            "js_runtimes": _javascript_runtimes(),
            # HTTP formats can be range-proxied to the browser, which renders
            # video and lets the AudioWorklet capture the exact audio heard.
            "format": format_selector,
        }
        try:
            with yt_dlp.YoutubeDL(options) as downloader:
                info = downloader.extract_info(url, download=False)
        except yt_dlp.utils.DownloadError as exc:
            # Extractor exceptions are not RuntimeError; otherwise the API
            # responds with an opaque 500 instead of an actionable message.
            message = str(exc).lower()
            if "sign in" in message or "bot" in message:
                reason = "YouTube requires sign-in for this video or network. Try another public video."
            elif "requested format" in message:
                reason = "This video has no browser-playable audio stream. Try another video or a direct MP4 URL."
            elif "private" in message or "unavailable" in message or "removed" in message:
                reason = "This video is unavailable or restricted. Try another public video."
            else:
                reason = "The video provider could not resolve this URL. Check the link and try again."
            raise RuntimeError(reason) from exc
        if not isinstance(info, dict):
            raise RuntimeError("The video provider returned no playable media")
        if info.get("_type") in {"playlist", "multi_video"}:
            raise RuntimeError("Paste one video URL rather than a playlist")
        return info

    @staticmethod
    def _stream_details(info: dict[str, Any]) -> tuple[MediaTrack, MediaTrack | None, bool]:
        """Return the main track, an optional separate audio track, and has_video."""

        def headers_for(item: dict[str, Any]) -> dict[str, str]:
            return {
                str(key): str(value)
                for key, value in (item.get("http_headers") or info.get("http_headers") or {}).items()
                if str(key).lower() not in {"cookie", "host", "content-length"}
            }

        def track(item: dict[str, Any]) -> MediaTrack:
            size = item.get("filesize")
            return MediaTrack(
                url=str(item["url"]),
                http_headers=headers_for(item),
                total_bytes=int(size) if size else None,
                format_id=str(item["format_id"]) if item.get("format_id") else None,
            )

        def has(item: dict[str, Any], kind: str) -> bool:
            return item.get(kind) not in {None, "none"}

        if str(info.get("url") or "").strip():
            # One file. An audio-only fallback still plays in a media element.
            return track(info), None, has(info, "vcodec") or info.get("vcodec") is None
        requested = info.get("requested_formats") or info.get("requested_downloads")
        items = [
            item for item in requested if isinstance(item, dict) and item.get("url")
        ] if isinstance(requested, list) else []
        progressive = next(
            (item for item in items if has(item, "vcodec") and has(item, "acodec")), None
        )
        if progressive:
            return track(progressive), None, True
        video = next((item for item in items if has(item, "vcodec")), None)
        audio = next((item for item in items if has(item, "acodec")), None)
        if audio is None:
            raise RuntimeError(
                "This provider did not expose a browser-playable audio stream"
            )
        if video is None:
            return track(audio), None, False
        return track(video), track(audio), True

    async def _extract_tracks(
        self,
        url: str,
        format_selector: str = MEDIA_FORMAT,
    ) -> tuple[dict[str, Any], MediaTrack, MediaTrack | None, bool]:
        try:
            info = await asyncio.wait_for(
                asyncio.to_thread(self._extract_sync, url, format_selector),
                timeout=45,
            )
        except TimeoutError as exc:
            raise RuntimeError("The video provider took too long to respond") from exc
        main, audio, has_video = self._stream_details(info)
        for item in (main, audio):
            if item is not None:
                await asyncio.to_thread(_validate_public_network_url, item.url)
        return info, main, audio, has_video

    async def resolve(self, url: str) -> MediaSourceInfo:
        await asyncio.to_thread(_validate_public_network_url, url)
        info, main, audio, has_video = await self._extract_tracks(url)

        source = ResolvedMediaSource(
            id=uuid4(),
            title=str(info.get("title") or "Video test source").strip(),
            duration_seconds=(
                float(info["duration"]) if info.get("duration") is not None else None
            ),
            uploader=(str(info["uploader"]).strip() if info.get("uploader") else None),
            webpage_url=str(info.get("webpage_url") or url),
            extractor=(str(info["extractor_key"]) if info.get("extractor_key") else None),
            main=main,
            audio=audio,
            has_video=has_video,
            created_at=datetime.now(timezone.utc),
        )
        async with self._lock:
            self._prune_locked()
            self._sources[source.id] = source
            while len(self._sources) > MAX_MEDIA_SOURCES:
                self._sources.popitem(last=False)
        return source.public()

    def _prune_locked(self) -> None:
        cutoff = datetime.now(timezone.utc) - MEDIA_SOURCE_TTL
        for source_id, source in list(self._sources.items()):
            if source.created_at < cutoff:
                self._sources.pop(source_id, None)

    async def source(self, source_id: UUID) -> ResolvedMediaSource:
        async with self._lock:
            self._prune_locked()
            source = self._sources.get(source_id)
            if source is None:
                raise KeyError(source_id)
            self._sources.move_to_end(source_id)
            return source

    async def delete(self, source_id: UUID) -> None:
        async with self._lock:
            self._sources.pop(source_id, None)

    async def _refresh_stream(self, source: ResolvedMediaSource, stale_generation: int) -> None:
        # A source ID is stable for the player, while YouTube's signed stream
        # URLs are not. Share a single refresh across concurrent range requests.
        async with source.refresh_lock:
            if source.generation != stale_generation:
                return
            await asyncio.to_thread(_validate_public_network_url, source.webpage_url)
            # Pin the same formats: the browser already holds byte offsets
            # and a total length for these exact files.
            pinned = "+".join(
                item.format_id
                for item in (source.main, source.audio)
                if item is not None and item.format_id
            )
            try:
                if not pinned:
                    raise RuntimeError("No pinned format")
                _info, main, audio, _has_video = await self._extract_tracks(
                    source.webpage_url, pinned,
                )
            except RuntimeError:
                _info, main, audio, _has_video = await self._extract_tracks(source.webpage_url)
            if (audio is None) != (source.audio is None):
                raise RuntimeError("The video provider changed its stream layout")
            for current, fresh in ((source.main, main), (source.audio, audio)):
                if current is None or fresh is None:
                    continue
                if (
                    current.total_bytes is not None
                    and fresh.total_bytes is not None
                    and current.total_bytes != fresh.total_bytes
                ):
                    raise RuntimeError("The video provider changed the stream file")
                current.url = fresh.url
                current.http_headers = fresh.http_headers
                current.total_bytes = fresh.total_bytes or current.total_bytes
                current.format_id = fresh.format_id or current.format_id
            source.generation += 1
            source.created_at = datetime.now(timezone.utc)

    def _schedule_proactive_refresh(self, source: ResolvedMediaSource) -> None:
        expires = [
            value
            for item in (source.main, source.audio)
            if item is not None and (value := _url_expires_at(item.url)) is not None
        ]
        if not expires or min(expires) - time.time() > PROACTIVE_REFRESH_SECONDS:
            return
        if source.refresh_task is not None and not source.refresh_task.done():
            return

        async def refresh() -> None:
            try:
                await self._refresh_stream(source, source.generation)
            except Exception:
                # The request path still refreshes on an actual 403.
                pass

        source.refresh_task = asyncio.create_task(refresh())

    async def proxy(
        self,
        source_id: UUID,
        request: Request,
        track_name: MediaTrackName = "main",
    ) -> StreamingResponse:
        try:
            source = await self.source(source_id)
            source.track(track_name)
        except KeyError as exc:
            raise HTTPException(404, "Video source expired; load the URL again") from exc

        client = self._http_client()
        self._schedule_proactive_refresh(source)

        async def open_stream() -> httpx.Response:
            track = source.track(track_name)
            headers = dict(track.http_headers)
            for name in ("range", "if-range", "if-none-match", "if-modified-since"):
                if value := request.headers.get(name):
                    headers[name] = value
            # Some signed YouTube endpoints reject HEAD even while byte-range
            # GET works. Probe one byte and return its metadata as HEAD.
            method = "GET" if request.method == "HEAD" else request.method
            if request.method == "HEAD":
                headers["range"] = "bytes=0-0"
            elif request.method == "GET":
                headers["range"] = _bounded_video_range(
                    request.headers.get("range"), track.total_bytes, track.range_bytes,
                )
            url = track.url
            for _ in range(6):
                await self._validate_stream_url(url)
                upstream = await client.send(
                    client.build_request(method, url, headers=headers),
                    stream=True,
                )
                if not upstream.is_redirect:
                    return upstream
                location = upstream.headers.get("location")
                await upstream.aclose()
                if not location:
                    raise ValueError("Missing video redirect target")
                url = str(upstream.url.join(location))
            raise ValueError("Too many video redirects")

        try:
            stale_generation = source.generation
            track = source.track(track_name)
            try:
                upstream = await open_stream()
            except httpx.HTTPError:
                await self._refresh_stream(source, stale_generation)
                upstream = await open_stream()
            else:
                if (
                    request.method == "GET"
                    and upstream.status_code in {400, 403, 416}
                    and track.range_bytes > SAFE_VIDEO_RANGE_BYTES
                    and _bounded_video_range(
                        request.headers.get("range"), track.total_bytes, track.range_bytes,
                    ) != _bounded_video_range(
                        request.headers.get("range"), track.total_bytes, SAFE_VIDEO_RANGE_BYTES,
                    )
                ):
                    # This upstream may reject larger ranges. Keep the
                    # conservative size only if it actually works; an expired
                    # signed URL fails either way and is refreshed below.
                    await upstream.aclose()
                    previous_range_bytes = track.range_bytes
                    track.range_bytes = SAFE_VIDEO_RANGE_BYTES
                    upstream = await open_stream()
                    if upstream.status_code >= 400:
                        track.range_bytes = previous_range_bytes
                if upstream.status_code in {401, 403, 404, 410}:
                    await upstream.aclose()
                    await self._refresh_stream(source, stale_generation)
                    upstream = await open_stream()
            if upstream.status_code >= 400:
                await upstream.aclose()
                raise HTTPException(502, "The remote video stream is unavailable")
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(502, "The remote video stream could not be opened") from exc

        response_headers = {
            name: value
            for name, value in upstream.headers.items()
            if name.lower()
            in {
                "accept-ranges",
                "content-length",
                "content-range",
                "content-type",
                "etag",
                "last-modified",
            }
        }
        response_headers["Cache-Control"] = "no-store"
        status_code = upstream.status_code
        if request.method == "HEAD":
            match = re.fullmatch(
                r"bytes \d+-\d+/(\d+)",
                upstream.headers.get("content-range", ""),
            )
            response_headers.pop("content-range", None)
            if match:
                response_headers["content-length"] = match[1]
            else:
                response_headers.pop("content-length", None)
            status_code = 200

        async def body():
            try:
                if request.method != "HEAD":
                    async for chunk in upstream.aiter_raw():
                        yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(
            body(),
            status_code=status_code,
            headers=response_headers,
            media_type=upstream.headers.get("content-type"),
        )


media_sources = MediaSourceRegistry()
