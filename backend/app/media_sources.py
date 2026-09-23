from __future__ import annotations

import asyncio
import ipaddress
import re
import shutil
import socket
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from pathlib import Path
from urllib.parse import urlparse
from uuid import UUID, uuid4

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, HttpUrl


MEDIA_SOURCE_TTL = timedelta(hours=6)
MAX_MEDIA_SOURCES = 8
# YouTube's signed progressive endpoints sometimes reject otherwise-valid
# range requests above 64 KiB at particular offsets. Browsers naturally ask
# for the next interval after a 206, so small bounded ranges trade a little
# request overhead for reliable seeking/playback across those endpoints.
MAX_VIDEO_RANGE_BYTES = 64 * 1024


def _bounded_video_range(value: str | None, total_bytes: int | None = None) -> str:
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
    end = min(int(match[2]), start + MAX_VIDEO_RANGE_BYTES - 1) if match[2] else start + MAX_VIDEO_RANGE_BYTES - 1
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


@dataclass(slots=True)
class ResolvedMediaSource:
    id: UUID
    title: str
    duration_seconds: float | None
    uploader: str | None
    webpage_url: str
    extractor: str | None
    stream_url: str
    http_headers: dict[str, str]
    created_at: datetime
    total_bytes: int | None = None
    refresh_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def public(self) -> MediaSourceInfo:
        return MediaSourceInfo(
            id=self.id,
            title=self.title,
            duration_seconds=self.duration_seconds,
            uploader=self.uploader,
            webpage_url=self.webpage_url,
            extractor=self.extractor,
            content_url=f"/api/v2/media-sources/{self.id}/content",
        )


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

    @staticmethod
    def _extract_sync(url: str) -> dict[str, Any]:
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
            # A progressive HTTP format lets the browser render video and lets
            # the AudioWorklet capture the exact audio the operator hears.
            "format": (
                "best[protocol^=http][vcodec!=none][acodec!=none]"
                "/best[vcodec!=none][acodec!=none]"
            ),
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
                reason = "This video has no supported combined audio/video stream. Try another video or a direct MP4 URL."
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
    def _stream_details(info: dict[str, Any]) -> tuple[str, dict[str, str]]:
        stream_url = str(info.get("url") or "").strip()
        if not stream_url:
            requested = info.get("requested_downloads") or info.get("requested_formats")
            if isinstance(requested, list):
                progressive = next(
                    (
                        item
                        for item in requested
                        if isinstance(item, dict)
                        and item.get("url")
                        and item.get("vcodec") not in {None, "none"}
                        and item.get("acodec") not in {None, "none"}
                    ),
                    None,
                )
                if progressive:
                    stream_url = str(progressive["url"])
        if not stream_url:
            raise RuntimeError(
                "This provider did not expose a browser-playable video stream"
            )
        headers = {
            str(key): str(value)
            for key, value in (info.get("http_headers") or {}).items()
            if str(key).lower() not in {"cookie", "host", "content-length"}
        }
        return stream_url, headers

    async def resolve(self, url: str) -> MediaSourceInfo:
        await asyncio.to_thread(_validate_public_network_url, url)
        try:
            info = await asyncio.wait_for(
                asyncio.to_thread(self._extract_sync, url),
                timeout=45,
            )
            stream_url, headers = self._stream_details(info)
            await asyncio.to_thread(_validate_public_network_url, stream_url)
        except TimeoutError as exc:
            raise RuntimeError("The video provider took too long to respond") from exc

        source = ResolvedMediaSource(
            id=uuid4(),
            title=str(info.get("title") or "Video test source").strip(),
            duration_seconds=(
                float(info["duration"]) if info.get("duration") is not None else None
            ),
            uploader=(str(info["uploader"]).strip() if info.get("uploader") else None),
            webpage_url=str(info.get("webpage_url") or url),
            extractor=(str(info["extractor_key"]) if info.get("extractor_key") else None),
            stream_url=stream_url,
            http_headers=headers,
            created_at=datetime.now(timezone.utc),
            total_bytes=int(info["filesize"]) if info.get("filesize") else None,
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

    async def _refresh_stream(self, source: ResolvedMediaSource, stale_url: str) -> None:
        # A source ID is stable for the player, while YouTube's signed stream
        # URL is not. Share a single refresh across concurrent range requests.
        async with source.refresh_lock:
            if source.stream_url != stale_url:
                return
            await asyncio.to_thread(_validate_public_network_url, source.webpage_url)
            info = await asyncio.wait_for(
                asyncio.to_thread(self._extract_sync, source.webpage_url),
                timeout=45,
            )
            stream_url, headers = self._stream_details(info)
            await asyncio.to_thread(_validate_public_network_url, stream_url)
            source.stream_url = stream_url
            source.http_headers = headers
            source.total_bytes = int(info["filesize"]) if info.get("filesize") else None
            source.created_at = datetime.now(timezone.utc)

    async def proxy(self, source_id: UUID, request: Request) -> StreamingResponse:
        try:
            source = await self.source(source_id)
        except KeyError as exc:
            raise HTTPException(404, "Video source expired; load the URL again") from exc

        # A dead upstream must not leave the player waiting forever. The read
        # guard is inactivity-based, not a limit on the video's duration.
        client = httpx.AsyncClient(
            follow_redirects=False, timeout=httpx.Timeout(30.0, connect=12.0),
        )
        async def open_stream() -> httpx.Response:
            headers = dict(source.http_headers)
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
                    request.headers.get("range"), source.total_bytes,
                )
            url = source.stream_url
            for _ in range(6):
                await asyncio.to_thread(_validate_public_network_url, url)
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
            stale_url = source.stream_url
            try:
                upstream = await open_stream()
            except httpx.HTTPError:
                await self._refresh_stream(source, stale_url)
                upstream = await open_stream()
            else:
                if upstream.status_code in {401, 403, 404, 410}:
                    await upstream.aclose()
                    await self._refresh_stream(source, stale_url)
                    upstream = await open_stream()
            if upstream.status_code >= 400:
                await upstream.aclose()
                raise HTTPException(502, "The remote video stream is unavailable")
        except Exception as exc:
            await client.aclose()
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
                await client.aclose()

        return StreamingResponse(
            body(),
            status_code=status_code,
            headers=response_headers,
            media_type=upstream.headers.get("content-type"),
        )


media_sources = MediaSourceRegistry()
