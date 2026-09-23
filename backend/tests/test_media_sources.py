from __future__ import annotations

import asyncio
import socket

import pytest

from app.media_sources import MediaSourceRegistry, _bounded_video_range, _javascript_runtimes, _validate_public_network_url


def test_media_source_rejects_private_and_non_http_urls() -> None:
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        _validate_public_network_url("file:///tmp/sermon.mp4")
    with pytest.raises(ValueError, match="private network"):
        _validate_public_network_url("http://127.0.0.1/private.mp4")


def test_media_source_resolves_one_progressive_stream(monkeypatch) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    registry = MediaSourceRegistry()
    monkeypatch.setattr(
        registry,
        "_extract_sync",
        lambda url: {
            "title": "Friday sermon",
            "duration": 125.5,
            "uploader": "Mosque",
            "webpage_url": url,
            "extractor_key": "Youtube",
            "url": "https://media.example/video.mp4",
            "http_headers": {
                "User-Agent": "Bayan test",
                "Cookie": "must-not-be-forwarded",
            },
        },
    )

    resolved = asyncio.run(
        registry.resolve("https://www.youtube.com/watch?v=test")
    )
    internal = asyncio.run(registry.source(resolved.id))

    assert resolved.title == "Friday sermon"
    assert resolved.duration_seconds == 125.5
    assert resolved.content_url.endswith(f"/{resolved.id}/content")
    assert internal.stream_url == "https://media.example/video.mp4"
    assert internal.http_headers == {"User-Agent": "Bayan test"}


def test_media_source_requires_a_browser_playable_video_stream() -> None:
    with pytest.raises(RuntimeError, match="browser-playable"):
        MediaSourceRegistry._stream_details(
            {
                "requested_formats": [
                    {
                        "url": "https://media.example/audio.webm",
                        "vcodec": "none",
                        "acodec": "opus",
                    }
                ]
            }
        )


def test_video_open_ended_ranges_are_bounded_without_changing_seek_position():
    assert _bounded_video_range("bytes=0-") == "bytes=0-65535"
    assert _bounded_video_range("bytes=53000000-") == "bytes=53000000-53065535"
    assert _bounded_video_range("bytes=10-20") == "bytes=10-20"
    assert _bounded_video_range("bytes=0-9999999") == "bytes=0-65535"
    assert _bounded_video_range("bytes=999-", 1000) == "bytes=999-999"


def test_youtube_extraction_uses_installed_node_and_maps_failures(monkeypatch):
    import yt_dlp
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name: "/opt/homebrew/bin/node" if name == "node" else None)
    assert _javascript_runtimes()["node"]["path"] == "/opt/homebrew/bin/node"
    seen = {}
    class Downloader:
        def __init__(self, options): seen.update(options)
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def extract_info(self, *_args, **_kwargs):
            raise yt_dlp.utils.DownloadError("Requested format is not available")
    monkeypatch.setattr(yt_dlp, "YoutubeDL", Downloader)
    with pytest.raises(RuntimeError, match="combined audio/video"):
        MediaSourceRegistry._extract_sync("https://www.youtube.com/watch?v=example")
    assert "node" in seen["js_runtimes"]
    assert seen["skip_download"] and seen["cachedir"] is False


def test_video_proxy_preserves_range_and_rejects_private_redirect(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4
    import httpx
    from fastapi import HTTPException, Request
    from app.media_sources import ResolvedMediaSource

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            "https://media.example/video.mp4", {}, datetime.now(timezone.utc),
        )
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ])
        seen = []
        redirect = False
        def respond(request):
            seen.append(str(request.url))
            assert request.headers["range"] == "bytes=0-2"
            if redirect:
                return httpx.Response(302, headers={"location": "http://localhost/private"})
            return httpx.Response(206, headers={"content-range": "bytes 0-2/12", "content-type": "video/mp4"}, stream=httpx.ByteStream(b"abc"))
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
        request = Request({"type": "http", "method": "GET", "headers": [(b"range", b"bytes=0-2")]})
        response = await registry.proxy(source_id, request)
        assert response.status_code == 206
        assert response.headers["content-range"] == "bytes 0-2/12"
        assert b"".join([chunk async for chunk in response.body_iterator]) == b"abc"
        redirect = True
        with pytest.raises(HTTPException) as error:
            await registry.proxy(source_id, request)
        assert error.value.status_code == 502
        assert len(seen) == 2  # private redirect was never requested
    asyncio.run(run())


def test_video_proxy_refreshes_expired_signed_stream(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4
    import httpx
    from fastapi import Request
    from app.media_sources import ResolvedMediaSource

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            "https://media.example/expired", {}, datetime.now(timezone.utc),
        )
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ])
        extracts = []
        def extract(_url):
            extracts.append(1)
            return {"url": "https://media.example/refreshed", "http_headers": {}}
        monkeypatch.setattr(registry, "_extract_sync", extract)
        def respond(request):
            if "expired" in str(request.url):
                return httpx.Response(403)
            return httpx.Response(206, headers={"content-range": "bytes 0-2/12"}, stream=httpx.ByteStream(b"abc"))
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
        request = Request({"type": "http", "method": "GET", "headers": [(b"range", b"bytes=0-2")]})
        response = await registry.proxy(source_id, request)
        assert response.status_code == 206
        assert b"".join([chunk async for chunk in response.body_iterator]) == b"abc"
        assert len(extracts) == 1
        assert registry._sources[source_id].stream_url.endswith("/refreshed")
    asyncio.run(run())


def test_video_head_uses_byte_probe_for_signed_streams(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4
    import httpx
    from fastapi import Request
    from app.media_sources import ResolvedMediaSource

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            "https://media.example/video.mp4", {}, datetime.now(timezone.utc),
        )
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ])
        def respond(request):
            assert request.method == "GET"
            assert request.headers["range"] == "bytes=0-0"
            return httpx.Response(206, headers={
                "content-range": "bytes 0-0/1200", "content-type": "video/mp4",
            }, stream=httpx.ByteStream(b"a"))
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
        response = await registry.proxy(source_id, Request({
            "type": "http", "method": "HEAD", "headers": [],
        }))
        assert response.status_code == 200
        assert response.headers["content-length"] == "1200"
        assert "content-range" not in response.headers
        assert b"".join([chunk async for chunk in response.body_iterator]) == b""
    asyncio.run(run())
