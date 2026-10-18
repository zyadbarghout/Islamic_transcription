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
        lambda url, _format=None: {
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
    assert resolved.audio_url is None and resolved.has_video
    assert internal.main.url == "https://media.example/video.mp4"
    assert internal.main.http_headers == {"User-Agent": "Bayan test"}


def test_media_source_requires_a_browser_playable_audio_stream() -> None:
    with pytest.raises(RuntimeError, match="browser-playable audio"):
        MediaSourceRegistry._stream_details(
            {
                "requested_formats": [
                    {
                        "url": "https://media.example/video.mp4",
                        "vcodec": "avc1",
                        "acodec": "none",
                    }
                ]
            }
        )


def test_media_source_splits_dash_video_and_audio_tracks() -> None:
    main, audio, has_video = MediaSourceRegistry._stream_details(
        {
            "requested_formats": [
                {"url": "https://media.example/v.mp4", "format_id": "136", "vcodec": "avc1",
                 "acodec": "none", "filesize": 900, "http_headers": {"User-Agent": "ua"}},
                {"url": "https://media.example/a.m4a", "format_id": "140", "vcodec": "none",
                 "acodec": "mp4a.40.2", "filesize": 300, "http_headers": {"User-Agent": "ua"}},
            ]
        }
    )
    assert has_video
    assert (main.url, main.format_id, main.total_bytes) == ("https://media.example/v.mp4", "136", 900)
    assert audio is not None and (audio.url, audio.format_id) == ("https://media.example/a.m4a", "140")
    assert audio.http_headers == {"User-Agent": "ua"}
    only_audio, none, has_video = MediaSourceRegistry._stream_details(
        {"requested_formats": [{"url": "https://media.example/a.webm", "vcodec": "none", "acodec": "opus"}]}
    )
    assert only_audio.url.endswith("a.webm") and none is None and not has_video


def test_video_open_ended_ranges_are_bounded_without_changing_seek_position():
    assert _bounded_video_range("bytes=0-") == "bytes=0-1048575"
    assert _bounded_video_range("bytes=10-20") == "bytes=10-20"
    assert _bounded_video_range("bytes=0-9999999") == "bytes=0-1048575"
    assert _bounded_video_range("bytes=999-", 1000) == "bytes=999-999"
    assert _bounded_video_range("bytes=0-", max_bytes=65536) == "bytes=0-65535"
    assert _bounded_video_range("bytes=53000000-", max_bytes=65536) == "bytes=53000000-53065535"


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
    with pytest.raises(RuntimeError, match="browser-playable audio stream"):
        MediaSourceRegistry._extract_sync("https://www.youtube.com/watch?v=example")
    assert "node" in seen["js_runtimes"]
    assert seen["skip_download"] and seen["cachedir"] is False


def test_video_proxy_preserves_range_and_rejects_private_redirect(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4
    import httpx
    from fastapi import HTTPException, Request
    from app.media_sources import MediaTrack, ResolvedMediaSource

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            MediaTrack("https://media.example/video.mp4", {}), datetime.now(timezone.utc),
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
    from app.media_sources import MediaTrack, ResolvedMediaSource

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            MediaTrack("https://media.example/expired", {}), datetime.now(timezone.utc),
        )
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ])
        extracts = []
        def extract(_url, _format=None):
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
        assert registry._sources[source_id].main.url.endswith("/refreshed")
    asyncio.run(run())


def test_video_head_uses_byte_probe_for_signed_streams(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4
    import httpx
    from fastapi import Request
    from app.media_sources import MediaTrack, ResolvedMediaSource

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            MediaTrack("https://media.example/video.mp4", {}), datetime.now(timezone.utc),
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


def test_video_proxy_reuses_client_and_falls_back_to_small_ranges(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4
    import httpx
    from fastapi import Request
    from app.media_sources import MediaTrack, ResolvedMediaSource, SAFE_VIDEO_RANGE_BYTES

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            MediaTrack("https://media.example/video.mp4", {}), datetime.now(timezone.utc),
        )
        lookups = []
        def getaddrinfo(*_a, **_kw):
            lookups.append(1)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        ranges = []
        def respond(request):
            ranges.append(request.headers["range"])
            if request.headers["range"] != "bytes=0-65535" and request.headers["range"] != "bytes=65536-131071":
                return httpx.Response(403)
            return httpx.Response(206, headers={"content-range": f"{request.headers['range'].replace('=', ' ')}/999999"}, stream=httpx.ByteStream(b"abc"))
        clients = []
        original = httpx.AsyncClient
        def make_client(**kw):
            client = original(transport=httpx.MockTransport(respond), **kw)
            clients.append(client)
            return client
        monkeypatch.setattr(httpx, "AsyncClient", make_client)
        for header in (b"bytes=0-", b"bytes=65536-"):
            response = await registry.proxy(source_id, Request({"type": "http", "method": "GET", "headers": [(b"range", header)]}))
            assert response.status_code == 206
            assert b"".join([chunk async for chunk in response.body_iterator]) == b"abc"
        # The 1 MiB range was rejected once; the source then keeps 64 KiB.
        assert ranges == ["bytes=0-1048575", "bytes=0-65535", "bytes=65536-131071"]
        assert registry._sources[source_id].main.range_bytes == SAFE_VIDEO_RANGE_BYTES
        assert len(clients) == 1 and not clients[0].is_closed
        assert len(lookups) == 1
        await registry.aclose()
        assert clients[0].is_closed
    asyncio.run(run())


def test_split_source_proxies_audio_track_and_refresh_pins_formats(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4
    import httpx
    from fastapi import Request
    from app.media_sources import MediaTrack, ResolvedMediaSource

    async def run():
        registry = MediaSourceRegistry()
        source_id = uuid4()
        registry._sources[source_id] = ResolvedMediaSource(
            source_id, "Test", 10, None, "https://video.example/1", "test",
            MediaTrack("https://media.example/v-expired", {}, 900, "136"),
            datetime.now(timezone.utc),
            audio=MediaTrack("https://media.example/a-expired", {}, 300, "140"),
        )
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ])
        selectors = []
        def extract(_url, format_selector=None):
            selectors.append(format_selector)
            return {"requested_formats": [
                {"url": "https://media.example/v-fresh", "format_id": "136", "vcodec": "avc1", "acodec": "none", "filesize": 900},
                {"url": "https://media.example/a-fresh", "format_id": "140", "vcodec": "none", "acodec": "mp4a", "filesize": 300},
            ]}
        monkeypatch.setattr(registry, "_extract_sync", extract)
        requested = []
        def respond(request):
            requested.append(str(request.url))
            if "expired" in str(request.url):
                return httpx.Response(403)
            return httpx.Response(206, headers={"content-range": "bytes 0-2/300"}, stream=httpx.ByteStream(b"aud"))
        original = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
        info = registry._sources[source_id].public()
        assert info.audio_url == f"/api/v2/media-sources/{source_id}/audio"
        response = await registry.proxy(
            source_id,
            Request({"type": "http", "method": "GET", "headers": [(b"range", b"bytes=0-2")]}),
            "audio",
        )
        assert response.status_code == 206
        assert b"".join([chunk async for chunk in response.body_iterator]) == b"aud"
        assert selectors == ["136+140"]
        source = registry._sources[source_id]
        assert source.main.url.endswith("v-fresh") and source.audio.url.endswith("a-fresh")
        assert requested[-1].endswith("a-fresh")
        await registry.aclose()
    asyncio.run(run())
