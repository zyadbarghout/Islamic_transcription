"""A stand-in for the Qwen3-TTS sidecar contract, for browser tests.

GET /health, POST /v1/voices and POST /v1/speech behave like
scripts/tts_server.py (raw PCM16 mono 24 kHz out); GET /calls lists what was
spoken so a test can check it.
"""

import json
import math
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAMPLE_RATE = 24_000
calls: list[dict] = []


def tone(seconds: float) -> bytes:
    count = int(seconds * SAMPLE_RATE)
    return struct.pack(
        f"<{count}h",
        *(int(6000 * math.sin(2 * math.pi * 220 * index / SAMPLE_RATE)) for index in range(count)),
    )


class Handler(BaseHTTPRequestHandler):
    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"ready": True, "provider": "fake", "model": "fake-tts", "sample_rate": SAMPLE_RATE})
        elif self.path == "/calls":
            self._json(calls)
        else:
            self._json({"detail": "not found"}, 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/v1/voices":
            self._json({"voice_id": "fake"})
            return
        if self.path != "/v1/speech":
            self._json({"detail": "not found"}, 404)
            return
        request = json.loads(body)
        calls.append(request)
        pcm = tone(max(0.3, len(request["text"]) / 14))
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(pcm)))
        self.end_headers()
        for start in range(0, len(pcm), 9600):
            self.wfile.write(pcm[start : start + 9600])

    def log_message(self, *_args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
