from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from uuid import UUID

from fastapi import Cookie, Header, HTTPException, Request, WebSocket


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


class LiveAuth:
    cookie_name = "iltp_admin"
    csrf_cookie_name = "iltp_csrf"

    def __init__(self) -> None:
        self.password_hash = os.getenv("ADMIN_PASSWORD_HASH", "").strip()
        self.password = os.getenv("ADMIN_PASSWORD", "")
        self.secret = os.getenv("SESSION_SECRET", "").encode() or secrets.token_bytes(32)
        self.secure_cookie = os.getenv(
            "SECURE_COOKIES", os.getenv("COOKIE_SECURE", "false")
        ).lower() == "true"

    @property
    def enabled(self) -> bool:
        return bool(self.password_hash or self.password)

    def verify_password(self, password: str) -> bool:
        if self.password_hash:
            try:
                from argon2 import PasswordHasher
                from argon2.exceptions import VerifyMismatchError

                try:
                    return PasswordHasher().verify(self.password_hash, password)
                except VerifyMismatchError:
                    return False
            except ImportError:
                return False
        return bool(self.password) and hmac.compare_digest(self.password, password)

    def _sign(self, payload: dict) -> str:
        encoded = _b64encode(json.dumps(payload, separators=(",", ":")).encode())
        signature = _b64encode(hmac.new(self.secret, encoded.encode(), hashlib.sha256).digest())
        return f"{encoded}.{signature}"

    def _verify(self, token: str, expected_kind: str) -> dict | None:
        try:
            encoded, supplied = token.split(".", 1)
            expected = _b64encode(
                hmac.new(self.secret, encoded.encode(), hashlib.sha256).digest()
            )
            if not hmac.compare_digest(supplied, expected):
                return None
            payload = json.loads(_b64decode(encoded))
            if payload.get("kind") != expected_kind or int(payload.get("exp", 0)) < int(time.time()):
                return None
            return payload
        except (ValueError, TypeError, json.JSONDecodeError):
            return None

    def issue_admin(self) -> tuple[str, str]:
        csrf = secrets.token_urlsafe(24)
        token = self._sign(
            {
                "kind": "admin",
                "exp": int(time.time()) + 12 * 60 * 60,
                "csrf": csrf,
            }
        )
        return token, csrf

    def issue_audience(self, session_id: UUID) -> str:
        return self._sign(
            {
                "kind": "audience",
                "session_id": str(session_id),
                "exp": int(time.time()) + 24 * 60 * 60,
            }
        )

    def require_admin(
        self,
        request: Request,
        admin_cookie: str | None = Cookie(default=None, alias=cookie_name),
        csrf_cookie: str | None = Cookie(default=None, alias=csrf_cookie_name),
        csrf_header: str | None = Header(default=None, alias="X-CSRF-Token"),
    ) -> None:
        if not self.enabled:
            return
        payload = self._verify(admin_cookie or "", "admin")
        if payload is None:
            raise HTTPException(401, "Moderator authentication required")
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            if (
                not csrf_cookie
                or not csrf_header
                or not hmac.compare_digest(csrf_cookie, csrf_header)
                or not hmac.compare_digest(str(payload.get("csrf", "")), csrf_header)
            ):
                raise HTTPException(403, "CSRF validation failed")

    def websocket_admin(self, websocket: WebSocket) -> bool:
        if not self.enabled:
            return True
        return self._verify(websocket.cookies.get(self.cookie_name, ""), "admin") is not None

    def audience_allowed(self, token: str | None, session_id: UUID) -> bool:
        payload = self._verify(token or "", "audience")
        return bool(payload and payload.get("session_id") == str(session_id))

    def issue_output(self, session_id: UUID, version: int) -> str:
        return self._sign({"kind": "output", "session_id": str(session_id),
                           "version": version, "exp": int(time.time()) + 24 * 60 * 60})

    def output_allowed(self, token: str | None, session_id: UUID, version: int) -> bool:
        payload = self._verify(token or "", "output")
        return bool(payload and payload.get("session_id") == str(session_id) and payload.get("version") == version)


live_auth = LiveAuth()
