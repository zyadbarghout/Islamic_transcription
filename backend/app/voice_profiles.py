"""Consented voice samples for spoken translation.

Live audio is erased as it is processed. The one exception is a reference
sample the speaker explicitly agreed to: data/voices/<id>/reference.wav, kept
next to consent.json (who, recorded by whom, when, the statement accepted and
the intended use). No profile exists without that record. Deleting a profile
removes the sample and the speaker embedding the TTS sidecar cached beside it.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import wave
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

VOICE_ID_PATTERN = r"^[0-9a-f]{32}$"
MIN_SAMPLE_SECONDS = 5.0
MAX_SAMPLE_SECONDS = 120.0
MAX_SAMPLE_BYTES = 12 * 1024 * 1024


class VoiceConsent(BaseModel):
    speaker_name: str = Field(min_length=2, max_length=120)
    recorded_by: str = Field(min_length=2, max_length=120)
    recorded_on: date
    consent_text: str = Field(min_length=20, max_length=2000)
    consent_accepted: bool
    intended_use: str = Field(min_length=5, max_length=500)

    @field_validator("speaker_name", "recorded_by", "consent_text", "intended_use")
    @classmethod
    def strip_text(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 2:
            raise ValueError("This field is required")
        return cleaned

    @field_validator("consent_accepted")
    @classmethod
    def require_acceptance(cls, value: bool) -> bool:
        if not value:
            raise ValueError("The speaker must accept the consent statement")
        return value


class VoiceProfile(BaseModel):
    id: str = Field(pattern=VOICE_ID_PATTERN)
    created_at: datetime
    duration_seconds: float
    consent: VoiceConsent


def validate_reference_wav(data: bytes) -> float:
    """Return the duration of a usable PCM16 WAV sample or raise ValueError."""
    if len(data) > MAX_SAMPLE_BYTES:
        raise ValueError("The voice sample is too large; record 20–30 seconds")
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            channels = source.getnchannels()
            width = source.getsampwidth()
            rate = source.getframerate()
            frames = source.getnframes()
    except (wave.Error, EOFError) as exc:
        raise ValueError("The voice sample must be a WAV file") from exc
    if width != 2 or channels not in {1, 2} or not 8_000 <= rate <= 48_000:
        raise ValueError("The voice sample must be 16-bit PCM WAV, mono or stereo")
    duration = frames / rate
    if duration < MIN_SAMPLE_SECONDS:
        raise ValueError(f"The voice sample is {duration:.0f} s; record 20–30 seconds")
    if duration > MAX_SAMPLE_SECONDS:
        raise ValueError("The voice sample is longer than two minutes; record 20–30 seconds")
    return round(duration, 1)


class VoiceProfileStore:
    def __init__(self, root: Path | None = None) -> None:
        default = Path(__file__).resolve().parents[2] / "data" / "voices"
        self.root = root or Path(os.getenv("VOICE_PROFILES_DIR", default))

    def _dir(self, voice_id: str) -> Path:
        if not re.fullmatch(VOICE_ID_PATTERN, voice_id):
            raise KeyError(voice_id)
        return self.root / voice_id

    def create(self, consent: VoiceConsent, wav: bytes) -> VoiceProfile:
        duration = validate_reference_wav(wav)
        profile = VoiceProfile(
            id=uuid4().hex,
            created_at=datetime.now(timezone.utc),
            duration_seconds=duration,
            consent=consent,
        )
        directory = self._dir(profile.id)
        directory.mkdir(parents=True)
        (directory / "reference.wav").write_bytes(wav)
        # consent.json is written last: a profile without it does not exist.
        (directory / "consent.json").write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        return profile

    def get(self, voice_id: str) -> VoiceProfile:
        try:
            raw = (self._dir(voice_id) / "consent.json").read_text(encoding="utf-8")
            return VoiceProfile.model_validate(json.loads(raw))
        except (OSError, ValueError) as exc:
            raise KeyError(voice_id) from exc

    def reference_wav(self, voice_id: str) -> bytes:
        self.get(voice_id)
        return (self._dir(voice_id) / "reference.wav").read_bytes()

    def list(self) -> list[VoiceProfile]:
        if not self.root.exists():
            return []
        profiles = []
        for directory in self.root.iterdir():
            try:
                profiles.append(self.get(directory.name))
            except KeyError:
                continue
        return sorted(profiles, key=lambda profile: profile.created_at, reverse=True)

    def delete(self, voice_id: str) -> None:
        directory = self._dir(voice_id)
        if not directory.exists():
            raise KeyError(voice_id)
        shutil.rmtree(directory)


voice_profiles = VoiceProfileStore()
