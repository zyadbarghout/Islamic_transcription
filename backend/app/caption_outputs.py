"""Durable locale-specific caption delivery. No audio or administrator secrets."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Callable, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .live_models import CaptionTextRun, LiveReference, LiveSegment, TargetLocale

if TYPE_CHECKING:
    from .live_broker import LiveEventBroker
    from .live_store import LiveStore


def source_key(text: str) -> str:
    """Ignore typography, not names, hamzas, numbers, or other lexical edits."""
    text = re.sub(r"[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed]", "", text)
    return " ".join(re.findall(r"\w+", text, re.UNICODE))



# The default mode publishes every caption without anyone watching. Phones
# mark one "may contain errors" only on evidence of an error: the two speech
# engines disagree, Cohere's check found content missing, audio was lost, a
# quotation's negation differs from its source, or a translation failed its
# check (a name, number or negation lost). Low confidence alone, or Cohere
# being offline, is not evidence: most such captions are right.
ERROR_EVIDENCE_REASONS = frozenset({
    "asr_engine_disagreement",
    "asr_verification_incomplete",
    "asr_audio_gap",
    "audio_gap",
    "asr_sanitizer_removed_content",
    "negation_differs_from_source",
})


def is_error_evidence(reason: str) -> bool:
    return reason in ERROR_EVIDENCE_REASONS or (
        reason.startswith("translation_") and reason.endswith("_review_required")
    )


def output_status(segment: LiveSegment) -> Literal["reviewed", "verified", "unverified"]:
    if segment.verification_provider == "moderator":
        return "reviewed"
    # The small processor model is wrong more often and nothing checks it.
    if segment.asr_provider.startswith("whisper-cpu:"):
        return "unverified"
    if any(is_error_evidence(reason) for reason in segment.review_reasons):
        return "unverified"
    return "verified"

class CaptionOutput(BaseModel):
    session_id: UUID
    segment_id: UUID
    semantic_sequence: int
    locale: TargetLocale
    revision: int = 1
    processing_generation: int
    source_version: str
    status: Literal["provisional", "verified", "reviewed", "unverified"]
    arabic_text: str
    text: str
    text_runs: list[CaptionTextRun] = Field(default_factory=list)
    translation_runs: list[CaptionTextRun] = Field(default_factory=list)
    references: list[LiveReference] = Field(default_factory=list)
    start_seconds: float
    end_seconds: float
    available_at: datetime
    published_at: datetime | None = None


class MediaClockAnchor(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    session_seconds: float = Field(ge=0, allow_inf_nan=False)
    media_seconds: float = Field(ge=0, allow_inf_nan=False)
    source_id: str = Field(default="recording", min_length=1, max_length=200)
    epoch: str = Field(default="recording", min_length=1, max_length=100)
    kind: Literal["manual", "video"] = "manual"


_PENDING = """published_json IS NULL OR
    json_extract(candidate_json, '$.revision') > json_extract(published_json, '$.revision')"""


def create_output_schema(db) -> None:
    db.executescript(f"""
        CREATE TABLE IF NOT EXISTS caption_sources (
            segment_id TEXT NOT NULL REFERENCES live_segments(id) ON DELETE CASCADE,
            version TEXT NOT NULL,
            processing_generation INTEGER NOT NULL,
            arabic_text TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY(segment_id, version)
        );
        CREATE TABLE IF NOT EXISTS caption_outputs (
            segment_id TEXT NOT NULL REFERENCES live_segments(id) ON DELETE CASCADE,
            session_id TEXT NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
            locale TEXT NOT NULL,
            candidate_json TEXT NOT NULL,
            published_json TEXT,
            not_before TEXT NOT NULL,
            manual INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(segment_id, locale)
        );
        CREATE INDEX IF NOT EXISTS idx_caption_outputs_session ON caption_outputs(session_id);
        CREATE INDEX IF NOT EXISTS idx_caption_pending ON caption_outputs(session_id) WHERE {_PENDING};
        CREATE TABLE IF NOT EXISTS media_clock_anchors (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
            session_seconds REAL NOT NULL,
            media_seconds REAL NOT NULL,
            source_id TEXT NOT NULL,
            epoch TEXT NOT NULL,
            kind TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_media_clock_session ON media_clock_anchors(session_id, session_seconds);
    """)


class CaptionOutputs:
    def __init__(
        self, store: LiveStore, broker: LiveEventBroker,
        countdown_paused: Callable[[UUID], bool] | None = None,
    ) -> None:
        self.store = store
        self.broker = broker
        self.countdown_paused = countdown_paused
        self._timers: dict[UUID, asyncio.Task] = {}

    def published(self, session_id: UUID) -> list[CaptionOutput]:
        with self.store._connect() as db:
            rows = db.execute(
                "SELECT o.published_json FROM caption_outputs o JOIN live_segments s ON s.id=o.segment_id "
                "WHERE o.session_id=? AND o.published_json IS NOT NULL ORDER BY s.semantic_sequence, o.locale",
                (str(session_id),),
            ).fetchall()
            managed = {row[0] for row in db.execute(
                "SELECT DISTINCT segment_id FROM caption_outputs WHERE session_id=?", (str(session_id),)
            )}
        outputs = [CaptionOutput.model_validate_json(row[0]) for row in rows]
        present = {(item.segment_id, item.locale) for item in outputs}
        # Read-only compatibility for sessions published before locale feeds
        # existed. Never fabricate an output for an unpublished caption.
        for position, segment in enumerate(self.store.segments(session_id), 1):
            if not segment.published or str(segment.id) in managed:
                continue
            for locale, text in segment.translations.items():
                if not text or (segment.id, locale) in present:
                    continue
                outputs.append(CaptionOutput(
                    session_id=session_id, segment_id=segment.id,
                    semantic_sequence=segment.semantic_sequence or position,
                    locale=locale, revision=segment.revision,
                    processing_generation=segment.processing_generation,
                    source_version=hashlib.sha256(f"{segment.processing_generation}\0{segment.arabic_text}".encode()).hexdigest()[:24],
                    status=output_status(segment),
                    arabic_text=segment.arabic_text, text=text,
                    text_runs=segment.text_runs,
                    translation_runs=segment.translation_runs.get(locale, []),
                    references=[r for r in segment.references if r.accepted or r.display_verified],
                    start_seconds=segment.start_seconds, end_seconds=segment.end_seconds,
                    available_at=segment.updated_at, published_at=segment.updated_at,
                ))
        return sorted(outputs, key=lambda item: (item.semantic_sequence, item.start_seconds, item.locale))

    def offer(
        self, segment: LiveSegment, locale: TargetLocale, text: str, *,
        status: Literal["provisional", "verified", "reviewed", "unverified"],
        references: list[LiveReference] | None = None,
        translation_runs: list[CaptionTextRun] | None = None,
        manual: bool = False,
    ) -> None:
        if not text.strip():
            return
        now = datetime.now(timezone.utc)
        version = hashlib.sha256(
            f"{segment.processing_generation}\0{segment.arabic_text}".encode()
        ).hexdigest()[:24]
        output = CaptionOutput(
            session_id=segment.session_id, segment_id=segment.id,
            semantic_sequence=segment.semantic_sequence or 0, locale=locale,
            processing_generation=segment.processing_generation, source_version=version,
            status=status, arabic_text=segment.arabic_text, text=text,
            text_runs=segment.text_runs, translation_runs=translation_runs or [CaptionTextRun(text=text)],
            references=[r for r in (references if references is not None else segment.references)
                        if r.accepted or r.display_verified],
            start_seconds=segment.start_seconds, end_seconds=segment.end_seconds,
            available_at=now,
        )
        with self.store._lock, self.store._write() as db:
            current = db.execute("SELECT processing_generation FROM live_segments WHERE id=?", (str(segment.id),)).fetchone()
            if current is None or current[0] != segment.processing_generation:
                return
            session = self.store.session(segment.session_id)
            row = db.execute("SELECT * FROM caption_outputs WHERE segment_id=? AND locale=?", (str(segment.id), locale)).fetchone()
            not_before = (now + timedelta(seconds=session.auto_publish_delay_seconds)).isoformat()
            if row:
                previous = CaptionOutput.model_validate_json(row["candidate_json"])
                # Never let the slower initial decode overwrite verification.
                if previous.processing_generation == output.processing_generation:
                    if previous.status != "provisional" and status == "provisional":
                        return
                    if not manual and (previous.source_version, previous.text, previous.status, previous.references) == (
                        output.source_version, output.text, output.status, output.references
                    ):
                        return
                    output.available_at = previous.available_at
                    not_before = row["not_before"]
                output.revision = previous.revision + 1
                if row["published_json"]:
                    not_before = now.isoformat()  # corrections never restart a countdown
            if manual:
                not_before = now.isoformat()
            db.execute("INSERT OR IGNORE INTO caption_sources VALUES (?, ?, ?, ?, ?)",
                       (str(segment.id), version, segment.processing_generation, segment.arabic_text, now.isoformat()))
            db.execute("""INSERT INTO caption_outputs
                (segment_id,session_id,locale,candidate_json,not_before,manual) VALUES (?,?,?,?,?,?)
                ON CONFLICT(segment_id,locale) DO UPDATE SET candidate_json=excluded.candidate_json,
                not_before=excluded.not_before,manual=excluded.manual""",
                (str(segment.id),str(segment.session_id),locale,output.model_dump_json(),not_before,int(manual)))
        self.flush(segment.session_id)

    @staticmethod
    def _blocked(segment: LiveSegment, locale: str) -> bool:
        reasons = segment.review_reasons
        if any(r in {"moderator_hold", "moderator_editing", "audio_gap", "asr_audio_gap"} for r in reasons):
            return True
        if segment.verification_status == "review_required":
            return True
        return bool(segment.translation_errors.get(locale) or segment.translation_warnings.get(locale))

    def flush(self, session_id: UUID) -> None:
        """Synchronous commit: no model/network await inside the mutation."""
        try:
            session = self.store.session(session_id)
        except KeyError:
            self.close_session(session_id)
            return
        if session.status in {"ending", "ended"}:
            self.close_session(session_id)
            return
        if session.output_paused:
            return
        now = datetime.now(timezone.utc)
        events: list[tuple[str, CaptionOutput]] = []
        next_due: datetime | None = None
        with self.store._lock, self.store._write() as db:
            # Only decode new candidates and corrections. Settled outputs can
            # still matter for ordering when one translation arrived early.
            params = (str(session_id),)
            pending = {
                (row["id"], row["locale"]): row for row in db.execute(
                    f"""SELECT s.*, o.locale, o.candidate_json, o.published_json, o.not_before, o.manual
                        FROM caption_outputs o JOIN live_segments s ON s.id=o.segment_id
                        WHERE o.session_id=? AND ({_PENDING})""", params,
                )
            }
            if not pending:
                self._schedule(session_id, None)
                return
            segments = db.execute(
                "SELECT id, published FROM live_segments WHERE session_id=?" + self.store.SEGMENT_ORDER, params,
            ).fetchall()
            early = {
                (row["segment_id"], row["locale"]) for row in db.execute(
                    """SELECT o.segment_id, o.locale FROM live_segments s
                       JOIN caption_outputs o ON s.id=o.segment_id
                       WHERE s.session_id=? AND s.published=0 AND o.published_json IS NOT NULL""", params,
                )
            }
            # The segment queue skips a caption held for review after a few
            # seconds and publishes the ones behind it. Once a later caption
            # is published, an earlier unpublished one must not hold this
            # language's outputs either: it froze spoken translation (and the
            # overlay) for the rest of a session after one held caption.
            last_published = max(
                (index for index, segment in enumerate(segments) if segment["published"]), default=-1
            )
            for locale in session.target_locales:
                blocked = False
                for index, meta in enumerate(segments):
                    passed = index < last_published
                    key = (meta["id"], locale)
                    row = pending.get(key)
                    if row is None:
                        if not meta["published"] and not passed and key not in early:
                            blocked = True
                        continue
                    segment = self.store._segment_from_row(row)
                    candidate = CaptionOutput.model_validate_json(row["candidate_json"])
                    previous = CaptionOutput.model_validate_json(row["published_json"]) if row["published_json"] else None
                    due = datetime.fromisoformat(row["not_before"])
                    ready = (
                        candidate.processing_generation == segment.processing_generation
                        and (bool(row["manual"]) or (
                            session.review_policy == "fast_safe_auto"
                            and not (self.countdown_paused and self.countdown_paused(segment.id))
                            and not self._blocked(segment, locale)
                        ))
                    )
                    if not ready or (blocked and previous is None):
                        if previous is None and not passed:
                            blocked = True
                        continue
                    if due > now:
                        next_due = min(next_due, due) if next_due else due
                        if previous is None:
                            blocked = True
                        continue
                    candidate.published_at = previous.published_at if previous else now
                    db.execute("UPDATE caption_outputs SET published_json=? WHERE segment_id=? AND locale=?",
                               (candidate.model_dump_json(), str(segment.id), locale))
                    events.append(("caption.updated" if previous else "caption.published", candidate))
        for event_type, output in events:
            self.broker.publish(session_id, event_type, {"output": output.model_dump(mode="json")},
                                segment_id=output.segment_id, revision=output.revision, audience_visible=True)
        self._schedule(session_id, next_due)

    def _schedule(self, session_id: UUID, due: datetime | None) -> None:
        old = self._timers.pop(session_id, None)
        if old is not None and old is not asyncio.current_task():
            old.cancel()
        if due is None:
            return
        async def release() -> None:
            try:
                await asyncio.sleep(max(0, (due - datetime.now(timezone.utc)).total_seconds()))
                self.flush(session_id)
            except asyncio.CancelledError:
                pass
            except Exception:
                self.broker.publish(session_id, "pipeline.degraded", {
                    "component": "output", "reason": "Caption output needs attention; text is retained"
                })
            finally:
                if self._timers.get(session_id) is asyncio.current_task():
                    self._timers.pop(session_id, None)
        self._timers[session_id] = asyncio.create_task(release())

    def resume_countdown(self, segment: LiveSegment, started: datetime) -> None:
        now = datetime.now(timezone.utc)
        with self.store._lock, self.store._write() as db:
            rows = db.execute(
                "SELECT locale, not_before FROM caption_outputs WHERE segment_id=? AND manual=0 AND published_json IS NULL",
                (str(segment.id),),
            ).fetchall()
            for row in rows:
                remaining = datetime.fromisoformat(row["not_before"]) - started
                due = segment.auto_publish_at or now + max(timedelta(seconds=1), remaining)
                db.execute(
                    "UPDATE caption_outputs SET not_before=? WHERE segment_id=? AND locale=?",
                    (due.isoformat(), str(segment.id), row["locale"]),
                )
        self.flush(segment.session_id)

    def reschedule(self, session_id: UUID, seconds: float) -> None:
        due = (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()
        with self.store._lock, self.store._write() as db:
            db.execute("UPDATE caption_outputs SET not_before=? WHERE session_id=? AND published_json IS NULL",
                       (due, str(session_id)))
        self.flush(session_id)

    def close_session(self, session_id: UUID) -> None:
        task = self._timers.pop(session_id, None)
        if task:
            task.cancel()

    def anchors(self, session_id: UUID) -> list[MediaClockAnchor]:
        with self.store._connect() as db:
            rows = db.execute("SELECT id,session_seconds,media_seconds,source_id,epoch,kind FROM media_clock_anchors WHERE session_id=? ORDER BY session_seconds",
                              (str(session_id),)).fetchall()
        return [MediaClockAnchor.model_validate(dict(row)) for row in rows]

    def add_anchor(self, session_id: UUID, anchor: MediaClockAnchor) -> MediaClockAnchor:
        with self.store._lock, self.store._write() as db:
            db.execute("INSERT INTO media_clock_anchors VALUES (?,?,?,?,?,?,?)",
                       (str(anchor.id), str(session_id), anchor.session_seconds, anchor.media_seconds, anchor.source_id, anchor.epoch, anchor.kind))
        return anchor
