from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Iterator
from uuid import UUID

from .live_models import (
    LiveEvent,
    LiveReference,
    LiveSegment,
    LiveSession,
    LiveSessionCreate,
    SegmentRevision,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RevisionConflict(RuntimeError):
    pass


class LiveStore:
    """Durable text/event storage. Audio is deliberately absent from this schema."""

    def __init__(self, path: Path | None = None) -> None:
        root = Path(__file__).resolve().parents[2]
        self.path = (
            path
            or Path(os.getenv("LIVE_DB_PATH", root / "data" / "live.sqlite3"))
        ).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._next_event_seq: dict[UUID, int] = {}
        self._init_db()
        self._writer = sqlite3.connect(
            self.path,
            timeout=10,
            check_same_thread=False,
        )
        self._writer.row_factory = sqlite3.Row
        self._writer.execute("PRAGMA foreign_keys = ON")
        self._writer.execute("PRAGMA journal_mode = WAL")
        self._writer.execute("PRAGMA synchronous = NORMAL")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA synchronous = NORMAL")
        try:
            yield db
            db.commit()
        finally:
            db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._writer
            self._writer.commit()
        except Exception:
            self._writer.rollback()
            raise

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = NORMAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS live_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    asr_engine TEXT NOT NULL DEFAULT 'adaptive',
                    source_locale TEXT NOT NULL,
                    target_locale TEXT NOT NULL,
                    target_locales_json TEXT NOT NULL DEFAULT '["en"]',
                    input_profile TEXT NOT NULL,
                    review_policy TEXT NOT NULL,
                    auto_publish_delay_seconds REAL NOT NULL DEFAULT 5,
                    phrase_hints_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    selected_asr TEXT NOT NULL,
                    selected_translation TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    ended_at TEXT
                );
                CREATE TABLE IF NOT EXISTS live_segments (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL,
                    stage TEXT NOT NULL,
                    arabic_text TEXT NOT NULL,
                    translation TEXT,
                    translations_json TEXT NOT NULL DEFAULT '{}',
                    asr_provider TEXT NOT NULL,
                    translation_provider TEXT,
                    translation_providers_json TEXT NOT NULL DEFAULT '{}',
                    translation_errors_json TEXT NOT NULL DEFAULT '{}',
                    translation_drafts_json TEXT NOT NULL DEFAULT '{}',
                    translation_warnings_json TEXT NOT NULL DEFAULT '{}',
                    asr_candidates_json TEXT NOT NULL DEFAULT '[]',
                    asr_uncertainty_reasons_json TEXT NOT NULL DEFAULT '[]',
                    verification_status TEXT NOT NULL DEFAULT 'pending',
                    verification_provider TEXT,
                    boundary_reason TEXT,
                    boundary_confidence REAL,
                    boundary_kind TEXT,
                    confidence REAL,
                    start_seconds REAL NOT NULL,
                    end_seconds REAL NOT NULL,
                    references_json TEXT NOT NULL,
                    review_reasons_json TEXT NOT NULL,
                    published INTEGER NOT NULL,
                    auto_publish_at TEXT,
                    bundle_status TEXT NOT NULL DEFAULT 'preparing',
                    review_deadline_at TEXT,
                    text_runs_json TEXT NOT NULL DEFAULT '[]',
                    translation_runs_json TEXT NOT NULL DEFAULT '{}',
                    stage_timings_json TEXT NOT NULL DEFAULT '{}',
                    endpoint_latency_ms INTEGER,
                    asr_latency_ms INTEGER,
                    translation_latency_ms INTEGER,
                    translation_latencies_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_live_segments_session
                    ON live_segments(session_id, created_at);
                CREATE TABLE IF NOT EXISTS live_segment_revisions (
                    segment_id TEXT NOT NULL REFERENCES live_segments(id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL,
                    arabic_text TEXT NOT NULL,
                    translations_json TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    PRIMARY KEY (segment_id, revision)
                );
                CREATE TABLE IF NOT EXISTS live_events (
                    session_id TEXT NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    type TEXT NOT NULL,
                    segment_id TEXT,
                    revision INTEGER,
                    occurred_at TEXT NOT NULL,
                    audience_visible INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, seq)
                );
                CREATE INDEX IF NOT EXISTS idx_live_events_session_audience
                    ON live_events(session_id, audience_visible, seq);
                CREATE TABLE IF NOT EXISTS live_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )
            session_columns = {
                row["name"]
                for row in db.execute("PRAGMA table_info(live_sessions)").fetchall()
            }
            if "target_locales_json" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions "
                    "ADD COLUMN target_locales_json TEXT NOT NULL DEFAULT '[\"en\"]'"
                )
            if "asr_engine" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions "
                    "ADD COLUMN asr_engine TEXT NOT NULL DEFAULT 'adaptive'"
                )
            if "auto_publish_delay_seconds" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions ADD COLUMN "
                    "auto_publish_delay_seconds REAL NOT NULL DEFAULT 5"
                )
            segment_columns = {
                row["name"]
                for row in db.execute("PRAGMA table_info(live_segments)").fetchall()
            }
            if "translations_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN translations_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "translation_providers_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN translation_providers_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "translation_latencies_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN translation_latencies_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "translation_errors_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN translation_errors_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "translation_drafts_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN translation_drafts_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "translation_warnings_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN translation_warnings_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "asr_candidates_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN asr_candidates_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "asr_uncertainty_reasons_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN asr_uncertainty_reasons_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "verification_status" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN verification_status TEXT "
                    "NOT NULL DEFAULT 'pending'"
                )
            if "verification_provider" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN verification_provider TEXT"
                )
            if "boundary_reason" not in segment_columns:
                db.execute("ALTER TABLE live_segments ADD COLUMN boundary_reason TEXT")
            if "boundary_confidence" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN boundary_confidence REAL"
                )
            if "boundary_kind" not in segment_columns:
                db.execute("ALTER TABLE live_segments ADD COLUMN boundary_kind TEXT")
            if "auto_publish_at" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments "
                    "ADD COLUMN auto_publish_at TEXT"
                )
            if "bundle_status" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN bundle_status TEXT "
                    "NOT NULL DEFAULT 'preparing'"
                )
            if "review_deadline_at" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN review_deadline_at TEXT"
                )
            if "text_runs_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN text_runs_json TEXT "
                    "NOT NULL DEFAULT '[]'"
                )
            if "translation_runs_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN translation_runs_json TEXT "
                    "NOT NULL DEFAULT '{}'"
                )
            if "stage_timings_json" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN stage_timings_json TEXT "
                    "NOT NULL DEFAULT '{}'"
                )
            # v2 used to expose a cloud/local hybrid mode and cloud free-tier
            # counters. Existing text remains valid; only the obsolete execution
            # choice and cloud-only accounting table are removed.
            db.execute(
                "UPDATE live_sessions SET mode = 'local_only' "
                "WHERE mode <> 'local_only'"
            )
            db.execute("DROP TABLE IF EXISTS live_usage")

    def create_session(
        self,
        body: LiveSessionCreate,
        *,
        selected_asr: str,
        selected_translation: str,
    ) -> LiveSession:
        session = LiveSession(
            **body.model_dump(),
            selected_asr=selected_asr,
            selected_translation=selected_translation,
        )
        with self._lock, self._write() as db:
            db.execute(
                """
                INSERT INTO live_sessions (
                    id, title, speaker, mode, asr_engine, source_locale, target_locale, target_locales_json,
                    input_profile, review_policy, auto_publish_delay_seconds,
                    phrase_hints_json, status,
                    selected_asr, selected_translation, created_at, started_at, ended_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session.id),
                    session.title,
                    session.speaker,
                    session.mode,
                    session.asr_engine,
                    session.source_locale,
                    session.target_locale,
                    json.dumps(session.target_locales),
                    session.input_profile,
                    session.review_policy,
                    session.auto_publish_delay_seconds,
                    json.dumps(session.phrase_hints, ensure_ascii=False),
                    session.status,
                    session.selected_asr,
                    session.selected_translation,
                    session.created_at.isoformat(),
                    None,
                    None,
                ),
            )
        self.audit(session.id, "session.created", "moderator", body.model_dump())
        return session

    def session(self, session_id: UUID) -> LiveSession:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM live_sessions WHERE id = ?", (str(session_id),)
            ).fetchone()
        if row is None:
            raise KeyError(session_id)
        return self._session_from_row(row)

    def sessions(self) -> list[LiveSession]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM live_sessions ORDER BY created_at DESC"
            ).fetchall()
        return [self._session_from_row(row) for row in rows]

    def delete_session(self, session_id: UUID) -> None:
        with self._lock, self._write() as db:
            db.execute(
                "DELETE FROM live_audit WHERE session_id = ?",
                (str(session_id),),
            )
            cursor = db.execute(
                "DELETE FROM live_sessions WHERE id = ?",
                (str(session_id),),
            )
            if cursor.rowcount == 0:
                raise KeyError(session_id)

    def set_session_status(self, session_id: UUID, status: str) -> LiveSession:
        now = _utc_now_iso()
        started_at = now if status == "live" else None
        ended_at = now if status == "ended" else None
        with self._lock, self._write() as db:
            current = db.execute(
                "SELECT status, started_at, ended_at FROM live_sessions WHERE id = ?",
                (str(session_id),),
            ).fetchone()
            if current is None:
                raise KeyError(session_id)
            db.execute(
                """
                UPDATE live_sessions
                SET status = ?, started_at = ?, ended_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    started_at or current["started_at"],
                    ended_at or current["ended_at"],
                    str(session_id),
                ),
            )
        self.audit(session_id, f"session.{status}", "moderator", {})
        return self.session(session_id)

    def set_auto_publish_delay(
        self,
        session_id: UUID,
        delay_seconds: float,
    ) -> LiveSession:
        if not 0 <= delay_seconds <= 60:
            raise ValueError("Publication delay must be between 0 and 60 seconds")
        with self._lock, self._write() as db:
            cursor = db.execute(
                "UPDATE live_sessions SET auto_publish_delay_seconds = ? "
                "WHERE id = ?",
                (delay_seconds, str(session_id)),
            )
            if cursor.rowcount == 0:
                raise KeyError(session_id)
        self.audit(
            session_id,
            "session.publication_settings_changed",
            "moderator",
            {"auto_publish_delay_seconds": delay_seconds},
        )
        return self.session(session_id)

    def create_segment(self, segment: LiveSegment) -> LiveSegment:
        with self._lock, self._write() as db:
            db.execute(
                """
                INSERT INTO live_segments (
                    id, session_id, revision, stage, arabic_text, translation, translations_json,
                    asr_provider, translation_provider, translation_providers_json,
                    translation_errors_json, translation_drafts_json,
                    translation_warnings_json, asr_candidates_json,
                    asr_uncertainty_reasons_json, verification_status,
                    verification_provider, boundary_reason, boundary_confidence,
                    boundary_kind, confidence, start_seconds,
                    end_seconds, references_json, review_reasons_json, published,
                    auto_publish_at, bundle_status, review_deadline_at,
                    text_runs_json, translation_runs_json, stage_timings_json,
                    endpoint_latency_ms, asr_latency_ms, translation_latency_ms, translation_latencies_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._segment_values(segment),
            )
            self._save_revision(db, segment)
        return segment

    def segment(self, segment_id: UUID) -> LiveSegment:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM live_segments WHERE id = ?", (str(segment_id),)
            ).fetchone()
        if row is None:
            raise KeyError(segment_id)
        return self._segment_from_row(row)

    def delete_segment(
        self,
        segment_id: UUID,
        *,
        expected_revision: int,
    ) -> LiveSegment:
        with self._lock:
            current = self.segment(segment_id)
            if current.revision != expected_revision:
                raise RevisionConflict(
                    f"Expected revision {expected_revision}, "
                    f"found {current.revision}"
                )
            with self._write() as db:
                db.execute(
                    "DELETE FROM live_events WHERE segment_id = ?",
                    (str(segment_id),),
                )
                cursor = db.execute(
                    "DELETE FROM live_segments WHERE id = ? AND revision = ?",
                    (str(segment_id), expected_revision),
                )
                if cursor.rowcount == 0:
                    raise RevisionConflict(
                        "The caption changed before it could be discarded"
                    )
        return current

    def segments(self, session_id: UUID, *, published_only: bool = False) -> list[LiveSegment]:
        query = "SELECT * FROM live_segments WHERE session_id = ?"
        params: list[Any] = [str(session_id)]
        if published_only:
            query += " AND published = 1"
        # Speech timestamps are authoritative. Semantic completion and model
        # enrichment can create or update rows later than a following acoustic
        # unit, so creation time alone can reorder reviewer tabs/publication.
        query += " ORDER BY start_seconds, created_at, rowid"
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [self._segment_from_row(row) for row in rows]

    def update_segment(
        self,
        segment_id: UUID,
        *,
        expected_revision: int | None = None,
        **changes: Any,
    ) -> LiveSegment:
        allowed = {
            "stage",
            "arabic_text",
            "translation",
            "translations",
            "translation_provider",
            "translation_providers",
            "translation_errors",
            "translation_drafts",
            "translation_warnings",
            "asr_candidates",
            "asr_uncertainty_reasons",
            "verification_status",
            "verification_provider",
            "boundary_reason",
            "boundary_confidence",
            "boundary_kind",
            "asr_provider",
            "confidence",
            "references",
            "review_reasons",
            "published",
            "auto_publish_at",
            "bundle_status",
            "review_deadline_at",
            "text_runs",
            "translation_runs",
            "stage_timings_ms",
            "endpoint_latency_ms",
            "asr_latency_ms",
            "start_seconds",
            "end_seconds",
            "translation_latency_ms",
            "translation_latencies_ms",
        }
        invalid = set(changes) - allowed
        if invalid:
            raise ValueError(f"Unsupported segment fields: {sorted(invalid)}")
        with self._lock:
            current = self.segment(segment_id)
            if expected_revision is not None and current.revision != expected_revision:
                raise RevisionConflict(
                    f"Expected revision {expected_revision}, found {current.revision}"
                )
            payload = current.model_dump()
            payload.update(changes)
            payload["revision"] = current.revision + 1
            payload["updated_at"] = datetime.now(timezone.utc)
            updated = LiveSegment.model_validate(payload)
            with self._write() as db:
                db.execute(
                    """
                    UPDATE live_segments SET
                        revision = ?, stage = ?, arabic_text = ?, translation = ?, translations_json = ?,
                        asr_provider = ?, translation_provider = ?, translation_providers_json = ?,
                        translation_errors_json = ?, translation_drafts_json = ?,
                        translation_warnings_json = ?, asr_candidates_json = ?,
                        asr_uncertainty_reasons_json = ?, verification_status = ?,
                        verification_provider = ?, boundary_reason = ?,
                        boundary_confidence = ?, boundary_kind = ?, confidence = ?,
                        start_seconds = ?, end_seconds = ?, references_json = ?,
                        review_reasons_json = ?, published = ?, auto_publish_at = ?,
                        bundle_status = ?, review_deadline_at = ?,
                        text_runs_json = ?, translation_runs_json = ?,
                        stage_timings_json = ?,
                        endpoint_latency_ms = ?,
                        asr_latency_ms = ?, translation_latency_ms = ?, translation_latencies_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        updated.revision,
                        updated.stage,
                        updated.arabic_text,
                        updated.translation,
                        json.dumps(updated.translations, ensure_ascii=False),
                        updated.asr_provider,
                        updated.translation_provider,
                        json.dumps(updated.translation_providers, ensure_ascii=False),
                        json.dumps(updated.translation_errors, ensure_ascii=False),
                        json.dumps(updated.translation_drafts, ensure_ascii=False),
                        json.dumps(
                            {
                                locale: [
                                    warning.model_dump(mode="json")
                                    for warning in warnings
                                ]
                                for locale, warnings in updated.translation_warnings.items()
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            [
                                item.model_dump(mode="json")
                                for item in updated.asr_candidates
                            ],
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            updated.asr_uncertainty_reasons,
                            ensure_ascii=False,
                        ),
                        updated.verification_status,
                        updated.verification_provider,
                        updated.boundary_reason,
                        updated.boundary_confidence,
                        updated.boundary_kind,
                        updated.confidence,
                        updated.start_seconds,
                        updated.end_seconds,
                        json.dumps(
                            [item.model_dump(mode="json") for item in updated.references],
                            ensure_ascii=False,
                        ),
                        json.dumps(updated.review_reasons, ensure_ascii=False),
                        int(updated.published),
                        (
                            updated.auto_publish_at.isoformat()
                            if updated.auto_publish_at
                            else None
                        ),
                        updated.bundle_status,
                        (
                            updated.review_deadline_at.isoformat()
                            if updated.review_deadline_at
                            else None
                        ),
                        json.dumps(
                            [item.model_dump(mode="json") for item in updated.text_runs],
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                locale: [item.model_dump(mode="json") for item in runs]
                                for locale, runs in updated.translation_runs.items()
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(updated.stage_timings_ms),
                        updated.endpoint_latency_ms,
                        updated.asr_latency_ms,
                        updated.translation_latency_ms,
                        json.dumps(updated.translation_latencies_ms),
                        updated.updated_at.isoformat(),
                        str(segment_id),
                    ),
                )
                if (
                    updated.arabic_text != current.arabic_text
                    or updated.translations != current.translations
                ):
                    self._save_revision(db, updated)
        return updated

    def segment_revisions(self, segment_id: UUID) -> list[SegmentRevision]:
        self.segment(segment_id)
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT segment_id, revision, arabic_text, translations_json,
                       occurred_at
                FROM live_segment_revisions
                WHERE segment_id = ?
                ORDER BY revision DESC
                """,
                (str(segment_id),),
            ).fetchall()
        revisions = [
            SegmentRevision(
                segment_id=UUID(row["segment_id"]),
                revision=row["revision"],
                arabic_text=row["arabic_text"],
                translations=json.loads(row["translations_json"] or "{}"),
                occurred_at=datetime.fromisoformat(row["occurred_at"]),
            )
            for row in rows
        ]
        # Translation progress may create several revisions without changing
        # reviewer-visible text. Keep only meaningful text snapshots.
        meaningful: list[SegmentRevision] = []
        previous: tuple[str, str] | None = None
        for revision in revisions:
            signature = (
                revision.arabic_text,
                json.dumps(revision.translations, ensure_ascii=False, sort_keys=True),
            )
            if signature != previous:
                meaningful.append(revision)
                previous = signature
        return meaningful

    @staticmethod
    def _save_revision(db: sqlite3.Connection, segment: LiveSegment) -> None:
        db.execute(
            """
            INSERT OR REPLACE INTO live_segment_revisions (
                segment_id, revision, arabic_text, translations_json,
                occurred_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(segment.id),
                segment.revision,
                segment.arabic_text,
                json.dumps(segment.translations, ensure_ascii=False),
                segment.updated_at.isoformat(),
            ),
        )

    def append_event(
        self,
        session_id: UUID,
        event_type: str,
        payload: dict[str, Any],
        *,
        segment_id: UUID | None = None,
        revision: int | None = None,
        audience_visible: bool = False,
    ) -> LiveEvent:
        occurred_at = datetime.now(timezone.utc)
        with self._lock, self._write() as db:
            seq = self._next_event_seq.get(session_id, 0)
            if seq <= 0:
                row = db.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq "
                    "FROM live_events WHERE session_id = ?",
                    (str(session_id),),
                ).fetchone()
                seq = int(row["next_seq"])
            self._next_event_seq[session_id] = seq + 1
            event = LiveEvent(
                type=event_type,
                session_id=session_id,
                seq=seq,
                segment_id=segment_id,
                revision=revision,
                occurred_at=occurred_at,
                payload=payload,
            )
            db.execute(
                """
                INSERT INTO live_events (
                    session_id, seq, type, segment_id, revision, occurred_at,
                    audience_visible, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session_id),
                    seq,
                    event_type,
                    str(segment_id) if segment_id else None,
                    revision,
                    occurred_at.isoformat(),
                    int(audience_visible),
                    json.dumps(payload, ensure_ascii=False, default=str),
                ),
            )
            if seq % 100 == 0:
                db.execute(
                    """
                    DELETE FROM live_events
                    WHERE session_id = ? AND seq <= ?
                    """,
                    (str(session_id), seq - 2000),
                )
        return event

    def events_after(
        self, session_id: UUID, after_seq: int, *, audience_only: bool = False
    ) -> list[LiveEvent]:
        query = "SELECT * FROM live_events WHERE session_id = ? AND seq > ?"
        params: list[Any] = [str(session_id), after_seq]
        if audience_only:
            query += " AND audience_visible = 1"
        query += " ORDER BY seq LIMIT 2000"
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [
            LiveEvent(
                type=row["type"],
                session_id=UUID(row["session_id"]),
                seq=row["seq"],
                segment_id=UUID(row["segment_id"]) if row["segment_id"] else None,
                revision=row["revision"],
                occurred_at=datetime.fromisoformat(row["occurred_at"]),
                payload=json.loads(row["payload_json"]),
            )
            for row in rows
        ]

    def metrics(self, session_id: UUID) -> dict[str, Any]:
        """Content-free operational measurements for one live session."""
        with self._connect() as db:
            segment = db.execute(
                """
                SELECT count(*) AS segment_count,
                       sum(published) AS published_count,
                       avg(endpoint_latency_ms) AS endpoint_latency_ms,
                       avg(asr_latency_ms) AS asr_latency_ms,
                       avg(translation_latency_ms) AS translation_latency_ms
                FROM live_segments
                WHERE session_id = ?
                """,
                (str(session_id),),
            ).fetchone()
            event = db.execute(
                """
                SELECT count(*) AS event_count,
                       sum(CASE WHEN type = 'pipeline.degraded' THEN 1 ELSE 0 END)
                         AS degraded_count,
                       sum(CASE WHEN type = 'audio.gap' THEN 1 ELSE 0 END)
                         AS audio_gap_count
                FROM live_events
                WHERE session_id = ?
                """,
                (str(session_id),),
            ).fetchone()
        return {
            "segment_count": int(segment["segment_count"] or 0),
            "published_count": int(segment["published_count"] or 0),
            "average_endpoint_latency_ms": segment["endpoint_latency_ms"],
            "average_asr_latency_ms": segment["asr_latency_ms"],
            "average_translation_latency_ms": segment["translation_latency_ms"],
            "event_count": int(event["event_count"] or 0),
            "degraded_count": int(event["degraded_count"] or 0),
            "audio_gap_count": int(event["audio_gap_count"] or 0),
        }

    def audit(
        self,
        session_id: UUID | None,
        action: str,
        actor: str,
        details: dict[str, Any],
    ) -> None:
        with self._lock, self._write() as db:
            db.execute(
                """
                INSERT INTO live_audit (session_id, action, actor, occurred_at, details_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(session_id) if session_id else None,
                    action,
                    actor,
                    _utc_now_iso(),
                    json.dumps(details, ensure_ascii=False, default=str),
                ),
            )

    @staticmethod
    def _session_from_row(row: sqlite3.Row) -> LiveSession:
        return LiveSession(
            id=UUID(row["id"]),
            title=row["title"],
            speaker=row["speaker"],
            mode=row["mode"],
            asr_engine=row["asr_engine"],
            source_locale=row["source_locale"],
            target_locale=row["target_locale"],
            target_locales=json.loads(row["target_locales_json"] or "[]")
            or [row["target_locale"]],
            input_profile=row["input_profile"],
            review_policy=row["review_policy"],
            auto_publish_delay_seconds=(
                row["auto_publish_delay_seconds"]
                if "auto_publish_delay_seconds" in row.keys()
                else 5
            ),
            phrase_hints=json.loads(row["phrase_hints_json"]),
            status=row["status"],
            selected_asr=row["selected_asr"],
            selected_translation=row["selected_translation"],
            created_at=datetime.fromisoformat(row["created_at"]),
            started_at=datetime.fromisoformat(row["started_at"]) if row["started_at"] else None,
            ended_at=datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None,
        )

    @staticmethod
    def _segment_from_row(row: sqlite3.Row) -> LiveSegment:
        stage = row["stage"]
        persisted_bundle = (
            row["bundle_status"]
            if "bundle_status" in row.keys()
            else None
        )
        bundle_status = persisted_bundle
        if not bundle_status or (
            bundle_status == "preparing"
            and stage in {"auto_pending", "queued", "review_required", "published", "failed"}
        ):
            bundle_status = (
                "published"
                if stage == "published"
                else "failed"
                if stage == "failed"
                else "held"
                if stage == "review_required"
                else "review_window"
                if stage in {"auto_pending", "queued"}
                else "preparing"
            )
        return LiveSegment(
            id=UUID(row["id"]),
            session_id=UUID(row["session_id"]),
            revision=row["revision"],
            stage=stage,
            bundle_status=bundle_status,
            arabic_text=row["arabic_text"],
            translation=row["translation"],
            translations=json.loads(row["translations_json"] or "{}"),
            asr_provider=row["asr_provider"],
            translation_provider=row["translation_provider"],
            translation_providers=json.loads(
                row["translation_providers_json"] or "{}"
            ),
            translation_errors=json.loads(
                row["translation_errors_json"] or "{}"
            ),
            translation_drafts=(
                json.loads(row["translation_drafts_json"] or "{}")
                if "translation_drafts_json" in row.keys()
                else {}
            ),
            translation_warnings=(
                json.loads(row["translation_warnings_json"] or "{}")
                if "translation_warnings_json" in row.keys()
                else {}
            ),
            asr_candidates=json.loads(row["asr_candidates_json"] or "[]"),
            asr_uncertainty_reasons=json.loads(
                row["asr_uncertainty_reasons_json"] or "[]"
            ),
            verification_status=(
                row["verification_status"]
                if "verification_status" in row.keys()
                else "pending"
            ),
            verification_provider=(
                row["verification_provider"]
                if "verification_provider" in row.keys()
                else None
            ),
            boundary_reason=(
                row["boundary_reason"] if "boundary_reason" in row.keys() else None
            ),
            boundary_confidence=(
                row["boundary_confidence"]
                if "boundary_confidence" in row.keys()
                else None
            ),
            boundary_kind=(
                row["boundary_kind"] if "boundary_kind" in row.keys() else None
            ),
            confidence=row["confidence"],
            start_seconds=row["start_seconds"],
            end_seconds=row["end_seconds"],
            references=[
                LiveReference.model_validate(item)
                for item in json.loads(row["references_json"])
            ],
            review_reasons=json.loads(row["review_reasons_json"]),
            published=bool(row["published"]),
            auto_publish_at=(
                datetime.fromisoformat(row["auto_publish_at"])
                if row["auto_publish_at"]
                else None
            ),
            review_deadline_at=(
                datetime.fromisoformat(row["review_deadline_at"])
                if "review_deadline_at" in row.keys()
                and row["review_deadline_at"]
                else None
            ),
            text_runs=(
                json.loads(row["text_runs_json"] or "[]")
                if "text_runs_json" in row.keys()
                else []
            ),
            translation_runs=(
                json.loads(row["translation_runs_json"] or "{}")
                if "translation_runs_json" in row.keys()
                else {}
            ),
            stage_timings_ms=(
                json.loads(row["stage_timings_json"] or "{}")
                if "stage_timings_json" in row.keys()
                else {}
            ),
            endpoint_latency_ms=row["endpoint_latency_ms"],
            asr_latency_ms=row["asr_latency_ms"],
            translation_latency_ms=row["translation_latency_ms"],
            translation_latencies_ms=json.loads(
                row["translation_latencies_json"] or "{}"
            ),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _segment_values(segment: LiveSegment) -> tuple[Any, ...]:
        return (
            str(segment.id),
            str(segment.session_id),
            segment.revision,
            segment.stage,
            segment.arabic_text,
            segment.translation,
            json.dumps(segment.translations, ensure_ascii=False),
            segment.asr_provider,
            segment.translation_provider,
            json.dumps(segment.translation_providers, ensure_ascii=False),
            json.dumps(segment.translation_errors, ensure_ascii=False),
            json.dumps(segment.translation_drafts, ensure_ascii=False),
            json.dumps(
                {
                    locale: [
                        warning.model_dump(mode="json") for warning in warnings
                    ]
                    for locale, warnings in segment.translation_warnings.items()
                },
                ensure_ascii=False,
            ),
            json.dumps(
                [item.model_dump(mode="json") for item in segment.asr_candidates],
                ensure_ascii=False,
            ),
            json.dumps(segment.asr_uncertainty_reasons, ensure_ascii=False),
            segment.verification_status,
            segment.verification_provider,
            segment.boundary_reason,
            segment.boundary_confidence,
            segment.boundary_kind,
            segment.confidence,
            segment.start_seconds,
            segment.end_seconds,
            json.dumps(
                [item.model_dump(mode="json") for item in segment.references],
                ensure_ascii=False,
            ),
            json.dumps(segment.review_reasons, ensure_ascii=False),
            int(segment.published),
            (
                segment.auto_publish_at.isoformat()
                if segment.auto_publish_at
                else None
            ),
            segment.bundle_status,
            (
                segment.review_deadline_at.isoformat()
                if segment.review_deadline_at
                else None
            ),
            json.dumps(
                [item.model_dump(mode="json") for item in segment.text_runs],
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    locale: [item.model_dump(mode="json") for item in runs]
                    for locale, runs in segment.translation_runs.items()
                },
                ensure_ascii=False,
            ),
            json.dumps(segment.stage_timings_ms),
            segment.endpoint_latency_ms,
            segment.asr_latency_ms,
            segment.translation_latency_ms,
            json.dumps(segment.translation_latencies_ms),
            segment.created_at.isoformat(),
            segment.updated_at.isoformat(),
        )
