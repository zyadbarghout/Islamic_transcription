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
    LiveDraft,
    LiveEvent,
    LiveReference,
    LiveSegment,
    LiveSession,
    LiveSessionCreate,
    SegmentRevision,
)
from .caption_outputs import create_output_schema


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
                    asr_engine TEXT NOT NULL DEFAULT 'nemotron',
                    translation_engine TEXT NOT NULL DEFAULT 'local',
                    source_locale TEXT NOT NULL,
                    target_locale TEXT NOT NULL,
                    target_locales_json TEXT NOT NULL DEFAULT '["en"]',
                    input_profile TEXT NOT NULL,
                    review_policy TEXT NOT NULL,
                    auto_publish_delay_seconds REAL NOT NULL DEFAULT 5,
                    audio_sample_cursor INTEGER NOT NULL DEFAULT 0,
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
                    semantic_sequence INTEGER,
                    processing_generation INTEGER NOT NULL DEFAULT 1,
                    ready_generation INTEGER,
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
                    source_status TEXT NOT NULL DEFAULT 'provisional',
                    source_ready_at TEXT,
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
                CREATE TABLE IF NOT EXISTS live_drafts (
                    session_id TEXT PRIMARY KEY REFERENCES live_sessions(id) ON DELETE CASCADE,
                    id TEXT NOT NULL UNIQUE,
                    revision INTEGER NOT NULL,
                    token_cursor INTEGER NOT NULL DEFAULT 0,
                    finalized_text TEXT NOT NULL DEFAULT '',
                    active_utterances_json TEXT NOT NULL DEFAULT '{}',
                    active_revisions_json TEXT NOT NULL DEFAULT '{}',
                    stable_tokens_json TEXT NOT NULL DEFAULT '[]',
                    asr_provider TEXT NOT NULL,
                    checkpoint_verification TEXT,
                    checkpoint_count INTEGER NOT NULL DEFAULT 0,
                    checkpoint_verifications_json TEXT NOT NULL DEFAULT '[]',
                    asr_candidates_json TEXT NOT NULL DEFAULT '[]',
                    asr_uncertainty_reasons_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL,
                    start_seconds REAL NOT NULL DEFAULT 0,
                    end_seconds REAL NOT NULL DEFAULT 0,
                    asr_latency_ms INTEGER,
                    stage_timings_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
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
            for name, definition in {
                "caption_delivery": "TEXT NOT NULL DEFAULT 'verified'",
                "output_paused": "INTEGER NOT NULL DEFAULT 0",
                "output_token_version": "INTEGER NOT NULL DEFAULT 0",
                "spoken_locales_json": "TEXT NOT NULL DEFAULT '[]'",
                "speech_voice_id": "TEXT",  # unused since voices are learned live
                "speech_voice": "TEXT NOT NULL DEFAULT 'speaker'",
                "voice_consent": "INTEGER NOT NULL DEFAULT 0",
            }.items():
                if name not in session_columns:
                    db.execute(f"ALTER TABLE live_sessions ADD COLUMN {name} {definition}")
            create_output_schema(db)
            if "target_locales_json" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions "
                    "ADD COLUMN target_locales_json TEXT NOT NULL DEFAULT '[\"en\"]'"
                )
            if "asr_engine" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions "
                    "ADD COLUMN asr_engine TEXT NOT NULL DEFAULT 'nemotron'"
                )
            if "translation_engine" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions "
                    "ADD COLUMN translation_engine TEXT NOT NULL DEFAULT 'local'"
                )
            if "auto_publish_delay_seconds" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions ADD COLUMN "
                    "auto_publish_delay_seconds REAL NOT NULL DEFAULT 5"
                )
            if "audio_sample_cursor" not in session_columns:
                db.execute(
                    "ALTER TABLE live_sessions ADD COLUMN "
                    "audio_sample_cursor INTEGER NOT NULL DEFAULT 0"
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
            if "semantic_sequence" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN semantic_sequence INTEGER"
                )
                db.execute(
                    """
                    WITH ranked AS (
                        SELECT id,
                               ROW_NUMBER() OVER (
                                   PARTITION BY session_id
                                   ORDER BY start_seconds, created_at, rowid
                               ) AS sequence
                        FROM live_segments
                    )
                    UPDATE live_segments
                    SET semantic_sequence = (
                        SELECT sequence FROM ranked WHERE ranked.id = live_segments.id
                    )
                    WHERE semantic_sequence IS NULL
                    """
                )
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_live_segments_semantic_order "
                "ON live_segments(session_id, semantic_sequence) "
                "WHERE semantic_sequence IS NOT NULL"
            )
            draft_columns = {
                row["name"]
                for row in db.execute("PRAGMA table_info(live_drafts)").fetchall()
            }
            if "committed_prefixes_json" not in draft_columns:
                db.execute("ALTER TABLE live_drafts ADD COLUMN committed_prefixes_json TEXT NOT NULL DEFAULT '{}'")
            if "checkpoint_verification" not in draft_columns:
                db.execute("ALTER TABLE live_drafts ADD COLUMN checkpoint_verification TEXT")
            if "checkpoint_count" not in draft_columns:
                db.execute("ALTER TABLE live_drafts ADD COLUMN checkpoint_count INTEGER NOT NULL DEFAULT 0")
            if "checkpoint_verifications_json" not in draft_columns:
                db.execute(
                    "ALTER TABLE live_drafts ADD COLUMN "
                    "checkpoint_verifications_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "id" not in draft_columns:
                db.execute("ALTER TABLE live_drafts ADD COLUMN id TEXT")
                db.execute("UPDATE live_drafts SET id = session_id WHERE id IS NULL")
                db.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_live_drafts_id "
                    "ON live_drafts(id)"
                )
            if "processing_generation" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN "
                    "processing_generation INTEGER NOT NULL DEFAULT 1"
                )
            if "ready_generation" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN ready_generation INTEGER"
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
            if "source_status" not in segment_columns:
                # Existing captions already passed through the old complete
                # enrichment path and must not reappear as provisional after
                # an upgrade. New rows always provide an explicit value.
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN source_status TEXT "
                    "NOT NULL DEFAULT 'ready'"
                )
            if "source_ready_at" not in segment_columns:
                db.execute(
                    "ALTER TABLE live_segments ADD COLUMN source_ready_at TEXT"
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
                "WHERE mode NOT IN ('local_only', 'cloud_allowed')"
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
                    id, title, speaker, mode, asr_engine, translation_engine, source_locale, target_locale, target_locales_json,
                    input_profile, review_policy, auto_publish_delay_seconds, caption_delivery,
                    audio_sample_cursor, phrase_hints_json, status,
                    selected_asr, selected_translation, created_at, started_at, ended_at,
                    spoken_locales_json, speech_voice, voice_consent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session.id),
                    session.title,
                    session.speaker,
                    session.mode,
                    session.asr_engine,
                    session.translation_engine,
                    session.source_locale,
                    session.target_locale,
                    json.dumps(session.target_locales),
                    session.input_profile,
                    session.review_policy,
                    session.auto_publish_delay_seconds,
                    session.caption_delivery,
                    session.audio_sample_cursor,
                    json.dumps(session.phrase_hints, ensure_ascii=False),
                    session.status,
                    session.selected_asr,
                    session.selected_translation,
                    session.created_at.isoformat(),
                    None,
                    None,
                    json.dumps(session.spoken_locales),
                    session.speech_voice,
                    int(session.voice_consent),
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

    def set_output_paused(self, session_id: UUID, paused: bool) -> LiveSession:
        with self._lock, self._write() as db:
            db.execute("UPDATE live_sessions SET output_paused=? WHERE id=?", (int(paused), str(session_id)))
        return self.session(session_id)

    def set_spoken_locales(self, session_id: UUID, locales: list[str]) -> LiveSession:
        with self._lock, self._write() as db:
            row = db.execute("SELECT status FROM live_sessions WHERE id=?", (str(session_id),)).fetchone()
            if row is None:
                raise KeyError(session_id)
            if row["status"] in {"ending", "ended"}:
                raise RevisionConflict("This session is ending or has ended")
            db.execute("UPDATE live_sessions SET spoken_locales_json=? WHERE id=?",
                       (json.dumps(list(dict.fromkeys(locales))), str(session_id)))
        self.audit(session_id, "session.spoken_locales_changed", "moderator", {"spoken_locales": locales})
        return self.session(session_id)

    def revoke_output_tokens(self, session_id: UUID) -> LiveSession:
        with self._lock, self._write() as db:
            db.execute("UPDATE live_sessions SET output_token_version=output_token_version+1 WHERE id=?", (str(session_id),))
        return self.session(session_id)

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
        self._next_event_seq.pop(session_id, None)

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
            status = db.execute(
                "SELECT status FROM live_sessions WHERE id = ?",
                (str(session_id),),
            ).fetchone()
            if status is None:
                raise KeyError(session_id)
            if status["status"] in {"ending", "ended"}:
                raise RevisionConflict("This session is ending or has ended")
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

    def set_audio_sample_cursor(
        self,
        session_id: UUID,
        sample_cursor: int,
    ) -> LiveSession:
        """Advance the content-free session media clock monotonically."""

        with self._lock, self._write() as db:
            cursor = db.execute(
                "UPDATE live_sessions SET audio_sample_cursor = "
                "MAX(audio_sample_cursor, ?) WHERE id = ?",
                (max(0, int(sample_cursor)), str(session_id)),
            )
            if cursor.rowcount == 0:
                raise KeyError(session_id)
        return self.session(session_id)

    def live_draft(self, session_id: UUID) -> LiveDraft | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM live_drafts WHERE session_id = ?",
                (str(session_id),),
            ).fetchone()
        return self._draft_from_row(row) if row is not None else None

    def save_live_draft(
        self,
        draft: LiveDraft,
        *,
        expected_revision: int | None = None,
    ) -> LiveDraft:
        """Insert or compare-and-swap the session's uncommitted text draft."""

        with self._lock, self._write() as db:
            row = db.execute(
                "SELECT * FROM live_drafts WHERE session_id = ?",
                (str(draft.session_id),),
            ).fetchone()
            now = datetime.now(timezone.utc)
            if row is None:
                if expected_revision not in {None, 0}:
                    raise RevisionConflict("The live draft changed before it was saved")
                saved = draft.model_copy(
                    update={"revision": 1, "created_at": now, "updated_at": now}
                )
                db.execute(
                    """
                    INSERT INTO live_drafts (
                        session_id, id, revision, token_cursor, finalized_text,
                        active_utterances_json, active_revisions_json,
                        stable_tokens_json, asr_provider, checkpoint_verification,
                        checkpoint_count, checkpoint_verifications_json,
                        asr_candidates_json,
                        asr_uncertainty_reasons_json, confidence,
                        start_seconds, end_seconds, asr_latency_ms,
                        stage_timings_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    self._draft_values(saved),
                )
                db.execute("UPDATE live_drafts SET committed_prefixes_json=? WHERE session_id=?",
                           (json.dumps(saved.committed_prefixes, ensure_ascii=False), str(saved.session_id)))
                return saved
            current = self._draft_from_row(row)
            if expected_revision is not None and current.revision != expected_revision:
                raise RevisionConflict("The live draft changed before it was saved")
            saved = draft.model_copy(
                update={
                    "revision": current.revision + 1,
                    "created_at": current.created_at,
                    "updated_at": now,
                }
            )
            self._update_draft_row(db, saved, current.revision)
            return saved

    def delete_live_draft(self, session_id: UUID) -> None:
        with self._lock, self._write() as db:
            db.execute(
                "DELETE FROM live_drafts WHERE session_id = ?",
                (str(session_id),),
            )

    def commit_live_draft(
        self,
        *,
        expected_revision: int,
        segment: LiveSegment,
        remainder: LiveDraft | None,
    ) -> tuple[LiveSegment, LiveDraft | None]:
        """Atomically create one caption and advance its live-draft cursor."""

        with self._lock, self._write() as db:
            row = db.execute(
                "SELECT * FROM live_drafts WHERE session_id = ?",
                (str(segment.session_id),),
            ).fetchone()
            if row is None:
                raise RevisionConflict("The live draft no longer exists")
            current = self._draft_from_row(row)
            if current.revision != expected_revision:
                raise RevisionConflict("The live draft changed before it was committed")
            sequence_row = db.execute(
                "SELECT COALESCE(MAX(semantic_sequence), 0) + 1 AS next_sequence "
                "FROM live_segments WHERE session_id = ?",
                (str(segment.session_id),),
            ).fetchone()
            committed = segment.model_copy(
                update={"semantic_sequence": int(sequence_row["next_sequence"])}
            )
            self._insert_segment(db, committed)
            self._save_revision(db, committed)
            saved_remainder: LiveDraft | None = None
            if remainder is None or (not remainder.display_text and not remainder.committed_prefixes):
                db.execute(
                    "DELETE FROM live_drafts WHERE session_id = ? AND revision = ?",
                    (str(segment.session_id), current.revision),
                )
            else:
                saved_remainder = remainder.model_copy(
                    update={
                        "revision": current.revision + 1,
                        "created_at": current.created_at,
                        "updated_at": datetime.now(timezone.utc),
                    }
                )
                self._update_draft_row(db, saved_remainder, current.revision)
            return committed, saved_remainder

    def create_segment(self, segment: LiveSegment) -> LiveSegment:
        with self._lock, self._write() as db:
            # Only commit_live_draft establishes a permanent semantic order.
            # Direct/imported rows may arrive out of speech order and must use
            # the timestamp fallback until an explicit sequence is supplied.
            self._insert_segment(db, segment)
            self._save_revision(db, segment)
        return segment

    def segment(self, segment_id: UUID) -> LiveSegment:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM live_segments WHERE id = ?", (str(segment_id),)
            ).fetchone()
            draft_row = None
            if row is None:
                draft_row = db.execute(
                    "SELECT * FROM live_drafts WHERE id = ?",
                    (str(segment_id),),
                ).fetchone()
        if row is None:
            if draft_row is None:
                raise KeyError(segment_id)
            draft = self._draft_from_row(draft_row)
            return LiveSegment(
                id=draft.id,
                session_id=draft.session_id,
                stage="assembling",
                arabic_text=draft.finalized_text,
                asr_provider=draft.asr_provider,
                asr_candidates=draft.asr_candidates,
                asr_uncertainty_reasons=draft.asr_uncertainty_reasons,
                review_reasons=draft.asr_uncertainty_reasons,
                confidence=draft.confidence,
                start_seconds=draft.start_seconds,
                end_seconds=draft.end_seconds,
                asr_latency_ms=draft.asr_latency_ms,
                stage_timings_ms=draft.stage_timings_ms,
                created_at=draft.created_at,
                updated_at=draft.updated_at,
            )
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
            if self.session(current.session_id).status in {"ending", "ended"}:
                raise RevisionConflict("This session is ending or has ended")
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

    # Draft commits have permanent order. Legacy rows fall back to timestamps.
    SEGMENT_ORDER = (
        " ORDER BY CASE WHEN semantic_sequence IS NULL THEN 1 ELSE 0 END, "
        "semantic_sequence, start_seconds, created_at, rowid"
    )

    def segments(self, session_id: UUID, *, published: bool | None = None) -> list[LiveSegment]:
        query = "SELECT * FROM live_segments WHERE session_id = ?"
        params: list[Any] = [str(session_id)]
        if published is not None:
            query += " AND published = ?"
            params.append(int(published))
        query += self.SEGMENT_ORDER
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [self._segment_from_row(row) for row in rows]

    def previous_segments(self, segment: LiveSegment, limit: int) -> list[LiveSegment]:
        """The captions just before this one in speech order, oldest first.

        Decoding a whole sermon for every new caption blocked the event loop
        for ~0.2 s per read at 800 captions.
        """
        with self._connect() as db:
            if segment.semantic_sequence is not None:
                # Live commits have a unique, indexed position. No timestamp-
                # only row can precede them in SEGMENT_ORDER.
                query = """
                SELECT * FROM live_segments
                WHERE session_id = ? AND semantic_sequence < (
                    SELECT semantic_sequence FROM live_segments WHERE id = ?
                )
                ORDER BY semantic_sequence DESC LIMIT ?
                """
            else:
                query = f"""
                WITH ordered AS (
                    SELECT id, ROW_NUMBER() OVER ({self.SEGMENT_ORDER}) AS position
                    FROM live_segments WHERE session_id = ?
                )
                SELECT live_segments.* FROM live_segments JOIN ordered USING (id)
                WHERE position < (SELECT position FROM ordered WHERE id = ?)
                ORDER BY position DESC LIMIT ?
                """
            rows = db.execute(query, (str(segment.session_id), str(segment.id), limit)).fetchall()
        return [self._segment_from_row(row) for row in reversed(rows)]

    def update_segment(
        self,
        segment_id: UUID,
        *,
        expected_revision: int | None = None,
        expected_processing_generation: int | None = None,
        require_mutable_session: bool = False,
        **changes: Any,
    ) -> LiveSegment:
        allowed = {
            "semantic_sequence",
            "processing_generation",
            "ready_generation",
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
            "source_status",
            "source_ready_at",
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
            if (
                expected_processing_generation is not None
                and current.processing_generation != expected_processing_generation
            ):
                raise RevisionConflict(
                    "The caption source changed while background processing was running"
                )
            if require_mutable_session:
                session_status = self.session(current.session_id).status
                if session_status in {"ending", "ended"}:
                    raise RevisionConflict("This session is ending or has ended")
            payload = current.model_dump()
            payload.update(changes)
            payload["revision"] = current.revision + 1
            payload["updated_at"] = datetime.now(timezone.utc)
            updated = LiveSegment.model_validate(payload)
            with self._write() as db:
                db.execute(
                    """
                    UPDATE live_segments SET
                        revision = ?, semantic_sequence = ?,
                        processing_generation = ?, ready_generation = ?,
                        stage = ?, arabic_text = ?, translation = ?, translations_json = ?,
                        asr_provider = ?, translation_provider = ?, translation_providers_json = ?,
                        translation_errors_json = ?, translation_drafts_json = ?,
                        translation_warnings_json = ?, asr_candidates_json = ?,
                        asr_uncertainty_reasons_json = ?, verification_status = ?,
                        verification_provider = ?, source_status = ?, source_ready_at = ?,
                        boundary_reason = ?,
                        boundary_confidence = ?, boundary_kind = ?, confidence = ?,
                        start_seconds = ?, end_seconds = ?, references_json = ?,
                        review_reasons_json = ?, published = ?, auto_publish_at = ?,
                        bundle_status = ?, review_deadline_at = ?,
                        text_runs_json = ?, translation_runs_json = ?,
                        stage_timings_json = ?,
                        endpoint_latency_ms = ?,
                        asr_latency_ms = ?, translation_latency_ms = ?, translation_latencies_json = ?,
                        updated_at = ?
                    WHERE id = ? AND revision = ? AND processing_generation = ?
                      AND (
                        ? = 0 OR EXISTS (
                            SELECT 1 FROM live_sessions
                            WHERE live_sessions.id = live_segments.session_id
                              AND live_sessions.status NOT IN ('ending', 'ended')
                        )
                      )
                    """,
                    (
                        updated.revision,
                        updated.semantic_sequence,
                        updated.processing_generation,
                        updated.ready_generation,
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
                        updated.source_status,
                        (
                            updated.source_ready_at.isoformat()
                            if updated.source_ready_at
                            else None
                        ),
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
                        current.revision,
                        current.processing_generation,
                        int(require_mutable_session),
                    ),
                )
                if db.execute("SELECT changes() AS count").fetchone()["count"] != 1:
                    raise RevisionConflict(
                        "The caption changed before this update could be committed"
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
        self,
        session_id: UUID,
        after_seq: int,
        *,
        audience_only: bool = False,
        through_seq: int | None = None,
        limit: int = 2000,
    ) -> list[LiveEvent]:
        query = "SELECT * FROM live_events WHERE session_id = ? AND seq > ?"
        params: list[Any] = [str(session_id), after_seq]
        if through_seq is not None:
            query += " AND seq <= ?"
            params.append(through_seq)
        if audience_only:
            query += " AND audience_visible = 1"
        query += " ORDER BY seq LIMIT ?"
        params.append(max(1, min(2000, int(limit))))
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

    def last_activity(self, session_id: UUID) -> datetime | None:
        """Time of the newest event of a session, if any."""

        with self._connect() as db:
            row = db.execute(
                "SELECT MAX(occurred_at) AS latest FROM live_events WHERE session_id = ?",
                (str(session_id),),
            ).fetchone()
        return datetime.fromisoformat(row["latest"]) if row and row["latest"] else None

    def event_window(self, session_id: UUID) -> tuple[int | None, int]:
        """Return retained minimum and current maximum sequence numbers."""

        with self._connect() as db:
            row = db.execute(
                "SELECT MIN(seq) AS minimum, COALESCE(MAX(seq), 0) AS maximum "
                "FROM live_events WHERE session_id = ?",
                (str(session_id),),
            ).fetchone()
        return (
            int(row["minimum"]) if row["minimum"] is not None else None,
            int(row["maximum"]),
        )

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
            translation_engine=(
                row["translation_engine"]
                if "translation_engine" in row.keys()
                else "local"
            ),
            source_locale=row["source_locale"],
            target_locale=row["target_locale"],
            target_locales=json.loads(row["target_locales_json"] or "[]")
            or [row["target_locale"]],
            input_profile=row["input_profile"],
            review_policy=row["review_policy"],
            caption_delivery=row["caption_delivery"],
            output_paused=bool(row["output_paused"]),
            output_token_version=row["output_token_version"],
            auto_publish_delay_seconds=(
                row["auto_publish_delay_seconds"]
                if "auto_publish_delay_seconds" in row.keys()
                else 5
            ),
            audio_sample_cursor=(
                row["audio_sample_cursor"]
                if "audio_sample_cursor" in row.keys()
                else 0
            ),
            phrase_hints=json.loads(row["phrase_hints_json"]),
            spoken_locales=json.loads(row["spoken_locales_json"] or "[]")
            if "spoken_locales_json" in row.keys()
            else [],
            speech_voice=row["speech_voice"] if "speech_voice" in row.keys() else "speaker",
            voice_consent=bool(row["voice_consent"]) if "voice_consent" in row.keys() else False,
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
            semantic_sequence=(
                row["semantic_sequence"]
                if "semantic_sequence" in row.keys()
                else None
            ),
            processing_generation=(
                row["processing_generation"]
                if "processing_generation" in row.keys()
                else 1
            ),
            ready_generation=(
                row["ready_generation"]
                if "ready_generation" in row.keys()
                else None
            ),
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
            source_status=(
                row["source_status"]
                if "source_status" in row.keys()
                else "ready"
            ),
            source_ready_at=(
                datetime.fromisoformat(row["source_ready_at"])
                if "source_ready_at" in row.keys() and row["source_ready_at"]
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
    def _draft_from_row(row: sqlite3.Row) -> LiveDraft:
        return LiveDraft(
            id=UUID(row["id"]),
            session_id=UUID(row["session_id"]),
            revision=row["revision"],
            token_cursor=row["token_cursor"],
            finalized_text=row["finalized_text"],
            active_utterances=json.loads(row["active_utterances_json"] or "{}"),
            committed_prefixes=json.loads(row["committed_prefixes_json"] or "{}"),
            active_revisions={
                key: int(value)
                for key, value in json.loads(
                    row["active_revisions_json"] or "{}"
                ).items()
            },
            stable_tokens=json.loads(row["stable_tokens_json"] or "[]"),
            asr_provider=row["asr_provider"],
            checkpoint_verification=(
                row["checkpoint_verification"]
                if "checkpoint_verification" in row.keys()
                else None
            ),
            checkpoint_count=(
                int(row["checkpoint_count"] or 0)
                if "checkpoint_count" in row.keys()
                else 0
            ),
            checkpoint_verifications=json.loads(
                row["checkpoint_verifications_json"] or "[]"
            )
            if "checkpoint_verifications_json" in row.keys()
            else [],
            asr_candidates=json.loads(row["asr_candidates_json"] or "[]"),
            asr_uncertainty_reasons=json.loads(
                row["asr_uncertainty_reasons_json"] or "[]"
            ),
            confidence=row["confidence"],
            start_seconds=row["start_seconds"],
            end_seconds=row["end_seconds"],
            asr_latency_ms=row["asr_latency_ms"],
            stage_timings_ms=json.loads(row["stage_timings_json"] or "{}"),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _draft_values(draft: LiveDraft) -> tuple[Any, ...]:
        return (
            str(draft.session_id),
            str(draft.id),
            draft.revision,
            draft.token_cursor,
            draft.finalized_text,
            json.dumps(draft.active_utterances, ensure_ascii=False),
            json.dumps(draft.active_revisions),
            json.dumps(
                [token.model_dump(mode="json") for token in draft.stable_tokens],
                ensure_ascii=False,
            ),
            draft.asr_provider,
            draft.checkpoint_verification,
            draft.checkpoint_count,
            json.dumps(
                [
                    item.model_dump(mode="json")
                    for item in draft.checkpoint_verifications
                ]
            ),
            json.dumps(
                [candidate.model_dump(mode="json") for candidate in draft.asr_candidates],
                ensure_ascii=False,
            ),
            json.dumps(draft.asr_uncertainty_reasons, ensure_ascii=False),
            draft.confidence,
            draft.start_seconds,
            draft.end_seconds,
            draft.asr_latency_ms,
            json.dumps(draft.stage_timings_ms),
            draft.created_at.isoformat(),
            draft.updated_at.isoformat(),
        )

    @classmethod
    def _update_draft_row(
        cls,
        db: sqlite3.Connection,
        draft: LiveDraft,
        expected_revision: int,
    ) -> None:
        values = cls._draft_values(draft)
        cursor = db.execute(
            """
            UPDATE live_drafts SET
                id = ?, revision = ?, token_cursor = ?, finalized_text = ?,
                active_utterances_json = ?, active_revisions_json = ?,
                stable_tokens_json = ?, asr_provider = ?, checkpoint_verification = ?,
                checkpoint_count = ?, checkpoint_verifications_json = ?,
                asr_candidates_json = ?, asr_uncertainty_reasons_json = ?,
                confidence = ?, start_seconds = ?, end_seconds = ?,
                asr_latency_ms = ?, stage_timings_json = ?,
                created_at = ?, updated_at = ?
            WHERE session_id = ? AND revision = ?
            """,
            (*values[1:], values[0], expected_revision),
        )
        if cursor.rowcount != 1:
            raise RevisionConflict("The live draft changed before it was saved")
        db.execute("UPDATE live_drafts SET committed_prefixes_json=? WHERE session_id=?",
                   (json.dumps(draft.committed_prefixes, ensure_ascii=False), str(draft.session_id)))

    @classmethod
    def _insert_segment(
        cls,
        db: sqlite3.Connection,
        segment: LiveSegment,
    ) -> None:
        db.execute(
            """
            INSERT INTO live_segments (
                id, session_id, revision, semantic_sequence,
                processing_generation, ready_generation,
                stage, arabic_text, translation, translations_json,
                asr_provider, translation_provider, translation_providers_json,
                translation_errors_json, translation_drafts_json,
                translation_warnings_json, asr_candidates_json,
                asr_uncertainty_reasons_json, verification_status,
                verification_provider, source_status, source_ready_at,
                boundary_reason, boundary_confidence,
                boundary_kind, confidence, start_seconds,
                end_seconds, references_json, review_reasons_json, published,
                auto_publish_at, bundle_status, review_deadline_at,
                text_runs_json, translation_runs_json, stage_timings_json,
                endpoint_latency_ms, asr_latency_ms, translation_latency_ms,
                translation_latencies_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            cls._segment_values(segment),
        )

    @staticmethod
    def _segment_values(segment: LiveSegment) -> tuple[Any, ...]:
        return (
            str(segment.id),
            str(segment.session_id),
            segment.revision,
            segment.semantic_sequence,
            segment.processing_generation,
            segment.ready_generation,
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
            segment.source_status,
            (
                segment.source_ready_at.isoformat()
                if segment.source_ready_at
                else None
            ),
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
