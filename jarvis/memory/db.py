"""SQLite Authoritative Database Layer for Jarvis Memory."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from jarvis.memory.models import (
    AgentEventRecord,
    ConversationMessage,
    ConversationRecord,
    EventRecord,
    Fact,
    InteractionRuleRecord,
    MigrationRecord,
    SessionRecord,
    SummaryRecord,
    TaskRecord,
    TaskResultRecord,
)
from jarvis.memory.redact import redact_secrets


class MemoryDB:
    """Thread-safe SQLite storage for all authoritative memory records."""

    SCHEMA = """
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    PRAGMA foreign_keys = ON;

    -- 1. Schema migrations table
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        description TEXT NOT NULL,
        applied_at TEXT NOT NULL
    );

    -- 2. Metadata table
    CREATE TABLE IF NOT EXISTS memory_metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );

    -- 3. Conversations (formerly sessions)
    CREATE TABLE IF NOT EXISTS conversations (
        session_id TEXT PRIMARY KEY,
        title TEXT,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        summary_id TEXT,
        metadata_json TEXT DEFAULT '{}'
    );

    -- 4. Conversation messages (formerly events)
    CREATE TABLE IF NOT EXISTS conversation_messages (
        message_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        ts TEXT NOT NULL,
        role TEXT NOT NULL,
        agent TEXT NOT NULL,
        content TEXT NOT NULL,
        task_id TEXT,
        embedded INTEGER DEFAULT 0,
        FOREIGN KEY (session_id) REFERENCES conversations(session_id) ON DELETE CASCADE
    );

    -- 5. Dedicated first-class interaction rules table
    CREATE TABLE IF NOT EXISTS interaction_rules (
        rule_id TEXT PRIMARY KEY,
        trigger TEXT NOT NULL,
        trigger_lower TEXT NOT NULL,
        response TEXT NOT NULL,
        is_active INTEGER DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        last_matched_at TEXT,
        metadata_json TEXT DEFAULT '{}'
    );

    -- 6. Facts (structured and authoritative)
    CREATE TABLE IF NOT EXISTS facts (
        fact_id TEXT PRIMARY KEY,
        subject TEXT NOT NULL,
        statement TEXT NOT NULL,
        confidence REAL DEFAULT 0.7,
        source_event TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        superseded_by TEXT,
        embedded INTEGER DEFAULT 0
    );

    -- 7. Tasks
    CREATE TABLE IF NOT EXISTS tasks (
        task_id TEXT PRIMARY KEY,
        session_id TEXT,
        agent TEXT NOT NULL,
        kind TEXT NOT NULL,
        request TEXT NOT NULL,
        status TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        embedded INTEGER DEFAULT 0
    );

    -- 8. Task results
    CREATE TABLE IF NOT EXISTS task_results (
        result_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL UNIQUE,
        outcome TEXT,
        error_message TEXT,
        details_json TEXT DEFAULT '{}',
        finished_at TEXT NOT NULL,
        FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
    );

    -- 9. Agent events
    CREATE TABLE IF NOT EXISTS agent_events (
        event_id TEXT PRIMARY KEY,
        agent TEXT NOT NULL,
        event_type TEXT NOT NULL,
        task_id TEXT,
        session_id TEXT,
        details_json TEXT DEFAULT '{}',
        ts TEXT NOT NULL
    );

    -- 10. Summaries
    CREATE TABLE IF NOT EXISTS summaries (
        summary_id TEXT PRIMARY KEY,
        scope TEXT NOT NULL,
        covers_from TEXT,
        covers_to TEXT,
        text TEXT NOT NULL,
        embedded INTEGER DEFAULT 0
    );

    -- Indexes
    CREATE INDEX IF NOT EXISTS idx_messages_session ON conversation_messages (session_id);
    CREATE INDEX IF NOT EXISTS idx_messages_embedded ON conversation_messages (embedded);
    CREATE INDEX IF NOT EXISTS idx_messages_ts ON conversation_messages (ts);
    CREATE INDEX IF NOT EXISTS idx_rules_trigger_lower ON interaction_rules (trigger_lower);
    CREATE INDEX IF NOT EXISTS idx_rules_active ON interaction_rules (is_active);
    CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts (subject);
    CREATE INDEX IF NOT EXISTS idx_facts_active ON facts (superseded_by);
    CREATE INDEX IF NOT EXISTS idx_facts_embedded ON facts (embedded);
    CREATE INDEX IF NOT EXISTS idx_tasks_session ON tasks (session_id);
    CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks (status);
    CREATE INDEX IF NOT EXISTS idx_tasks_embedded ON tasks (embedded);
    CREATE INDEX IF NOT EXISTS idx_task_results_task_id ON task_results (task_id);
    CREATE INDEX IF NOT EXISTS idx_agent_events_agent ON agent_events (agent);
    CREATE INDEX IF NOT EXISTS idx_agent_events_ts ON agent_events (ts);
    CREATE INDEX IF NOT EXISTS idx_agent_events_task_id ON agent_events (task_id);
    CREATE INDEX IF NOT EXISTS idx_agent_events_type ON agent_events (event_type);
    CREATE INDEX IF NOT EXISTS idx_agent_events_session ON agent_events (session_id);
    CREATE INDEX IF NOT EXISTS idx_summaries_embedded ON summaries (embedded);

    -- Compatibility Views & Triggers
    CREATE VIEW IF NOT EXISTS meta AS
    SELECT key, value FROM memory_metadata;

    CREATE TRIGGER IF NOT EXISTS trg_meta_insert
    INSTEAD OF INSERT ON meta
    BEGIN
        INSERT OR REPLACE INTO memory_metadata (key, value, updated_at)
        VALUES (NEW.key, NEW.value, datetime('now'));
    END;

    CREATE TRIGGER IF NOT EXISTS trg_meta_update
    INSTEAD OF UPDATE ON meta
    BEGIN
        UPDATE memory_metadata SET value = NEW.value, updated_at = datetime('now') WHERE key = OLD.key;
    END;

    CREATE TRIGGER IF NOT EXISTS trg_meta_delete
    INSTEAD OF DELETE ON meta
    BEGIN
        DELETE FROM memory_metadata WHERE key = OLD.key;
    END;

    CREATE VIEW IF NOT EXISTS sessions AS
    SELECT session_id, started_at, ended_at, summary_id FROM conversations;

    CREATE TRIGGER IF NOT EXISTS trg_sessions_insert
    INSTEAD OF INSERT ON sessions
    BEGIN
        INSERT OR REPLACE INTO conversations (session_id, started_at, ended_at, summary_id)
        VALUES (NEW.session_id, NEW.started_at, NEW.ended_at, NEW.summary_id);
    END;

    CREATE TRIGGER IF NOT EXISTS trg_sessions_update
    INSTEAD OF UPDATE ON sessions
    BEGIN
        UPDATE conversations SET started_at = NEW.started_at, ended_at = NEW.ended_at, summary_id = NEW.summary_id
        WHERE session_id = OLD.session_id;
    END;

    CREATE TRIGGER IF NOT EXISTS trg_sessions_delete
    INSTEAD OF DELETE ON sessions
    BEGIN
        DELETE FROM conversations WHERE session_id = OLD.session_id;
    END;

    CREATE VIEW IF NOT EXISTS events AS
    SELECT message_id AS event_id, session_id, ts, role, agent, content, task_id, embedded
    FROM conversation_messages;

    CREATE TRIGGER IF NOT EXISTS trg_events_insert
    INSTEAD OF INSERT ON events
    BEGIN
        INSERT OR IGNORE INTO conversations (session_id, started_at) VALUES (NEW.session_id, NEW.ts);
        INSERT OR REPLACE INTO conversation_messages (message_id, session_id, ts, role, agent, content, task_id, embedded)
        VALUES (NEW.event_id, NEW.session_id, NEW.ts, NEW.role, NEW.agent, NEW.content, NEW.task_id, NEW.embedded);
    END;

    CREATE TRIGGER IF NOT EXISTS trg_events_update
    INSTEAD OF UPDATE ON events
    BEGIN
        UPDATE conversation_messages SET
            session_id = NEW.session_id, ts = NEW.ts, role = NEW.role,
            agent = NEW.agent, content = NEW.content, task_id = NEW.task_id, embedded = NEW.embedded
        WHERE message_id = OLD.event_id;
    END;

    CREATE TRIGGER IF NOT EXISTS trg_events_delete
    INSTEAD OF DELETE ON events
    BEGIN
        DELETE FROM conversation_messages WHERE message_id = OLD.event_id;
    END;
    """

    def __init__(self, db_path: Path | str, redact: bool = True) -> None:
        self.db_path = Path(db_path)
        self.redact = redact
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema idempotently and record migrations."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            conn = self._get_connection()
            conn.executescript(self.SCHEMA)

            cur = conn.cursor()
            # Record initial schema migration if not present
            cur.execute("SELECT version FROM schema_migrations WHERE version = 1")
            if not cur.fetchone():
                now = datetime.now().isoformat()
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (1, '001_initial_schema', ?)",
                    (now,),
                )

            # Record schema version in metadata
            cur.execute("SELECT value FROM memory_metadata WHERE key = 'schema_version'")
            if not cur.fetchone():
                now = datetime.now().isoformat()
                conn.execute(
                    "INSERT OR REPLACE INTO memory_metadata (key, value, updated_at) VALUES ('schema_version', '1.0', ?)",
                    (now,),
                )
            conn.commit()

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                timeout=30.0,
            )
            self._conn.row_factory = sqlite3.Row
            # Enforce foreign key constraints on every connection
            self._conn.execute("PRAGMA foreign_keys = ON")
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    # ---------------- Meta & Diagnostics ---------------- #

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            conn = self._get_connection()
            now = datetime.now().isoformat()
            conn.execute(
                "INSERT OR REPLACE INTO memory_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                (key, value, now),
            )
            conn.commit()

    def get_meta(self, key: str) -> Optional[str]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT value FROM memory_metadata WHERE key = ?", (key,))
            row = cur.fetchone()
            return row["value"] if row else None

    def check_integrity(self) -> Tuple[bool, str]:
        """Run SQLite PRAGMA integrity_check and return status."""
        try:
            with self._lock:
                conn = self._get_connection()
                cur = conn.cursor()
                cur.execute("PRAGMA integrity_check")
                row = cur.fetchone()
                status = row[0] if row else "unknown"
                return (status.lower() == "ok", status)
        except Exception as e:
            return (False, str(e))

    def is_healthy(self) -> bool:
        """Check if SQLite database is connected, responsive, and structurally intact."""
        try:
            with self._lock:
                conn = self._get_connection()
                cur = conn.cursor()
                cur.execute("SELECT 1")
                cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ("
                    "'schema_migrations', 'memory_metadata', 'conversations', "
                    "'conversation_messages', 'interaction_rules', 'facts', "
                    "'tasks', 'task_results', 'agent_events', 'summaries')"
                )
                tables = {row[0] for row in cur.fetchall()}
                required = {
                    "schema_migrations", "memory_metadata", "conversations",
                    "conversation_messages", "interaction_rules", "facts",
                    "tasks", "task_results", "agent_events", "summaries",
                }
                if not required.issubset(tables):
                    return False
                intact, _ = self.check_integrity()
                return intact
        except Exception:
            return False

    def get_schema_version(self) -> str:
        """Return the active schema version."""
        ver = self.get_meta("schema_version")
        return ver or "1.0"

    def get_applied_migrations(self) -> List[Dict[str, Any]]:
        """Return all recorded migrations."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT version, description, applied_at FROM schema_migrations ORDER BY version ASC")
            return [
                {"version": r["version"], "description": r["description"], "applied_at": r["applied_at"]}
                for r in cur.fetchall()
            ]

    # ---------------- Sessions / Conversations ---------------- #

    def insert_session(self, session: SessionRecord) -> None:
        with self._lock:
            conn = self._get_connection()
            title = getattr(session, "title", None)
            meta_json = getattr(session, "metadata_json", "{}")
            conn.execute(
                """INSERT OR REPLACE INTO conversations 
                   (session_id, title, started_at, ended_at, summary_id, metadata_json) 
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session.session_id, title, session.started_at, session.ended_at, session.summary_id, meta_json),
            )
            conn.commit()

    def end_session(self, session_id: str, summary_id: Optional[str] = None) -> None:
        with self._lock:
            conn = self._get_connection()
            now = datetime.now().isoformat()
            if summary_id:
                conn.execute(
                    "UPDATE conversations SET ended_at = ?, summary_id = ? WHERE session_id = ?",
                    (now, summary_id, session_id),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET ended_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
            conn.commit()

    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM conversations WHERE session_id = ?", (session_id,))
            row = cur.fetchone()
            if not row:
                return None
            return SessionRecord(
                session_id=row["session_id"],
                title=row["title"] if "title" in row.keys() else None,
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                summary_id=row["summary_id"],
                metadata_json=row["metadata_json"] if "metadata_json" in row.keys() else "{}",
            )

    get_conversation = get_session

    def list_conversations(self, limit: int = 50) -> List[ConversationRecord]:
        """List most recent conversation records ordered by started_at DESC."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM conversations ORDER BY started_at DESC LIMIT ?", (limit,))
            return [
                ConversationRecord(
                    session_id=r["session_id"],
                    title=r["title"] if "title" in r.keys() else None,
                    started_at=r["started_at"],
                    ended_at=r["ended_at"],
                    summary_id=r["summary_id"],
                    metadata_json=r["metadata_json"] if "metadata_json" in r.keys() else "{}",
                )
                for r in cur.fetchall()
            ]

    # ---------------- Events / Conversation Messages ---------------- #

    def insert_event(self, event: EventRecord) -> str:
        content = redact_secrets(event.content) if self.redact else event.content
        msg_id = getattr(event, "message_id", None) or getattr(event, "event_id", None) or f"msg_{uuid.uuid4().hex[:8]}"
        with self._lock:
            conn = self._get_connection()
            # Ensure parent conversation exists to satisfy foreign key referential integrity
            conn.execute(
                "INSERT OR IGNORE INTO conversations (session_id, started_at) VALUES (?, ?)",
                (event.session_id, event.ts),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO conversation_messages
                (message_id, session_id, ts, role, agent, content, task_id, embedded)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    event.session_id,
                    event.ts,
                    event.role,
                    event.agent,
                    content,
                    event.task_id,
                    event.embedded,
                ),
            )
            conn.commit()
        return msg_id

    def get_event(self, event_id: str) -> Optional[EventRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM conversation_messages WHERE message_id = ?", (event_id,))
            row = cur.fetchone()
            if not row:
                return None
            return EventRecord(
                event_id=row["message_id"],
                session_id=row["session_id"],
                ts=row["ts"],
                role=row["role"],
                agent=row["agent"],
                content=row["content"],
                task_id=row["task_id"],
                embedded=row["embedded"],
            )

    def get_unembedded_events(self, limit: int = 50) -> List[EventRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM events WHERE embedded = 0 ORDER BY ts ASC LIMIT ?",
                (limit,),
            )
            return [
                EventRecord(
                    event_id=r["event_id"],
                    session_id=r["session_id"],
                    ts=r["ts"],
                    role=r["role"],
                    agent=r["agent"],
                    content=r["content"],
                    task_id=r["task_id"],
                    embedded=r["embedded"],
                )
                for r in cur.fetchall()
            ]

    def get_events_for_session(self, session_id: str) -> List[EventRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM events WHERE session_id = ? ORDER BY ts ASC", (session_id,))
            return [
                EventRecord(
                    event_id=r["event_id"],
                    session_id=r["session_id"],
                    ts=r["ts"],
                    role=r["role"],
                    agent=r["agent"],
                    content=r["content"],
                    task_id=r["task_id"],
                    embedded=r["embedded"],
                )
                for r in cur.fetchall()
            ]

    def mark_events_embedded(self, event_ids: List[str]) -> None:
        if not event_ids:
            return
        with self._lock:
            conn = self._get_connection()
            placeholders = ",".join("?" for _ in event_ids)
            conn.execute(
                f"UPDATE events SET embedded = 1 WHERE event_id IN ({placeholders})",
                event_ids,
            )
            conn.commit()

    def get_recent_events(self, session_id: Optional[str] = None, limit: int = 10) -> List[EventRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            if session_id:
                cur.execute(
                    "SELECT * FROM events WHERE session_id = ? ORDER BY ts DESC LIMIT ?",
                    (session_id, limit),
                )
            else:
                cur.execute("SELECT * FROM events ORDER BY ts DESC LIMIT ?", (limit,))
            rows = cur.fetchall()
            return [
                EventRecord(
                    event_id=r["event_id"],
                    session_id=r["session_id"],
                    ts=r["ts"],
                    role=r["role"],
                    agent=r["agent"],
                    content=r["content"],
                    task_id=r["task_id"],
                    embedded=r["embedded"],
                )
                for r in reversed(rows)
            ]

    def search_history_terms(
        self, terms: List[str], limit: int = 5, session_id: Optional[str] = None
    ) -> List[EventRecord]:
        """Search the full persisted message history lexically and return matched turns plus neighbors.

        SQLite remains authoritative; this query intentionally has no recent-message cutoff so
        older sessions remain searchable when vector embeddings are absent or stale.
        """
        normalized = list(dict.fromkeys(term.strip().lower() for term in terms if term.strip()))
        if not normalized or limit <= 0:
            return []
        match_expr = " + ".join("CASE WHEN instr(lower(content), ?) > 0 THEN 1 ELSE 0 END" for _ in normalized)
        match_filter = " OR ".join("instr(lower(content), ?) > 0" for _ in normalized)
        min_matches = min(2, len(normalized))
        params: List[Any] = list(normalized) + list(normalized)
        session_filter = ""
        if session_id:
            session_filter = " AND session_id = ?"
            params.append(session_id)
        params.extend([min_matches, limit])
        sql = f"""
            WITH ordered AS (
                SELECT m.*, ROW_NUMBER() OVER (
                    PARTITION BY session_id ORDER BY ts, rowid
                ) AS seq
                FROM conversation_messages AS m
            ), scored AS (
                SELECT ordered.*, ({match_expr}) AS term_score
                FROM ordered
                WHERE ({match_filter}){session_filter}
            ), chosen AS (
                SELECT session_id, seq FROM scored
                WHERE term_score >= ?
                ORDER BY term_score DESC, ts DESC
                LIMIT ?
            )
            SELECT DISTINCT o.* FROM ordered AS o
            JOIN chosen AS c ON c.session_id = o.session_id AND o.seq BETWEEN c.seq - 1 AND c.seq + 1
            ORDER BY o.ts DESC, o.seq DESC
        """
        with self._lock:
            cur = self._get_connection().cursor()
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            EventRecord(
                event_id=r["message_id"], session_id=r["session_id"], ts=r["ts"],
                role=r["role"], agent=r["agent"], content=r["content"],
                task_id=r["task_id"], embedded=r["embedded"],
            )
            for r in rows
        ]

    # ---------------- Tasks ---------------- #

    def insert_or_replace_task(self, task: TaskRecord) -> str:
        request_text = redact_secrets(task.request) if self.redact else task.request
        outcome_text = redact_secrets(task.outcome) if (self.redact and task.outcome) else task.outcome
        error_text = redact_secrets(task.error_message) if (self.redact and task.error_message) else task.error_message
        now_iso = datetime.now().isoformat()

        # If task failed/cancelled/timeout and no explicit error_message, infer from outcome or details
        if task.status in ("failed", "error", "cancelled", "timeout") and not error_text:
            error_text = outcome_text or task.details.get("error")

        with self._lock:
            conn = self._get_connection()
            conn.execute(
                """
                INSERT OR REPLACE INTO tasks
                (task_id, session_id, agent, kind, request, status, started_at, finished_at, embedded)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.task_id,
                    task.session_id,
                    task.agent,
                    task.kind,
                    request_text,
                    task.status,
                    task.started_at,
                    task.finished_at,
                    task.embedded,
                ),
            )
            if outcome_text is not None or error_text is not None or (task.details_json and task.details_json != "{}"):
                res_id = f"res_{task.task_id}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO task_results
                    (result_id, task_id, outcome, error_message, details_json, finished_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        res_id,
                        task.task_id,
                        outcome_text,
                        error_text,
                        task.details_json or "{}",
                        task.finished_at or now_iso,
                    ),
                )
            conn.commit()
        return task.task_id

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                """
                SELECT t.*, r.outcome AS res_outcome, r.error_message AS res_error, r.details_json AS res_details_json
                FROM tasks t
                LEFT JOIN task_results r ON t.task_id = r.task_id
                WHERE t.task_id = ?
                """,
                (task_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return TaskRecord(
                task_id=row["task_id"],
                session_id=row["session_id"],
                agent=row["agent"],
                kind=row["kind"],
                request=row["request"],
                status=row["status"],
                outcome=row["res_outcome"],
                error_message=row["res_error"],
                details_json=row["res_details_json"] or "{}",
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                embedded=row["embedded"],
            )

    def get_unembedded_tasks(self, limit: int = 50) -> List[TaskRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                """
                SELECT t.*, r.outcome AS res_outcome, r.details_json AS res_details_json
                FROM tasks t
                LEFT JOIN task_results r ON t.task_id = r.task_id
                WHERE t.embedded = 0
                ORDER BY t.finished_at ASC LIMIT ?
                """,
                (limit,),
            )
            return [
                TaskRecord(
                    task_id=r["task_id"],
                    session_id=r["session_id"],
                    agent=r["agent"],
                    kind=r["kind"],
                    request=r["request"],
                    status=r["status"],
                    outcome=r["res_outcome"],
                    details_json=r["res_details_json"] or "{}",
                    started_at=r["started_at"],
                    finished_at=r["finished_at"],
                    embedded=r["embedded"],
                )
                for r in cur.fetchall()
            ]

    def mark_tasks_embedded(self, task_ids: List[str]) -> None:
        if not task_ids:
            return
        with self._lock:
            conn = self._get_connection()
            placeholders = ",".join("?" for _ in task_ids)
            conn.execute(
                f"UPDATE tasks SET embedded = 1 WHERE task_id IN ({placeholders})",
                task_ids,
            )
            conn.commit()

    def list_recent_tasks(self, agent: Optional[str] = None, limit: int = 5) -> List[TaskRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            query = """
                SELECT t.*, r.outcome AS res_outcome, r.error_message AS res_error, r.details_json AS res_details_json
                FROM tasks t
                LEFT JOIN task_results r ON t.task_id = r.task_id
            """
            params: list[Any] = []
            if agent:
                query += " WHERE t.agent = ?"
                params.append(agent)
            query += " ORDER BY t.finished_at DESC LIMIT ?"
            params.append(limit)
            cur.execute(query, tuple(params))
            return [
                TaskRecord(
                    task_id=r["task_id"],
                    session_id=r["session_id"],
                    agent=r["agent"],
                    kind=r["kind"],
                    request=r["request"],
                    status=r["status"],
                    outcome=r["res_outcome"],
                    error_message=r["res_error"],
                    details_json=r["res_details_json"] or "{}",
                    started_at=r["started_at"],
                    finished_at=r["finished_at"],
                    embedded=r["embedded"],
                )
                for r in cur.fetchall()
            ]

    # ---------------- Facts ---------------- #

    def insert_or_update_fact(self, fact: Fact) -> str:
        stmt = redact_secrets(fact.statement) if self.redact else fact.statement
        with self._lock:
            conn = self._get_connection()
            conn.execute(
                """
                INSERT OR REPLACE INTO facts
                (fact_id, subject, statement, confidence, source_event, created_at, updated_at, superseded_by, embedded)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact.fact_id,
                    fact.subject,
                    stmt,
                    fact.confidence,
                    fact.source_event,
                    fact.created_at,
                    fact.updated_at,
                    fact.superseded_by,
                    fact.embedded,
                ),
            )
            conn.commit()
        return fact.fact_id

    def supersede_fact(self, old_fact_id: str, new_fact_id: str) -> None:
        with self._lock:
            conn = self._get_connection()
            now = datetime.now().isoformat()
            conn.execute(
                "UPDATE facts SET superseded_by = ?, updated_at = ? WHERE fact_id = ?",
                (new_fact_id, now, old_fact_id),
            )
            conn.commit()

    def get_fact(self, fact_id: str) -> Optional[Fact]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM facts WHERE fact_id = ?", (fact_id,))
            row = cur.fetchone()
            if not row:
                return None
            return Fact(
                fact_id=row["fact_id"],
                subject=row["subject"],
                statement=row["statement"],
                confidence=row["confidence"],
                source_event=row["source_event"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                superseded_by=row["superseded_by"],
                embedded=row["embedded"],
            )

    def is_fact_active(self, fact_id: str) -> bool:
        """Check whether a fact exists and has not been superseded or deleted."""
        fact = self.get_fact(fact_id)
        if fact is None:
            return False
        return fact.superseded_by is None

    def is_task_active(self, task_id: str) -> bool:
        """Check whether a task record exists in SQLite."""
        return self.get_task(task_id) is not None

    def is_event_active(self, event_id: str) -> bool:
        """Check whether an event record exists in SQLite."""
        return self.get_event(event_id) is not None

    def get_active_facts(self, subject: Optional[str] = None) -> List[Fact]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            if subject:
                cur.execute(
                    "SELECT * FROM facts WHERE (subject = ? OR subject LIKE ?) AND superseded_by IS NULL ORDER BY confidence DESC, updated_at DESC, created_at DESC",
                    (subject, f"{subject}:%"),
                )
            else:
                cur.execute(
                    """SELECT * FROM facts 
                       WHERE superseded_by IS NULL 
                       AND NOT (subject LIKE 'interaction_rule%' OR statement LIKE 'When %user sends%') 
                       ORDER BY confidence DESC, updated_at DESC, created_at DESC"""
                )
            return [
                Fact(
                    fact_id=r["fact_id"],
                    subject=r["subject"],
                    statement=r["statement"],
                    confidence=r["confidence"],
                    source_event=r["source_event"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    superseded_by=r["superseded_by"],
                    embedded=r["embedded"],
                )
                for r in cur.fetchall()
            ]

    def get_all_active_facts(self) -> List[Fact]:
        """Return all active, non-superseded facts regardless of subject."""
        return self.get_active_facts(subject=None)

    def insert_or_update_rule(self, rule: InteractionRuleRecord) -> str:
        """Insert or update an interaction rule in the dedicated interaction_rules table.
        
        Handles duplicate rules consistently: if an active rule with the same trigger_lower
        already exists, updates its response and timestamp rather than creating an ambiguous duplicate.
        """
        with self._lock:
            conn = self._get_connection()
            now = datetime.now().isoformat()
            trigger_lower = (rule.trigger_lower or rule.trigger.strip().lower())
            cur = conn.cursor()
            cur.execute(
                "SELECT rule_id FROM interaction_rules WHERE trigger_lower = ? AND is_active = 1",
                (trigger_lower,),
            )
            existing = cur.fetchone()
            if existing:
                rule_id = existing["rule_id"]
                conn.execute(
                    """UPDATE interaction_rules 
                       SET trigger = ?, response = ?, is_active = 1, updated_at = ?, metadata_json = ?
                       WHERE rule_id = ?""",
                    (rule.trigger, rule.response, now, rule.metadata_json or "{}", rule_id),
                )
            else:
                rule_id = rule.rule_id or f"rule_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """INSERT OR REPLACE INTO interaction_rules 
                       (rule_id, trigger, trigger_lower, response, is_active, created_at, updated_at, last_matched_at, metadata_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        rule_id,
                        rule.trigger,
                        trigger_lower,
                        rule.response,
                        rule.is_active,
                        rule.created_at or now,
                        rule.updated_at or now,
                        rule.last_matched_at,
                        rule.metadata_json or "{}",
                    ),
                )
            conn.commit()
            return rule_id

    def record_rule_matched(self, rule_id: str) -> None:
        """Update last_matched_at timestamp for an interaction rule."""
        with self._lock:
            conn = self._get_connection()
            conn.execute(
                "UPDATE interaction_rules SET last_matched_at = ? WHERE rule_id = ?",
                (datetime.now().isoformat(), rule_id),
            )
            conn.commit()

    def get_interaction_rules(self) -> List[Dict[str, Any]]:
        """Return all active interaction rules from dedicated table and legacy facts."""
        rules: List[Dict[str, Any]] = []
        seen_triggers = set()
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                """SELECT rule_id, trigger, response, created_at, updated_at, metadata_json 
                   FROM interaction_rules 
                   WHERE is_active = 1 
                   ORDER BY updated_at DESC"""
            )
            for r in cur.fetchall():
                trigger = r["trigger"].strip()
                rules.append({
                    "rule_id": r["rule_id"],
                    "trigger": trigger,
                    "response": r["response"].strip(),
                    "fact_id": None,
                    "statement": f"When user sends '{trigger}', reply '{r['response']}'",
                })
                seen_triggers.add(trigger.lower())

        # Also load legacy rules stored as facts (for full backward compatibility)
        facts = self.get_active_facts(subject="interaction_rule")
        rule_regex = re.compile(
            r"when\s+(?:the\s+)?user\s+sends\s+['\"]?([^'\"]+?)['\"]?,\s*(?:you\s+(?:should|must)\s+|please\s+)?(?:reply|respond|say|greet)(?:\s+(?:with|exactly|first))*\s+(?:['\"]([^'\"]+)['\"]|([^'\"]+?))(?:\s+first)?\.?$",
            re.IGNORECASE,
        )
        for f in facts:
            m = rule_regex.search(f.statement)
            if m:
                trigger = m.group(1).strip()
                response = (m.group(2) or m.group(3) or "").strip()
            else:
                trigger = f.subject.split(":", 1)[1].strip() if ":" in f.subject else ""
                response = f.statement.strip()
            if trigger and trigger.lower() not in seen_triggers:
                rules.append({
                    "rule_id": None,
                    "trigger": trigger,
                    "response": response,
                    "fact_id": f.fact_id,
                    "statement": f.statement,
                })
                seen_triggers.add(trigger.lower())
        return rules

    def get_interaction_rule_records(self, active_only: bool = True) -> List[InteractionRuleRecord]:
        """Return InteractionRuleRecords from the dedicated interaction_rules table."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            query = "SELECT * FROM interaction_rules"
            if active_only:
                query += " WHERE is_active = 1"
            query += " ORDER BY updated_at DESC"
            cur.execute(query)
            return [
                InteractionRuleRecord(
                    rule_id=r["rule_id"],
                    trigger=r["trigger"],
                    trigger_lower=r["trigger_lower"],
                    response=r["response"],
                    is_active=r["is_active"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    last_matched_at=r["last_matched_at"],
                    metadata_json=r["metadata_json"],
                )
                for r in cur.fetchall()
            ]

    def delete_interaction_rule(self, trigger: str) -> bool:
        """Deactivate or remove interaction rule matching trigger from both table and facts."""
        deleted = False
        with self._lock:
            conn = self._get_connection()
            cur = conn.execute(
                "UPDATE interaction_rules SET is_active = 0, updated_at = ? WHERE trigger_lower = ?",
                (datetime.now().isoformat(), trigger.strip().lower()),
            )
            if cur.rowcount > 0:
                deleted = True
            conn.commit()

        # Also remove legacy rule in facts if any
        rules = self.get_interaction_rules()
        for r in rules:
            if r.get("trigger", "").lower() == trigger.lower():
                fid = r.get("fact_id")
                if fid and self.delete_by_id(fid):
                    deleted = True
        return deleted

    # ---------------- Agent Events ---------------- #

    def insert_agent_event(self, event: AgentEventRecord) -> str:
        """Record an agent lifecycle or diagnostic event with secret scrubbing."""
        details_str = event.details_json or "{}"
        if self.redact and details_str:
            details_str = redact_secrets(details_str)
        with self._lock:
            conn = self._get_connection()
            conn.execute(
                """INSERT OR REPLACE INTO agent_events
                   (event_id, agent, event_type, task_id, session_id, details_json, ts)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id,
                    event.agent,
                    event.event_type,
                    event.task_id,
                    event.session_id,
                    details_str,
                    event.ts or datetime.now().isoformat(),
                ),
            )
            conn.commit()
            return event.event_id

    def get_agent_event(self, event_id: str) -> Optional[AgentEventRecord]:
        """Fetch a single agent event by event_id."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM agent_events WHERE event_id = ?", (event_id,))
            r = cur.fetchone()
            if not r:
                return None
            return AgentEventRecord(
                event_id=r["event_id"],
                agent=r["agent"],
                event_type=r["event_type"],
                task_id=r["task_id"],
                session_id=r["session_id"],
                details_json=r["details_json"],
                ts=r["ts"],
            )

    def get_agent_events(
        self,
        agent: Optional[str] = None,
        task_id: Optional[str] = None,
        event_type: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[AgentEventRecord]:
        """Retrieve recent agent events with optional filtering."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            clauses = []
            params = []
            if agent:
                clauses.append("agent = ?")
                params.append(agent)
            if task_id:
                clauses.append("task_id = ?")
                params.append(task_id)
            if event_type:
                clauses.append("event_type = ?")
                params.append(event_type)
            if session_id:
                clauses.append("session_id = ?")
                params.append(session_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            query = f"SELECT * FROM agent_events {where} ORDER BY ts DESC LIMIT ?"
            params.append(limit)
            cur.execute(query, params)
            return [
                AgentEventRecord(
                    event_id=r["event_id"],
                    agent=r["agent"],
                    event_type=r["event_type"],
                    task_id=r["task_id"],
                    session_id=r["session_id"],
                    details_json=r["details_json"],
                    ts=r["ts"],
                )
                for r in cur.fetchall()
            ]

    # ---------------- Task Results ---------------- #

    def insert_task_result(self, result: TaskResultRecord) -> None:
        """Record or update a task result."""
        with self._lock:
            conn = self._get_connection()
            conn.execute(
                """INSERT OR REPLACE INTO task_results
                   (result_id, task_id, outcome, error_message, details_json, finished_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    result.result_id,
                    result.task_id,
                    result.outcome,
                    result.error_message,
                    result.details_json or "{}",
                    result.finished_at or datetime.now().isoformat(),
                ),
            )
            conn.commit()

    def get_task_result(self, task_id: str) -> Optional[TaskResultRecord]:
        """Fetch task result by task_id."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM task_results WHERE task_id = ?", (task_id,))
            r = cur.fetchone()
            if not r:
                return None
            return TaskResultRecord(
                result_id=r["result_id"],
                task_id=r["task_id"],
                outcome=r["outcome"],
                error_message=r["error_message"],
                details_json=r["details_json"],
                finished_at=r["finished_at"],
            )

    def get_identity_profile(self) -> Dict[str, Any]:
        """Return structured active user profile (name, preferred address, relationship).
        
        Uses deterministic precedence: confidence DESC, updated_at DESC, created_at DESC.
        Database iteration order never decides which record wins.
        """
        profile: Dict[str, Any] = {
            "name": None,
            "preferred_address": None,
            "relationship": None,
            "preferences": [],
        }
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                """SELECT * FROM facts 
                   WHERE superseded_by IS NULL 
                   ORDER BY confidence DESC, updated_at DESC, created_at DESC"""
            )
            rows = cur.fetchall()
            facts = [
                Fact(
                    fact_id=r["fact_id"],
                    subject=r["subject"],
                    statement=r["statement"],
                    confidence=r["confidence"],
                    source_event=r["source_event"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    superseded_by=r["superseded_by"],
                    embedded=r["embedded"],
                )
                for r in rows
            ]

        for f in facts:
            subj = f.subject.lower()
            stmt = f.statement
            if (subj == "user_name" or stmt.lower().startswith("user name:")) and profile["name"] is None:
                val = stmt.split(":", 1)[1].strip() if ":" in stmt else stmt
                if val.lower() not in {"ahh", "ahhh"}:
                    profile["name"] = val
            elif (subj == "preferred_address" or stmt.lower().startswith("preferred address:") or stmt.lower().startswith("call me:")) and profile["preferred_address"] is None:
                val = stmt.split(":", 1)[1].strip() if ":" in stmt else stmt
                val = re.sub(r"\(.*?\)", "", val).strip()
                if val.lower() not in {"ahh", "ahhh"}:
                    profile["preferred_address"] = val
            elif (subj == "relationship" or stmt.lower().startswith("relationship:") or "creator_claim" in subj) and profile["relationship"] is None:
                val = stmt.split(":", 1)[1].strip() if ":" in stmt else stmt
                profile["relationship"] = val
            elif subj.startswith("user_preference") or stmt.lower().startswith("user preference:"):
                val = stmt.split(":", 1)[1].strip() if ":" in stmt else stmt
                if val not in profile["preferences"]:
                    profile["preferences"].append(val)
        return profile

    def _set_authoritative_identity_fact(
        self,
        cur: sqlite3.Cursor,
        field: str,
        value: str,
        source_event: Optional[str],
    ) -> Tuple[Fact, List[str]]:
        """Upsert one canonical identity field using the caller's transaction."""
        is_name = field == "user_name"
        canonical_subject = "user_name" if is_name else "preferred_address"
        cleaned = value.strip()
        statement = (
            f"User Name: {cleaned}"
            if is_name
            else f"Preferred Address: {cleaned} (Always address the user as {cleaned})"
        )
        cur.execute(
            "SELECT * FROM facts WHERE superseded_by IS NULL "
            "ORDER BY confidence DESC, updated_at DESC, created_at DESC, fact_id DESC"
        )
        active = cur.fetchall()
        candidates = []
        for row in active:
            subject = (row["subject"] or "").lower()
            old_statement = row["statement"] or ""
            old_lower = old_statement.lower()
            is_field = (
                subject == "user_name" or old_lower.startswith("user name:")
                if is_name
                else subject == "preferred_address"
                or old_lower.startswith("preferred address:")
                or old_lower.startswith("call me:")
            )
            if is_field:
                old_value = old_statement.split(":", 1)[1].strip() if ":" in old_statement else old_statement
                old_value = re.sub(r"\s*\(.*?\)\s*$", "", old_value).strip()
                candidates.append((row, old_value))

        canonical = next(
            (row for row, old_value in candidates if old_value.casefold() == cleaned.casefold()),
            None,
        )
        fact_id = canonical["fact_id"] if canonical else f"fact_{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}"
        now_iso = datetime.now().isoformat()
        superseded_statements: List[str] = []

        for row, _old_value in candidates:
            if canonical and row["fact_id"] == fact_id:
                continue
            cur.execute(
                "UPDATE facts SET superseded_by = ?, updated_at = ?, embedded = 1 WHERE fact_id = ?",
                (fact_id, now_iso, row["fact_id"]),
            )
            superseded_statements.append(row["statement"])

        if canonical:
            cur.execute(
                """UPDATE facts SET subject = ?, statement = ?, confidence = 1.0,
                   source_event = COALESCE(?, source_event), updated_at = ?, embedded = 0
                   WHERE fact_id = ?""",
                (canonical_subject, statement, source_event, now_iso, fact_id),
            )
            created_at = canonical["created_at"]
            stored_source_event = source_event or canonical["source_event"]
        else:
            cur.execute(
                """INSERT INTO facts
                   (fact_id, subject, statement, confidence, source_event, created_at, updated_at, superseded_by, embedded)
                   VALUES (?, ?, ?, 1.0, ?, ?, ?, NULL, 0)""",
                (fact_id, canonical_subject, statement, source_event, now_iso, now_iso),
            )
            created_at = now_iso
            stored_source_event = source_event

        return Fact(
            fact_id=fact_id,
            subject=canonical_subject,
            statement=statement,
            confidence=1.0,
            source_event=stored_source_event,
            created_at=created_at,
            updated_at=now_iso,
            superseded_by=None,
            embedded=0,
        ), superseded_statements

    def set_authoritative_preferred_address(
        self, address: str, source_event: Optional[str] = None
    ) -> Tuple[Fact, List[str]]:
        """Set authoritative preferred address and supersede conflicting active address records."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            authoritative_fact, superseded_statements = self._set_authoritative_identity_fact(
                cur, "preferred_address", address, source_event
            )
            conn.commit()
            return authoritative_fact, superseded_statements

    def get_superseded_fact_ids(self, superseded_by: str) -> List[str]:
        """Return fact IDs superseded by a given target ID/label."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT fact_id FROM facts WHERE superseded_by = ?", (superseded_by,))
            return [r["fact_id"] for r in cur.fetchall()]

    def is_fact_active(self, fact_id: str) -> bool:
        """Check whether a fact exists and is active (not superseded or deleted)."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM facts WHERE fact_id = ? AND superseded_by IS NULL", (fact_id,))
            return cur.fetchone() is not None

    def delete_preferred_address_records(self) -> Tuple[List[str], List[str]]:
        """Supersede/deactivate all active preferred address records. Returns (statements, fact_ids)."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM facts WHERE superseded_by IS NULL")
            removed_stmts: List[str] = []
            removed_ids: List[str] = []
            now_iso = datetime.now().isoformat()
            for r in cur.fetchall():
                subj = r["subject"].lower()
                stmt = r["statement"]
                if (
                    subj == "preferred_address"
                    or stmt.lower().startswith("preferred address:")
                    or stmt.lower().startswith("call me:")
                ):
                    cur.execute(
                        "UPDATE facts SET superseded_by = ?, updated_at = ?, embedded = 1 WHERE fact_id = ?",
                        ("deleted", now_iso, r["fact_id"]),
                    )
                    removed_stmts.append(stmt)
                    removed_ids.append(r["fact_id"])
            conn.commit()
            return removed_stmts, removed_ids

    def delete_preferred_address(self) -> List[str]:
        """Supersede/deactivate all active preferred address records."""
        stmts, _ = self.delete_preferred_address_records()
        return stmts

    def set_authoritative_name(
        self, name: str, source_event: Optional[str] = None
    ) -> Tuple[Fact, List[str]]:
        """Set authoritative user name and supersede all other conflicting name records."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            authoritative_fact, superseded_statements = self._set_authoritative_identity_fact(
                cur, "user_name", name, source_event
            )
            # An obsolete "Ahh" preferred address was previously also cleared
            # by name correction. Keep that legacy cleanup narrowly scoped.
            cur.execute(
                """UPDATE facts SET superseded_by = ?, updated_at = ?, embedded = 1
                   WHERE superseded_by IS NULL AND subject = 'preferred_address'
                   AND lower(statement) LIKE '%ahh%'""",
                (authoritative_fact.fact_id, authoritative_fact.updated_at),
            )
            conn.commit()
            return authoritative_fact, superseded_statements

    def set_authoritative_identity_profile(
        self,
        name: str,
        preferred_address: str,
        source_event: Optional[str] = None,
    ) -> Tuple[Fact, List[str], Fact, List[str]]:
        """Update both identity fields atomically while preserving other memories."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                name_fact, superseded_names = self._set_authoritative_identity_fact(
                    cur, "user_name", name, source_event
                )
                address_fact, superseded_addresses = self._set_authoritative_identity_fact(
                    cur, "preferred_address", preferred_address, source_event
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return name_fact, superseded_names, address_fact, superseded_addresses

    def delete_all_names_records(self) -> Tuple[List[str], List[str]]:
        """Supersede/delete all active name records. Returns (statements, fact_ids)."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM facts WHERE superseded_by IS NULL")
            removed_stmts: List[str] = []
            removed_ids: List[str] = []
            now_iso = datetime.now().isoformat()
            for r in cur.fetchall():
                subj = r["subject"].lower()
                stmt = r["statement"]
                if subj == "user_name" or stmt.lower().startswith("user name:"):
                    cur.execute(
                        "UPDATE facts SET superseded_by = ?, updated_at = ?, embedded = 1 WHERE fact_id = ?",
                        ("deleted", now_iso, r["fact_id"]),
                    )
                    removed_stmts.append(stmt)
                    removed_ids.append(r["fact_id"])
            conn.commit()
            return removed_stmts, removed_ids

    def delete_all_names(self) -> List[str]:
        """Supersede/delete all active name records."""
        stmts, _ = self.delete_all_names_records()
        return stmts

    def get_name_records(self) -> Dict[str, List[str]]:
        """Return active and historical name records."""
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                """SELECT statement, superseded_by FROM facts
                   WHERE subject = 'user_name' OR statement LIKE 'User Name:%'
                   ORDER BY updated_at DESC, created_at DESC, fact_id DESC"""
            )
            records: Dict[str, List[str]] = {"active": [], "historical": []}
            for stmt, sup in cur.fetchall():
                if sup is None:
                    records["active"].append(stmt)
                else:
                    records["historical"].append(stmt)
            return records

    def get_unembedded_facts(self, limit: int = 50) -> List[Fact]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM facts WHERE embedded = 0 AND superseded_by IS NULL ORDER BY updated_at ASC LIMIT ?",
                (limit,),
            )
            return [
                Fact(
                    fact_id=r["fact_id"],
                    subject=r["subject"],
                    statement=r["statement"],
                    confidence=r["confidence"],
                    source_event=r["source_event"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    superseded_by=r["superseded_by"],
                    embedded=r["embedded"],
                )
                for r in cur.fetchall()
            ]

    def mark_facts_embedded(self, fact_ids: List[str]) -> None:
        if not fact_ids:
            return
        with self._lock:
            conn = self._get_connection()
            placeholders = ",".join("?" for _ in fact_ids)
            conn.execute(
                f"UPDATE facts SET embedded = 1 WHERE fact_id IN ({placeholders})",
                fact_ids,
            )
            conn.commit()

    # ---------------- Summaries ---------------- #

    def insert_summary(self, summary: SummaryRecord) -> str:
        text = redact_secrets(summary.text) if self.redact else summary.text
        with self._lock:
            conn = self._get_connection()
            conn.execute(
                """
                INSERT OR REPLACE INTO summaries
                (summary_id, scope, covers_from, covers_to, text, embedded)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.summary_id,
                    summary.scope,
                    summary.covers_from,
                    summary.covers_to,
                    text,
                    summary.embedded,
                ),
            )
            conn.commit()
        return summary.summary_id

    def get_summary(self, summary_id: str) -> Optional[SummaryRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM summaries WHERE summary_id = ?", (summary_id,))
            row = cur.fetchone()
            if not row:
                return None
            return SummaryRecord(
                summary_id=row["summary_id"],
                scope=row["scope"],
                covers_from=row["covers_from"],
                covers_to=row["covers_to"],
                text=row["text"],
                embedded=row["embedded"],
            )

    def get_unembedded_summaries(self, limit: int = 50) -> List[SummaryRecord]:
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM summaries WHERE embedded = 0 ORDER BY summary_id ASC LIMIT ?",
                (limit,),
            )
            return [
                SummaryRecord(
                    summary_id=r["summary_id"],
                    scope=r["scope"],
                    covers_from=r["covers_from"],
                    covers_to=r["covers_to"],
                    text=r["text"],
                    embedded=r["embedded"],
                )
                for r in cur.fetchall()
            ]

    def mark_summaries_embedded(self, summary_ids: List[str]) -> None:
        if not summary_ids:
            return
        with self._lock:
            conn = self._get_connection()
            placeholders = ",".join("?" for _ in summary_ids)
            conn.execute(
                f"UPDATE summaries SET embedded = 1 WHERE summary_id IN ({placeholders})",
                summary_ids,
            )
            conn.commit()

    # ---------------- Forgetting & Resetting ---------------- #

    def delete_by_id(self, memory_id: str) -> bool:
        """Delete a record from any authoritative table by its ID."""
        with self._lock:
            conn = self._get_connection()
            deleted = False
            for table, id_col in [
                ("conversation_messages", "message_id"),
                ("task_results", "result_id"),
                ("tasks", "task_id"),
                ("facts", "fact_id"),
                ("summaries", "summary_id"),
                ("interaction_rules", "rule_id"),
                ("agent_events", "event_id"),
                ("conversations", "session_id"),
            ]:
                cur = conn.execute(f"DELETE FROM {table} WHERE {id_col} = ?", (memory_id,))
                if cur.rowcount > 0:
                    deleted = True
            conn.commit()
            return deleted

    def reset_all_embedded_flags(self) -> None:
        """Reset all embedded flags to 0 to trigger a full reindex."""
        with self._lock:
            conn = self._get_connection()
            conn.execute("UPDATE conversation_messages SET embedded = 0")
            conn.execute("UPDATE tasks SET embedded = 0")
            conn.execute("UPDATE facts SET embedded = 0 WHERE superseded_by IS NULL")
            conn.execute("UPDATE facts SET embedded = 1 WHERE superseded_by IS NOT NULL")
            conn.execute("UPDATE summaries SET embedded = 0")
            conn.commit()

    def checkpoint_wal(self) -> None:
        """Execute WAL checkpoint to flush WAL logs cleanly into database file."""
        with self._lock:
            conn = self._get_connection()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.commit()

    def reset_profile_facts_records(self) -> Tuple[int, List[str]]:
        """Deactivate/supersede all profile facts (names, addresses, preferences, claims). Returns (count, fact_ids)."""
        now_iso = datetime.now().isoformat()
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute(
                """SELECT fact_id FROM facts 
                   WHERE superseded_by IS NULL 
                   AND (subject IN ('user_name', 'preferred_address', 'relationship', 'creator_claim', 'preference')
                        OR subject LIKE 'preference:%'
                        OR subject LIKE 'preference_%'
                        OR subject LIKE 'user_preference%'
                        OR statement LIKE 'User Name:%'
                        OR statement LIKE 'Preferred Address:%'
                        OR statement LIKE 'User Preference:%'
                        OR statement LIKE 'Call me:%')"""
            )
            fact_ids = [r["fact_id"] for r in cur.fetchall()]
            if fact_ids:
                placeholders = ",".join("?" for _ in fact_ids)
                conn.execute(
                    f"UPDATE facts SET superseded_by = 'user_reset', updated_at = ?, embedded = 1 WHERE fact_id IN ({placeholders})",
                    (now_iso, *fact_ids),
                )
                conn.commit()
            return len(fact_ids), fact_ids

    def reset_profile_facts(self) -> int:
        """Deactivate/supersede all profile facts (names, addresses, preferences, claims)."""
        count, _ = self.reset_profile_facts_records()
        return count

    def reset_interaction_rules_records(self) -> Tuple[int, List[str]]:
        """Deactivate/supersede all interaction rules. Returns (count, fact_ids)."""
        now_iso = datetime.now().isoformat()
        with self._lock:
            conn = self._get_connection()
            cur = conn.cursor()

            # Deactivate in interaction_rules table
            cur.execute("SELECT rule_id FROM interaction_rules WHERE is_active = 1")
            rule_ids = [r["rule_id"] for r in cur.fetchall()]
            if rule_ids:
                placeholders = ",".join("?" for _ in rule_ids)
                conn.execute(
                    f"UPDATE interaction_rules SET is_active = 0, updated_at = ? WHERE rule_id IN ({placeholders})",
                    (now_iso, *rule_ids),
                )

            # Deactivate in facts table
            cur.execute(
                """SELECT fact_id FROM facts 
                   WHERE superseded_by IS NULL 
                   AND (subject LIKE 'interaction_rule%' OR statement LIKE 'When %user sends%')"""
            )
            fact_ids = [r["fact_id"] for r in cur.fetchall()]
            if fact_ids:
                placeholders = ",".join("?" for _ in fact_ids)
                conn.execute(
                    f"UPDATE facts SET superseded_by = 'user_reset', updated_at = ?, embedded = 1 WHERE fact_id IN ({placeholders})",
                    (now_iso, *fact_ids),
                )
            conn.commit()
            total_count = len(rule_ids) + len(fact_ids)
            return total_count, rule_ids + fact_ids

    def reset_interaction_rules(self) -> int:
        """Deactivate/supersede all interaction rules."""
        count, _ = self.reset_interaction_rules_records()
        return count

    def reset_history_records(self) -> Dict[str, int]:
        """Delete episodic conversation events, tasks, and summaries."""
        with self._lock:
            conn = self._get_connection()
            c_events = conn.execute("DELETE FROM conversation_messages").rowcount
            conn.execute("DELETE FROM task_results")
            c_tasks = conn.execute("DELETE FROM tasks").rowcount
            c_summaries = conn.execute("DELETE FROM summaries").rowcount
            c_agent_events = conn.execute("DELETE FROM agent_events").rowcount
            conn.commit()
            return {
                "events_deleted": c_events,
                "tasks_deleted": c_tasks,
                "summaries_deleted": c_summaries,
                "agent_events_deleted": c_agent_events,
            }

    def clear_all_data(self) -> None:
        """Safely delete all table contents (useful for test resets)."""
        with self._lock:
            conn = self._get_connection()
            conn.execute("DELETE FROM conversation_messages")
            conn.execute("DELETE FROM task_results")
            conn.execute("DELETE FROM tasks")
            conn.execute("DELETE FROM facts")
            conn.execute("DELETE FROM interaction_rules")
            conn.execute("DELETE FROM agent_events")
            conn.execute("DELETE FROM summaries")
            conn.execute("DELETE FROM conversations")
            conn.commit()
