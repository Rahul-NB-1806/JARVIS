"""Phase A Automated Test Suite: Memory Database Foundation.

Verifies:
1. Directory structure creation (data_dir, chroma, backups, logs).
2. Fresh SQLite initialization with all 10 authoritative tables and views.
3. Idempotent initialization without data loss across restarts.
4. Schema migrations tracking and metadata versioning.
5. Foreign keys, CASCADE deletes, and referential integrity.
6. Indexes and unique constraints.
7. Transaction boundaries and rollback handling.
8. Database integrity (PRAGMA integrity_check) and health checks.
9. Backward compatibility for legacy session/event/meta queries.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest

from jarvis.memory.config import MemoryConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.models import (
    AgentEventRecord,
    ConversationMessage,
    ConversationRecord,
    Fact,
    InteractionRuleRecord,
    SessionRecord,
    TaskRecord,
    TaskResultRecord,
)


@pytest.fixture
def temp_memory_dir():
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


class TestMemoryPhaseAFoundation:
    """Test suite for Phase A — Database foundation."""

    def test_directory_creation_automatic_and_configurable(self, temp_memory_dir: Path):
        """Verify .jarvis/memory directories are automatically created and configurable."""
        custom_base = temp_memory_dir / ".jarvis" / "memory"
        config = MemoryConfig(data_dir=custom_base)

        assert not custom_base.exists()
        config.ensure_directories()

        assert custom_base.exists()
        assert config.vector_dir.exists()
        assert config.backup_dir.exists()
        assert config.log_dir.exists()
        assert config.vector_dir == custom_base / "chroma"
        assert config.backup_dir == custom_base / "backups"
        assert config.log_dir == custom_base / "logs"

    def test_fresh_database_initialization_all_tables(self, temp_memory_dir: Path):
        """Verify all 10 required tables are created in fresh SQLite database."""
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)

        expected_tables = {
            "schema_migrations",
            "memory_metadata",
            "conversations",
            "conversation_messages",
            "interaction_rules",
            "facts",
            "tasks",
            "task_results",
            "agent_events",
            "summaries",
        }

        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cur.fetchall()}

        for tbl in expected_tables:
            assert tbl in tables, f"Expected table '{tbl}' was not created."

        # Check views
        cur.execute("SELECT name FROM sqlite_master WHERE type='view'")
        views = {row[0] for row in cur.fetchall()}
        for vw in {"meta", "sessions", "events"}:
            assert vw in views, f"Expected view '{vw}' was not created."

        conn.close()
        db.close()

    def test_idempotent_initialization_preserves_data(self, temp_memory_dir: Path):
        """Verify running initialization repeatedly never destroys existing data."""
        db_path = temp_memory_dir / "memory.db"

        # 1. Initialize and insert data across tables
        db1 = MemoryDB(db_path)
        try:
            db1.insert_session(SessionRecord(session_id="sess_100", title="Test Session"))
            db1.insert_event(
                ConversationMessage(
                    message_id="msg_100",
                    session_id="sess_100",
                    role="user",
                    agent="user",
                    content="Hello Jarvis",
                )
            )
            db1.insert_or_update_rule(
                InteractionRuleRecord(
                    rule_id="rule_100",
                    trigger="ping",
                    response="pong",
                )
            )
            db1.insert_or_update_fact(
                Fact(
                    fact_id="fact_100",
                    subject="user_name",
                    statement="User Name: Alice",
                )
            )
            db1.insert_or_replace_task(
                TaskRecord(
                    task_id="task_100",
                    session_id="sess_100",
                    agent="research",
                    kind="research",
                    request="Research quantum computing",
                    status="completed",
                    outcome="Done with results",
                )
            )
            db1.insert_agent_event(
                AgentEventRecord(
                    event_id="agtevt_100",
                    agent="research",
                    event_type="dispatch",
                    task_id="task_100",
                )
            )
        finally:
            db1.close()

        # 2. Re-initialize against the same file
        db2 = MemoryDB(db_path)
        try:
            # 3. Verify all records survived intact
            sess = db2.get_session("sess_100")
            assert sess is not None
            assert sess.title == "Test Session"

            events = db2.get_events_for_session("sess_100")
            assert len(events) == 1
            assert events[0].content == "Hello Jarvis"

            rules = db2.get_interaction_rule_records()
            assert len(rules) == 1
            assert rules[0].trigger == "ping"
            assert rules[0].response == "pong"

            facts = db2.get_active_facts(subject="user_name")
            assert len(facts) == 1
            assert facts[0].statement == "User Name: Alice"

            task = db2.get_task("task_100")
            assert task is not None
            assert task.status == "completed"

            task_res = db2.get_task_result("task_100")
            assert task_res is not None
            assert task_res.outcome == "Done with results"

            agt_events = db2.get_agent_events(agent="research")
            assert len(agt_events) == 1
            assert agt_events[0].task_id == "task_100"
        finally:
            db2.close()

    def test_schema_migrations_and_version_tracking(self, temp_memory_dir: Path):
        """Verify schema_migrations table records migration and metadata tracks schema_version."""
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)

        migrations = db.get_applied_migrations()
        assert len(migrations) == 1
        assert migrations[0]["version"] == 1
        assert migrations[0]["description"] == "001_initial_schema"
        assert migrations[0]["applied_at"] is not None

        assert db.get_schema_version() == "1.0"
        assert db.get_meta("schema_version") == "1.0"

        # Re-running init must not duplicate migration 1
        db._init_db()
        migrations2 = db.get_applied_migrations()
        assert len(migrations2) == 1

        db.close()

    def test_foreign_keys_and_referential_integrity(self, temp_memory_dir: Path):
        """Verify foreign keys are enforced and cascading deletes work as expected."""
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)

        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA foreign_keys = ON")

        # 1. Foreign key violation: inserting task_result for non-existent task must fail
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """INSERT INTO task_results (result_id, task_id, outcome, finished_at)
                   VALUES ('res_orphan', 'non_existent_task', 'success', '2026-10-17T00:00:00')"""
            )

        # 2. Foreign key violation: inserting conversation_messages for non-existent session
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """INSERT INTO conversation_messages (message_id, session_id, ts, role, agent, content)
                   VALUES ('msg_orphan', 'non_existent_sess', '2026-10-17T00:00:00', 'user', 'user', 'hi')"""
            )

        # 3. Cascading delete: deleting a conversation deletes its messages
        conn.execute(
            "INSERT INTO conversations (session_id, started_at) VALUES ('sess_fk', '2026-10-17T00:00:00')"
        )
        conn.execute(
            """INSERT INTO conversation_messages (message_id, session_id, ts, role, agent, content)
               VALUES ('msg_fk1', 'sess_fk', '2026-10-17T00:00:01', 'user', 'user', 'test cascade')"""
        )
        conn.commit()

        # Delete conversation
        conn.execute("DELETE FROM conversations WHERE session_id = 'sess_fk'")
        conn.commit()

        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM conversation_messages WHERE session_id = 'sess_fk'")
        assert cur.fetchone()[0] == 0, "CASCADE delete failed for conversation_messages"

        # 4. Cascading delete: deleting a task deletes its task_result
        conn.execute(
            """INSERT INTO tasks (task_id, agent, kind, request, status)
               VALUES ('task_fk', 'research', 'research', 'req', 'completed')"""
        )
        conn.execute(
            """INSERT INTO task_results (result_id, task_id, outcome, finished_at)
               VALUES ('res_fk', 'task_fk', 'ok', '2026-10-17T00:00:00')"""
        )
        conn.commit()

        conn.execute("DELETE FROM tasks WHERE task_id = 'task_fk'")
        conn.commit()

        cur.execute("SELECT COUNT(*) FROM task_results WHERE task_id = 'task_fk'")
        assert cur.fetchone()[0] == 0, "CASCADE delete failed for task_results"

        conn.close()
        db.close()

    def test_indexes_and_unique_constraints(self, temp_memory_dir: Path):
        """Verify required indexes and unique constraints are established."""
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)

        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='index'")
        indexes = {row[0] for row in cur.fetchall()}

        expected_indexes = {
            "idx_messages_session",
            "idx_messages_embedded",
            "idx_messages_ts",
            "idx_rules_trigger_lower",
            "idx_rules_active",
            "idx_facts_subject",
            "idx_facts_active",
            "idx_facts_embedded",
            "idx_tasks_session",
            "idx_tasks_status",
            "idx_tasks_embedded",
            "idx_task_results_task_id",
            "idx_agent_events_agent",
            "idx_agent_events_ts",
            "idx_agent_events_task_id",
            "idx_summaries_embedded",
        }

        for idx in expected_indexes:
            assert idx in indexes, f"Expected index '{idx}' was not found."

        # Unique constraint: task_id in task_results
        conn.execute(
            "INSERT INTO tasks (task_id, agent, kind, request, status) VALUES ('task_u', 'a', 'k', 'r', 'ok')"
        )
        conn.execute(
            "INSERT INTO task_results (result_id, task_id, outcome, finished_at) VALUES ('res_u1', 'task_u', 'ok', 'now')"
        )
        conn.commit()

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO task_results (result_id, task_id, outcome, finished_at) VALUES ('res_u2', 'task_u', 'dup', 'now')"
            )

        conn.close()
        db.close()

    def test_transaction_rollback_on_error(self, temp_memory_dir: Path):
        """Verify transaction rollback handles database errors cleanly without corrupting state."""
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)

        conn = db._get_connection()
        initial_count = conn.execute("SELECT COUNT(*) FROM interaction_rules").fetchone()[0]

        # Simulate a transaction block that fails midway
        try:
            with conn:
                conn.execute(
                    """INSERT INTO interaction_rules (rule_id, trigger, trigger_lower, response, created_at, updated_at)
                       VALUES ('r_rollback', 'test', 'test', 'resp', 'now', 'now')"""
                )
                # Intentionally trigger an integrity error
                conn.execute(
                    """INSERT INTO task_results (result_id, task_id, finished_at)
                       VALUES ('bad_res', 'non_existent_task', 'now')"""
                )
        except sqlite3.IntegrityError:
            pass

        # Verify rollback: rule was NOT committed
        final_count = conn.execute("SELECT COUNT(*) FROM interaction_rules").fetchone()[0]
        assert final_count == initial_count, "Transaction was not rolled back after error!"

        db.close()

    def test_database_integrity_and_health_checks(self, temp_memory_dir: Path):
        """Verify check_integrity and is_healthy."""
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)

        ok, msg = db.check_integrity()
        assert ok is True
        assert msg.lower() == "ok"
        assert db.is_healthy() is True

        db.close()

    def test_backward_compatibility_views(self, temp_memory_dir: Path):
        """Verify legacy queries targeting meta, sessions, and events views still work transparently."""
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)

        conn = sqlite3.connect(str(db_path))

        # 1. Meta view
        conn.execute("INSERT INTO meta (key, value) VALUES ('legacy_key', 'legacy_val')")
        conn.commit()
        val = conn.execute("SELECT value FROM meta WHERE key = 'legacy_key'").fetchone()[0]
        assert val == "legacy_val"
        val_underlying = conn.execute(
            "SELECT value FROM memory_metadata WHERE key = 'legacy_key'"
        ).fetchone()[0]
        assert val_underlying == "legacy_val"

        # 2. Sessions view
        conn.execute(
            "INSERT INTO sessions (session_id, started_at) VALUES ('legacy_sess', '2026-10-17T12:00:00')"
        )
        conn.commit()
        s_row = conn.execute("SELECT session_id FROM sessions WHERE session_id = 'legacy_sess'").fetchone()
        assert s_row is not None
        s_underlying = conn.execute(
            "SELECT session_id FROM conversations WHERE session_id = 'legacy_sess'"
        ).fetchone()
        assert s_underlying is not None

        # 3. Events view
        conn.execute(
            """INSERT INTO events (event_id, session_id, ts, role, agent, content, embedded)
               VALUES ('legacy_evt', 'legacy_sess', '2026-10-17T12:00:01', 'user', 'user', 'legacy text', 0)"""
        )
        conn.commit()
        e_row = conn.execute("SELECT content FROM events WHERE event_id = 'legacy_evt'").fetchone()
        assert e_row[0] == "legacy text"
        e_underlying = conn.execute(
            "SELECT content FROM conversation_messages WHERE message_id = 'legacy_evt'"
        ).fetchone()
        assert e_underlying[0] == "legacy text"

        conn.close()
        db.close()
