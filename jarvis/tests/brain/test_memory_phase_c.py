"""Phase C Automated Test Suite: Conversation Memory Persistence.

Verifies:
1. Brain interaction path automatically creates conversation sessions in `conversations`.
2. User inputs and assistant responses persist to `conversation_messages`.
3. Strict session association: messages are bound to their respective `session_id`.
4. Chronological ordering: turns are logged and retrieved in exact dialogue order.
5. Secret redaction: sensitive tokens/keys are redacted before persisting to disk.
6. Independent SQLite inspection: verifies actual database contents via separate connection.
7. Multi-session isolation: multiple conversations coexist without cross-contamination.
"""

from __future__ import annotations

import gc
import sqlite3
import tempfile
import time
from pathlib import Path

import pytest

from jarvis.brain.brain import JarvisBrain
from jarvis.memory.config import MemoryConfig
from jarvis.memory.service import MemoryService


@pytest.fixture
def temp_memory_dir():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        yield Path(tmp_dir)
        gc.collect()


class TestMemoryPhaseCConversationMemory:
    """Phase C: Conversation Memory & Session Association."""

    def test_brain_persists_user_and_assistant_turns(self, temp_memory_dir: Path):
        """Verify processing user input through Brain records user and assistant turns in conversation_messages."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)
        brain = JarvisBrain(memory_service=service)

        try:
            session_id = brain.session_id
            assert session_id is not None
            assert session_id != "default_session"

            # Send input through normal Brain interface
            decision = brain.process("Hello Jarvis")
            assert decision.response_text is not None

            # Retrieve messages through MemoryService
            messages = service.get_session_messages(session_id)
            assert len(messages) >= 2

            user_msgs = [m for m in messages if m.role == "user"]
            asst_msgs = [m for m in messages if m.role == "assistant"]

            assert len(user_msgs) >= 1
            assert user_msgs[0].content == "Hello Jarvis"
            assert user_msgs[0].session_id == session_id

            assert len(asst_msgs) >= 1
            assert asst_msgs[0].content == decision.response_text
            assert asst_msgs[0].session_id == session_id

            # Verify directly with independent SQLite connection
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()

            # Check conversation record
            cur.execute("SELECT session_id, started_at FROM conversations WHERE session_id = ?", (session_id,))
            conv_row = cur.fetchone()
            assert conv_row is not None
            assert conv_row[0] == session_id

            # Check conversation_messages records
            cur.execute(
                "SELECT role, content FROM conversation_messages WHERE session_id = ? ORDER BY ts ASC",
                (session_id,),
            )
            db_rows = cur.fetchall()
            assert len(db_rows) >= 2
            assert db_rows[0][0] == "user"
            assert db_rows[0][1] == "Hello Jarvis"
            assert db_rows[1][0] == "assistant"
            assert db_rows[1][1] == decision.response_text
            conn.close()
        finally:
            service.close()
            del brain
            del service
            gc.collect()

    def test_chronological_ordering_of_multi_turn_dialogue(self, temp_memory_dir: Path):
        """Verify multi-turn interactions maintain correct chronological ordering."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)
        brain = JarvisBrain(memory_service=service)

        try:
            session_id = brain.session_id

            turns = [
                ("Turn 1: Hey Jarvis", "hi"),
                ("Turn 2: What can you do?", "what can you do"),
                ("Turn 3: Good morning", "good morning"),
            ]

            for _, prompt in turns:
                brain.process(prompt)
                time.sleep(0.01)

            messages = service.get_session_messages(session_id)
            assert len(messages) >= 6

            # Verify timestamps are strictly monotonically non-decreasing
            timestamps = [m.ts for m in messages]
            for i in range(len(timestamps) - 1):
                assert timestamps[i] <= timestamps[i + 1], (
                    f"Timestamp order violated: {timestamps[i]} > {timestamps[i + 1]}"
                )

            # Verify alternating turn roles
            roles = [m.role for m in messages]
            assert roles[0] == "user"
            assert roles[1] == "assistant"
            assert roles[2] == "user"
            assert roles[3] == "assistant"
        finally:
            service.close()
            del brain
            del service
            gc.collect()

    def test_multi_session_isolation(self, temp_memory_dir: Path):
        """Verify distinct sessions keep their conversation histories cleanly isolated."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            # Session 1
            sid1 = service.start_session("session_alpha")
            service.log_turn(sid1, "user", "brain", "Message in session alpha")
            service.log_turn(sid1, "assistant", "brain", "Reply in session alpha")

            # Session 2
            sid2 = service.start_session("session_beta")
            service.log_turn(sid2, "user", "brain", "Message in session beta")
            service.log_turn(sid2, "assistant", "brain", "Reply in session beta")

            # Check messages in session 1
            msgs_s1 = service.get_session_messages("session_alpha")
            assert len(msgs_s1) == 2
            assert all(m.session_id == "session_alpha" for m in msgs_s1)
            assert "session alpha" in msgs_s1[0].content
            assert not any("session beta" in m.content for m in msgs_s1)

            # Check messages in session 2
            msgs_s2 = service.get_session_messages("session_beta")
            assert len(msgs_s2) == 2
            assert all(m.session_id == "session_beta" for m in msgs_s2)
            assert "session beta" in msgs_s2[0].content
            assert not any("session alpha" in m.content for m in msgs_s2)

            # Verify list_conversations returns both sessions
            convs = service.list_conversations()
            conv_ids = [c.session_id for c in convs]
            assert "session_alpha" in conv_ids
            assert "session_beta" in conv_ids
        finally:
            service.close()

    def test_secret_redaction_before_persistence(self, temp_memory_dir: Path):
        """Verify sensitive tokens and keys are automatically redacted before being saved to conversation_messages."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir, redact_secrets=True)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            fake_key = "sk-" + "a1b2c3d4e5f6" * 4
            input_text = f"My secret API key is {fake_key} please keep it safe"

            service.log_turn("sec_sess", "user", "brain", input_text)

            # Verify the message returned by service has key redacted
            msgs = service.get_session_messages("sec_sess")
            assert len(msgs) == 1
            assert fake_key not in msgs[0].content
            assert "[REDACTED_API_KEY]" in msgs[0].content

            # Verify raw SQLite content on disk does NOT contain the secret
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT content FROM conversation_messages WHERE session_id = 'sec_sess'")
            raw_content = cur.fetchone()[0]
            assert fake_key not in raw_content
            assert "[REDACTED_API_KEY]" in raw_content
            conn.close()
        finally:
            service.close()

    def test_conversation_end_and_status(self, temp_memory_dir: Path):
        """Verify end_session updates the ended_at timestamp on the conversation record."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            sid = service.start_session("sess_lifecycle")
            conv_before = service.db.get_session(sid)
            assert conv_before is not None
            assert conv_before.ended_at is None

            service.end_session(sid)

            conv_after = service.db.get_session(sid)
            assert conv_after is not None
            assert conv_after.ended_at is not None

            # Verify in independent connection
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT ended_at FROM conversations WHERE session_id = 'sess_lifecycle'")
            assert cur.fetchone()[0] is not None
            conn.close()
        finally:
            service.close()
