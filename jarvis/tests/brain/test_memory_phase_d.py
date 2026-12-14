"""Phase D Automated Test Suite: Facts & Authoritative Memory.

Verifies:
1. Creation and retrieval of structured factual memory in `facts`.
2. Fact supersession: old facts are marked superseded_by and omitted from active queries.
3. Strict separation: interaction rules are not stored as ordinary facts.
4. Deterministic precedence: confidence DESC, updated_at DESC, created_at DESC.
5. Brain integration: natural language identity updates supersede conflicting records.
6. Secret redaction: secrets are redacted prior to persisting into facts.
7. Independent SQLite verification: directly verifies raw table contents.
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
from jarvis.memory.models import Fact
from jarvis.memory.service import MemoryService


@pytest.fixture
def temp_memory_dir():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        yield Path(tmp_dir)
        gc.collect()


class TestMemoryPhaseDFactsAndAuthoritativeMemory:
    """Phase D: Facts and Authoritative Memory."""

    def test_fact_creation_and_retrieval(self, temp_memory_dir: Path):
        """Verify facts can be added and retrieved by subject."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            f1_id = service.add_fact("User works on AI systems", subject="user_work")
            f2_id = service.add_fact("Project is named Jarvis", subject="project_name")

            # Retrieve all active facts
            all_facts = service.get_facts()
            assert len(all_facts) >= 2
            stmts = [f.statement for f in all_facts]
            assert "User works on AI systems" in stmts
            assert "Project is named Jarvis" in stmts

            # Filter by subject
            work_facts = service.get_facts(subject="user_work")
            assert len(work_facts) == 1
            assert work_facts[0].statement == "User works on AI systems"

            # Verify in independent raw SQLite connection
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT subject, statement, confidence FROM facts WHERE fact_id = ?", (f1_id,))
            row = cur.fetchone()
            assert row is not None
            assert row[0] == "user_work"
            assert row[1] == "User works on AI systems"
            assert row[2] == 0.7
            conn.close()
        finally:
            service.close()

    def test_fact_supersession_lifecycle(self, temp_memory_dir: Path):
        """Verify superseding a fact deactivates the old fact while retaining history."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            # Add initial fact
            f1_id = service.add_fact("User lives in Chicago", subject="user_city", confidence=0.8)
            assert service.db.is_fact_active(f1_id) is True

            # Supersede with updated fact
            f2_id = service.add_fact("User relocated to San Francisco", subject="user_city", confidence=0.9)
            service.supersede_fact(f1_id, f2_id)

            # Verification: old fact is no longer active
            assert service.db.is_fact_active(f1_id) is False
            assert service.db.is_fact_active(f2_id) is True

            # get_facts must return only the active fact
            active_city_facts = service.get_facts(subject="user_city")
            assert len(active_city_facts) == 1
            assert active_city_facts[0].fact_id == f2_id
            assert active_city_facts[0].statement == "User relocated to San Francisco"

            # Independent SQLite check verifies superseded_by pointer
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT superseded_by FROM facts WHERE fact_id = ?", (f1_id,))
            assert cur.fetchone()[0] == f2_id
            conn.close()
        finally:
            service.close()

    def test_interaction_rules_isolated_from_facts(self, temp_memory_dir: Path):
        """Ensure interaction rules are strictly stored in interaction_rules table and NOT in facts."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)
        brain = JarvisBrain(memory_service=service)

        try:
            # 1. Add an ordinary fact
            service.add_fact("User prefers dark mode", subject="preference")

            # 2. Add an interaction rule via Brain
            brain.process("If I say ping, reply with pong.")

            # 3. Add an interaction rule directly via service
            service.add_interaction_rule("status", "operational")

            # 4. Verify get_facts does not return interaction rules
            facts = service.get_facts()
            for f in facts:
                assert not f.subject.startswith("interaction_rule"), (
                    f"Rule found in facts table: {f.subject}"
                )
                assert "when user sends" not in f.statement.lower()

            # 5. Raw SQLite inspection: check facts table has NO interaction_rule subjects
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM facts WHERE subject LIKE 'interaction_rule%'")
            count = cur.fetchone()[0]
            assert count == 0, "Interaction rules leaked into facts table!"

            # Check interaction_rules table has the 2 rules
            cur.execute("SELECT COUNT(*) FROM interaction_rules WHERE is_active = 1")
            rule_count = cur.fetchone()[0]
            assert rule_count == 2
            conn.close()
        finally:
            service.close()
            del brain
            del service
            gc.collect()

    def test_deterministic_precedence_ordering(self, temp_memory_dir: Path):
        """Verify identity profile uses deterministic precedence (confidence DESC, updated_at DESC, created_at DESC)."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            # Insert lower-confidence fact
            service.db.insert_or_update_fact(
                Fact(
                    fact_id="name_low",
                    subject="user_name",
                    statement="User Name: John",
                    confidence=0.5,
                    created_at="2026-10-17T10:00:00",
                    updated_at="2026-10-17T10:00:00",
                )
            )

            # Insert higher-confidence fact
            service.db.insert_or_update_fact(
                Fact(
                    fact_id="name_high",
                    subject="user_name",
                    statement="User Name: Jonathan",
                    confidence=0.9,
                    created_at="2026-10-17T09:00:00",
                    updated_at="2026-10-17T09:00:00",
                )
            )

            # Profile resolution must choose the higher-confidence name regardless of insertion/row order
            profile = service.get_identity_profile()
            assert profile["name"] == "Jonathan"

            # Now insert a tied-confidence (0.9) fact with newer updated_at timestamp
            service.db.insert_or_update_fact(
                Fact(
                    fact_id="name_newer",
                    subject="user_name",
                    statement="User Name: Jack",
                    confidence=0.9,
                    created_at="2026-10-17T11:00:00",
                    updated_at="2026-10-17T11:00:00",
                )
            )

            profile2 = service.get_identity_profile()
            assert profile2["name"] == "Jack", "Newer updated_at must win when confidence is equal"
        finally:
            service.close()

    def test_authoritative_name_change_through_brain(self, temp_memory_dir: Path):
        """Verify Brain user name changes update authoritative memory and supersede older name records."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)
        brain = JarvisBrain(memory_service=service)

        try:
            # Set first name
            dec1 = brain.process("My name is Alice")
            assert "I'll remember that your name is Alice" in dec1.response_text
            assert service.get_identity_profile()["name"] == "Alice"

            # Set new name - supersedes Alice
            dec2 = brain.process("Call me Bob, that's my real name")
            # Or explicit name update
            dec2 = brain.process("My name is Bob")
            assert "I'll remember that your name is Bob" in dec2.response_text
            assert service.get_identity_profile()["name"] == "Bob"

            # Independent SQLite check: Alice's record is superseded
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT statement, superseded_by FROM facts WHERE subject = 'user_name'")
            rows = cur.fetchall()
            assert len(rows) >= 2

            alice_row = [r for r in rows if "Alice" in r[0]][0]
            bob_row = [r for r in rows if "Bob" in r[0]][0]

            assert alice_row[1] is not None, "Alice record must be superseded!"
            assert bob_row[1] is None, "Bob record must be active!"
            conn.close()
        finally:
            service.close()
            del brain
            del service
            gc.collect()

    def test_secret_redaction_in_facts(self, temp_memory_dir: Path):
        """Verify secrets in statements are redacted before persistence into facts."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir, redact_secrets=True)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            fake_token = "ghp_" + "1234567890abcdef" * 2
            fact_id = service.add_fact(f"GitHub token is {fake_token}", subject="auth_token")

            # Check retrieved fact
            fact = service.db.get_fact(fact_id)
            assert fact is not None
            assert fake_token not in fact.statement
            assert "[REDACTED_API_KEY]" in fact.statement

            # Check raw SQLite
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT statement FROM facts WHERE fact_id = ?", (fact_id,))
            raw_statement = cur.fetchone()[0]
            assert fake_token not in raw_statement
            conn.close()
        finally:
            service.close()
