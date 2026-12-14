"""Phase B Automated Test Suite: Interaction Rules Rebuild & Restart Persistence.

Verifies:
1. Natural language rule creation: trigger and response extraction.
2. Incomplete or ambiguous rule instructions ask for clarification.
3. Rule is validated and saved directly into the `interaction_rules` table.
4. Transaction guarantee: failed DB write produces an error message, never false success.
5. Deterministic matching: trigger exact match returns configured response without LLM.
6. Consistent duplicate handling: re-adding a rule with the same trigger updates it without duplicates.
7. Deleting a rule deactivates it in `interaction_rules`.
8. Mandatory real persistence across process restarts:
   - Create rule in Brain instance 1.
   - Verify in independent read-only SQLite connection.
   - Terminate Brain 1.
   - Start fresh Brain instance 2 on the exact same database.
   - Send trigger, verify persisted response.
"""

from __future__ import annotations

import gc
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jarvis.brain.brain import JarvisBrain
from jarvis.memory.config import MemoryConfig
from jarvis.memory.models import InteractionRuleRecord
from jarvis.memory.service import MemoryService


@pytest.fixture
def temp_memory_dir():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        yield Path(tmp_dir)
        gc.collect()


class TestMemoryPhaseBInteractionRules:
    """Phase B: Interaction Rules & Persistence Across Restarts."""

    def test_rule_saved_to_interaction_rules_table(self, temp_memory_dir: Path):
        """Verify adding an interaction rule writes directly to interaction_rules table."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            rule = service.add_interaction_rule("status check", "All systems nominal.")
            assert rule.trigger == "status check"
            assert rule.response == "All systems nominal."
            assert rule.is_active == 1

            # Verify with independent SQLite connection
            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute(
                "SELECT trigger, response, is_active FROM interaction_rules WHERE trigger_lower = 'status check'"
            )
            row = cur.fetchone()
            assert row is not None
            assert row[0] == "status check"
            assert row[1] == "All systems nominal."
            assert row[2] == 1
            conn.close()
        finally:
            service.close()

    def test_duplicate_rules_handled_consistently(self, temp_memory_dir: Path):
        """Verify re-adding a rule with the same trigger updates the existing rule rather than duplicating."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            service.add_interaction_rule("ping", "pong 1")
            service.add_interaction_rule("PING", "pong 2")

            # Check dedicated records
            rules = service.db.get_interaction_rule_records(active_only=True)
            assert len(rules) == 1
            assert rules[0].trigger_lower == "ping"
            assert rules[0].response == "pong 2"

            # Check via service retrieval
            retrieved = service.get_interaction_rules()
            assert len(retrieved) == 1
            assert retrieved[0]["response"] == "pong 2"
        finally:
            service.close()

    def test_failed_database_write_never_produces_false_success(self, temp_memory_dir: Path):
        """Verify if database transaction fails, Brain reports error rather than false success."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            # Mock add_interaction_rule to raise an error simulating DB failure
            service.add_interaction_rule = MagicMock(side_effect=sqlite3.OperationalError("disk I/O error"))

            brain = JarvisBrain(memory_service=service)
            decision = brain.process("If I say boom, reply with crash.")

            assert "Database write failed" in decision.response_text
            assert "Rule saved" not in decision.response_text
        finally:
            service.close()

    def test_clarification_on_incomplete_or_ambiguous_rules(self, temp_memory_dir: Path):
        """Verify incomplete rule requests prompt for clarification."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)
        brain = JarvisBrain(memory_service=service)

        try:
            for phrase in ["create a rule", "can u add a rule", "add a rule please"]:
                decision = brain.process(phrase)
                assert decision.intent == "clarification_needed"
                assert "clarify the trigger" in decision.response_text.lower()
        finally:
            service.close()

    def test_rule_deletion_deactivates_in_database(self, temp_memory_dir: Path):
        """Verify deleting a rule deactivates it in interaction_rules table and prevents further matches."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)
        brain = JarvisBrain(memory_service=service)

        try:
            # 1. Create rule
            brain.process("If I say alpha, reply with beta.")
            dec1 = brain.process("alpha")
            assert dec1.response_text == "beta"

            # 2. Delete rule
            dec_del = brain.process("Delete the rule for alpha")
            assert "Rule removed: 'alpha'" in dec_del.response_text

            # 3. Verify in SQLite
            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute("SELECT is_active FROM interaction_rules WHERE trigger_lower = 'alpha'")
            row = cur.fetchone()
            assert row is not None
            assert row[0] == 0, "Rule should be marked inactive (is_active = 0)"
            conn.close()

            # 4. Trigger no longer matches the rule
            dec2 = brain.process("alpha")
            assert dec2.intent != "interaction_rule"
        finally:
            service.close()

    def test_full_lifecycle_and_persistence_across_restarts(self, temp_memory_dir: Path):
        """Mandatory real integration test:
        1. Start Jarvis with fresh database.
        2. Create rule through normal Brain interface.
        3. Inspect database using separate read-only SQLite connection.
        4. Stop Jarvis process.
        5. Start Jarvis again without deleting/reinitializing database.
        6. Send trigger through Brain, confirm persisted rule replies.
        7. Verify rule still exists after restart.
        """
        db_path = temp_memory_dir / "memory.db"

        # --- STEP 1: Process 1 initializes and creates the rule --- #
        config1 = MemoryConfig(data_dir=temp_memory_dir)
        service1 = MemoryService(config=config1, enable_background_worker=False)
        brain1 = JarvisBrain(memory_service=service1)

        # Create rule via natural language
        resp1 = brain1.process("If I say ping, reply with pong.")
        assert "Rule saved: When you send 'ping', I will reply with 'pong'." in resp1.response_text

        # Verify immediate match in process 1
        immediate_match = brain1.process("ping")
        assert immediate_match.intent == "interaction_rule"
        assert immediate_match.response_text == "pong"

        # --- STEP 2: Inspect via independent SQLite read connection --- #
        ro_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        cur = ro_conn.cursor()
        cur.execute(
            "SELECT rule_id, trigger, trigger_lower, response, is_active FROM interaction_rules WHERE trigger_lower = 'ping'"
        )
        row = cur.fetchone()
        assert row is not None, "Rule was not saved to interaction_rules table!"
        assert row[1] == "ping"
        assert row[2] == "ping"
        assert row[3] == "pong"
        assert row[4] == 1
        saved_rule_id = row[0]
        ro_conn.close()

        # --- STEP 3: Complete shutdown of Process 1 --- #
        service1.close()
        del brain1
        del service1
        gc.collect()

        # --- STEP 4: Start fresh Jarvis Process 2 against the same DB --- #
        config2 = MemoryConfig(data_dir=temp_memory_dir)
        service2 = MemoryService(config=config2, enable_background_worker=False)
        brain2 = JarvisBrain(memory_service=service2)

        try:
            # --- STEP 5: Send trigger through normal Brain interface --- #
            restart_match = brain2.process("ping")
            assert restart_match.intent == "interaction_rule"
            assert restart_match.response_text == "pong", (
                f"Expected 'pong', got '{restart_match.response_text}'"
            )

            # --- STEP 6: Verify rule still exists and last_matched_at was updated --- #
            ro_conn2 = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur2 = ro_conn2.cursor()
            cur2.execute(
                "SELECT rule_id, trigger, response, is_active, last_matched_at FROM interaction_rules WHERE rule_id = ?",
                (saved_rule_id,),
            )
            row2 = cur2.fetchone()
            assert row2 is not None
            assert row2[1] == "ping"
            assert row2[2] == "pong"
            assert row2[3] == 1
            assert row2[4] is not None, "last_matched_at should be recorded upon matching"
            ro_conn2.close()

            # --- STEP 7: Verify natural language variations work after restart --- #
            # e.g., Quoted trigger, capitalizations
            cap_match = brain2.process("PING")
            assert cap_match.response_text == "pong"

            # Create another rule with quotes and informal phrasing
            brain2.process('can u add a rule like whenever I say launch, respond with "All systems go!"')
            launch_match = brain2.process("launch")
            assert launch_match.response_text == "All systems go!"
        finally:
            service2.close()
            del brain2
            del service2
            gc.collect()

        # --- STEP 8: Verify both rules persisted across a second restart --- #
        service3 = MemoryService(config=MemoryConfig(data_dir=temp_memory_dir), enable_background_worker=False)
        brain3 = JarvisBrain(memory_service=service3)
        try:
            assert brain3.process("ping").response_text == "pong"
            assert brain3.process("launch").response_text == "All systems go!"
        finally:
            service3.close()
            del brain3
            del service3
            gc.collect()
