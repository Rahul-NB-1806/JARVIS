"""Automated Regression Suite for Live Database Discrepancy Investigation.

Tests Scenarios A through H strictly in isolated temporary databases:
- Test A: Legacy name migration (Ur vs Rahul supersession).
- Test B: Preferred address persistence (name & address independent across restart).
- Test C: Runtime extraction (saving preferred address to SQLite from natural phrasing).
- Test D: Database path consistency (service and repair script point to same DB).
- Test E: Unrelated facts preservation during repair.
- Test F: Safe dry run (makes zero modifications and creates no backup).
- Test G: Repair safety, backup creation, and rollback verification.
- Test H: Fresh-session retrieval without vector search dependence.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.memory import ConversationMemory
from jarvis.brain.models import AgentType, BrainDecision
from jarvis.memory.config import MemoryConfig
from jarvis.memory.models import Fact
from jarvis.memory.service import MemoryService
from scripts.repair_facts_dryrun import inspect_and_review


class FakeLLMForDiscrepancyTests:
    def interpret_intent(self, *, user_input, conversation_context="", system_context=""):
        from jarvis.brain.models import Complexity, ExecutionStrategy, IntentCategory, IntentInterpretation
        return IntentInterpretation(
            intent=IntentCategory.CONVERSATION,
            action=ExecutionStrategy.DIRECT,
            complexity=Complexity.LOW,
            requires_reasoning=False,
            requires_agent=False,
            agent=AgentType.NONE,
            confidence=0.95,
            reason="test direct response",
            needs_clarification=False,
            task=user_input,
            response_text="",
        )

    def generate_text(self, prompt="", system_prompt="", temperature=None):
        return "Understood, Sir."


# ---------------- Test A: Legacy name migration ---------------- #

def test_a_legacy_name_migration(tmp_path: Path):
    """Test A: A legacy user_name record with Ur is safely superseded by Rahul."""
    test_dir = tmp_path / "test_a"
    cfg = MemoryConfig(data_dir=test_dir, enable_background_indexing=False)
    service = MemoryService(config=cfg, enable_background_worker=False)

    try:
        # Pre-existing legacy fact
        legacy_fact = Fact(
            fact_id="legacy_fact_user_name",
            subject="user_name",
            statement="User Name: Ur",
            created_at="2026-10-10T19:49:31.936859",
            updated_at="2026-10-10T19:49:31.936859",
        )
        service.db.insert_or_update_fact(legacy_fact)

        # New explicit name correction establishes Rahul
        new_id = service.add_fact("User Name: Rahul", subject="user_name")

        # Verify Rahul is active and Ur is historical
        active = service.get_facts(subject="user_name")
        assert len(active) == 1
        assert active[0].fact_id == new_id
        assert "Rahul" in active[0].statement

        old = service.db.get_fact("legacy_fact_user_name")
        assert old is not None
        assert old.superseded_by == new_id

        profile = service.get_identity_profile()
        assert profile["name"] == "Rahul"
    finally:
        service.close()


# ---------------- Test B: Preferred address persistence ---------------- #

def test_b_preferred_address_persistence(tmp_path: Path):
    """Test B: Actual name (Rahul) and preferred address (Sir) persist independently across restarts."""
    test_dir = tmp_path / "test_b"
    cfg = MemoryConfig(data_dir=test_dir, enable_background_indexing=False)

    # Session 1: Store both facts
    service1 = MemoryService(config=cfg, enable_background_worker=False)
    service1.add_fact("User Name: Rahul", subject="user_name")
    service1.add_fact("Preferred Address: Sir (Always address the user as Sir)", subject="preferred_address")
    service1.close()

    # Session 2: Reopen using same database
    service2 = MemoryService(config=cfg, enable_background_worker=False)
    try:
        profile = service2.get_identity_profile()
        assert profile["name"] == "Rahul"
        assert profile["preferred_address"] == "Sir"

        active_facts = service2.get_facts()
        stmts = [f.statement for f in active_facts]
        assert any("Rahul" in s for s in stmts)
        assert any("Sir" in s for s in stmts)
    finally:
        service2.close()


# ---------------- Test C: Runtime extraction ---------------- #

def test_c_runtime_extraction_saves_preferred_address(tmp_path: Path):
    """Test C: Natural message establishing preferred address is persisted to SQLite."""
    test_dir = tmp_path / "test_c"
    mem_json = test_dir / "memory.json"
    cfg = MemoryConfig(data_dir=test_dir, enable_background_indexing=False)

    service = MemoryService(config=cfg, enable_background_worker=False)
    fake_llm = FakeLLMForDiscrepancyTests()
    conv_mem = ConversationMemory(persistence_file=mem_json, memory_service=service)

    brain = JarvisBrain(
        memory=conv_mem,
        memory_service=service,
    )
    brain.llm = fake_llm
    brain.router.semantic_classifier = fake_llm.interpret_intent

    try:
        # Message using exact historical phrasing
        brain.process("just say sir not rahul and i always treat u as a friend okay")

        # Verify fact was saved to SQLite persistence layer
        profile = service.get_identity_profile()
        assert profile["preferred_address"] == "Sir"
        assert profile["relationship"] is not None
        assert "friend" in profile["relationship"].lower()

        active_db_facts = service.get_facts(subject="preferred_address")
        assert len(active_db_facts) >= 1
        assert "Sir" in active_db_facts[0].statement
    finally:
        brain.close()
        service.close()


# ---------------- Test D: Database path consistency ---------------- #

def test_d_database_path_consistency(tmp_path: Path):
    """Test D: MemoryService and inspection utilities can be pointed to the exact same DB explicitly."""
    custom_dir = tmp_path / "custom_data_dir"
    cfg = MemoryConfig(data_dir=custom_dir, enable_background_indexing=False)
    service = MemoryService(config=cfg, enable_background_worker=False)

    try:
        service.add_fact("User Name: TestPath", subject="user_name")
        expected_db = custom_dir / "memory.db"
        assert service.db.db_path.resolve() == expected_db.resolve()
        assert expected_db.is_file()

        # Run inspect_and_review pointing to the exact same path
        inspect_and_review(expected_db, apply=False)
    finally:
        service.close()


# ---------------- Test E: Unrelated facts preservation ---------------- #

def test_e_unrelated_facts_remain_intact_during_repair(tmp_path: Path):
    """Test E: Repairing name contradiction does not alter unrelated facts, preferences, or rules."""
    test_dir = tmp_path / "test_e"
    cfg = MemoryConfig(data_dir=test_dir, enable_background_indexing=False)
    service = MemoryService(config=cfg, enable_background_worker=False)

    try:
        # Recreate live-like database state
        f_ur = service.db.insert_or_update_fact(
            Fact(
                fact_id="legacy_fact_user_name",
                subject="user_name",
                statement="User Name: Ur",
                created_at="2026-10-10T19:49:31.936859",
            )
        )
        f_pref1 = service.db.insert_or_update_fact(
            Fact(
                fact_id="legacy_fact_user_preference",
                subject="user_preference",
                statement="User Preference: I like dark mode",
                created_at="2026-10-10T19:49:31.936859",
            )
        )
        f_pref2 = service.db.insert_or_update_fact(
            Fact(
                fact_id="legacy_fact_explicit_fact",
                subject="explicit_fact",
                statement="Explicit Fact: I like dark mode.",
                created_at="2026-10-10T19:49:31.936859",
            )
        )
        f_proj = service.db.insert_or_update_fact(
            Fact(
                fact_id="fact_proj_1",
                subject="project:jarvis",
                statement="Project: Building Jarvis",
                created_at="2026-10-10T20:00:00.000000",
            )
        )
        f_rule = service.db.insert_or_update_fact(
            Fact(
                fact_id="fact_rule_1",
                subject="interaction_rule:ahh",
                statement="When user sends 'ahh', respond with 'Hell' first.",
                created_at="2026-10-10T20:01:00.000000",
            )
        )
        f_rahul = service.db.insert_or_update_fact(
            Fact(
                fact_id="fact_1791642842722_3b796a11",
                subject="user",
                statement="User Name: Rahul",
                created_at="2026-10-10T20:04:02.722578",
            )
        )

        service.close()

        # Run repair on the temporary database
        db_file = test_dir / "memory.db"
        inspect_and_review(db_file, apply=True, assume_yes=True)

        # Reopen and verify
        service2 = MemoryService(config=cfg, enable_background_worker=False)
        try:
            # Ur must be superseded
            assert service2.db.get_fact(f_ur).superseded_by == f_rahul

            # Rahul must be active
            assert service2.db.get_fact(f_rahul).superseded_by is None

            # All unrelated facts MUST remain active (superseded_by is None)
            assert service2.db.get_fact(f_pref1).superseded_by is None
            assert service2.db.get_fact(f_pref2).superseded_by is None
            assert service2.db.get_fact(f_proj).superseded_by is None
            assert service2.db.get_fact(f_rule).superseded_by is None
        finally:
            service2.close()
    finally:
        pass


# ---------------- Test F: Safe dry run ---------------- #

def test_f_safe_dry_run_makes_no_changes(tmp_path: Path):
    """Test F: Running audit without --apply makes zero modifications and creates no backup."""
    test_dir = tmp_path / "test_f"
    cfg = MemoryConfig(data_dir=test_dir, enable_background_indexing=False)
    service = MemoryService(config=cfg, enable_background_worker=False)

    try:
        service.db.insert_or_update_fact(
            Fact(fact_id="legacy_ur", subject="user_name", statement="User Name: Ur", created_at="2026-10-10T19:49:31")
        )
        service.db.insert_or_update_fact(
            Fact(fact_id="new_rahul", subject="user", statement="User Name: Rahul", created_at="2026-10-10T20:04:02")
        )
        service.close()

        db_file = test_dir / "memory.db"
        initial_mtime = db_file.stat().st_mtime_ns

        # Run dry run
        inspect_and_review(db_file, apply=False)

        # Verify no backup file was created
        bak_files = list(test_dir.glob("*.bak*"))
        assert len(bak_files) == 0

        # Re-check database state
        service2 = MemoryService(config=cfg, enable_background_worker=False)
        try:
            assert service2.db.get_fact("legacy_ur").superseded_by is None
            assert service2.db.get_fact("new_rahul").superseded_by is None
        finally:
            service2.close()
    finally:
        pass


# ---------------- Test G: Repair safety, backup, and rollback ---------------- #

def test_g_repair_safety_backup_and_rollback(tmp_path: Path):
    """Test G: Proposed repair creates a valid backup and can be rolled back safely."""
    test_dir = tmp_path / "test_g"
    cfg = MemoryConfig(data_dir=test_dir, enable_background_indexing=False)
    service = MemoryService(config=cfg, enable_background_worker=False)

    try:
        service.db.insert_or_update_fact(
            Fact(fact_id="legacy_ur", subject="user_name", statement="User Name: Ur", created_at="2026-10-10T19:49:31")
        )
        service.db.insert_or_update_fact(
            Fact(fact_id="new_rahul", subject="user", statement="User Name: Rahul", created_at="2026-10-10T20:04:02")
        )
        service.close()

        db_file = test_dir / "memory.db"

        # Apply repair
        inspect_and_review(db_file, apply=True, assume_yes=True)

        # 1. Verify safety backup exists
        bak_files = list(test_dir.glob("*.bak_*"))
        assert len(bak_files) == 1
        backup_path = bak_files[0]
        assert backup_path.is_file()

        # 2. Verify repaired DB state
        conn = sqlite3.connect(str(db_file))
        cur = conn.cursor()
        cur.execute("SELECT superseded_by FROM facts WHERE fact_id = 'legacy_ur'")
        assert cur.fetchone()[0] == "new_rahul"
        conn.close()

        # 3. Test Rollback: Restore backup file over db_file
        shutil.copy2(backup_path, db_file)
        conn_restored = sqlite3.connect(str(db_file))
        cur_r = conn_restored.cursor()
        cur_r.execute("SELECT superseded_by FROM facts WHERE fact_id = 'legacy_ur'")
        assert cur_r.fetchone()[0] is None  # Perfectly restored!
        conn_restored.close()
    finally:
        pass


# ---------------- Test H: Fresh-session retrieval ---------------- #

def test_h_fresh_session_retrieval_without_vector_store(tmp_path: Path):
    """Test H: Active name and address can be retrieved in a fresh session without vector search."""
    test_dir = tmp_path / "test_h"
    cfg = MemoryConfig(data_dir=test_dir, enable_background_indexing=False)

    # Session 1: Store facts
    service1 = MemoryService(config=cfg, enable_background_worker=False)
    service1.add_fact("User Name: Rahul", subject="user_name")
    service1.add_fact("Preferred Address: Sir (Always address the user as Sir)", subject="preferred_address")
    service1.close()

    # Session 2: Fresh session, vector store empty/mocked
    service2 = MemoryService(config=cfg, enable_background_worker=False)
    try:
        # Retrieve context directly from SQLite
        with patch.object(service2.retriever, "recall", return_value=([], 0.0)):
            ctx = service2.recall_prompt_context("who am i", include_facts=True)
            assert "User's actual name: Rahul" in ctx
            assert "Preferred form of address: Sir" in ctx
    finally:
        service2.close()
