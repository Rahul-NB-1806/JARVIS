"""Comprehensive Regression Tests for Safe Memory Architecture.

Covers:
1. SQLite as single source of truth across restarts.
2. Prevention of stale JSON resurrecting deleted facts.
3. Strict guards against accidental memory extraction (quotes, hypotheticals, third party, casual remarks).
4. Permanent deletion and authoritative supersession of facts and rules.
5. Obsolete identity noise filtering in vector retrieval context.
6. Isolated WAL-checkpointed backup, manifest verification, and rollback restoration.
7. Scoped reset capabilities (profile, rules, history, all) tested exclusively in temporary storage.
8. Embedder timeout resilience.
"""

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.brain_llm import OllamaBrainLLM
from jarvis.brain.memory import ConversationMemory
from jarvis.brain.memory_intent import MemoryCategory, MemoryIntent, MemoryIntentInterpreter, MemoryOperation
from jarvis.brain.models import AgentType, BrainAction, BrainDecision
from jarvis.memory.backup import MemoryBackupManager
from jarvis.memory.config import MemoryConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.models import EventRecord, Fact, MemoryHit, TaskRecord, VectorRecord
from jarvis.memory.retrieve import MemoryRetriever
from jarvis.memory.service import MemoryService
from jarvis.memory.vector_store import BaseVectorStore, ChromaVectorStore


class MockVectorStore(BaseVectorStore):
    """In-memory vector store mock for isolated testing."""

    def __init__(self):
        self.vectors = {}
        self.deleted_keys = []

    def upsert(self, records):
        for r in records:
            self.vectors[r.id] = r

    def query(self, query_vector, top_k=5, where=None):
        hits = []
        for vid, r in list(self.vectors.items())[:top_k]:
            hits.append(
                MemoryHit(
                    memory_id=vid,
                    text=getattr(r, "document", str(r)),
                    score=0.9,
                    record_type="event",
                    source="vector",
                )
            )
        return hits

    def delete(self, ids=None, where=None):
        if ids:
            if isinstance(ids, dict):
                where = ids
                ids = None
            else:
                for i in ids:
                    self.deleted_keys.append(i)
                    self.vectors.pop(i, None)
        if where:
            to_del = []
            for vid, r in list(self.vectors.items()):
                meta = getattr(r, "metadata", {}) or {}
                match = True
                for k, v in where.items():
                    if meta.get(k) != v:
                        match = False
                        break
                if match:
                    to_del.append(vid)
            for vid in to_del:
                self.deleted_keys.append(vid)
                self.vectors.pop(vid, None)

    def count(self):
        return len(self.vectors)

    def reset(self):
        self.vectors.clear()


class TestSafeMemoryArchitecture(unittest.TestCase):
    """Tests executing exclusively in temporary directories without touching live user data."""

    def setUp(self):
        import gc
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.base_path = Path(self.tmp_dir.name)
        self.data_dir = self.base_path / "memory"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.json_file = self.base_path / ".jarvis_memory.json"

        self.config = MemoryConfig(
            data_dir=self.data_dir,
            enable_background_indexing=False,
        )
        self.db = MemoryDB(self.config.db_path)
        self.vector_store = MockVectorStore()
        self.service = MemoryService(
            config=self.config,
            db=self.db,
            vector_store=self.vector_store,
            enable_background_worker=False,
        )

    def tearDown(self):
        import gc
        try:
            self.service.close()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass
        gc.collect()
        try:
            self.tmp_dir.cleanup()
        except Exception:
            pass

    # =========================================================================
    # TASK 1 & 3: SQLite AS SINGLE SOURCE OF TRUTH & RESTART PERSISTENCE
    # =========================================================================

    def test_authoritative_sqlite_single_source_of_truth_on_restart(self):
        """Authoritative SQLite facts must win across restarts, and deleted facts must stay deleted."""
        conv_mem = ConversationMemory(
            persistence_file=self.json_file,
            memory_service=self.service,
            enable_persistence=True,
        )

        # 1. Set authoritative user name and preferred address
        conv_mem.set_authoritative_name("Rahul")
        conv_mem.set_authoritative_preferred_address("Sir")
        conv_mem.store_fact("user_preference:theme", "User Preference: dark mode")
        conv_mem.store_fact("interaction_rule:ping", "When user sends 'ping', respond with 'pong' first.")

        # Verify active facts in DB
        active_facts = self.service.get_facts()
        self.assertGreaterEqual(len(active_facts), 3)
        self.assertEqual(self.service.get_identity_profile().get("name"), "Rahul")
        self.assertEqual(self.service.get_identity_profile().get("preferred_address"), "Sir")

        # 2. Delete the rule and preferred address permanently
        self.service.delete_rule("ping")
        self.service.delete_preferred_address()

        # 3. Simulate process restart: instantiate fresh service and ConversationMemory pointing to the same DB
        fresh_db = MemoryDB(self.config.db_path)
        fresh_service = MemoryService(
            config=self.config,
            db=fresh_db,
            vector_store=self.vector_store,
            enable_background_worker=False,
        )
        fresh_conv_mem = ConversationMemory(
            persistence_file=self.json_file,
            memory_service=fresh_service,
            enable_persistence=True,
        )

        facts = fresh_conv_mem.get_facts()
        # Deleted rule and preferred address must NOT resurface
        self.assertNotIn("interaction_rule:ping", facts)
        self.assertNotIn("preferred_address", facts)
        # Active user name and preference must remain intact
        self.assertEqual(facts.get("user_name"), "Rahul")
        self.assertEqual(facts.get("user_preference:theme"), "User Preference: dark mode")
        fresh_service.close()

    def test_stale_json_cannot_override_authoritative_sqlite(self):
        """Stale or conflicting entries in .jarvis_memory.json must be overwritten by SQLite truth."""
        # Pre-populate JSON with stale data (e.g. obsolete 'Ahh' and deleted 'Bob')
        stale_data = {
            "facts": {
                "user_name": "Bob",
                "preferred_address": "Ahh",
                "stale_fact": "This was deleted from SQLite long ago",
            },
            "history": {"user_name": ["Alice"]},
            "updated_at": "2020-01-01T00:00:00",
        }
        with open(self.json_file, "w", encoding="utf-8") as f:
            json.dump(stale_data, f)

        # SQLite has authoritative name Rahul and address Sir
        self.service.set_authoritative_name("Rahul")
        self.service.set_authoritative_preferred_address("Sir")

        # Initialize ConversationMemory attached to SQLite
        conv_mem = ConversationMemory(
            persistence_file=self.json_file,
            memory_service=self.service,
            enable_persistence=True,
        )

        facts = conv_mem.get_facts()
        self.assertEqual(facts.get("user_name"), "Rahul")
        self.assertEqual(facts.get("preferred_address"), "Sir")
        self.assertNotIn("stale_fact", facts)

        # Verify JSON file has been synchronized with SQLite truth
        with open(self.json_file, "r", encoding="utf-8") as f:
            synced_data = json.load(f)
        self.assertEqual(synced_data["facts"].get("user_name"), "Rahul")
        self.assertEqual(synced_data["facts"].get("preferred_address"), "Sir")
        self.assertNotIn("stale_fact", synced_data["facts"])

    # =========================================================================
    # TASK 2: ACCIDENTAL EXTRACTION PREVENTION GUARDS
    # =========================================================================

    def test_accidental_extraction_guards_in_passive_memory(self):
        """Casual conversation, quotes, hypotheticals, and third-party claims must NOT create facts."""
        conv_mem = ConversationMemory(
            persistence_file=self.json_file,
            memory_service=None,  # standalone mode with passive extraction enabled
            extract_passively=True,
            enable_persistence=False,
        )

        # 1. Quotations / Reported speech
        conv_mem.add_user_message('He said "my name is Alex"')
        self.assertNotIn("user_name", conv_mem.get_facts())
        conv_mem.add_user_message('My boss told me "I prefer dark mode"')
        self.assertFalse(any("dark mode" in str(v).lower() for v in conv_mem.get_facts().values()))

        # 2. Hypotheticals and conditionals
        conv_mem.add_user_message("What if my name is Bob?")
        self.assertNotIn("user_name", conv_mem.get_facts())
        conv_mem.add_user_message("Suppose I prefer light mode.")
        self.assertFalse(any("light mode" in str(v).lower() for v in conv_mem.get_facts().values()))
        conv_mem.add_user_message("Assuming my name is Charlie, what would you say?")
        self.assertNotIn("user_name", conv_mem.get_facts())

        # 3. Third-party mentions
        conv_mem.add_user_message("My friend's name is Charlie.")
        self.assertNotIn("user_name", conv_mem.get_facts())
        conv_mem.add_user_message("My colleague Alexander was working on the server.")
        self.assertNotIn("user_name", conv_mem.get_facts())

        # 4. Casual conversational remarks
        conv_mem.add_user_message("I like that idea.")
        self.assertFalse(any("that idea" in str(v).lower() for v in conv_mem.get_facts().values()))
        conv_mem.add_user_message("I like this design.")
        self.assertFalse(any("this design" in str(v).lower() for v in conv_mem.get_facts().values()))
        conv_mem.add_user_message("I prefer to wait for the results.")
        self.assertFalse(any("wait" in str(v).lower() for v in conv_mem.get_facts().values()))

        # 5. Explicit declarations SHOULD still be extracted
        conv_mem.add_user_message("My name is Rahul.")
        self.assertEqual(conv_mem.get_facts().get("user_name"), "Rahul")

        conv_mem.add_user_message("Call me Sir, not Rahul.")
        self.assertEqual(conv_mem.get_facts().get("preferred_address"), "Sir")

        conv_mem.add_user_message("Remember that I like dark mode.")
        self.assertTrue(any("dark mode" in str(v).lower() for v in conv_mem.get_facts().values()))

    def test_routing_intentional_commands_via_memory_intent_interpreter(self):
        """Intentional memory commands route safely through MemoryIntentInterpreter without passive leaks."""
        interpreter = MemoryIntentInterpreter(llm=None)

        # Casual statements -> UNKNOWN_OR_AMBIGUOUS (no accidental memory operation)
        self.assertEqual(
            interpreter.interpret("I like that idea").operation,
            MemoryOperation.UNKNOWN_OR_AMBIGUOUS,
        )
        self.assertEqual(
            interpreter.interpret("What if my name is Bob?").operation,
            MemoryOperation.UNKNOWN_OR_AMBIGUOUS,
        )
        self.assertEqual(
            interpreter.interpret('He said "my name is Alex"').operation,
            MemoryOperation.UNKNOWN_OR_AMBIGUOUS,
        )

        # Intentional commands -> Structured Operations
        set_name = interpreter.interpret("My name is Rahul")
        self.assertEqual(set_name.operation, MemoryOperation.SET_USER_NAME)
        self.assertEqual(set_name.new_value, "Rahul")

        set_addr = interpreter.interpret("Set my preferred address to Sir")
        self.assertEqual(set_addr.operation, MemoryOperation.SET_PREFERRED_ADDRESS)
        self.assertEqual(set_addr.new_value, "Sir")

        create_mem = interpreter.interpret("Remember that I prefer Python over Java")
        self.assertEqual(create_mem.operation, MemoryOperation.CREATE_MEMORY)

        del_rule = interpreter.interpret("Delete the rule for ahhh")
        self.assertEqual(del_rule.operation, MemoryOperation.DELETE_RULE)
        self.assertEqual(del_rule.target_key, "ahhh")

    # =========================================================================
    # TASK 3: RETRIEVAL CONSISTENCY & NOISE FILTERING
    # =========================================================================

    def test_retrieval_filters_superseded_identity_noise(self):
        """Vector hits containing obsolete identity noise (like 'Ahh') must be suppressed from prompt context."""
        retriever = MemoryRetriever(
            embedder=MagicMock(),
            vector_store=self.vector_store,
            config=self.config.retrieval,
        )

        # Active facts have authoritative name Rahul and address Sir
        facts = [
            Fact(subject="user_name", statement="User Name: Rahul"),
            Fact(subject="preferred_address", statement="Preferred Address: Sir (Always address the user as Sir)"),
            Fact(subject="user_preference", statement="User Preference: Dark mode enabled"),
        ]

        # Vector search recalled an old turn containing obsolete 'Ahh' address
        noisy_hits = [
            MemoryHit(
                id="evt_old_1",
                text="Assistant: Hello, Ahh! How can I assist you today, Ahh?",
                score=0.9,
                type="episodic",
            ),
            MemoryHit(
                id="evt_valid_2",
                text="User discussed the project roadmap with Jarvis.",
                score=0.85,
                type="episodic",
            ),
        ]

        prompt_context = retriever.format_context_for_prompt(hits=noisy_hits, facts=facts)

        # Authoritative facts must be present
        self.assertIn("Rahul", prompt_context)
        self.assertIn("Sir", prompt_context)
        self.assertIn("Dark mode enabled", prompt_context)

        # Obsolete 'Ahh' greeting hit must be filtered out
        self.assertNotIn("Hello, Ahh", prompt_context)
        # Unrelated valid memory hit must be preserved
        self.assertIn("project roadmap", prompt_context)

    # =========================================================================
    # TASK 4: SAFE WAL-CHECKPOINTED BACKUP, MANIFEST & ROLLBACK RESTORATION
    # =========================================================================

    def test_safe_backup_creation_and_rollback_restoration(self):
        """Backup manager flushes WAL, copies DB, vectors, JSON and manifest, and restores accurately."""
        # 1. Populate state
        self.service.set_authoritative_name("Rahul")
        self.service.set_authoritative_preferred_address("Sir")
        self.service.add_fact("Project: Jarvis Autonomous Assistant", subject="project")
        self.service.log_turn("sess_1", "user", "brain", "Hello Jarvis")

        # 2. Create backup
        backup_res = self.service.create_backup("test_backup_alpha", note="Pre-mutation snapshot")
        self.assertTrue(backup_res["success"])
        backup_dir = Path(backup_res["backup_dir"])
        self.assertTrue(backup_dir.exists())

        # Check manifest
        manifest_file = backup_dir / "manifest.json"
        self.assertTrue(manifest_file.exists())
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["note"], "Pre-mutation snapshot")
        self.assertTrue((backup_dir / self.config.db_filename).exists())

        # 3. Mutate / Corrupt state in active DB
        self.service.delete_all_names()
        self.service.delete_preferred_address()
        self.service.add_fact("Corrupted fact", subject="corrupted")
        self.assertIsNone(self.service.get_identity_profile().get("name"))

        # 4. Restore from backup
        restore_res = self.service.restore_backup("test_backup_alpha")
        self.assertTrue(restore_res["success"])

        # 5. Verify restored state
        restored_profile = self.service.get_identity_profile()
        self.assertEqual(restored_profile.get("name"), "Rahul")
        self.assertEqual(restored_profile.get("preferred_address"), "Sir")
        self.assertEqual(len(self.service.get_facts(subject="corrupted")), 0)

    # =========================================================================
    # TASK 4: SCOPED RESETS (PROFILE, RULES, HISTORY, ALL) IN ISOLATED STORAGE
    # =========================================================================

    def test_scoped_reset_profile_preserves_rules_and_history(self):
        """Scoped reset 'profile' deletes only identity facts, preserving rules and event logs."""
        self.service.set_authoritative_name("Rahul")
        self.service.set_authoritative_preferred_address("Sir")
        self.service.add_fact("When user sends 'ping', respond with 'pong' first.", subject="interaction_rule:ping")
        self.service.log_turn("sess_test", "user", "brain", "Ping request")

        # Perform scoped profile reset
        res = self.service.reset_memory(scope="profile", create_backup=True)
        self.assertEqual(res["scope"], "profile")
        self.assertIsNotNone(res["pre_reset_backup"])

        # Profile facts deleted
        profile = self.service.get_identity_profile()
        self.assertIsNone(profile.get("name"))
        self.assertIsNone(profile.get("preferred_address"))

        # Interaction rules and history preserved
        rules = self.service.get_interaction_rules()
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0]["trigger"], "ping")
        self.assertEqual(len(self.db.get_events_for_session("sess_test")), 1)

    def test_scoped_reset_rules_preserves_profile_and_history(self):
        """Scoped reset 'rules' deletes only interaction rules, preserving user profile and history."""
        self.service.set_authoritative_name("Rahul")
        self.service.add_fact("When user sends 'ping', respond with 'pong' first.", subject="interaction_rule:ping")
        self.service.log_turn("sess_test", "user", "brain", "Log message")

        res = self.service.reset_memory(scope="rules", create_backup=True)
        self.assertEqual(res["scope"], "rules")

        # Rules deleted
        self.assertEqual(len(self.service.get_interaction_rules()), 0)
        # Profile preserved
        self.assertEqual(self.service.get_identity_profile().get("name"), "Rahul")
        # History preserved
        self.assertEqual(len(self.db.get_events_for_session("sess_test")), 1)

    def test_scoped_reset_history_preserves_profile_and_rules(self):
        """Scoped reset 'history' deletes sessions and events, preserving profile and rules."""
        self.service.set_authoritative_name("Rahul")
        self.service.add_fact("When user sends 'ping', respond with 'pong' first.", subject="interaction_rule:ping")
        self.service.log_turn("sess_test", "user", "brain", "Log message")

        res = self.service.reset_memory(scope="history", create_backup=True)
        self.assertEqual(res["scope"], "history")

        # History deleted
        self.assertEqual(len(self.db.get_events_for_session("sess_test")), 0)
        # Profile and rules preserved
        self.assertEqual(self.service.get_identity_profile().get("name"), "Rahul")
        self.assertEqual(len(self.service.get_interaction_rules()), 1)

    def test_scoped_reset_all_preserves_backup(self):
        """Reset 'all' wipes database tables but creates a verifiable pre-reset backup first."""
        self.service.set_authoritative_name("Rahul")
        self.service.add_fact("When user sends 'ping', respond with 'pong' first.", subject="interaction_rule:ping")

        res = self.service.reset_memory(scope="all", create_backup=True)
        self.assertEqual(res["scope"], "all")
        backup_name = res["pre_reset_backup"]
        self.assertIsNotNone(backup_name)

        # Database is completely clean
        self.assertIsNone(self.service.get_identity_profile().get("name"))
        self.assertEqual(len(self.service.get_facts()), 0)
        self.assertEqual(len(self.service.get_interaction_rules()), 0)

        # Restore from pre-reset backup recovers everything
        self.service.restore_backup(backup_name)
        self.assertEqual(self.service.get_identity_profile().get("name"), "Rahul")
        self.assertEqual(len(self.service.get_interaction_rules()), 1)

    # =========================================================================
    # TASK 5: EMBEDDER TIMEOUT RESILIENCE
    # =========================================================================

    def test_embedder_timeout_resilience(self):
        """An embedding timeout or connection failure must not crash retrieval or conversation."""
        timing_mock_embedder = MagicMock()
        timing_mock_embedder.embed_query.side_effect = TimeoutError("Embedder timeout after 2.0s")

        retriever = MemoryRetriever(
            embedder=timing_mock_embedder,
            vector_store=self.vector_store,
            config=self.config.retrieval,
        )

        # Recall should handle timeout gracefully and return empty hits without raising
        hits, latency = retriever.recall("Find my previous notes", budget_ms=100)
        self.assertEqual(hits, [])
    # =========================================================================
    # TASK 6: VECTOR PURGING, FILTERING, AND RESET RESILIENCE
    # =========================================================================

    def test_superseded_vectors_deleted_by_fact_id(self):
        """Superseding a name or address must delete the vector using fact_id, not statement string."""
        # Insert an initial name fact
        old_fact_id = self.db.insert_or_update_fact(
            Fact(
                fact_id="fact_old_name_999",
                subject="user_name",
                statement="User Name: OldName",
                confidence=1.0,
                created_at="2026-01-01T00:00:00",
                updated_at="2026-01-01T00:00:00",
            )
        )
        # Mock vector_store.delete
        with patch.object(self.vector_store, "delete") as mock_delete:
            self.service.set_authoritative_name("Rahul")
            self.assertTrue(mock_delete.called)
            # Flatten deleted IDs across all calls
            deleted_ids = [item for call_args in mock_delete.call_args_list for item in call_args[0][0]]
            self.assertIn("fact_old_name_999", deleted_ids)
            self.assertIn("fact:fact_old_name_999", deleted_ids)

    def test_recall_filters_stale_superseded_vectors(self):
        """Retriever must filter out superseded facts returned by Chroma if SQLite marks them superseded."""
        # Old fact that has been superseded
        self.db.insert_or_update_fact(
            Fact(
                fact_id="fact_superseded_001",
                subject="user_name",
                statement="User Name: Ahh",
                confidence=1.0,
                created_at="2026-01-01T00:00:00",
                updated_at="2026-01-01T00:00:00",
                superseded_by="fact_new_rahul",
            )
        )
        # Active fact
        self.db.insert_or_update_fact(
            Fact(
                fact_id="fact_new_rahul",
                subject="user_name",
                statement="User Name: Rahul",
                confidence=1.0,
                created_at="2026-01-01T01:00:00",
                updated_at="2026-01-01T01:00:00",
                superseded_by=None,
            )
        )

        mock_hit_stale = MemoryHit(
            id="fact:fact_superseded_001",
            text="User Name: Ahh",
            type="semantic",
            similarity=0.95,
            score=0.95,
            metadata={"source_table": "facts", "source_id": "fact_superseded_001"},
        )
        mock_hit_active = MemoryHit(
            id="fact:fact_new_rahul",
            text="User Name: Rahul",
            type="semantic",
            similarity=0.92,
            score=0.92,
            metadata={"source_table": "facts", "source_id": "fact_new_rahul"},
        )

        with patch.object(self.service.embedder, "embed_text", return_value=[0.1, 0.2, 0.3]), patch.object(
            self.vector_store, "query", return_value=[mock_hit_stale, mock_hit_active]
        ):
            retriever = MemoryRetriever(
                embedder=self.service.embedder,
                vector_store=self.vector_store,
                config=self.config.retrieval,
                db=self.db,
            )
            hits, _ = retriever.recall("Who am I?")
            returned_ids = [h.id for h in hits]
            self.assertNotIn("fact:fact_superseded_001", returned_ids)
            self.assertIn("fact:fact_new_rahul", returned_ids)

    def test_recent_messages_can_be_scoped_to_one_session(self):
        self.service.log_turn("session-a", "user", "brain", "A private project discussion")
        self.service.log_turn("session-b", "user", "brain", "A separate project discussion")
        messages = self.service.get_recent_messages(limit=10, session_id="session-a")
        self.assertEqual([message.session_id for message in messages], ["session-a"])

    def test_keyword_history_recall_works_when_embeddings_are_unavailable(self):
        self.service.log_turn("old-session", "user", "brain", "Explain the neural network architecture")
        self.service.log_turn("old-session", "assistant", "brain", "A neural network has connected layers.")
        with patch.object(self.service, "recall", return_value=[]):
            context = self.service.recall_prompt_context("Explain the neural network architecture")
        self.assertIn("neural network architecture", context.lower())
        self.assertIn("connected layers", context.lower())

    def test_keyword_history_fallback_finds_turns_older_than_recent_500(self):
        self.db.insert_event(EventRecord(
            event_id="old-user-1", session_id="old-session", ts="2020-01-01T00:00:00",
            role="user", agent="brain", content="Explain the bluewhale navigation project",
        ))
        self.db.insert_event(EventRecord(
            event_id="old-assistant-1", session_id="old-session", ts="2020-01-01T00:00:01",
            role="assistant", agent="brain", content="The bluewhale project maps migration routes.",
        ))
        for index in range(510):
            self.service.log_turn(f"recent-{index}", "user", "brain", f"Unrelated recent note number {index}")

        with patch.object(self.service, "recall", return_value=[]):
            context = self.service.recall_prompt_context("What was the bluewhale navigation project?")
        self.assertIn("bluewhale navigation project", context.lower())
        self.assertIn("maps migration routes", context.lower())
        self.assertNotIn("Unrelated recent note", context)

    def test_full_history_keyword_search_needs_content_overlap(self):
        self.service.log_turn("session-one", "user", "brain", "A note about ordinary plans")
        with patch.object(self.service, "recall", return_value=[]):
            context = self.service.recall_prompt_context("Find the bluewhale migration archive")
        self.assertNotIn("Keyword-matched conversation history", context)

    def test_unembedded_facts_excludes_superseded(self):
        """get_unembedded_facts and reset_all_embedded_flags must never re-embed superseded facts."""
        self.db.insert_or_update_fact(
            Fact(
                fact_id="fact_active_1",
                subject="preference:coffee",
                statement="I like dark roast coffee",
                confidence=1.0,
                created_at="2026-01-01T00:00:00",
                updated_at="2026-01-01T00:00:00",
                superseded_by=None,
                embedded=0,
            )
        )
        self.db.insert_or_update_fact(
            Fact(
                fact_id="fact_stale_1",
                subject="user_name",
                statement="User Name: Ahh",
                confidence=1.0,
                created_at="2026-01-01T00:00:00",
                updated_at="2026-01-01T00:00:00",
                superseded_by="deleted",
                embedded=0,
            )
        )

        unembedded = self.db.get_unembedded_facts()
        unembedded_ids = [f.fact_id for f in unembedded]
        self.assertIn("fact_active_1", unembedded_ids)
        self.assertNotIn("fact_stale_1", unembedded_ids)

        # Trigger full reindex reset
        self.db.reset_all_embedded_flags()
        unembedded_after_reset = self.db.get_unembedded_facts()
        unembedded_after_ids = [f.fact_id for f in unembedded_after_reset]
        self.assertIn("fact_active_1", unembedded_after_ids)
        self.assertNotIn("fact_stale_1", unembedded_after_ids)

    def test_has_memory_cues_broad_stem_coverage(self):
        """Natural-language memory requests with various stems must return True."""
        from jarvis.brain.memory_intent import has_memory_cues

        self.assertTrue(has_memory_cues("Commit this to memory: I drink oat milk."))
        self.assertTrue(has_memory_cues("Please take note that my meeting is at 3pm."))
        self.assertTrue(has_memory_cues("Track my preference for dark theme."))
        self.assertTrue(has_memory_cues("Discard the rule about ping pong."))
        self.assertTrue(has_memory_cues("Save this preference: espresso only."))
        self.assertTrue(has_memory_cues("Erase the memory about my old address."))

        # Ordinary casual queries must not trigger memory cues
        self.assertFalse(has_memory_cues("What is the weather today?"))
        self.assertFalse(has_memory_cues("Write a python script to parse JSON."))
        self.assertFalse(has_memory_cues("How far is Paris from London?"))

    def test_chroma_reset_resilience_on_delete_failure(self):
        """ChromaVectorStore.reset() must succeed in recreating collection even if delete_collection fails."""
        mock_client = MagicMock()
        mock_client.delete_collection.side_effect = RuntimeError("Collection does not exist")
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        store = ChromaVectorStore.__new__(ChromaVectorStore)
        store._client = mock_client
        store.collection_name = "test_col"
        store.config = self.config.vector_store
        store._collection = None

        # Call reset - should not raise, and should recreate collection
        store.reset()
        self.assertEqual(store._collection, mock_collection)
    # =========================================================================
    # TASK 7: BACKUP INTEGRITY, SCOPED VECTOR INVALIDATION, AND REAL CHROMA
    # =========================================================================

    def test_backup_manager_real_constructor_and_defaults(self):
        """MemoryBackupManager must accept MemoryConfig and resolve proper default paths."""
        mgr = MemoryBackupManager(self.config, db_instance=self.db)
        self.assertEqual(mgr.data_dir, self.config.data_dir)
        self.assertEqual(mgr.db_path, self.config.db_path)
        self.assertEqual(mgr.vector_dir, self.config.vector_dir)
        self.assertEqual(mgr.backups_dir, self.config.data_dir / "backups")

        # Create backup and check manifest with checksums
        self.db.set_authoritative_name("Rahul")
        res = mgr.create_backup("test_defaults_snapshot")
        self.assertEqual(res["status"], "SUCCESS")
        manifest = res["manifest"]
        self.assertIn("checksums", manifest)
        self.assertIn(self.config.db_filename, manifest["checksums"])

    def test_backup_integrity_verification_and_corrupt_rejection(self):
        """restore_backup must verify SHA-256 checksums and refuse to restore corrupted archives."""
        self.service.set_authoritative_name("Rahul")
        res = self.service.create_backup("tamper_test")
        self.assertEqual(res["status"], "SUCCESS")
        backup_dir = Path(res["backup_dir"])

        # Tamper with the backed-up database
        backup_db = backup_dir / self.config.db_filename
        self.assertTrue(backup_db.is_file())
        with open(backup_db, "ab") as f:
            f.write(b"CORRUPTED_BYTES_HERE")

        # Attempt restore - should be rejected with FAILED
        restore_res = self.service.restore_backup(backup_dir)
        self.assertEqual(restore_res["status"], "FAILED")
        self.assertFalse(restore_res["success"])
        self.assertIn("checksum mismatch", restore_res["reason"])

    def test_failed_backup_aborts_reset_without_mutating_data(self):
        """A failed pre-reset backup must abort reset_memory immediately with FAILED and touch nothing."""
        self.service.set_authoritative_name("Rahul")
        with patch.object(self.service.backup_manager, "create_backup", return_value={"status": "FAILED", "reason": "Simulated disk failure"}):
            res = self.service.reset_memory(scope="profile", create_backup=True)
            self.assertEqual(res["status"], "FAILED")
            self.assertIn("Pre-reset backup failed", res["reason"])

        # Profile facts must remain completely untouched
        self.assertEqual(self.service.get_identity_profile().get("name"), "Rahul")

    def test_invalid_reset_scope_rejected(self):
        """Invalid reset scope must return FAILED immediately."""
        res = self.service.reset_memory(scope="everything_now")
        self.assertEqual(res["status"], "FAILED")
        self.assertIn("Invalid reset scope", res["reason"])

    def test_scoped_reset_profile_vector_invalidation(self):
        """Profile reset must delete only profile fact vectors, preserving interaction rules in vector store."""
        name_fact, _ = self.db.set_authoritative_name("Rahul")
        rule_fid = self.db.insert_or_update_fact(
            Fact(
                fact_id="fact_rule_1",
                subject="interaction_rule:ping",
                statement="When user sends ping, reply pong",
                confidence=1.0,
                created_at="2026-01-01T00:00:00",
                updated_at="2026-01-01T00:00:00",
            )
        )
        self.vector_store.upsert([
            VectorRecord(id=f"fact:{name_fact.fact_id}", text="User Name: Rahul", vector=[0.1], metadata={"type": "semantic"}),
            VectorRecord(id=f"fact:{rule_fid}", text="When user sends ping, reply pong", vector=[0.2], metadata={"type": "semantic"}),
        ])

        self.service.reset_memory(scope="profile", create_backup=False)

        # Profile vector removed, rule vector intact
        self.assertNotIn(f"fact:{name_fact.fact_id}", self.vector_store.vectors)
        self.assertIn(f"fact:{rule_fid}", self.vector_store.vectors)

    def test_scoped_reset_rules_vector_invalidation(self):
        """Rules reset must delete only rule vectors, preserving profile facts in vector store."""
        name_fact, _ = self.db.set_authoritative_name("Rahul")
        rule_fid = self.db.insert_or_update_fact(
            Fact(
                fact_id="fact_rule_2",
                subject="interaction_rule:hello",
                statement="When user sends hello, reply hi",
                confidence=1.0,
                created_at="2026-01-01T00:00:00",
                updated_at="2026-01-01T00:00:00",
            )
        )
        self.vector_store.upsert([
            VectorRecord(id=f"fact:{name_fact.fact_id}", text="User Name: Rahul", vector=[0.1], metadata={"type": "semantic"}),
            VectorRecord(id=f"fact:{rule_fid}", text="When user sends hello, reply hi", vector=[0.2], metadata={"type": "semantic"}),
        ])

        self.service.reset_memory(scope="rules", create_backup=False)

        # Rule vector removed, profile vector intact
        self.assertNotIn(f"fact:{rule_fid}", self.vector_store.vectors)
        self.assertIn(f"fact:{name_fact.fact_id}", self.vector_store.vectors)

    def test_scoped_reset_history_vector_invalidation(self):
        """History reset must delete episodic, task, and summary vectors while preserving semantic facts."""
        self.vector_store.upsert([
            VectorRecord(id="fact:fact_1", text="User Name: Rahul", vector=[0.1], metadata={"type": "semantic"}),
            VectorRecord(id="event:evt_1", text="User said hi", vector=[0.2], metadata={"type": "episodic"}),
            VectorRecord(id="task:tsk_1", text="Research done", vector=[0.3], metadata={"type": "task"}),
            VectorRecord(id="sum:sum_1", text="Weekly summary", vector=[0.4], metadata={"type": "summary"}),
        ])

        self.service.reset_memory(scope="history", create_backup=False)

        # Episodic, task, summary vectors removed; semantic fact vector intact
        self.assertNotIn("event:evt_1", self.vector_store.vectors)
        self.assertNotIn("task:tsk_1", self.vector_store.vectors)
        self.assertNotIn("sum:sum_1", self.vector_store.vectors)
        self.assertIn("fact:fact_1", self.vector_store.vectors)

    def test_chroma_vector_store_real_delete_by_ids_and_where(self):
        """Test real ChromaVectorStore delete() with exact IDs and metadata filters in isolated temp storage."""
        chroma_dir = self.base_path / "real_chroma_test"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        store = ChromaVectorStore(
            persist_dir=chroma_dir,
            config=self.config.vector_store,
        )

        try:
            # 3 records: semantic fact, episodic event, task
            r_fact = VectorRecord(id="fact:101", text="Fact 101", vector=[0.1] * 768, metadata={"type": "semantic"})
            r_event = VectorRecord(id="event:202", text="Event 202", vector=[0.2] * 768, metadata={"type": "episodic"})
            r_task = VectorRecord(id="task:303", text="Task 303", vector=[0.3] * 768, metadata={"type": "task"})

            store.upsert([r_fact, r_event, r_task])
            self.assertEqual(store.count(), 3)

            # 1. Delete by metadata where
            store.delete(where={"type": "episodic"})
            self.assertEqual(store.count(), 2)

            # Query to confirm episodic is gone
            hits = store.query(query_vector=[0.2] * 768, top_k=5)
            hit_ids = [h.id for h in hits]
            self.assertNotIn("event:202", hit_ids)
            self.assertIn("fact:101", hit_ids)
            self.assertIn("task:303", hit_ids)

            # 2. Delete by exact ID
            store.delete(ids=["fact:101"])
            self.assertEqual(store.count(), 1)
            hits_after = store.query(query_vector=[0.3] * 768, top_k=5)
            self.assertEqual(len(hits_after), 1)
            self.assertEqual(hits_after[0].id, "task:303")
        finally:
            store.close()

    # =========================================================================
    # TASK 8: FAILURE-INJECTION TESTS (ROLLBACK & RECOVERY VALIDATION)
    # =========================================================================

    def test_failure_injection_vector_deletion_rolls_back_sqlite(self):
        """If vector deletion fails during reset, SQLite changes must be rolled back."""
        self.service.set_authoritative_name("Rahul")
        self.service.set_authoritative_preferred_address("Sir")
        self.assertEqual(self.service.get_identity_profile().get("name"), "Rahul")

        # Inject error into vector_store.delete
        with patch.object(self.vector_store, "delete", side_effect=RuntimeError("Simulated vector index crash")):
            res = self.service.reset_memory(scope="profile", create_backup=True)
            self.assertEqual(res["status"], "FAILED")
            self.assertTrue(res.get("rolled_back"))
            self.assertIn("Simulated vector index crash", res["reason"])

        # Crucial check: SQLite must NOT be partially reset! Original facts must be active!
        profile_after = self.service.get_identity_profile()
        self.assertEqual(profile_after.get("name"), "Rahul")
        self.assertEqual(profile_after.get("preferred_address"), "Sir")

    def test_failure_injection_json_sync_rolls_back_sqlite_and_vectors(self):
        """If JSON synchronization fails during reset, SQLite and vectors must be rolled back."""
        self.service.set_authoritative_name("Rahul")
        # Ensure legacy file exists
        with open(self.config.legacy_file_path, "w", encoding="utf-8") as f:
            json.dump({"user_name": "Rahul"}, f)

        orig_open = open

        def faulty_open(path, mode="r", *args, **kwargs):
            if "w" in mode and str(self.config.legacy_file_path) in str(path):
                raise IOError("Simulated disk error writing JSON file")
            return orig_open(path, mode, *args, **kwargs)

        with patch("builtins.open", side_effect=faulty_open):
            res = self.service.reset_memory(scope="profile", create_backup=True)
            self.assertEqual(res["status"], "FAILED")
            self.assertTrue(res.get("rolled_back"))
            self.assertIn("Simulated disk error writing JSON file", res["reason"])

        # Original state must be preserved
        self.assertEqual(self.service.get_identity_profile().get("name"), "Rahul")

    def test_failure_injection_database_restore_failure_recovers_original_state(self):
        """If database restore fails midway, restore_backup must recover the live state from safety snapshot."""
        # 1. State A: Name is StateA
        self.service.set_authoritative_name("StateA")
        backup_res = self.service.create_backup("state_a_snapshot")
        self.assertEqual(backup_res["status"], "SUCCESS")

        # 2. State B: Name is StateB
        self.service.set_authoritative_name("StateB")
        self.assertEqual(self.service.get_identity_profile().get("name"), "StateB")

        # 3. Inject failure when restoring database
        orig_copy2 = shutil.copy2

        def faulty_copy2(src, dst, *args, **kwargs):
            if "state_a_snapshot" in str(src) and str(dst) == str(self.config.db_path):
                raise IOError("Simulated disk error during DB restoration")
            return orig_copy2(src, dst, *args, **kwargs)

        with patch("shutil.copy2", side_effect=faulty_copy2):
            res = self.service.restore_backup(backup_res["backup_dir"])
            self.assertEqual(res["status"], "FAILED")
            self.assertTrue(res.get("recovered"))
            self.assertIn("Simulated disk error during DB restoration", res["reason"])

        # Verify live database was recovered to StateB
        self.assertEqual(self.service.get_identity_profile().get("name"), "StateB")

    def test_failure_injection_vector_directory_restore_failure_recovers_original_state(self):
        """If vector directory copy fails midway, restore_backup must recover the live state from safety snapshot."""
        # 1. State A: Name is StateA
        self.service.set_authoritative_name("StateA")
        backup_res = self.service.create_backup("state_a_vec_snapshot")
        self.assertEqual(backup_res["status"], "SUCCESS")

        # 2. State B: Name is StateB
        self.service.set_authoritative_name("StateB")
        self.assertEqual(self.service.get_identity_profile().get("name"), "StateB")

        # 3. Inject failure when copying vector directory
        orig_copytree = shutil.copytree

        def faulty_copytree(src, dst, *args, **kwargs):
            if "state_a_vec_snapshot" in str(src) and str(dst) == str(self.config.vector_dir):
                raise IOError("Simulated vector tree copy error")
            return orig_copytree(src, dst, *args, **kwargs)

        with patch("shutil.copytree", side_effect=faulty_copytree):
            res = self.service.restore_backup(backup_res["backup_dir"])
            self.assertEqual(res["status"], "FAILED")
            self.assertTrue(res.get("recovered"))
            self.assertIn("Simulated vector tree copy error", res["reason"])

        # Verify live state remains StateB
        self.assertEqual(self.service.get_identity_profile().get("name"), "StateB")


if __name__ == "__main__":
    unittest.main()
