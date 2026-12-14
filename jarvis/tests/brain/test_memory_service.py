"""Comprehensive Test Suite for Jarvis Long-Term Memory Module."""

import gc
import json
import tempfile
import unittest
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from jarvis.memory.config import EmbedderConfig, MemoryConfig, RetrievalConfig, VectorStoreConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.embedder import OllamaEmbedder
from jarvis.memory.ingest import IngestionWorker, build_event_text, build_fact_text, build_task_text
from jarvis.memory.migrate import MemoryMigrator
from jarvis.memory.models import EventRecord, Fact, MemoryHit, SessionRecord, TaskRecord, VectorRecord
from jarvis.memory.redact import redact_secrets
from jarvis.memory.retrieve import MemoryRetriever
from jarvis.memory.service import MemoryService
from jarvis.memory.vector_store import BaseVectorStore, ChromaVectorStore
from jarvis.common.model_scheduler import ModelPriority
from jarvis.brain.memory import ConversationMemory


class MockVectorStore(BaseVectorStore):
    """In-memory mock vector store for deterministic testing."""

    def __init__(self):
        self.records: dict[str, VectorRecord] = {}

    def upsert(self, records):
        for r in records:
            self.records[r.id] = r

    def query(self, query_vector, top_k=5, where=None):
        hits = []
        for r in self.records.values():
            if where:
                match = True
                for k, v in where.items():
                    if k == "$and":
                        for cond in v:
                            for ck, cv in cond.items():
                                if r.metadata.get(ck) != cv:
                                    match = False
                    elif r.metadata.get(k) != v:
                        match = False
                if not match:
                    continue
            hits.append(
                MemoryHit(
                    id=r.id,
                    text=r.text,
                    type=r.metadata.get("type", "episodic"),
                    similarity=0.85,
                    score=0.85,
                    agent=r.metadata.get("agent", "brain"),
                    ts=r.metadata.get("ts"),
                    metadata=r.metadata,
                )
            )
        return hits[:top_k]

    def delete(self, ids):
        for i in ids:
            self.records.pop(i, None)

    def reset(self):
        self.records.clear()

    def count(self):
        return len(self.records)


class TestMemoryModule(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.data_dir = Path(self.temp_dir.name)
        self.config = MemoryConfig(data_dir=self.data_dir, enable_background_indexing=False)
        self.db = MemoryDB(self.config.db_path, redact=True)

    def tearDown(self):
        self.db.close()
        gc.collect()
        self.temp_dir.cleanup()

    # 1. SQLite Schema Initialization
    def test_sqlite_schema_initialization(self):
        meta_ver = self.db.get_meta("schema_version")
        self.assertEqual(meta_ver, "1.0")

    # 2. Session Creation and Termination
    def test_session_creation_and_termination(self):
        session = SessionRecord(session_id="sess_001")
        self.db.insert_session(session)
        loaded = self.db.get_session("sess_001")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.session_id, "sess_001")
        self.assertIsNone(loaded.ended_at)

        self.db.end_session("sess_001")
        loaded_ended = self.db.get_session("sess_001")
        self.assertIsNotNone(loaded_ended.ended_at)

    # 3. Recording and Retrieving Conversation Events
    def test_recording_and_retrieving_events(self):
        evt = EventRecord(
            session_id="sess_001",
            role="user",
            agent="brain",
            content="Can you research quantum key distribution?",
        )
        eid = self.db.insert_event(evt)
        loaded = self.db.get_event(eid)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.content, "Can you research quantum key distribution?")
        self.assertEqual(loaded.embedded, 0)

        unembedded = self.db.get_unembedded_events()
        self.assertEqual(len(unembedded), 1)
        self.db.mark_events_embedded([eid])
        self.assertEqual(len(self.db.get_unembedded_events()), 0)

    def test_get_session_messages_zero_limit_returns_no_messages(self):
        service = MemoryService(
            config=self.config,
            db=self.db,
            embedder=Mock(),
            vector_store=MockVectorStore(),
            enable_background_worker=False,
        )
        service.log_turn("limit_zero_session", "user", "brain", "first")
        service.log_turn("limit_zero_session", "assistant", "brain", "second")

        self.assertEqual(service.get_session_messages("limit_zero_session", limit=0), [])

    def test_embedding_inference_uses_background_scheduler_priority(self):
        embedder = OllamaEmbedder(EmbedderConfig(model="nomic-embed-text:latest"))
        response = Mock(status_code=200)
        response.json.return_value = {"embedding": [0.1, 0.2]}

        with patch("jarvis.memory.embedder.get_model_scheduler") as get_scheduler:
            scheduler = get_scheduler.return_value
            scheduler.acquire.return_value = nullcontext()
            with patch("jarvis.memory.embedder.requests.post", return_value=response):
                self.assertEqual(embedder.embed_text("schedule this"), [0.1, 0.2])

        scheduler.acquire.assert_called_once_with(
            "nomic-embed-text:latest",
            priority=ModelPriority.BACKGROUND_EMBEDDING,
            timeout_seconds=embedder.timeout,
        )

    def test_interaction_rules_are_not_added_to_general_llm_context(self):
        memory = ConversationMemory(enable_persistence=False)
        memory.store_fact(
            "interaction_rule:ti",
            "When user sends 'ti', respond with 'hell yeah' first.",
        )

        context = memory.get_memory_context_prompt()
        self.assertNotIn("Interaction Rule", context)
        self.assertNotIn("hell yeah", context)

        service = MemoryService(
            config=self.config,
            db=self.db,
            embedder=Mock(),
            vector_store=MockVectorStore(),
            enable_background_worker=False,
        )
        fact = Fact(
            subject="interaction_rule:ti",
            statement="When user sends 'ti', respond with 'hell yeah' first.",
        )
        recalled_context = service.retriever.format_context_for_prompt([], facts=[fact])
        self.assertNotIn("Active Interaction Rules", recalled_context)
        self.assertNotIn("hell yeah", recalled_context)

    # 4. Adding, Retrieving, and Updating Facts with Supersession
    def test_facts_crud_and_supersession(self):
        f1 = Fact(subject="user_name", statement="User name: Leo")
        fid1 = self.db.insert_or_update_fact(f1)

        active = self.db.get_active_facts("user_name")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].statement, "User name: Leo")

        # Supersede fact
        f2 = Fact(subject="user_name", statement="User name: Alexander")
        fid2 = self.db.insert_or_update_fact(f2)
        self.db.supersede_fact(fid1, fid2)

        active_after = self.db.get_active_facts("user_name")
        self.assertEqual(len(active_after), 1)
        self.assertEqual(active_after[0].fact_id, fid2)

        old_fact = self.db.get_fact(fid1)
        self.assertEqual(old_fact.superseded_by, fid2)

    # 5. Recording Successful, Failed, and Cancelled Tasks
    def test_task_records(self):
        task_ok = TaskRecord(
            task_id="t_ok",
            session_id="sess_001",
            agent="research",
            kind="research",
            request="Research lithium batteries",
            status="completed",
            outcome="Battery life improved 15%",
        )
        self.db.insert_or_replace_task(task_ok)

        task_fail = TaskRecord(
            task_id="t_fail",
            session_id="sess_001",
            agent="research",
            kind="research",
            request="Research unknown",
            status="failed",
            outcome="Connection timeout",
        )
        self.db.insert_or_replace_task(task_fail)

        loaded_ok = self.db.get_task("t_ok")
        self.assertEqual(loaded_ok.status, "completed")
        self.assertEqual(loaded_ok.outcome, "Battery life improved 15%")

        loaded_fail = self.db.get_task("t_fail")
        self.assertEqual(loaded_fail.status, "failed")

        recent = self.db.list_recent_tasks(agent="research", limit=5)
        self.assertEqual(len(recent), 2)

    # 6. Persistence After Closing and Reopening
    def test_persistence_across_close_reopen(self):
        f = Fact(subject="test_key", statement="Persisted value")
        self.db.insert_or_update_fact(f)
        self.db.close()

        # Reopen
        new_db = MemoryDB(self.config.db_path)
        active = new_db.get_active_facts("test_key")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].statement, "Persisted value")
        new_db.close()

    # 7. Secret Redaction
    def test_secret_redaction(self):
        raw_text = "Here is my secret api_key: secretvalue123456 and password: mysecretpassword!"
        redacted = redact_secrets(raw_text)
        self.assertNotIn("secretvalue123456", redacted)
        self.assertNotIn("mysecretpassword!", redacted)
        self.assertIn("[REDACTED_SECRET]", redacted)
        self.assertIn("[REDACTED_PASSWORD]", redacted)

        # Standalone API key pattern
        standalone_key = "My tavily key is tvly-1234567890abcdef123456 for research."
        redacted_key = redact_secrets(standalone_key)
        self.assertNotIn("tvly-1234567890abcdef123456", redacted_key)
        self.assertIn("[REDACTED_API_KEY]", redacted_key)

        # Store in DB with redaction
        evt = EventRecord(content="my token is tvly-abcdef1234567890abcdef")
        eid = self.db.insert_event(evt)
        loaded = self.db.get_event(eid)
        self.assertNotIn("tvly-abcdef1234567890abcdef", loaded.content)
        self.assertIn("[REDACTED_API_KEY]", loaded.content)

    # 8. Forgetting in Database and Vector Index
    def test_forget_record(self):
        mock_vec = MockVectorStore()
        service = MemoryService(config=self.config, db=self.db, vector_store=mock_vec, enable_background_worker=False)
        fid = service.add_fact("User loves TypeScript", subject="user")
        mock_vec.upsert([
            VectorRecord(
                id=f"fact:{fid}",
                text="User loves TypeScript",
                vector=[0.1] * 768,
                metadata={"type": "semantic"},
            )
        ])
        self.assertIsNotNone(self.db.get_fact(fid))
        self.assertEqual(mock_vec.count(), 1)

        success = service.forget(fid)
        self.assertTrue(success)
        self.assertIsNone(self.db.get_fact(fid))
        self.assertEqual(mock_vec.count(), 0)
        service.close()

    # 9. Retrieval Gate and Formatting
    def test_retrieval_gate_and_formatting(self):
        retriever = MemoryRetriever(
            embedder=Mock(),
            vector_store=MockVectorStore(),
            config=RetrievalConfig(),
        )
        # Trivial messages skipped
        self.assertFalse(retriever.should_retrieve("hi"))
        self.assertFalse(retriever.should_retrieve("hello"))
        self.assertFalse(retriever.should_retrieve("thanks"))
        self.assertFalse(retriever.should_retrieve("ok"))

        # Informational or task queries accepted
        self.assertTrue(retriever.should_retrieve("What did we discuss yesterday?"))
        self.assertTrue(retriever.should_retrieve("What research did you do about lithium?"))

        # Context formatting
        hits = [
            MemoryHit(
                id="t1",
                text="Research on batteries completed",
                type="task",
                agent="research",
                ts="2026-10-09T10:00:00",
            )
        ]
        facts = [Fact(subject="user", statement="Prefers dark mode")]
        prompt_text = retriever.format_context_for_prompt(hits, facts)
        self.assertIn("[Known facts about the user]", prompt_text)
        self.assertIn("Prefers dark mode", prompt_text)
        self.assertIn("[Relevant past memories", prompt_text)
        self.assertIn("Research on batteries completed", prompt_text)

    # 10. Ingestion and Reindexing
    def test_ingestion_and_reindex(self):
        mock_embedder = Mock()
        mock_embedder.embed_text.return_value = [0.05] * 768
        mock_vec = MockVectorStore()

        worker = IngestionWorker(
            db=self.db,
            embedder=mock_embedder,
            vector_store=mock_vec,
            batch_size=10,
        )

        # Add records
        self.db.insert_event(EventRecord(content="Turn 1"))
        self.db.insert_or_replace_task(TaskRecord(task_id="t1", request="Task 1", status="completed"))
        self.db.insert_or_update_fact(Fact(fact_id="f1", statement="Fact 1"))

        self.assertEqual(mock_vec.count(), 0)
        indexed_count = worker.process_all_pending()
        self.assertEqual(indexed_count, 3)
        self.assertEqual(mock_vec.count(), 3)

        # Reindex
        self.db.reset_all_embedded_flags()
        mock_vec.reset()
        self.assertEqual(mock_vec.count(), 0)
        reindexed_count = worker.process_all_pending()
        self.assertEqual(reindexed_count, 3)
        self.assertEqual(mock_vec.count(), 3)

    # 11. Migration Idempotency
    def test_migration_idempotency(self):
        legacy_file = self.data_dir / "legacy_memory.json"
        payload = {
            "facts": {"user_name": "Leo", "preference": "Python"},
            "history": {"user_name": ["Alexander"]},
            "updated_at": "2026-10-10T12:00:00",
        }
        with open(legacy_file, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        migrator = MemoryMigrator(self.db, legacy_file)
        rep1 = migrator.migrate()
        self.assertEqual(rep1["status"], "SUCCESS")
        self.assertEqual(rep1["facts_imported"], 2)
        self.assertEqual(rep1["history_imported"], 1)

        # Check facts in SQLite
        active_facts = self.db.get_active_facts()
        statements = [f.statement for f in active_facts]
        self.assertTrue(any("Leo" in s for s in statements))

        # Check backup created
        backup_file = legacy_file.with_suffix(".json.bak")
        self.assertTrue(backup_file.exists())

        # Second migration attempt should be idempotent and skipped
        rep2 = migrator.migrate()
        self.assertEqual(rep2["status"], "ALREADY_MIGRATED")
        self.assertTrue(rep2["already_migrated"])

    # 12. Graceful Operation When Ollama Fails
    def test_graceful_operation_when_ollama_unavailable(self):
        failing_embedder = Mock()
        failing_embedder.embed_text.return_value = None  # Simulates network failure / offline

        service = MemoryService(
            config=self.config,
            db=self.db,
            embedder=failing_embedder,
            vector_store=MockVectorStore(),
            enable_background_worker=False,
        )

        # Logging turns and facts should still succeed in SQLite!
        sid = service.start_session("s_offline")
        eid = service.log_turn(sid, "user", "brain", "Hello while offline")
        fid = service.add_fact("User prefers offline resilience")

        self.assertIsNotNone(self.db.get_event(eid))
        self.assertIsNotNone(self.db.get_fact(fid))

        # Recall should return empty without throwing
        hits = service.recall("What is my preference?")
        self.assertEqual(hits, [])

        service.close()

    def test_ingestion_worker_keeps_live_thread_reference_after_stop_timeout(self):
        worker = IngestionWorker(
            db=Mock(), embedder=Mock(), vector_store=Mock(),
        )
        live_thread = Mock()
        live_thread.is_alive.return_value = True
        worker._thread = live_thread

        stopped = worker.stop(timeout=0)

        self.assertFalse(stopped)
        self.assertIs(worker._thread, live_thread)

    def test_memory_service_does_not_close_stores_while_worker_is_alive(self):
        service = MemoryService.__new__(MemoryService)
        service.ingest_worker = Mock()
        service.ingest_worker.stop.return_value = False
        service.db = Mock()
        service.vector_store = Mock()

        service.close()

        service.db.close.assert_not_called()
        service.vector_store.close.assert_not_called()


if __name__ == "__main__":
    unittest.main()
