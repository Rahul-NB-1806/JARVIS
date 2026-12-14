"""Phase G Verification: ChromaDB & Semantic Retrieval Integration.

Tests cover:
1. ChromaDB isolation under `.jarvis/memory/chroma/`, collection creation, upsert, query, delete.
2. SQLite single source of truth: vector index wipe + full reindex without losing SQLite data.
3. SQLite authority overriding stale vector hits (suppression of superseded/deleted records).
4. Graceful degradation when Ollama is unavailable: circuit breaker trips, background worker pauses,
   direct SQLite operations (facts, rules, tasks, events, prompt context) continue uninterrupted.
5. Seamless catch-up indexing upon Ollama recovery.
"""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import Mock, patch

import pytest
import requests

from jarvis.memory.config import MemoryConfig, RetrievalConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.embedder import OllamaEmbedder
from jarvis.memory.ingest import IngestionWorker
from jarvis.memory.models import EventRecord, Fact, SummaryRecord, TaskRecord, VectorRecord
from jarvis.memory.retrieve import MemoryRetriever
from jarvis.memory.service import MemoryService
from jarvis.memory.vector_store import ChromaVectorStore


@pytest.fixture
def temp_memory_dir() -> Generator[Path, None, None]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        yield Path(td)
    gc.collect()


class TestMemoryPhaseGChromaAndSemanticRetrieval:
    """Phase G test suite verifying ChromaDB and semantic retrieval."""

    def test_chroma_isolation_and_operations(self, temp_memory_dir: Path) -> None:
        chroma_dir = temp_memory_dir / "chroma"
        vec_store = ChromaVectorStore(persist_dir=chroma_dir)
        try:
            assert chroma_dir.is_dir()
            assert vec_store.count() == 0

            # Upsert orthogonal vector records
            vec1 = [1.0] + [0.0] * 767
            vec2 = [0.0] * 767 + [1.0]
            records = [
                VectorRecord(
                    id="doc_1",
                    text="Quantum computing research",
                    vector=vec1,
                    metadata={"type": "task", "agent": "research"},
                ),
                VectorRecord(
                    id="doc_2",
                    text="User preferred language is Python",
                    vector=vec2,
                    metadata={"type": "semantic", "agent": "brain"},
                ),
            ]
            vec_store.upsert(records)
            assert vec_store.count() == 2

            # Query with nearest vector
            hits = vec_store.query(query_vector=vec1, top_k=2)
            assert len(hits) == 2
            assert hits[0].id == "doc_1"
            assert hits[0].similarity > 0.95

            # Query with metadata filter
            filtered = vec_store.query(query_vector=vec1, top_k=2, where={"type": "semantic"})
            assert len(filtered) == 1
            assert filtered[0].id == "doc_2"

            # Delete single record
            vec_store.delete(ids=["doc_1"])
            assert vec_store.count() == 1

            # Reset collection
            vec_store.reset()
            assert vec_store.count() == 0
        finally:
            vec_store.close()
            del vec_store
            gc.collect()

    def test_sqlite_authoritative_reindex_resilience(self, temp_memory_dir: Path) -> None:
        cfg = MemoryConfig(data_dir=temp_memory_dir, enable_background_indexing=False)
        mock_embedder = Mock()
        mock_embedder.embed_text.return_value = [0.05] * 768
        mock_embedder.is_in_cooldown.return_value = False

        service = MemoryService(cfg, embedder=mock_embedder)
        try:
            # 1. Populate SQLite with multiple record types
            fid = service.add_fact("User is a software engineer", subject="user")
            sid = service.start_session("session_reindex")
            eid = service.log_turn(sid, "user", "brain", "How do I optimize SQLite?")
            tid = service.log_task(
                TaskRecord(
                    task_id="tsk_opt_1",
                    session_id=sid,
                    request="Optimize SQLite config",
                    status="completed",
                    outcome="WAL mode enabled",
                )
            )

            # 2. Ingest pending into vector store
            indexed_first = service.ingest_worker.process_all_pending()
            assert indexed_first == 3
            assert service.vector_store.count() == 3

            # 3. Simulate vector index corruption / wipe
            service.vector_store.reset()
            assert service.vector_store.count() == 0

            # 4. Verify SQLite authoritative records remain 100% intact
            assert service.get_fact(fid) is not None
            assert service.db.get_event(eid) is not None
            assert service.get_task(tid) is not None

            # 5. Full re-index restores vector store from SQLite
            reindexed = service.reindex()
            assert reindexed == 3
            assert service.vector_store.count() == 3
        finally:
            service.close()
            del service
            gc.collect()

    def test_sqlite_authority_suppresses_stale_vectors(self, temp_memory_dir: Path) -> None:
        cfg = MemoryConfig(data_dir=temp_memory_dir, enable_background_indexing=False)
        mock_embedder = Mock()
        mock_embedder.embed_text.return_value = [0.1] * 768
        mock_embedder.is_in_cooldown.return_value = False

        service = MemoryService(cfg, embedder=mock_embedder)
        try:
            # Insert fact 1
            f1_id = service.add_fact("User lives in Chicago", subject="user_location")
            # Ingest to vector store
            service.ingest_worker.process_all_pending()
            assert service.vector_store.count() == 1

            # Supersede fact 1 with fact 2 in SQLite
            f2_id = service.add_fact("User lives in New York", subject="user_location")
            service.supersede_fact(f1_id, f2_id)

            # Even if stale vector for f1 remained in vector store:
            service.vector_store.upsert([
                VectorRecord(
                    id=f"fact:{f1_id}",
                    text="User lives in Chicago",
                    vector=[0.1] * 768,
                    metadata={"type": "semantic", "source_table": "facts", "source_id": f1_id},
                )
            ])

            # Query retrieval pipeline
            hits, _ = service.retriever.recall(query="Where does the user live?")
            hit_ids = [h.id for h in hits]

            # SQLite authority MUST suppress f1 because it is superseded
            assert f"fact:{f1_id}" not in hit_ids
            assert f1_id not in hit_ids
        finally:
            service.close()
            del service
            gc.collect()

    def test_graceful_degradation_during_ollama_outage(self, temp_memory_dir: Path) -> None:
        cfg = MemoryConfig(data_dir=temp_memory_dir, enable_background_indexing=False)
        embedder = OllamaEmbedder()
        embedder.cooldown_seconds = 60.0

        service = MemoryService(cfg, embedder=embedder)
        try:
            # Mock requests.post raising ConnectionError (simulating Ollama offline)
            with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Connection refused")):
                # Ingestion worker attempts to embed
                service.db.insert_or_update_fact(Fact(fact_id="f_offline", statement="Important fact"))
                indexed = service.ingest_worker.process_pending()

                # Fast fail, no crashes, worker detects outage
                assert indexed == 0
                assert embedder.is_in_cooldown() is True
                assert service.ingest_worker.is_outage() is True

                # Direct SQLite operations continue without error
                fid = service.add_fact("User prefers dark theme", subject="theme")
                assert fid is not None
                assert service.get_fact(fid).statement == "User prefers dark theme"

                rule = service.add_interaction_rule("status check", "all systems nominal")
                assert rule.trigger == "status check"
                assert service.match_interaction_rule("status check") is not None

                # Prompt context recall still returns authoritative active facts from SQLite!
                context = service.recall_prompt_context(query="What is my theme?")
                assert "User prefers dark theme" in context
        finally:
            service.close()
            del service
            gc.collect()

    def test_seamless_catchup_indexing_upon_ollama_recovery(self, temp_memory_dir: Path) -> None:
        cfg = MemoryConfig(data_dir=temp_memory_dir, enable_background_indexing=False)
        embedder = OllamaEmbedder()
        embedder.cooldown_seconds = 60.0

        service = MemoryService(cfg, embedder=embedder)
        try:
            # 1. Simulate outage: 2 facts accumulate unembedded
            with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Down")):
                service.add_fact("Accumulated fact 1", subject="user")
                service.add_fact("Accumulated fact 2", subject="user")
                service.ingest_worker.process_pending()
                assert embedder.is_in_cooldown() is True
                assert service.vector_store.count() == 0

            # 2. Simulate recovery: reset cooldown and mock successful response
            embedder.reset_cooldown()
            assert embedder.is_in_cooldown() is False

            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"embedding": [0.05] * 768}

            with patch("requests.post", return_value=mock_response):
                indexed_count = service.ingest_worker.process_all_pending()
                assert indexed_count == 2
                assert service.vector_store.count() == 2

                # Verify SQLite unembedded list is now empty
                unembedded = service.db.get_unembedded_facts()
                assert len(unembedded) == 0
        finally:
            service.close()
            del service
            gc.collect()
