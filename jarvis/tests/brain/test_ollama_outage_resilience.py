"""Regression tests for Ollama outage resilience, circuit breaker, background ingest, health reporting, and CLI lifecycle.
"""

from __future__ import annotations

import io
import logging
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from jarvis.main import main
from jarvis.memory.config import EmbedderConfig, MemoryConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.embedder import OllamaEmbedder
from jarvis.memory.ingest import IngestionWorker
from jarvis.memory.models import Fact, TaskRecord
from jarvis.memory.service import MemoryService
from jarvis.memory.vector_store import BaseVectorStore


class MockVectorStore(BaseVectorStore):
    def __init__(self):
        self.records = {}
        self.should_fail_upsert = False

    def upsert(self, records):
        if self.should_fail_upsert:
            raise RuntimeError("Simulated vector store write failure")
        for r in records:
            self.records[r.id] = r

    def query(self, query_vector, top_k=5, where=None):
        return []

    def delete(self, ids=None, where=None):
        if ids:
            for i in ids:
                self.records.pop(i, None)

    def reset(self):
        self.records.clear()

    def count(self):
        return len(self.records)


# ---------------------------------------------------------------------------
# 1. Embedder Circuit Breaker and Retries
# ---------------------------------------------------------------------------

class TestEmbedderResilience:
    @patch("requests.post")
    def test_connection_refused_no_immediate_repeated_retries(self, mock_post):
        """Connection refused must immediately fail without retrying and enter cooldown."""
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused by peer")
        embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=2.0, host="http://127.0.0.1:11434"))

        result = embedder.embed_text("test prompt")
        assert result is None
        # Exactly ONE attempt was made; no immediate second retry on ConnectionError
        assert mock_post.call_count == 1
        assert embedder.is_in_cooldown()

    @patch("requests.post")
    def test_timeout_bounded_retry_behavior(self, mock_post):
        """Timeouts should perform bounded retries (attempt 1, attempt 2) then fail."""
        mock_post.side_effect = requests.exceptions.Timeout("Read timed out")
        embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=0.5))

        result = embedder.embed_text("timeout prompt")
        assert result is None
        # Bounded retry: max_attempts is 2
        assert mock_post.call_count == 2

    @patch("requests.post")
    def test_multiple_requests_during_outage_prevent_retry_storms(self, mock_post):
        """Once in cooldown, multiple subsequent requests fail immediately without hammering Ollama."""
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused")
        embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=1.0))

        # First request trips cooldown
        res1 = embedder.embed_text("query 1")
        assert res1 is None
        assert mock_post.call_count == 1

        # Subsequent single calls in cooldown
        res2 = embedder.embed_text("query 2")
        res3 = embedder.embed_text("query 3")
        assert res2 is None
        assert res3 is None
        assert mock_post.call_count == 1  # Still 1! No new network calls

        # Batch calls in cooldown
        batch_res = embedder.embed_batch(["text 4", "text 5", "text 6"])
        assert batch_res == [None, None, None]
        assert mock_post.call_count == 1  # Still 1!

    @patch("requests.post")
    def test_failed_embeddings_never_cached(self, mock_post):
        """Failed embedding operations must not pollute the cache with None or dummy vectors."""
        mock_post.side_effect = requests.exceptions.ConnectionError("Down")
        embedder = OllamaEmbedder()

        embedder.embed_text("cache test")
        assert len(embedder._query_cache) == 0

    @patch("requests.post")
    def test_no_warning_spam_per_failed_record(self, mock_post, caplog):
        """Worker processing multiple records during an outage must not log a warning per record."""
        mock_post.side_effect = requests.exceptions.ConnectionError("Refused")
        embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=0.1))

        with caplog.at_level(logging.WARNING):
            embedder.embed_text("item 1")
            embedder.embed_text("item 2")
            embedder.embed_text("item 3")

        warning_logs = [r for r in caplog.records if r.levelno >= logging.WARNING and "connection refused" in r.message.lower()]
        # Logged at most once on trip, not 3 times
        assert len(warning_logs) == 1


# ---------------------------------------------------------------------------
# 2. Ingestion Worker Outage Handling & Recovery
# ---------------------------------------------------------------------------

class TestIngestionWorkerOutageResilience:
    @pytest.fixture
    def setup_env(self, tmp_path):
        db_path = tmp_path / "test_memory.db"
        db = MemoryDB(db_path, redact=False)
        vector_store = MockVectorStore()
        embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=1.0))
        worker = IngestionWorker(
            db=db,
            embedder=embedder,
            vector_store=vector_store,
            poll_interval=0.1,
            outage_check_interval=0.2,
        )
        return db, vector_store, embedder, worker

    def test_failed_embeddings_leave_records_eligible_for_indexing(self, setup_env):
        db, vector_store, embedder, worker = setup_env
        fact = Fact(fact_id="f1", subject="user_preference", statement="Prefers Vim", confidence=0.9)
        db.insert_or_update_fact(fact)

        # Ollama is down
        with patch.object(embedder, "embed_text", return_value=None):
            embedder._cooldown_until = time.time() + 10.0
            indexed = worker.process_pending()
            assert indexed == 0

        # Fact must still be unembedded in SQLite
        unembedded = db.get_unembedded_facts()
        assert len(unembedded) == 1
        assert unembedded[0].fact_id == "f1"
        assert len(vector_store.records) == 0

    def test_vector_store_failure_does_not_mark_records_embedded(self, setup_env):
        db, vector_store, embedder, worker = setup_env
        fact = Fact(fact_id="f2", subject="user_preference", statement="Prefers Dark Mode", confidence=0.9)
        db.insert_or_update_fact(fact)

        vector_store.should_fail_upsert = True
        with patch.object(embedder, "embed_text", return_value=[0.1] * 768):
            indexed = worker.process_pending()
            assert indexed == 0

        # Vector store failed, so SQLite record MUST NOT be marked embedded
        unembedded = db.get_unembedded_facts()
        assert len(unembedded) == 1
        assert unembedded[0].fact_id == "f2"

    def test_ollama_recovery_indexes_pending_records(self, setup_env):
        db, vector_store, embedder, worker = setup_env
        db.insert_or_update_fact(Fact(fact_id="f3", subject="pref", statement="Likes Python", confidence=1.0))

        # 1. Outage period: fails and trips cooldown
        with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Refused")):
            worker.process_pending()
            assert len(db.get_unembedded_facts()) == 1

        # 2. Recovery period: Ollama is back
        embedder.reset_cooldown()
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {"embedding": [0.5] * 768}

        with patch("requests.post", return_value=fake_resp):
            indexed = worker.process_pending()
            assert indexed == 1
            assert len(db.get_unembedded_facts()) == 0
            assert "fact:f3" in vector_store.records

    def test_responsive_worker_shutdown(self, setup_env):
        """Worker in outage backoff must shut down promptly when stop() is called."""
        db, vector_store, embedder, worker = setup_env
        embedder._cooldown_until = time.time() + 100.0  # long cooldown
        worker.outage_check_interval = 60.0  # long interval

        worker.start()
        assert worker.is_outage()
        start = time.time()
        worker.stop(timeout=2.0)
        elapsed = time.time() - start
        assert elapsed < 1.5  # stopped quickly without waiting for outage_check_interval


# ---------------------------------------------------------------------------
# 3. SQLite Deterministic Operations and Service Health
# ---------------------------------------------------------------------------

class TestMemoryServiceOutageResilience:
    @pytest.fixture
    def service(self, tmp_path):
        cfg = MemoryConfig(data_dir=tmp_path, enable_background_indexing=False)
        embedder = OllamaEmbedder(EmbedderConfig(timeout_seconds=0.1))
        vs = MockVectorStore()
        return MemoryService(config=cfg, embedder=embedder, vector_store=vs, enable_background_worker=False)

    def test_sqlite_memory_and_rules_work_during_ollama_outage(self, service):
        """Deterministic facts and interaction rules are 100% operational when Ollama is down."""
        with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Down")):
            # Add and retrieve facts
            fid = service.add_fact("User lives in Tokyo", subject="location")
            facts = service.get_facts(subject="location")
            assert len(facts) == 1
            assert facts[0].statement == "User lives in Tokyo"

            # Set authoritative name
            res = service.set_authoritative_name("Rahul")
            assert res["name"] == "Rahul"
            profile = service.get_identity_profile()
            assert profile["name"] == "Rahul"

            # Deterministic interaction rule
            service.add_fact("When user sends 'ping', respond with 'pong' first.", subject="interaction_rule:ping")
            rules = service.get_interaction_rules()
            assert any(r.get("trigger") == "ping" and r.get("response") == "pong" for r in rules)

            # Prompt context recall still surfaces SQLite facts even if vector retrieval fails
            context = service.recall_prompt_context("ping")
            assert "User lives in Tokyo" in context or "Rahul" in context

    @patch("requests.get")
    def test_accurate_health_reporting_connected(self, mock_get, service):
        """Health diagnostics when Ollama is connected and model is available."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": [{"name": service.embedder.model}]}
        mock_get.return_value = mock_resp

        health = service.check_health()
        assert health["database"] == "Available"
        assert health["vector_store"] == "Available"
        assert health["ollama_endpoint"] == "Connected"
        assert health["embedding_model"] == "Available"
        assert health["semantic_retrieval"] == "Operational"

    @patch("requests.get")
    def test_accurate_health_reporting_outage(self, mock_get, service):
        """Health diagnostics when Ollama connection is refused."""
        mock_get.side_effect = requests.exceptions.ConnectionError("Refused")

        health = service.check_health()
        assert health["database"] == "Available"
        assert health["vector_store"] == "Available"
        assert health["ollama_endpoint"] == "Unavailable"
        assert health["embedding_model"] in ("Unavailable", "Missing")
        assert health["semantic_retrieval"] == "Degraded"

    @patch("requests.get")
    def test_accurate_health_reporting_model_missing(self, mock_get, service):
        """Health diagnostics when Ollama is running but model is missing."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": [{"name": "other-model:latest"}]}
        mock_get.return_value = mock_resp

        health = service.check_health()
        assert health["database"] == "Available"
        assert health["vector_store"] == "Available"
        assert health["ollama_endpoint"] == "Connected"
        assert health["embedding_model"] == "Missing"
        assert health["semantic_retrieval"] == "Degraded"


# ---------------------------------------------------------------------------
# 4. CLI Interruption, EOF, and Normal Exit Handling
# ---------------------------------------------------------------------------

class TestCLILifecycleHandling:
    @patch("builtins.input", side_effect=KeyboardInterrupt)
    @patch("sys.argv", ["jarvis"])
    def test_cli_keyboard_interrupt_logs_and_ends_gracefully(self, mock_input, caplog):
        """KeyboardInterrupt (Ctrl+C) must log SIGINT specifically and print clean exit."""
        with caplog.at_level(logging.INFO):
            with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
                main()
                output = mock_stdout.getvalue()
                assert "Session ended." in output
                assert "Memory database:" in output
                assert "Semantic retrieval:" in output

        log_messages = [r.message for r in caplog.records if "KeyboardInterrupt" in r.message]
        assert len(log_messages) >= 1

    @patch("builtins.input", side_effect=EOFError)
    @patch("sys.argv", ["jarvis"])
    def test_cli_eof_error_logs_and_ends_gracefully(self, mock_input, caplog):
        """EOFError (closed stdin) must log stream closure specifically."""
        with caplog.at_level(logging.INFO):
            with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
                main()
                output = mock_stdout.getvalue()
                assert "Session ended." in output

        log_messages = [r.message for r in caplog.records if "EOFError" in r.message]
        assert len(log_messages) >= 1

    @patch("builtins.input", side_effect=["exit"])
    @patch("sys.argv", ["jarvis"])
    def test_cli_normal_exit_command(self, mock_input, caplog):
        """Typing 'exit' must bid goodbye normally."""
        with caplog.at_level(logging.INFO):
            with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
                main()
                output = mock_stdout.getvalue()
                assert "Goodbye, sir." in output

        log_messages = [r.message for r in caplog.records if "normal" in r.message.lower() or "exit" in r.message.lower()]
        assert len(log_messages) >= 1
