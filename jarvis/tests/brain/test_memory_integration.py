"""Integration Tests for Jarvis Brain and TaskManager with Long-Term Memory."""

import gc
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.models import AgentType, BrainAction, BrainDecision, ResourceLimits, TaskRequest, TaskResult
from jarvis.brain.task_manager import TaskManager
from jarvis.memory.config import MemoryConfig
from jarvis.memory.models import TaskRecord, VectorRecord
from jarvis.memory.service import MemoryService
from jarvis.memory.vector_store import BaseVectorStore


class FastMockVectorStore(BaseVectorStore):
    """Deterministic in-memory vector store for integration testing."""

    def __init__(self):
        self.records = {}

    def upsert(self, records):
        for r in records:
            self.records[r.id] = r

    def query(self, query_vector, top_k=5, where=None):
        from jarvis.memory.models import MemoryHit

        hits = []
        for r in self.records.values():
            hits.append(
                MemoryHit(
                    id=r.id,
                    text=r.text,
                    type=r.metadata.get("type", "episodic"),
                    similarity=0.90,
                    score=0.90,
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


class FastMockEmbedder:
    def __init__(self):
        self.dim = 768

    def embed_text(self, text):
        return [0.05] * self.dim

    def embed_batch(self, texts):
        return [[0.05] * self.dim for _ in texts]


class FakeLLM:
    def __init__(self):
        self.calls = []

    def interpret_intent(self, user_input, **kwargs):
        from jarvis.brain.models import Complexity, ExecutionStrategy, IntentCategory, IntentInterpretation

        lower = user_input.lower()
        if "research" in lower:
            return IntentInterpretation(
                intent=IntentCategory.RESEARCH_REQUEST,
                action=ExecutionStrategy.DELEGATE,
                agent=AgentType.RESEARCH,
                complexity=Complexity.LOW,
                requires_agent=True,
                requires_reasoning=False,
                confidence=0.95,
                reason="research request",
                task=user_input,
            )
        return IntentInterpretation(
            intent=IntentCategory.INFORMATION,
            action=ExecutionStrategy.DIRECT,
            agent=AgentType.NONE,
            complexity=Complexity.LOW,
            requires_agent=False,
            requires_reasoning=True,
            confidence=0.95,
            reason="direct question",
            task=user_input,
            response_text="",
        )

    def generate_text(self, prompt, **kwargs):
        self.calls.append(prompt)
        if "dark mode" in prompt.lower() or "preference" in prompt.lower():
            return "Based on your saved preference, you prefer dark mode."
        if "research" in prompt.lower() and "quantum" in prompt.lower():
            return "In our previous session, I researched quantum computing and found 5 key papers."
        return "I recall our previous discussion."


class TestMemoryBrainIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.data_dir = Path(self.temp_dir.name)
        self.cfg = MemoryConfig(data_dir=self.data_dir, enable_background_indexing=False)

    def tearDown(self):
        gc.collect()
        self.temp_dir.cleanup()

    def test_brain_logs_turns_and_recalls_after_restart(self):
        # Session 1: Create brain with persistent memory
        mem_service1 = MemoryService(
            config=self.cfg,
            embedder=FastMockEmbedder(),
            vector_store=FastMockVectorStore(),
            enable_background_worker=False,
        )
        fake_llm1 = FakeLLM()
        brain1 = JarvisBrain(
            memory_service=mem_service1,
            resource_limits=ResourceLimits(default_timeout_seconds=30),
            decision_router=DecisionRouter(api_key=""),
        )
        brain1.llm = fake_llm1
        brain1.router.semantic_classifier = fake_llm1.interpret_intent

        # User converses
        r1 = brain1.process("Hello Jarvis, remember that I like dark mode.")
        self.assertIn("dark mode", r1.response_text.lower())

        # Index pending records
        mem_service1.ingest_worker.process_all_pending()

        # End Session 1 and close
        mem_service1.end_session()
        mem_service1.close()
        del brain1
        del mem_service1
        gc.collect()

        # Session 2: Restart with a new Brain instance pointing to the same database!
        mem_service2 = MemoryService(
            config=self.cfg,
            embedder=FastMockEmbedder(),
            vector_store=FastMockVectorStore(),
            enable_background_worker=False,
        )
        # Re-sync vector store from SQLite
        mem_service2.reindex()

        fake_llm2 = FakeLLM()
        brain2 = JarvisBrain(
            memory_service=mem_service2,
            resource_limits=ResourceLimits(default_timeout_seconds=30),
            decision_router=DecisionRouter(api_key=""),
        )
        brain2.llm = fake_llm2
        brain2.router.semantic_classifier = fake_llm2.interpret_intent

        # Ask about preference in new session
        r2 = brain2.process("What are my saved preferences?")
        self.assertIsNotNone(r2)
        # Check that prompt received the recalled context
        self.assertTrue(any("dark mode" in p.lower() for p in fake_llm2.calls))

        # Check measured latency
        self.assertGreaterEqual(mem_service2.last_recall_latency_ms, 0.0)
        self.assertLess(mem_service2.last_recall_latency_ms, 800.0)

        mem_service2.close()

    def test_task_manager_records_terminal_task_in_memory(self):
        mem_service = MemoryService(
            config=self.cfg,
            embedder=FastMockEmbedder(),
            vector_store=FastMockVectorStore(),
            enable_background_worker=False,
        )
        tm = TaskManager(
            resource_limits=ResourceLimits(default_timeout_seconds=30),
            memory_service=mem_service,
        )

        # Directly execute a mock research task that completes
        def fake_exec(_req):
            return "Quantum computing report: 5 papers surveyed."

        tm._execute_research_agent = fake_exec

        res = tm.submit_task(
            TaskRequest(
                task_id="task_qc_1",
                agent=AgentType.RESEARCH,
                action=BrainAction.DELEGATE,
                user_input="Research quantum computing",
                task_description="Research quantum computing",
            )
        )
        self.assertEqual(res.status, "QUEUED")

        # Wait for background task to complete
        future = tm._futures.get("task_qc_1")
        if future:
            future.result(timeout=5.0)

        # Confirm recorded in SQLite tasks
        recorded = mem_service.db.get_task("task_qc_1")
        self.assertIsNotNone(recorded)
        self.assertEqual(recorded.status, "completed")
        self.assertIn("Quantum computing report", recorded.outcome)

        # Ingest and recall
        mem_service.ingest_worker.process_all_pending()
        hits = mem_service.recall("What research did you do?")
        self.assertGreaterEqual(len(hits), 1)

        mem_service.close()
        tm._executor.shutdown(wait=False)


if __name__ == "__main__":
    unittest.main()
