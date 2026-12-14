"""Comprehensive regression test suite for Brain, Conversation Memory, File Agent Routing, and Research Reliability Fixes.

Covers:
1. Capability registry & truthful answers distinguishing implemented from unimplemented agents.
2. Multi-turn file creation with pending task context merging.
3. Desktop resolution and strict FileSecurityPolicy enforcement without bypass.
4. Pending-task state handling: greetings, cancellation, and intent switching.
5. Natural language interaction rule parsing, persistence, restart survival, and duplicate prevention.
6. Research character limit extraction, budget enforcement, evidence bounding, and fallback preservation.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from jarvis.agents.file.agent import FileAgent
from jarvis.agents.file.security import FileSecurityPolicy
from jarvis.agents.research.agent import ResearchAgent
from jarvis.agents.research.models import (
    OutputConstraints,
    ResearchResult,
    ResearchState,
    Source,
    extract_output_constraints,
    extract_requested_characters,
)
from jarvis.agents.research.router import ResearchRouter
from jarvis.agents.research.synthesizer import ReportSynthesizer
from jarvis.brain.brain import JarvisBrain
from jarvis.brain.memory import SystemMemory
from jarvis.brain.memory_intent import (
    MemoryIntent,
    MemoryOperation,
    MemoryIntentInterpreter,
)
from jarvis.brain.models import (
    AgentType,
    Complexity,
    DecisionRoute,
    ExecutionStrategy,
    IntentCategory,
    ResourceLimits,
    TaskRequest,
    TaskResult,
)
from jarvis.brain.task_manager import TaskManager
from jarvis.memory.config import MemoryConfig
from jarvis.memory.service import MemoryService


def _process_text(brain: JarvisBrain, query: str) -> str:
    """Helper to call brain.process and return response_text."""
    decision = brain.process(query)
    return decision.response_text or ""


# ---------------------------------------------------------------------------
# 1. Capability Answers & System Memory
# ---------------------------------------------------------------------------

class TestCapabilityTruthfulness:
    """Verify that capability queries report File Agent truthfully and do not claim unverified agents."""

    def test_system_memory_reports_file_agent_when_available(self):
        sys_mem = SystemMemory()
        cap_answer = sys_mem.capability_answer()

        assert "File Agent" in cap_answer or "File" in cap_answer
        assert "reading" in cap_answer.lower()
        assert "writing" in cap_answer.lower()
        assert "searching" in cap_answer.lower()
        assert "copying" in cap_answer.lower()

        # Unimplemented agents must be clearly marked
        assert "coding" in cap_answer.lower()
        assert "not yet implemented" in cap_answer.lower()
        assert "computer" in cap_answer.lower()
        assert "phone" in cap_answer.lower()

    def test_system_memory_to_prompt_accuracy(self):
        sys_mem = SystemMemory()
        prompt = sys_mem.to_prompt()

        assert "File (implemented)" in prompt
        assert "reading" in prompt.lower()
        assert "Coding (not implemented)" in prompt
        assert "Computer (not implemented)" in prompt
        assert "Phone (not implemented)" in prompt

    def test_brain_direct_capability_query(self):
        """Brain answers capability questions directly without dispatching or claiming unimplemented agents."""
        brain = JarvisBrain()
        response = _process_text(brain, "What are your capabilities?")

        assert "File Agent" in response or "file operations" in response.lower()
        assert "Research Agent" in response
        assert "not yet implemented" in response.lower()

    def test_brain_file_capability_query(self):
        brain = JarvisBrain()
        route = DecisionRoute(
            intent=IntentCategory.CAPABILITY_QUESTION,
            route=ExecutionStrategy.DIRECT,
            confidence=0.95,
            response_text="",
        )
        with patch.object(brain.router, "classify", return_value=route):
            response = _process_text(brain, "Can you handle files?")

        assert "File" in response
        assert "reading" in response.lower()
        assert "writing" in response.lower()


# ---------------------------------------------------------------------------
# 2. Interaction Rule Parsing, Persistence, and Deduplication
# ---------------------------------------------------------------------------

class TestInteractionRules:
    """Verify natural-language rule extraction, validation, persistence, and execution."""

    @pytest.mark.parametrize(
        "query,expected_trigger,expected_response",
        [
            ("If I say ahh then u should start a convo with hell yeah", "ahh", "hell yeah"),
            ("If I say ahh, reply with hell yeah.", "ahh", "hell yeah"),
            ("When I say ahh, start a conversation with hell yeah.", "ahh", "hell yeah"),
            ("Create a rule: if I say ahh then you should say hell yeah.", "ahh", "hell yeah"),
            ("Whenever I type ahh, respond exactly with hell yeah.", "ahh", "hell yeah"),
            ("If I say 'ping' reply with 'pong'", "ping", "pong"),
            ("When I say hello Jarvis then reply with Greetings!", "hello Jarvis", "Greetings"),
        ],
    )
    def test_deterministic_rule_extraction_variants(self, query, expected_trigger, expected_response):
        interpreter = MemoryIntentInterpreter()
        intent = interpreter.parse_deterministic(query)
        assert intent is not None
        assert intent.operation == MemoryOperation.CREATE_RULE
        assert intent.target_key == expected_trigger
        assert intent.new_value == expected_response

    def test_instruction_words_stripped_cleanly(self):
        query = "If I say test then you should start a conversation with testing complete"
        interpreter = MemoryIntentInterpreter()
        intent = interpreter.parse_deterministic(query)
        assert intent is not None
        assert intent.target_key == "test"
        assert intent.new_value == "testing complete"
        assert "then you should" not in intent.new_value
        assert "start a conversation with" not in intent.new_value

    def test_rule_persistence_and_restart_survival(self, tmp_path):
        """Test rule survives process restart using SQLite/file persistence."""
        cfg1 = MemoryConfig(data_dir=tmp_path, enable_background_indexing=False)
        mem1 = MemoryService(config=cfg1, enable_background_worker=False)
        brain1 = JarvisBrain(memory_service=mem1)

        create_res = _process_text(brain1, "If I say ahh then u should start a convo with hell yeah")
        assert "Rule saved" in create_res or "hell yeah" in create_res

        # Test trigger in Session 1
        response1 = _process_text(brain1, "ahh")
        assert response1 == "hell yeah"

        # Session 2: simulate process restart with fresh instances
        cfg2 = MemoryConfig(data_dir=tmp_path, enable_background_indexing=False)
        mem2 = MemoryService(config=cfg2, enable_background_worker=False)
        brain2 = JarvisBrain(memory_service=mem2)

        # Verify rule works after restart
        response2 = _process_text(brain2, "ahh")
        assert response2 == "hell yeah"

    def test_exact_trigger_matching(self, tmp_path):
        """Verify ahh matches exactly and does not trigger on arbitrary words containing substring."""
        cfg = MemoryConfig(data_dir=tmp_path, enable_background_indexing=False)
        mem = MemoryService(config=cfg, enable_background_worker=False)
        brain = JarvisBrain(memory_service=mem)

        _process_text(brain, "If I say ahh then u should start a convo with hell yeah")

        # Exact trigger
        assert _process_text(brain, "ahh") == "hell yeah"
        assert _process_text(brain, "AHH") == "hell yeah"  # case-insensitive exact match

        # Substring / sentence must NOT trigger
        other_decision = brain.process("ahhh that is great")
        # The conversational LLM may use the recent exchange as context, but
        # the deterministic interaction rule itself must remain exact-match.
        assert other_decision.intent != "interaction_rule"

    def test_duplicate_rule_prevention(self, tmp_path):
        """Repeated creation of the same trigger supersedes cleanly without duplicates."""
        cfg = MemoryConfig(data_dir=tmp_path, enable_background_indexing=False)
        mem = MemoryService(config=cfg, enable_background_worker=False)
        brain = JarvisBrain(memory_service=mem)

        _process_text(brain, "If I say ahh then u should start a convo with hell yeah")
        _process_text(brain, "If I say ahh then reply with heaven yeah")

        # Should be updated to heaven yeah
        assert _process_text(brain, "ahh") == "heaven yeah"

        # Check total interaction rules
        rules = [r for r in mem.get_interaction_rules() if r.get("trigger") == "ahh"]
        assert len(rules) == 1


# ---------------------------------------------------------------------------
# 3. Multi-Turn File Creation & Pending-Task Context
# ---------------------------------------------------------------------------

class TestMultiTurnFileCreation:
    """Verify multi-turn clarification, context retention, and FileSecurityPolicy enforcement."""

    def test_full_multi_turn_file_creation_authorized(self, monkeypatch, tmp_path):
        """Test full conversation sequence with authorized destination."""
        allowed_dir = tmp_path / "workspace"
        allowed_dir.mkdir()
        monkeypatch.setenv("JARVIS_ALLOWED_FILE_ROOTS", str(allowed_dir))

        task_mgr = TaskManager(ResourceLimits(default_timeout_seconds=30))
        brain = JarvisBrain(task_manager=task_mgr)

        # Turn 1: Initial vague request
        t1 = _process_text(brain, "Can you create a file for me?")
        assert "name" in t1.lower()
        assert brain.pending_file_request is not None

        # Turn 2: Provide name and authorized location
        t2 = _process_text(brain, f"Name the file hello and keep it in {allowed_dir}")
        assert "empty" in t2.lower() or "content" in t2.lower()
        assert brain.pending_file_request["name"] == "hello"
        assert str(allowed_dir) in brain.pending_file_request["destination"]

        # Turn 3: Specify empty file
        t3 = _process_text(brain, f"The file should be empty. Its name is hello, and the location is {allowed_dir}.")
        assert "successfully" in t3.lower() or "created" in t3.lower()
        assert brain.pending_file_request is None
        import time
        time.sleep(0.5)
        assert (allowed_dir / "hello").exists()

    def test_desktop_unauthorized_rejection_without_policy_bypass(self, monkeypatch, tmp_path):
        """When Desktop is outside allowed roots, request must be rejected without weakening policy."""
        allowed_dir = tmp_path / "restricted_sandbox"
        allowed_dir.mkdir()
        mock_desktop = tmp_path / "Desktop"
        mock_desktop.mkdir()
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.setenv("JARVIS_ALLOWED_FILE_ROOTS", str(allowed_dir))

        task_mgr = TaskManager(ResourceLimits(default_timeout_seconds=30))
        brain = JarvisBrain(task_manager=task_mgr)

        # Turn 1:
        t1 = _process_text(brain, "Can you create a file for me?")
        assert "name" in t1.lower()

        # Turn 2: Name hello on Desktop
        t2 = _process_text(brain, "Name the file hello and keep it on the Desktop.")
        assert "empty" in t2.lower() or "content" in t2.lower()

        # Turn 3: Empty file
        t3 = _process_text(brain, "The file should be empty. Its name is hello, and the location is Desktop.")

        # Desktop is outside restricted_sandbox -> must be rejected securely!
        assert "outside the configured" in t3 or "outside the authorized workspace" in t3 or "not authorized" in t3 or "access denied" in t3.lower()
        assert brain.pending_file_request is None

    def test_desktop_authorized_creation(self, monkeypatch, tmp_path):
        """When Desktop IS configured in allowed roots, file creation succeeds."""
        mock_desktop = tmp_path / "Desktop"
        mock_desktop.mkdir()

        # Mock Path.home() and Windows registry so Desktop resolves to mock_desktop
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.setattr(JarvisBrain, "_get_windows_desktop_from_registry", lambda self: mock_desktop)
        monkeypatch.setenv("JARVIS_ALLOWED_FILE_ROOTS", str(mock_desktop))

        task_mgr = TaskManager(ResourceLimits(default_timeout_seconds=30))
        brain = JarvisBrain(task_manager=task_mgr)

        # Turn 1
        _process_text(brain, "Can you create a file for me?")
        # Turn 2
        _process_text(brain, "Name the file hello and keep it on the Desktop.")
        # Turn 3
        res = _process_text(brain, "The file should be empty. Its name is hello, and the location is Desktop.")

        assert "created" in res.lower()
        import time
        time.sleep(0.5)
        assert (mock_desktop / "hello").exists()
        assert (mock_desktop / "hello").read_text() == ""


# ---------------------------------------------------------------------------
# 4. Pending-Task State Edge Cases
# ---------------------------------------------------------------------------

class TestPendingTaskStateEdgeCases:
    """Verify pending task state is not corrupted by greetings, cancellation, or intent changes."""

    def test_greeting_during_pending_task(self):
        brain = JarvisBrain()
        _process_text(brain, "Can you create a file for me?")
        assert brain.pending_file_request is not None

        # User says hi
        res = _process_text(brain, "hi")
        assert "hello" in res.lower() or "how can i help" in res.lower()
        # Pending task should still be preserved
        assert brain.pending_file_request is not None

    def test_cancellation_clears_pending_task(self):
        brain = JarvisBrain()
        _process_text(brain, "Can you create a file for me?")
        assert brain.pending_file_request is not None

        res = _process_text(brain, "never mind, cancel that")
        assert "cancelled" in res.lower()
        assert brain.pending_file_request is None

    def test_intent_switch_clears_pending_task(self):
        brain = JarvisBrain()
        _process_text(brain, "Can you create a file for me?")
        assert brain.pending_file_request is not None

        # Switch to research
        with patch.object(brain.router, "classify") as mock_classify:
            mock_classify.return_value = DecisionRoute(
                intent=IntentCategory.RESEARCH_REQUEST,
                route=ExecutionStrategy.DELEGATE,
                complexity=Complexity.LOW,
                agent=AgentType.RESEARCH,
                confidence=0.95,
                requires_agent=True,
                needs_clarification=False,
                response_text="",
                reason="Research task",
            )
            with patch.object(brain.task_manager, "submit_task") as mock_submit:
                mock_submit.return_value = TaskResult(
                    task_id="task_123",
                    status="QUEUED",
                    agent=AgentType.RESEARCH,
                )
                res = _process_text(brain, "Do research about quantum computing")
                assert brain.pending_file_request is None
                assert "task" in res.lower() or "research" in res.lower() or "task_123" in res.lower()

    def test_capability_question_does_not_clear_or_corrupt_pending_task(self):
        brain = JarvisBrain()
        _process_text(brain, "Can you create a file for me?")
        assert brain.pending_file_request is not None

        res = _process_text(brain, "What are your capabilities?")
        assert "File Agent" in res or "File" in res
        # Pending task still intact
        assert brain.pending_file_request is not None


# ---------------------------------------------------------------------------
# 5. Research Character Limits, Evidence Bounding, and Timeouts
# ---------------------------------------------------------------------------

class TestResearchReliabilityAndCharacterLimits:
    """Verify character limit extraction, budget enforcement, evidence bounding, and fallback preservation."""

    def test_extract_requested_characters(self):
        assert extract_requested_characters("Do research about AWS and give the content within 5000 characters.") == 5000
        assert extract_requested_characters("Summary in under 1200 characters") == 1200
        assert extract_requested_characters("Max 3500 chars please") == 3500
        assert extract_requested_characters("Write a report on AI") is None

    def test_extract_output_constraints_character_bound(self):
        constraints, _ = extract_output_constraints("Do research about AWS and give the content within 5000 characters.")
        assert constraints.max_characters == 5000

    def test_research_router_propagates_character_limit(self):
        router = ResearchRouter()
        _, output_constraints, _ = router.route("Do research about AWS and give the content within 5000 characters.")
        assert output_constraints.max_characters == 5000

    def test_synthesizer_evidence_bounding(self):
        """Synthesizer caps findings per source to avoid excessive prompts."""
        synthesizer = ReportSynthesizer(llm=MagicMock())
        sources = {
            f"https://source{i}.com": Source(
                id=i,
                title=f"Source {i}",
                url=f"https://source{i}.com",
                snippet=f"Snippet {i}",
            )
            for i in range(1, 6)
        }
        findings = []
        for i in range(1, 6):
            for j in range(10):
                findings.append(f"Finding {j} for source {i} [Source {i}]")
        state = ResearchState(
            task="Test evidence bounding",
            sources=sources,
            findings=findings,
        )
        evidence = synthesizer._prepare_evidence_for_synthesis(state)
        # Should be bounded to top 4 findings per source
        assert evidence.count("Finding") == 20  # 5 sources * 4 findings

    def test_synthesizer_character_truncation_preserves_citations(self):
        synthesizer = ReportSynthesizer(llm=MagicMock())
        long_body = "A" * 1000
        sources_block = "\n\n### Sources\n- [Source 1] AWS: https://aws.amazon.com"
        full_text = long_body + sources_block

        constraints = OutputConstraints(max_characters=300)
        truncated = synthesizer._enforce_constraints_on_text(full_text, constraints=constraints)

        assert len(truncated) <= 300
        assert "https://aws.amazon.com" in truncated

    def test_research_agent_fallback_preserves_character_limit_and_sources(self):
        """When synthesis fails or times out, fallback report is source-grounded and respects char limit."""
        agent = ResearchAgent()
        sources = {
            "https://docs.aws.amazon.com": Source(
                id=1,
                title="AWS Documentation",
                url="https://docs.aws.amazon.com",
                snippet="AWS offers compute, storage, and networking services.",
            )
        }
        findings = ["AWS is the leading cloud provider. [Source 1]"]

        state = ResearchState(
            task="Research AWS within 500 characters",
            requested_characters=500,
            constraints=OutputConstraints(max_characters=500),
            sources=sources,
            findings=findings,
        )

        fallback = agent._partial_report(state, error="LLM synthesis timeout exceeded")

        assert len(fallback) <= 500
        assert "AWS" in fallback
        assert "https://docs.aws.amazon.com" in fallback
