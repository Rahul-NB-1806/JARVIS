"""Phase 8 End-to-End Acceptance Tests (Tests A-F).

Validates the full Brain -> DecisionRouter -> TaskManager -> Research Agent integration
under deterministic, isolated testing conditions.
"""

import unittest
from unittest.mock import MagicMock, patch

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.memory import ConversationMemory
from jarvis.brain.models import (
    AgentType,
    BrainAction,
    Complexity,
    ExecutionStrategy,
    IntentCategory,
    IntentInterpretation,
    ResourceLimits,
    TaskRequest,
    TaskResult,
)
from jarvis.brain.task_manager import TaskManager


class FakeAcceptanceLLM:
    """Mock LLM supporting deterministic intent interpretation and text generation."""

    def __init__(self):
        self.interpret_calls = []
        self.generate_calls = []

    def interpret_intent(self, *, user_input, conversation_context="", system_context=""):
        self.interpret_calls.append({
            "user_input": user_input,
            "context": conversation_context,
        })
        text = user_input.lower().strip()

        if text in {"hi", "hello", "good morning", "thanks", "how are you?"}:
            return IntentInterpretation(
                intent=IntentCategory.CONVERSATION,
                action=ExecutionStrategy.DIRECT,
                complexity=Complexity.LOW,
                requires_reasoning=False,
                requires_agent=False,
                agent=AgentType.NONE,
                confidence=0.99,
                reason="Conversational greeting/chitchat",
                needs_clarification=False,
                task=user_input,
                response_text="Hello! How can I assist you today?",
            )
        elif "research" in text and ("ai" in text or "latest" in text or "developments" in text):
            return IntentInterpretation(
                intent=IntentCategory.RESEARCH_REQUEST,
                action=ExecutionStrategy.DELEGATE,
                complexity=Complexity.HIGH,
                requires_reasoning=True,
                requires_agent=True,
                agent=AgentType.RESEARCH,
                confidence=0.95,
                reason="Web research requested",
                needs_clarification=False,
                task=user_input,
                response_text="",
            )
        elif "research this" in text and not conversation_context:
            return IntentInterpretation(
                intent=IntentCategory.AMBIGUOUS,
                action=ExecutionStrategy.ASK_CLARIFICATION,
                complexity=Complexity.LOW,
                requires_reasoning=False,
                requires_agent=False,
                agent=AgentType.NONE,
                confidence=0.90,
                reason="Missing research topic",
                needs_clarification=True,
                task=user_input,
                response_text="What topic would you like me to research?",
            )
        elif "explain" in text and "finding" in text:
            return IntentInterpretation(
                intent=IntentCategory.INFORMATION,
                action=ExecutionStrategy.DIRECT,
                complexity=Complexity.MEDIUM,
                requires_reasoning=True,
                requires_agent=False,
                agent=AgentType.NONE,
                confidence=0.95,
                reason="Follow-up question about prior research",
                needs_clarification=False,
                task=user_input,
                response_text="",
            )
        else:
            return IntentInterpretation(
                intent=IntentCategory.INFORMATION,
                action=ExecutionStrategy.DIRECT,
                complexity=Complexity.LOW,
                requires_reasoning=False,
                requires_agent=False,
                agent=AgentType.NONE,
                confidence=0.90,
                reason="General information query",
                needs_clarification=False,
                task=user_input,
                response_text="",
            )

    def generate_text(self, prompt="", system_prompt="", temperature=None):
        self.generate_calls.append({"prompt": prompt})
        if "finding" in prompt.lower() and "finding 2" in prompt.lower():
            return "The second finding explains autonomous execution and safety sandboxing."
        return "Deterministic response from JarvisBrain."


class TestEndToEndAcceptance(unittest.TestCase):
    """Execution of Phase 8 Acceptance Tests A through F."""

    def setUp(self):
        self.fake_llm = FakeAcceptanceLLM()
        self.memory = ConversationMemory(enable_persistence=False)
        self.task_manager = TaskManager(
            resource_limits=ResourceLimits(max_concurrent_research=1, default_timeout_seconds=30)
        )
        self.brain = JarvisBrain(
            task_manager=self.task_manager,
            decision_router=DecisionRouter(api_key=""),
            memory=self.memory,
        )
        self.brain.llm = self.fake_llm
        self.brain.router.semantic_classifier = self.fake_llm.interpret_intent

    def tearDown(self):
        self.task_manager._executor.shutdown(wait=True, cancel_futures=True)

    def test_a_conversation(self):
        """Test A: Input 'hi' receives conversational handling without research."""
        decision = self.brain.process("hi")
        self.assertEqual(decision.action, BrainAction.RESPOND)
        self.assertEqual(decision.agent, AgentType.NONE)
        self.assertIn("help you", decision.response_text.lower())
        self.assertEqual(len(self.task_manager.list_tasks()), 0)

    def test_b_real_research_delegation(self):
        """Test B: Research request delegates to TaskManager and invokes Research Agent."""
        mock_research_agent = MagicMock()
        mock_result = MagicMock()
        mock_result.status = "SUFFICIENT"
        mock_result.report = "AI agents utilize multi-step planning and web retrieval [Source 1: arxiv.org]."
        mock_result.sources = [{"title": "Arxiv", "url": "https://arxiv.org/abs/123"}]
        mock_result.findings = ["AI agents utilize multi-step planning"]
        mock_research_agent.research.return_value = mock_result

        with patch.object(self.task_manager, "_execute_research_agent", return_value=mock_result.report):
            decision = self.brain.process("Research the latest developments in AI agents.")
            self.assertEqual(decision.action, BrainAction.DELEGATE)
            self.assertEqual(decision.agent, AgentType.RESEARCH)
            self.assertIsNotNone(decision.task_id)
            self.assertIn("research started in the background", decision.response_text.lower())

    def test_c_follow_up_context(self):
        """Test C: 'Can you explain the second finding?' uses previous research context."""
        # Seed memory with prior research result
        self.memory.add_user_message("Research AI agents")
        self.memory.add_assistant_message("Finding 1: Planning.\nFinding 2: Autonomous execution and tool sandboxing.")
        self.memory.store_agent_result(
            task_id="task-prev-1",
            result="Finding 1: Planning.\nFinding 2: Autonomous execution and tool sandboxing.",
            status="COMPLETED",
        )

        decision = self.brain.process("Can you explain the second finding?")
        self.assertEqual(decision.action, BrainAction.RESPOND)
        self.assertEqual(decision.agent, AgentType.NONE)
        # Ensure context reached generation
        self.assertGreaterEqual(len(self.fake_llm.generate_calls), 1)
        last_prompt = self.fake_llm.generate_calls[-1]["prompt"]
        self.assertIn("finding", last_prompt.lower())

    def test_d_missing_research_topic_clarification(self):
        """Test D: 'Research this for me.' without prior context asks for clarification."""
        decision = self.brain.process("Research this for me.")
        self.assertEqual(decision.action, BrainAction.FOLLOW_UP)
        self.assertIn("what topic", decision.response_text.lower())
        self.assertEqual(len(self.task_manager.list_tasks()), 0)

    def test_e_research_failure_propagation(self):
        """Test E: Research Agent failure propagates as clean error, no fake report."""
        class FailingResearchAgent:
            def research(self, task):
                raise RuntimeError("Tavily search rate limit exceeded")

        req = TaskRequest(
            task_id="task-fail-test",
            user_input="research quantum computing",
            agent=AgentType.RESEARCH,
            action=BrainAction.DELEGATE,
            task_description="research quantum computing",
            context={"research_agent": FailingResearchAgent()},
        )
        self.task_manager.submit_task(req)

        # Wait for background task failure
        import time
        deadline = time.time() + 4.0
        status = None
        while time.time() < deadline:
            st = self.task_manager.get_task_status("task-fail-test")
            if st and st.get("status") in {"FAILED", "COMPLETED"}:
                status = st
                break
            time.sleep(0.05)

        self.assertIsNotNone(status)
        self.assertEqual(status["status"], "FAILED")
        self.assertIn("Tavily search rate limit exceeded", status.get("error", ""))
        self.assertIsNone(status.get("result"))

    def test_f_session_isolation(self):
        """Test F: Fresh task isolation prevents leakage of prior research."""
        mem1 = ConversationMemory(enable_persistence=False)
        mem1.add_user_message("Topic Alpha")
        mem1.store_fact("user_name", "Alice")

        mem2 = ConversationMemory(enable_persistence=False)
        self.assertEqual(mem2.get_facts(), {})
        self.assertEqual(mem2.get_messages(), [])


if __name__ == "__main__":
    unittest.main()
