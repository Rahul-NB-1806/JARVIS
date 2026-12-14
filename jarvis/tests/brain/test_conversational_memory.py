"""Automated regression tests for Conversational Memory and Semantic Decision Routing."""

import unittest
from unittest.mock import MagicMock, Mock, patch

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.brain_llm import OllamaConnectionError
from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.memory import AgentTaskRecord, ConversationMemory, SystemMemory
from jarvis.brain.models import (
    AgentType, BrainAction, BrainDecision, Complexity, ExecutionStrategy,
    IntentCategory, IntentInterpretation, ResourceLimits, TaskRequest,
)
from jarvis.brain.task_manager import TaskManager


class FakeQwenMemoryLLM:
    """Mock LLM to test context and memory propagation deterministically."""

    def __init__(self, answer="Default response", error=None):
        self.answer = answer
        self.error = error
        self.interpret_calls = []
        self.generate_calls = []

    def interpret_intent(self, *, user_input, conversation_context="", system_context=""):
        self.interpret_calls.append({
            "user_input": user_input,
            "conversation_context": conversation_context,
            "system_context": system_context,
        })
        if self.error:
            raise self.error
        text = user_input.lower().strip()
        if "research" in text and "ai" in text:
            intent, action, agent = IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE, AgentType.RESEARCH
        elif text == "i need help":
            intent, action, agent = IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION, AgentType.NONE
        elif "what is my name" in text or "what did i just tell you" in text or "what is aws" in text:
            intent, action, agent = IntentCategory.INFORMATION, ExecutionStrategy.DIRECT, AgentType.NONE
        else:
            intent, action, agent = IntentCategory.CONVERSATION, ExecutionStrategy.DIRECT, AgentType.NONE

        return IntentInterpretation(
            intent=intent,
            action=action,
            complexity=Complexity.LOW,
            requires_reasoning=False,
            requires_agent=agent != AgentType.NONE,
            agent=agent,
            confidence=0.95,
            reason="test classification",
            needs_clarification=action == ExecutionStrategy.ASK_CLARIFICATION,
            task=user_input,
            response_text="",
        )

    def generate_text(self, prompt="", system_prompt="", temperature=None):
        self.generate_calls.append({
            "prompt": prompt,
            "system_prompt": system_prompt,
            "temperature": temperature,
        })
        if self.error:
            raise self.error
        if "what is my name" in prompt.lower() and "leo" in prompt.lower():
            return "Your name is Leo."
        if "what did i just tell you" in prompt.lower() and "leo" in prompt.lower():
            return "You just told me that your name is Leo."
        if "favorite color" in prompt.lower():
            return "I don't know your favorite color since it was not mentioned."
        return self.answer


class TestConversationalMemoryAndRouting(unittest.TestCase):
    """Test suite covering the 12 regression scenarios."""

    def setUp(self):
        self.qwen = FakeQwenMemoryLLM()
        self.task_manager = Mock()
        self.brain = JarvisBrain(
            task_manager=self.task_manager,
            decision_router=DecisionRouter(api_key=""),
            memory=ConversationMemory(enable_persistence=False),
        )
        self.brain.llm = self.qwen
        self.brain.router.semantic_classifier = self.qwen.interpret_intent

    def test_01_user_provides_name_and_recalls_on_later_turn(self):
        # Turn 1: User gives name
        r1 = self.brain.process("my name is leo.")
        self.assertIn("user_name", self.brain.memory.get_facts())
        self.assertEqual(self.brain.memory.get_facts()["user_name"], "Leo")

        # Turn 2: User asks for their name
        r2 = self.brain.process("what is my name?")
        self.assertEqual(r2.response_text, "Your name is Leo.")
        # Identity facts are answered directly from authoritative memory.
        self.assertEqual(self.qwen.generate_calls, [])

    def test_02_followup_question_uses_previous_context(self):
        self.brain.process("my name is leo.")
        r2 = self.brain.process("what did I just tell you?")
        self.assertEqual(r2.response_text, "You just told me that your name is Leo.")

    def test_03_unknown_personal_fact_not_fabricated(self):
        self.brain.process("hello there")
        r2 = self.brain.process("what is my favorite color?")
        self.assertIn("don't know", r2.response_text.lower())

    def test_04_genuine_ambiguity_triggers_clarification(self):
        r = self.brain.process("i need help")
        self.assertEqual(r.action, BrainAction.FOLLOW_UP)
        self.assertEqual(r.intent, "ambiguous_request")

    def test_05_relevant_conversation_context_reaches_qwen_routing(self):
        self.brain.process("I am working on Python programming")
        self.brain.process("what was I working on?")
        last_interpret = self.qwen.interpret_calls[-1]
        self.assertIn("Python programming", last_interpret["conversation_context"])

    def test_06_relevant_context_reaches_response_generation(self):
        self.brain.process("I love hiking in the mountains.")
        self.brain.process("what do I love doing?")
        last_generate = self.qwen.generate_calls[-1]
        self.assertIn("hiking in the mountains", last_generate["prompt"])

    def test_07_qwen_timeout_not_misclassified_as_ambiguity(self):
        timeout_brain = JarvisBrain(
            task_manager=self.task_manager,
            decision_router=DecisionRouter(api_key=""),
        )
        failing_qwen = FakeQwenMemoryLLM(error=OllamaConnectionError("Connection timed out after 30.0s"))
        timeout_brain.llm = failing_qwen
        timeout_brain.router.semantic_classifier = failing_qwen.interpret_intent

        result = timeout_brain.process("what is the weather today?")
        self.assertEqual(result.intent, "error_occurred")
        self.assertNotEqual(result.action, BrainAction.FOLLOW_UP)
        self.assertIn("couldn't reach", result.response_text.lower())

    def test_08_greeting_fast_path_still_works_instantly(self):
        r1 = self.brain.process("hi")
        self.assertEqual(r1.intent, "conversation")
        self.assertIn("Hello! How can I help you today?", r1.response_text)
        # Should not call Qwen generate_text
        self.assertEqual(len(self.qwen.generate_calls), 0)

    def test_09_normal_questions_not_classified_using_hardcoded_rules(self):
        # Verify that normal questions route through semantic_classifier
        self.brain.process("what is AWS?")
        self.assertEqual(len(self.qwen.interpret_calls), 1)
        self.assertEqual(self.qwen.interpret_calls[0]["user_input"], "what is AWS?")

    def test_10_research_requests_invoke_task_manager_in_production(self):
        self.task_manager.submit_task.return_value = Mock(
            task_id="research_test123",
            status="QUEUED",
            agent=AgentType.RESEARCH,
        )
        result = self.brain.process("research the latest AI models")
        self.task_manager.submit_task.assert_called_once()
        self.assertEqual(result.agent, AgentType.RESEARCH)

    def test_11_duplicate_routing_logic_consolidated(self):
        from jarvis.brain.router import BrainRouter as CompatRouter
        from jarvis.brain.brain_router import BrainRouter as BrainRouterCompat
        self.assertIs(CompatRouter, DecisionRouter)
        self.assertIs(BrainRouterCompat, DecisionRouter)

    def test_12_existing_task_manager_and_agent_functionality_intact(self):
        real_tm = TaskManager(ResourceLimits(default_timeout_seconds=30))
        status = real_tm.get_all_tasks_status()
        self.assertIsInstance(status, list)
        self.assertFalse(hasattr(real_tm, "_simulate_research"))

    def test_13_creator_claim_distinguished_from_user_name(self):
        self.brain.process("my name is leo.")
        self.assertEqual(self.brain.memory.get_facts().get("user_name"), "Leo")

        # Statement about building Jarvis
        self.brain.process("I built Jarvis myself.")
        facts = self.brain.memory.get_facts()
        # Name should NOT be overwritten with creator or myself
        self.assertEqual(facts.get("user_name"), "Leo")
        # Should record creator claim
        self.assertIn("creator_claim", facts)
        self.assertIn("User-provided claim", facts["creator_claim"])

    def test_14_memory_persists_across_application_restarts(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_memory_file = Path(tmp_dir) / "test_memory.json"
            
            # Session 1: User introduces name
            mem1 = ConversationMemory(persistence_file=temp_memory_file, enable_persistence=True)
            mem1.add_user_message("my name is leo.")
            self.assertEqual(mem1.get_facts().get("user_name"), "Leo")
            self.assertTrue(temp_memory_file.exists())

            # Session 2: Fresh instance (simulating application restart)
            mem2 = ConversationMemory(persistence_file=temp_memory_file, enable_persistence=True)
            self.assertEqual(mem2.get_facts().get("user_name"), "Leo")
            self.assertIn("Leo", mem2.get_memory_context_prompt())

    def test_15_name_contradiction_safely_resolved(self):
        self.brain.process("my name is leo.")
        self.assertEqual(self.brain.memory.get_facts().get("user_name"), "Leo")

        # User updates name
        self.brain.process("Actually, call me Alexander.")
        self.assertEqual(self.brain.memory.get_facts().get("user_name"), "Alexander")
        self.assertIn("user_name", self.brain.memory._fact_history)
        self.assertIn("Leo", self.brain.memory._fact_history["user_name"])


if __name__ == "__main__":
    unittest.main()
