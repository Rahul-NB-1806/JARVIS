"""Integration coverage for decision routing and the responsive Brain loop."""

import unittest
import threading
import time
from unittest.mock import Mock

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.brain_llm import OllamaConnectionError
from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.models import (
    AgentType, Complexity, ExecutionStrategy, IntentCategory,
    IntentInterpretation, ResourceLimits, TaskResult,
)
from jarvis.brain.task_manager import TaskManager


class FakeQwen:
    def __init__(self, answer="Hello from Qwen", error=None):
        self.answer = answer
        self.error = error
        self.calls = 0
        self.interpret_calls = 0

    def interpret_intent(self, *, user_input, conversation_context="", system_context=""):
        self.interpret_calls += 1
        text = user_input.lower()
        if "can you do research" in text:
            intent, action, agent = IntentCategory.CAPABILITY_QUESTION, ExecutionStrategy.DIRECT, AgentType.NONE
            response = "Yes. Jarvis has a Research Agent for web-based research."
        elif "research" in text and "latest" in text:
            intent, action, agent = IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE, AgentType.RESEARCH
            response = ""
        elif "research this" in text and "nvidia" in conversation_context.lower():
            intent, action, agent = IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE, AgentType.RESEARCH
            response = ""
        elif "research this" in text:
            intent, action, agent = IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION, AgentType.NONE
            response = "What topic should I research?"
        elif text.strip() == "i need help":
            intent, action, agent = IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION, AgentType.NONE
            response = "What would you like help with?"
        elif "build a react" in text:
            intent, action, agent = IntentCategory.CODING_REQUEST, ExecutionStrategy.DELEGATE, AgentType.CODING
            response = ""
        elif text.startswith("how are you") or text.startswith("what is"):
            intent, action, agent = IntentCategory.INFORMATION, ExecutionStrategy.DIRECT, AgentType.NONE
            response = ""
        else:
            intent, action, agent = IntentCategory.CONVERSATION, ExecutionStrategy.DIRECT, AgentType.NONE
            response = ""
        return IntentInterpretation(
            intent=intent, action=action, complexity=Complexity.LOW,
            requires_reasoning=False, requires_agent=agent != AgentType.NONE,
            agent=agent, confidence=0.95, reason="test semantic interpretation",
            needs_clarification=action == ExecutionStrategy.ASK_CLARIFICATION,
            task=("Research the latest NVIDIA GPUs" if "research this" in text and "nvidia" in conversation_context.lower() else user_input),
            response_text=response,
        )

    def generate_text(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return self.answer


class TestBrainDecisionFlow(unittest.TestCase):
    def make_brain(self, task_manager=None, qwen=None):
        manager = task_manager or Mock()
        brain = JarvisBrain(
            task_manager=manager,
            resource_limits=ResourceLimits(default_timeout_seconds=30),
            decision_router=DecisionRouter(api_key=""),
        )
        brain.llm = qwen or FakeQwen()
        brain.router.semantic_classifier = brain.llm.interpret_intent
        brain._await_task_completion = Mock(side_effect=AssertionError("must not block on background work"))
        return brain, manager

    def test_conversation_uses_qwen_directly_without_task_manager(self):
        qwen = FakeQwen("I'm doing well and ready to chat.")
        brain, manager = self.make_brain(qwen=qwen)
        result = brain.process("how are you?")
        self.assertIn("doing well", result.response_text)
        self.assertEqual(qwen.calls, 1)
        manager.submit_task.assert_not_called()

    def test_qwen_unavailable_reports_model_failure_instead_of_inventing_reply(self):
        brain, manager = self.make_brain(qwen=FakeQwen(error=OllamaConnectionError("offline")))
        result = brain.process("how are you?")
        self.assertIn("couldn't reach", result.response_text)
        manager.submit_task.assert_not_called()

    def test_unrecognized_casual_text_is_sent_to_qwen(self):
        qwen = FakeQwen("Doing well, thanks for asking!")
        brain, manager = self.make_brain(qwen=qwen)
        result = brain.process("how are u?")
        self.assertIn("Doing well", result.response_text)
        self.assertEqual(qwen.calls, 1)
        manager.submit_task.assert_not_called()

    def test_greeting_is_generated_by_qwen(self):
        qwen = FakeQwen("Hello! How can I help?")
        brain, _ = self.make_brain(qwen=qwen)
        result = brain.process("hey there")
        self.assertEqual(result.response_text, "Hello! How can I help?")
        self.assertEqual(qwen.calls, 1)

    def test_capability_question_does_not_create_a_research_task(self):
        brain, manager = self.make_brain(qwen=FakeQwen())
        result = brain.process("Can you do research?")
        self.assertIn("Research Agent", result.response_text)
        manager.submit_task.assert_not_called()

    def test_context_resolves_research_this(self):
        manager = Mock()
        manager.submit_task.return_value = TaskResult(
            task_id="research_nvidia", status="QUEUED", agent=AgentType.RESEARCH,
        )
        brain, manager = self.make_brain(task_manager=manager, qwen=FakeQwen())
        brain.memory.add_assistant_message("The latest NVIDIA GPUs were the topic.")
        result = brain.process("Can you research this?")
        self.assertEqual(result.task_id, "research_nvidia")
        manager.submit_task.assert_called_once()

    def test_unresolved_research_this_asks_for_clarification(self):
        qwen = FakeQwen()
        brain, manager = self.make_brain(qwen=qwen)
        result = brain.process("Can you research this?")
        self.assertIn("topic should I research", result.response_text)
        manager.submit_task.assert_not_called()

    def test_empty_qwen_output_uses_a_safe_information_fallback(self):
        brain, _ = self.make_brain(qwen=FakeQwen(answer=""))
        result = brain.process("what is recursion?")
        self.assertIn("couldn't reach the local language model", result.response_text)

    def test_ambiguous_request_asks_without_qwen_or_task_submission(self):
        qwen = FakeQwen()
        brain, manager = self.make_brain(qwen=qwen)
        result = brain.process("I need help")
        self.assertIn("what would you like help with", result.response_text.lower())
        self.assertEqual(qwen.calls, 0)
        manager.submit_task.assert_not_called()

    def test_research_returns_immediately_with_task_id(self):
        manager = Mock()
        manager.submit_task.return_value = TaskResult(
            task_id="research_demo", status="QUEUED", agent=AgentType.RESEARCH,
        )
        brain, _ = self.make_brain(task_manager=manager)
        result = brain.process("research the latest AI models")
        self.assertEqual(result.task_id, "research_demo")
        self.assertIn("status research_demo", result.response_text)
        brain._await_task_completion.assert_not_called()

    def test_unsupported_agent_returns_not_implemented_without_task(self):
        manager = Mock()
        brain, _ = self.make_brain(task_manager=manager)
        result = brain.process("build a React login page")
        self.assertIn("not implemented", result.response_text.lower())
        manager.submit_task.assert_not_called()

    def test_result_command_uses_qwen_for_final_communication(self):
        manager = Mock()
        manager.get_task_status.return_value = {
            "task_id": "research_done", "status": "COMPLETED", "agent": "RESEARCH",
            "result": "Research report text", "user_input": "research topic",
            "task_description": "research topic", "completed_at": 1.0,
        }
        qwen = FakeQwen("Here is the clear summary.")
        brain, _ = self.make_brain(task_manager=manager, qwen=qwen)
        result = brain.process("result research_done")
        self.assertEqual(result.response_text, "Here is the clear summary.")
        self.assertEqual(qwen.calls, 1)

    def test_user_can_continue_chat_while_real_background_task_runs(self):
        manager = TaskManager(ResourceLimits(default_timeout_seconds=30))
        self.addCleanup(manager._executor.shutdown, wait=True, cancel_futures=True)
        started, release = threading.Event(), threading.Event()

        def slow_research(_task_request):
            started.set()
            release.wait(3)
            return "done"

        manager._execute_research_agent = slow_research
        qwen = FakeQwen("I'm doing well.")
        brain, _ = self.make_brain(task_manager=manager, qwen=qwen)
        submitted = brain.process("research the latest AI models")
        self.assertTrue(submitted.task_id)
        self.assertTrue(started.wait(1))

        start = time.perf_counter()
        response = brain.process("how are you?")
        elapsed = time.perf_counter() - start
        self.assertIn("doing well", response.response_text)
        self.assertLess(elapsed, 0.5)
        self.assertEqual(manager.get_task_status(submitted.task_id)["status"], "RUNNING")
        release.set()


if __name__ == "__main__":
    unittest.main()
