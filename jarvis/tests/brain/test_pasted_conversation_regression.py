"""Regression coverage for the pasted Postman conversation and task persistence failures."""

import sqlite3
import unittest
from unittest.mock import Mock

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.memory import AgentTaskRecord, ConversationMemory
from jarvis.brain.models import AgentType, ResourceLimits, TaskRequest
from jarvis.brain.task_manager import TaskManager


TRANSCRIPT_TURNS = (
    "what is my name",
    "okay good",
    "can u tell me abt ou previous convasation abt postman",
    "what happened",
    "we decussed abt postman can u temm me what we discussed",
    "tell me what we dicussed",
    "what is codex",
    "good answer",
    "why did u start a research?",
)


class PastedConversationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.task_manager = Mock()
        self.brain = JarvisBrain(
            task_manager=self.task_manager,
            decision_router=DecisionRouter(api_key=""),
            memory=ConversationMemory(enable_persistence=False),
        )
        # These turns are the actual conversation history Jarvis should retrieve.
        self.brain.memory.add_user_message("What is Postman used for in API development?")
        self.brain.memory.add_assistant_message(
            "We discussed Postman as a tool for sending HTTP requests and testing APIs."
        )

    def test_pasted_conversation_routes_recall_and_acknowledgements_without_research(self):
        self.assertEqual(TRANSCRIPT_TURNS[1], "okay good")
        ack = self.brain.process(TRANSCRIPT_TURNS[1])
        self.assertIn("Glad that helped", ack.response_text)

        recall = self.brain.process(TRANSCRIPT_TURNS[2])
        self.assertIn("API development", recall.response_text)
        self.assertIn("testing APIs", recall.response_text)
        self.assertEqual(recall.intent, "conversation_recall")

        followup = self.brain.process(TRANSCRIPT_TURNS[4])
        self.assertEqual(followup.intent, "conversation_recall")
        self.assertIn("Postman", followup.response_text)

        broad_recall = self.brain.process(TRANSCRIPT_TURNS[5])
        self.assertEqual(broad_recall.intent, "conversation_recall")
        self.assertIn("testing APIs", broad_recall.response_text)

        codex = self.brain.process(TRANSCRIPT_TURNS[6])
        self.assertIn("OpenAI", codex.response_text)
        self.assertNotIn("Anthropic", codex.response_text)

        good_answer = self.brain.process(TRANSCRIPT_TURNS[7])
        self.assertEqual(good_answer.intent, "conversation")
        self.task_manager.submit_task.assert_not_called()

    def test_why_research_explains_prior_misroute_instead_of_starting_another(self):
        self.brain.memory.store_task(AgentTaskRecord(
            task_id="research_previous",
            agent_type=AgentType.RESEARCH,
            user_request="good answer",
            task_description="good answer",
            status="COMPLETED",
        ))
        answer = self.brain.process(TRANSCRIPT_TURNS[8])
        self.assertEqual(answer.intent, "task_explanation")
        self.assertIn("misread", answer.response_text)
        self.assertIn("good answer", answer.response_text)
        self.task_manager.submit_task.assert_not_called()


class TaskOutcomePersistenceRegressionTests(unittest.TestCase):
    def test_what_happened_reports_the_recent_task_result(self):
        manager = Mock()
        brain = JarvisBrain(
            task_manager=manager,
            decision_router=DecisionRouter(api_key=""),
            memory=ConversationMemory(enable_persistence=False),
        )
        brain.memory.store_task(AgentTaskRecord(
            task_id="research_postman",
            agent_type=AgentType.RESEARCH,
            user_request="research Postman API usage",
            task_description="research Postman API usage",
            status="COMPLETED",
            result="The stored report covered API collections and request testing.",
        ))
        answer = brain.process(TRANSCRIPT_TURNS[3])
        self.assertIn("API collections", answer.response_text)
        self.assertEqual(answer.intent, "task_explanation")
        manager.submit_task.assert_not_called()

    def test_locked_outcome_write_retries_and_only_marks_success(self):
        service = Mock()
        service.log_task.side_effect = [
            sqlite3.OperationalError("database is locked"),
            sqlite3.OperationalError("database is locked"),
            "task_1",
        ]
        manager = TaskManager(ResourceLimits(default_timeout_seconds=30), memory_service=service)
        request = TaskRequest(
            user_input="research request", agent=AgentType.RESEARCH,
            action="DELEGATE", task_description="research request",
        )
        manager._tasks["task_1"] = {
            "status": "RUNNING", "agent": AgentType.RESEARCH, "request": request,
            "context": {}, "created_at": 1.0, "started_at": 1.0,
            "completed_at": None,
        }
        manager._set_task_status("task_1", "COMPLETED", result="saved result")
        self.assertEqual(service.log_task.call_count, 3)
        self.assertIn("task_1", manager._recorded_memory_tasks)
        manager.shutdown()


if __name__ == "__main__":
    unittest.main()
