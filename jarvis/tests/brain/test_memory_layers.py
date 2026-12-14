"""System, conversation, task, and explicit regression memory coverage."""

import json
import unittest
from pathlib import Path

from jarvis.brain.memory import (
    AgentTaskRecord, ConversationMemory, InterpretationRegressionStore, SystemMemory,
)


class TestMemoryLayers(unittest.TestCase):
    def test_system_identity_is_separate_and_truthful_about_agents(self):
        memory = SystemMemory(brain_model="qwen2.5:3b")
        self.assertIn("Jarvis", memory.to_prompt())
        self.assertIn("Research (implemented)", memory.to_prompt())
        self.assertIn("Coding (not implemented)", memory.to_prompt())
        self.assertIn("working Research Agent", memory.capability_answer())
        self.assertIn("I'm Jarvis", memory.capability_answer())

    def test_conversation_context_excludes_current_turn_and_task_memory_is_bounded(self):
        memory = ConversationMemory(max_recent_messages=8, max_task_records=10)
        memory.add_user_message("Research Tesla.")
        memory.add_assistant_message("Research is running.")
        memory.add_user_message("Compare it with BYD.")
        context = memory.get_conversation_context()
        self.assertIn("Research Tesla", context)
        self.assertNotIn("Compare it with BYD", context)

        for index in range(5):
            memory.store_task(AgentTaskRecord(
                task_id=f"research_{index}", agent_type="RESEARCH",
                user_request=f"Research topic {index}", task_description=f"Topic {index}",
                status="RUNNING",
            ))
        tasks = memory.get_relevant_task_context("status")
        self.assertEqual(len(tasks), 3)
        self.assertEqual(tasks[-1]["task_id"], "research_4")

    def test_interpretation_failures_are_recorded_only_when_explicitly_requested(self):
        path = Path(__file__).resolve().parents[2] / ".intent_regression_test.jsonl"
        try:
            store = InterpretationRegressionStore(path)
            store.record_failure(
                "Can you do research?", "RESEARCH_REQUEST", "CAPABILITY_QUESTION",
            )
            entry = json.loads(path.read_text(encoding="utf-8").strip())
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(entry["predicted_intent"], "RESEARCH_REQUEST")
        self.assertEqual(entry["correct_intent"], "CAPABILITY_QUESTION")
        self.assertEqual(entry["failure_type"], "intent_misclassification")


if __name__ == "__main__":
    unittest.main()
