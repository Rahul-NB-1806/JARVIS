"""Tests for Jarvis Brain supervisor execution."""

import unittest
from unittest.mock import MagicMock, patch
from jarvis.brain.brain import JarvisBrain
from jarvis.brain.models import (
    AgentType, BrainAction, BrainDecision, Complexity, ExecutionStrategy,
    IntentCategory, IntentInterpretation, ResponseMode,
)


def _interpretation(intent, action=ExecutionStrategy.DIRECT, response=""):
    return IntentInterpretation(
        intent=intent, action=action, complexity=Complexity.LOW,
        requires_agent=False, agent=AgentType.NONE, confidence=0.95,
        response_text=response, needs_clarification=action == ExecutionStrategy.ASK_CLARIFICATION,
    )


class TestJarvisBrain(unittest.TestCase):

    @patch("jarvis.brain.brain.OllamaBrainLLM")
    def test_brain_conversational_turn(self, mock_llm_class):
        # Setup mock LLM
        mock_llm = MagicMock()
        mock_llm_class.return_value = mock_llm
        mock_llm.generate_text.return_value = "Hello! How can I help you today?"
        
        brain = JarvisBrain()
        brain.router.semantic_classifier = lambda **_: _interpretation(
            IntentCategory.CONVERSATION, response="Hello! How can I help you today?"
        )
        res = brain.process("Hello")
        
        # Check decision fields
        self.assertEqual(res.agent, AgentType.NONE)
        self.assertEqual(res.action, BrainAction.RESPOND)
        self.assertIn("Hello", res.response_text)
        self.assertEqual(res.intent, "conversation")

    def test_brain_direct_response_no_llm(self):
        # The fast router handles an ambiguous request without Qwen or a worker.
        with patch("jarvis.brain.brain.OllamaBrainLLM") as mock_llm_class:
            mock_llm = MagicMock()
            mock_llm_class.return_value = mock_llm
            brain = JarvisBrain()
            brain.router.semantic_classifier = lambda **_: _interpretation(
                IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION,
                "What would you like help with?",
            )
            res = brain.process("I need help")
            self.assertEqual(res.intent, "ambiguous_request")
            self.assertEqual(res.agent, AgentType.NONE)
            self.assertEqual(res.action, BrainAction.FOLLOW_UP)
            self.assertIn("what would you like help with", res.response_text.lower())
            mock_llm.generate_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
