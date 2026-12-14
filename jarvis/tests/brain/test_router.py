"""Compatibility tests for semantic request routing."""

import unittest

from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.models import AgentType, Complexity, ExecutionStrategy, IntentCategory, IntentInterpretation


def _intent(intent, action=ExecutionStrategy.DIRECT, agent=AgentType.NONE):
    return IntentInterpretation(
        intent=intent, action=action, complexity=Complexity.LOW,
        requires_agent=agent != AgentType.NONE, agent=agent, confidence=0.95,
    )


class TestBrainRouter(unittest.TestCase):
    def test_semantic_conversation_and_information_route_directly(self):
        outputs = {
            "hello there": _intent(IntentCategory.CONVERSATION),
            "What is quantum computing?": _intent(IntentCategory.INFORMATION),
        }
        router = DecisionRouter(semantic_classifier=lambda *, user_input, **_: outputs[user_input])
        for text, expected in outputs.items():
            with self.subTest(text=text):
                decision = router.classify(text)
                self.assertEqual(decision.intent, expected.intent)
                self.assertEqual(decision.route, ExecutionStrategy.DIRECT)

    def test_specialist_routes_keep_agent_identity_and_implementation_status(self):
        outputs = {
            "research quantum computing": _intent(IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE, AgentType.RESEARCH),
            "find my resume": _intent(IntentCategory.FILE_REQUEST, ExecutionStrategy.DELEGATE, AgentType.FILE),
            "write code for a binary search tree": _intent(IntentCategory.CODING_REQUEST, ExecutionStrategy.DELEGATE, AgentType.CODING),
        }
        router = DecisionRouter(semantic_classifier=lambda *, user_input, **_: outputs[user_input])
        for text, expected in outputs.items():
            with self.subTest(text=text):
                decision = router.classify(text)
                self.assertEqual(decision.intent, expected.intent)
                self.assertEqual(decision.route, ExecutionStrategy.DELEGATE)
                self.assertEqual(decision.agent, expected.agent)
                self.assertEqual(decision.status, "READY" if expected.agent in {AgentType.RESEARCH, AgentType.FILE} else "NOT_IMPLEMENTED")


if __name__ == "__main__":
    unittest.main()
