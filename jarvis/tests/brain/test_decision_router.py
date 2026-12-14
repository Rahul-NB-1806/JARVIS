"""Semantic routing, validation, and required interpretation regressions."""

import json
import unittest
from unittest.mock import patch

from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.models import (
    AgentType, Complexity, DecisionRoute, ExecutionStrategy, IntentCategory, IntentInterpretation,
)


def interpretation(intent, action=ExecutionStrategy.DIRECT, agent=AgentType.NONE,
                   task="", response="Jev/Qwen answer", confidence=0.94,
                   needs_clarification=False, requires_reasoning=False,
                   requires_agent=None):
    return IntentInterpretation(
        intent=intent, action=action, complexity=Complexity.LOW,
        requires_reasoning=requires_reasoning,
        requires_agent=(agent != AgentType.NONE if requires_agent is None else requires_agent), agent=agent,
        confidence=confidence, reason="Semantic test fixture", task=task,
        response_text=response, needs_clarification=needs_clarification,
    )


class TestSemanticDecisionRouter(unittest.TestCase):
    def setUp(self):
        self.expected = {
            "hi": interpretation(IntentCategory.CONVERSATION),
            "how are you?": interpretation(IntentCategory.CONVERSATION),
            "Can you do research?": interpretation(
                IntentCategory.CAPABILITY_QUESTION,
                response="Yes. Jarvis has a web Research Agent that can return a structured report.",
            ),
            "How do you perform research?": interpretation(
                IntentCategory.EXPLANATION_QUESTION,
                response="The Research Agent plans, searches with Tavily, evaluates sources, and synthesizes a report.",
            ),
            "Research the latest AI models.": interpretation(
                IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE,
                AgentType.RESEARCH, "Research the latest AI models.", "", requires_reasoning=True,
            ),
            "Can you research the latest AI models?": interpretation(
                IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE,
                AgentType.RESEARCH, "Research the latest AI models.", "", requires_reasoning=True,
            ),
            "Can you research this?": interpretation(
                IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE,
                AgentType.RESEARCH, "Research the latest NVIDIA GPUs.", "", requires_reasoning=True,
            ),
            "Write a Python program that sorts a list.": interpretation(
                IntentCategory.CODING_REQUEST, ExecutionStrategy.DELEGATE,
                AgentType.CODING, "Write a Python program that sorts a list.", "",
            ),
            "Open Chrome.": interpretation(
                IntentCategory.COMPUTER_REQUEST, ExecutionStrategy.DELEGATE,
                AgentType.COMPUTER, "Open Chrome.", "",
            ),
            "What agents do you have?": interpretation(
                IntentCategory.CAPABILITY_QUESTION,
                response="Jarvis has a working Research Agent. Coding, Computer, Phone, and File agents are not implemented yet.",
            ),
            "What is your architecture?": interpretation(
                IntentCategory.EXPLANATION_QUESTION,
                response="JEV interprets requests, the Brain orchestrates, and the Task Manager runs specialist work in the background.",
            ),
        }

        def classifier(*, user_input, conversation_context="", system_context=""):
            result = self.expected.get(user_input)
            if user_input == "Can you research this?" and "NVIDIA" not in conversation_context:
                return interpretation(
                    IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION,
                    response="What topic should I research?", needs_clarification=True,
                )
            if result is None:
                return interpretation(IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION,
                                       response="Please clarify.", needs_clarification=True)
            return result

        self.classifier = classifier
        self.router = DecisionRouter(api_key="", semantic_classifier=classifier)

    def test_required_semantic_cases(self):
        cases = (
            ("hi", "", IntentCategory.CONVERSATION, ExecutionStrategy.DIRECT, AgentType.NONE),
            ("how are you?", "", IntentCategory.CONVERSATION, ExecutionStrategy.DIRECT, AgentType.NONE),
            ("Can you do research?", "", IntentCategory.CAPABILITY_QUESTION, ExecutionStrategy.DIRECT, AgentType.NONE),
            ("How do you perform research?", "", IntentCategory.EXPLANATION_QUESTION, ExecutionStrategy.DIRECT, AgentType.NONE),
            ("Research the latest AI models.", "", IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE, AgentType.RESEARCH),
            ("Can you research the latest AI models?", "", IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE, AgentType.RESEARCH),
            ("Can you research this?", "Earlier we discussed The latest NVIDIA GPUs.", IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE, AgentType.RESEARCH),
            ("Can you research this?", "", IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION, AgentType.NONE),
            ("Write a Python program that sorts a list.", "", IntentCategory.CODING_REQUEST, ExecutionStrategy.DELEGATE, AgentType.CODING),
            ("Open Chrome.", "", IntentCategory.COMPUTER_REQUEST, ExecutionStrategy.DELEGATE, AgentType.COMPUTER),
            ("What agents do you have?", "", IntentCategory.CAPABILITY_QUESTION, ExecutionStrategy.DIRECT, AgentType.NONE),
            ("What is your architecture?", "", IntentCategory.EXPLANATION_QUESTION, ExecutionStrategy.DIRECT, AgentType.NONE),
        )
        for user_input, context, intent, action, agent in cases:
            with self.subTest(user_input=user_input, context=context):
                route = self.router.classify(user_input, conversation_context=context)
                self.assertEqual(route.intent, intent)
                self.assertEqual(route.route, action)
                self.assertEqual(route.agent, agent)
                self.assertEqual(route.requires_agent, agent != AgentType.NONE)

    def test_non_actionable_intents_cannot_become_agent_delegations(self):
        # These are real malformed combinations emitted by the local Qwen
        # interpreter during reproduction. They describe direct user-facing
        # turns, so the semantic boundary must not turn them into tasks.
        for intent in (
            IntentCategory.CONVERSATION,
            IntentCategory.INFORMATION,
            IntentCategory.CAPABILITY_QUESTION,
            IntentCategory.EXPLANATION_QUESTION,
        ):
            with self.subTest(intent=intent):
                raw = interpretation(
                    intent, ExecutionStrategy.DELEGATE, AgentType.NONE,
                    requires_agent=True, response="A direct answer from Qwen.",
                )
                route = DecisionRouter._from_interpretation(raw, "qwen")
                self.assertEqual(route.route, ExecutionStrategy.DIRECT)
                self.assertEqual(route.agent, AgentType.NONE)
                self.assertFalse(route.requires_agent)
                self.assertEqual(route.response_text, "A direct answer from Qwen.")

    def test_direct_decision_route_cannot_delegate_non_actionable_intent(self):
        raw = DecisionRoute(
            intent=IntentCategory.CAPABILITY_QUESTION,
            route=ExecutionStrategy.DELEGATE,
            requires_agent=True,
            response_text="A direct answer from Qwen.",
        )

        route = DecisionRouter(semantic_classifier=lambda **_: raw).classify("Can you do research?")

        self.assertEqual(route.route, ExecutionStrategy.DIRECT)
        self.assertEqual(route.agent, AgentType.NONE)
        self.assertFalse(route.requires_agent)
        self.assertEqual(route.response_text, "A direct answer from Qwen.")

    def test_unimplemented_multi_step_decision_route_is_not_implemented(self):
        raw = DecisionRoute(
            intent=IntentCategory.CODING_REQUEST,
            route=ExecutionStrategy.MULTI_STEP,
            agent=AgentType.CODING,
            requires_agent=True,
            task_text="Create a program",
        )

        route = DecisionRouter(semantic_classifier=lambda **_: raw).classify("Create a program")

        self.assertEqual(route.status, "NOT_IMPLEMENTED")

    def test_invalid_specialist_pair_still_fails_validation(self):
        raw = interpretation(
            IntentCategory.RESEARCH_REQUEST, ExecutionStrategy.DELEGATE,
            AgentType.CODING, "Research the latest AI models.", "",
        )
        with self.assertRaisesRegex(ValueError, "inconsistent intent/agent"):
            DecisionRouter._from_interpretation(raw, "qwen")

    def test_context_is_passed_to_semantic_interpreter(self):
        seen = {}
        def classifier(**kwargs):
            seen.update(kwargs)
            return interpretation(IntentCategory.AMBIGUOUS, ExecutionStrategy.ASK_CLARIFICATION,
                                  needs_clarification=True)
        DecisionRouter(semantic_classifier=classifier).classify(
            "Can you research this?", conversation_context="The latest NVIDIA GPUs",
            system_context="Research Agent is enabled",
        )
        self.assertEqual(seen["conversation_context"], "The latest NVIDIA GPUs")
        self.assertEqual(seen["system_context"], "Research Agent is enabled")

    def test_jev_capability_research_disagreement_uses_qwen(self):
        qwen = interpretation(IntentCategory.CAPABILITY_QUESTION)
        router = DecisionRouter(api_key="test", semantic_classifier=lambda **_: qwen)
        with patch("jarvis.brain.decision_router.urlopen", return_value=_jev_response(
            "research_request", "delegate", "research", "yes", "yes",
        )):
            result = router.classify("Can you do research?")
        self.assertEqual(result.intent, IntentCategory.CAPABILITY_QUESTION)
        self.assertEqual(result.route, ExecutionStrategy.DIRECT)
        self.assertEqual(result.agent, AgentType.NONE)
        self.assertEqual(result.source, "qwen")

    def test_jev_success_is_structured_and_contextual(self):
        router = DecisionRouter(api_key="test", validate_delegation=False)
        with patch("jarvis.brain.decision_router.urlopen", return_value=_jev_response(
            "research_request", "delegate", "research", "yes", "yes", task="Research NVIDIA GPUs",
        )) as urlopen:
            result = router.classify("Can you research this?", conversation_context="The latest NVIDIA GPUs")
        self.assertEqual(result.intent, IntentCategory.RESEARCH_REQUEST)
        self.assertEqual(result.route, ExecutionStrategy.DELEGATE)
        self.assertEqual(result.agent, AgentType.RESEARCH)
        self.assertEqual(result.task_text, "Research NVIDIA GPUs")
        payload = json.loads(urlopen.call_args.args[0].data.decode())
        self.assertIn("The latest NVIDIA GPUs", payload["state"]["conversation_context"])

    def test_jev_invalid_or_timeout_falls_back_to_qwen(self):
        expected = interpretation(IntentCategory.CONVERSATION)
        classifier = lambda **_: expected
        for error in (None, TimeoutError("slow endpoint")):
            router = DecisionRouter(api_key="test", semantic_classifier=classifier)
            with self.subTest(error=error), patch("jarvis.brain.decision_router.urlopen", side_effect=error):
                result = router.classify("hi")
            self.assertEqual(result.source, "qwen")
            self.assertEqual(result.intent, IntentCategory.CONVERSATION)

    def test_no_available_model_fails_safe_to_clarification(self):
        result = DecisionRouter().classify("Please do the thing")
        self.assertEqual(result.route, ExecutionStrategy.ASK_CLARIFICATION)
        self.assertTrue(result.needs_clarification)


def _jev_response(intent, action, agent, requires_agent, requires_reasoning,
                  task="", response="", needs_clarification="no"):
    choices = {
        "intent": intent,
        "action": action,
        "complexity": "high" if requires_reasoning == "yes" else "low",
        "requires_reasoning": requires_reasoning,
        "requires_agent": requires_agent,
        "agent": agent,
        "needs_clarification": needs_clarification,
    }
    answers = {
        name: {"type": "choice", "choice": value, "confidence": 0.96}
        for name, value in choices.items()
    }
    answers.update({
        "reason": {"type": "text", "text": "Semantic test"},
        "task": {"type": "text", "text": task},
        "response_text": {"type": "text", "text": response},
    })
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def read(self): return json.dumps({"answers": answers}).encode()
    return Response()


if __name__ == "__main__":
    unittest.main()
