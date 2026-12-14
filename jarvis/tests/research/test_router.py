"""Tests for Research Intent & Complexity Router."""

import unittest
from jarvis.agents.research.router import ResearchRouter
from jarvis.agents.research.models import ResearchMode


class TestResearchRouter(unittest.TestCase):

    def test_conversational_routing(self):
        conversational_queries = [
            "hi", "hello", "hey", "hello what are you doing",
            "what are you doing?", "how are you?", "good morning",
            "thanks", "thank you", "bye"
        ]
        for q in conversational_queries:
            mode, constraints, length = ResearchRouter.route(q)
            self.assertEqual(mode, ResearchMode.CONVERSATIONAL, f"Failed for '{q}'")
            self.assertEqual(constraints.max_rounds, 0)
            self.assertEqual(constraints.max_model_calls, 0)

    def test_simple_factual_routing(self):
        factual_queries = [
            "What is AWS?",
            "What is Python?",
            "What is an AI agent?",
            "Who created Linux?",
            "Define machine learning",
        ]
        for q in factual_queries:
            mode, constraints, length = ResearchRouter.route(q)
            self.assertEqual(mode, ResearchMode.SIMPLE_FACTUAL, f"Failed for '{q}'")
            self.assertEqual(constraints.max_rounds, 1)

    def test_normal_research_routing(self):
        normal_queries = [
            "Explain AI agents in detail.",
            "How does RAG work?",
            "Explain the architecture of coding agents.",
        ]
        for q in normal_queries:
            mode, constraints, length = ResearchRouter.route(q)
            self.assertEqual(mode, ResearchMode.NORMAL_RESEARCH, f"Failed for '{q}'")
            self.assertGreaterEqual(constraints.max_rounds, 2)

    def test_deep_research_routing(self):
        deep_queries = [
            "Do a comprehensive analysis of autonomous coding agents.",
            "Deep research AI agent architectures.",
            "Compare coding agents, models, tools, benchmarks, limitations and security risks.",
            "Explain AI agents in 10000 words.",
        ]
        for q in deep_queries:
            mode, constraints, length = ResearchRouter.route(q)
            self.assertEqual(mode, ResearchMode.DEEP_RESEARCH, f"Failed for '{q}'")
            self.assertGreaterEqual(constraints.max_rounds, 4)


if __name__ == "__main__":
    unittest.main()
