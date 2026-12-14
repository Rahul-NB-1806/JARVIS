"""Tests for State Isolation and Cross-Task Contamination Prevention."""

import unittest
from unittest.mock import MagicMock
from jarvis.agents.research.agent import ResearchAgent
from jarvis.agents.research.models import ResearchMode, ResearchStatus
from jarvis.agents.research.search.tavily import TavilySearchResult


class TestStateIsolation(unittest.TestCase):

    def test_zero_cross_task_contamination(self):
        mock_llm = MagicMock()
        mock_llm.get_metrics.return_value = {"total_calls": 1, "operation_totals_sec": {}, "calls": []}
        mock_llm.generate_text.side_effect = [
            "Qwen is an open-source large language model created by Alibaba [Source 1].",
            "Python is a high-level programming language [Source 1].",
        ]

        mock_search = MagicMock()
        mock_search.call_durations = [0.1]
        mock_search.get_metrics.return_value = {"total_calls": 1, "quota_rotations": 0, "keys_in_cooldown": 0}
        mock_search.search.side_effect = [
            MagicMock(results=[TavilySearchResult(title="Qwen LLM", url="https://qwenlm.github.io", content="Qwen model details", score=0.99)], response_time=0.1),
            MagicMock(results=[TavilySearchResult(title="Python Org", url="https://python.org", content="Python language details", score=0.99)], response_time=0.1),
        ]

        agent = ResearchAgent(llm=mock_llm, search_tool=mock_search)

        # 1. Execute Task A: What is Qwen?
        res_a = agent.research("What is Qwen?")
        self.assertEqual(res_a.mode, ResearchMode.SIMPLE_FACTUAL.value)
        self.assertIn("Qwen", res_a.report)
        self.assertEqual(len(res_a.sources), 1)
        self.assertEqual(res_a.sources[0]["id"], 1)

        # 2. Execute Task B: Conversational query
        res_b = agent.research("hello what are you doing")
        self.assertEqual(res_b.mode, ResearchMode.CONVERSATIONAL.value)
        self.assertEqual(res_b.status, ResearchStatus.NO_RESEARCH_REQUIRED.value)
        self.assertEqual(len(res_b.sources), 0, "Conversational task must have ZERO sources")
        self.assertEqual(len(res_b.findings), 0, "Conversational task must have ZERO findings")
        self.assertNotIn("Qwen", res_b.report, "Conversational task must NOT contain Qwen from prior task")

        # 3. Execute Task C: What is Python?
        res_c = agent.research("What is Python?")
        self.assertEqual(res_c.mode, ResearchMode.SIMPLE_FACTUAL.value)
        self.assertEqual(len(res_c.sources), 1)
        self.assertEqual(res_c.sources[0]["id"], 1, "Source counter must reset to 1 on fresh task")
        self.assertEqual(res_c.sources[0]["title"], "Python Org")
        self.assertNotIn("Qwen", res_c.report)


if __name__ == "__main__":
    unittest.main()
