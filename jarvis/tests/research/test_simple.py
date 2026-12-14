"""Tests for SIMPLE_FACTUAL research pipeline."""

import unittest
from unittest.mock import MagicMock
from types import SimpleNamespace
from jarvis.agents.research.agent import ResearchAgent
from jarvis.agents.research.models import ResearchMode, ResearchStatus
from jarvis.agents.research.search.tavily import TavilySearchResult
from jarvis.agents.research.synthesizer import SourceSupportReview


class TestSimpleFactual(unittest.TestCase):

    def test_simple_factual_fast_path(self):
        mock_llm = MagicMock()
        mock_llm.get_metrics.return_value = {"total_calls": 1, "operation_totals_sec": {"SYNTHESIS": 0.5}, "calls": []}
        mock_llm.generate_text.return_value = "Amazon Web Services (AWS) is a comprehensive cloud computing platform [Source 1]."
        mock_llm.generate_structured.return_value = SimpleNamespace(
            parsed=SourceSupportReview(verdict="SUPPORTED")
        )

        mock_search = MagicMock()
        mock_search.call_durations = [0.2]
        mock_search.get_metrics.return_value = {"total_calls": 1, "quota_rotations": 0, "keys_in_cooldown": 0}
        mock_search.search.return_value = MagicMock(
            results=[
                TavilySearchResult(title="AWS Overview", url="https://aws.amazon.com/what-is-aws", content="AWS cloud platform details", score=0.99),
                TavilySearchResult(title="AWS Cloud", url="https://aws.amazon.com/about-aws", content="Infrastructure details", score=0.95),
            ],
            response_time=0.2,
        )

        agent = ResearchAgent(llm=mock_llm, search_tool=mock_search)
        result = agent.research("What is AWS?")

        self.assertEqual(result.mode, ResearchMode.SIMPLE_FACTUAL.value)
        self.assertEqual(result.status, ResearchStatus.SUFFICIENT.value)
        self.assertEqual(len(result.sources), 2)
        # Verify exactly 1 search call and 1 synthesis LLM call
        self.assertEqual(mock_search.search.call_count, 1)
        self.assertEqual(mock_llm.generate_text.call_count, 1)
        # Verify planner LLM was NOT called
        self.assertEqual(mock_llm.generate_structured.call_count, 1)
        self.assertIs(mock_llm.generate_structured.call_args.kwargs["response_model"], SourceSupportReview)


if __name__ == "__main__":
    unittest.main()
