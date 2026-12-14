"""Tests for NORMAL_RESEARCH pipeline."""

import unittest
from unittest.mock import MagicMock
from jarvis.agents.research.agent import ResearchAgent
from jarvis.agents.research.models import (
    ResearchMode,
    ResearchPlanModel,
    FindingsModel,
    EvaluationSimpleModel,
)
from jarvis.agents.research.synthesizer import SourceSupportReview
from jarvis.agents.research.search.tavily import TavilySearchResult


class TestNormalResearch(unittest.TestCase):

    def test_normal_research_flow(self):
        mock_llm = MagicMock()
        mock_llm.get_metrics.return_value = {"total_calls": 3, "operation_totals_sec": {}, "calls": []}
        mock_llm.generate_text.return_value = "Normal research report on AI agents [Source 1]."

        # Mock structured responses: Planner -> Analysis -> Evaluator
        structured_responses = iter([
            MagicMock(parsed=ResearchPlanModel(
                original_task="Explain AI agents in detail.",
                task_type="research",
                user_intent="detailed explanation of AI agents",
                subject="AI agents",
                research_questions=["What is an AI agent architecture?", "How do AI agents use tools?"],
                search_strategy="authoritative sources only",
                freshness_requirement="evergreen",
            )),
            MagicMock(parsed=FindingsModel(findings=["AI agents use LLM reasoning cores [Source 1]"])),
            MagicMock(parsed=EvaluationSimpleModel(status="SUFFICIENT", reason="Found all core details")),
        ])

        def structured_response(*args, **kwargs):
            if kwargs.get("response_model") is SourceSupportReview:
                return MagicMock(parsed=SourceSupportReview(verdict="SUPPORTED"))
            return next(structured_responses)

        mock_llm.generate_structured.side_effect = structured_response

        mock_search = MagicMock()
        mock_search.call_durations = [0.1, 0.1]
        mock_search.get_metrics.return_value = {"total_calls": 2, "quota_rotations": 0, "keys_in_cooldown": 0}
        mock_search.search.return_value = MagicMock(
            results=[
                TavilySearchResult(title="AI Agent Architecture", url="https://arxiv.org/abs/2308.11432", content="Autonomous agent framework", score=0.9),
            ],
            response_time=0.1,
        )

        agent = ResearchAgent(llm=mock_llm, search_tool=mock_search)
        result = agent.research("Explain AI agents in detail.")

        self.assertEqual(result.mode, ResearchMode.NORMAL_RESEARCH.value)
        self.assertEqual(result.status, "SUFFICIENT")
        self.assertGreaterEqual(len(result.sources), 1)
        self.assertGreaterEqual(len(result.findings), 1)


if __name__ == "__main__":
    unittest.main()
