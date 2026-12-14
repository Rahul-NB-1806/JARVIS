"""Tests for DEEP_RESEARCH adaptive multi-round pipeline."""

import unittest
from unittest.mock import MagicMock
from jarvis.agents.research.agent import ResearchAgent
from jarvis.agents.research.models import (
    ResearchMode,
    ResearchPlanModel,
    SearchQueriesModel,
    FindingsModel,
    EvaluationSimpleModel,
)
from jarvis.agents.research.synthesizer import SourceSupportReview
from jarvis.agents.research.search.tavily import TavilySearchResult


class TestDeepResearch(unittest.TestCase):

    def test_deep_research_adaptive_gap_loop(self):
        mock_llm = MagicMock()
        mock_llm.get_metrics.return_value = {"total_calls": 5, "operation_totals_sec": {}, "calls": []}
        mock_llm.generate_text.return_value = "# Deep Research Report\nExecutive Summary..."

        # Planner -> SearchPlan Q1 -> Analysis R1 -> Evaluator (Gap) -> SearchPlan Gap -> Analysis R2 -> Evaluator (Sufficient)
        mock_llm.generate_structured.side_effect = [
            MagicMock(parsed=ResearchPlanModel(
                original_task="Do a comprehensive analysis of autonomous coding agents.",
                task_type="research",
                user_intent="comprehensive analysis of autonomous coding agents",
                subject="autonomous coding agents",
                research_questions=["Coding agent architectures", "Coding agent benchmarks"],
                search_strategy="broad multi-angle",
                freshness_requirement="current 2026",
            )),
            MagicMock(parsed=SearchQueriesModel(search_queries=["coding agent architectures query"])),
            MagicMock(parsed=SearchQueriesModel(search_queries=["coding agent benchmarks query"])),
            MagicMock(parsed=FindingsModel(findings=["Coding agents use tool execution [Source 1]"])),
            MagicMock(parsed=EvaluationSimpleModel(status="MORE_RESEARCH_NEEDED", reason="Missing security sandboxing analysis", missing_information=["sandboxing security risks"])),
            MagicMock(parsed=SearchQueriesModel(search_queries=["sandboxing security risks query"])),
            MagicMock(parsed=FindingsModel(findings=["Sandboxing prevents unauthorized execution [Source 2]"])),
            MagicMock(parsed=EvaluationSimpleModel(status="SUFFICIENT", reason="All gaps covered")),
            MagicMock(parsed=SourceSupportReview(verdict="SUPPORTED")),
        ]

        mock_search = MagicMock()
        mock_search.call_durations = [0.1, 0.1, 0.1]
        mock_search.get_metrics.return_value = {"total_calls": 3, "quota_rotations": 0, "keys_in_cooldown": 0}
        mock_search.search.side_effect = [
            MagicMock(results=[TavilySearchResult(title="Agent Arch", url="https://agent.ai", content="Architecture details", score=0.9)]),
            MagicMock(results=[TavilySearchResult(title="Agent Bench", url="https://bench.ai", content="Benchmark details", score=0.9)]),
            MagicMock(results=[TavilySearchResult(title="Agent Sec", url="https://sec.ai", content="Security sandbox details", score=0.9)]),
        ]

        agent = ResearchAgent(llm=mock_llm, search_tool=mock_search)
        result = agent.research("Do a comprehensive analysis of autonomous coding agents.")

        self.assertEqual(result.mode, ResearchMode.DEEP_RESEARCH.value)
        self.assertEqual(result.status, "SUFFICIENT")
        self.assertEqual(len(result.sources), 3)
        self.assertGreaterEqual(result.metrics.get("research_rounds", 0), 2)


if __name__ == "__main__":
    unittest.main()
