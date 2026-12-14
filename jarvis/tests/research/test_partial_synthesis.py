"""A synthesis failure must not discard findings and sources."""

import unittest

from jarvis.agents.research.agent import ResearchAgent
from jarvis.agents.research.models import ResearchPlanModel, ResearchStatus, Source
from unittest.mock import MagicMock


class _Events:
    def add_listener(self, _listener): pass
    def emit(self, *_args, **_kwargs): pass


class _LLM:
    timing_metrics = []
    def reset_metrics(self): pass
    def get_metrics(self): return {"total_calls": 0, "calls": [], "operation_totals_sec": {}}


class _Search:
    call_durations = []
    def get_metrics(self): return {"total_calls": 0}


class _Planner:
    def create_plan(self, task, complexity):
        return ResearchPlanModel(
            original_task=task, task_type="CURRENT_RESEARCH", user_intent="Research",
            subject=task, search_strategy="web", freshness_requirement="current",
        )


class _Executor:
    def reset_request_state(self): pass
    def execute_research(self, state):
        state.findings.append("Model A supports feature X [Source 1].")
        source = Source(
            id=1, title="Official source", url="https://example.com/official",
            snippet="Feature X is supported.",
        )
        state.sources[source.url] = source
        state.status = ResearchStatus.PARTIAL_RESULT
        return state


class _EmptyExecutor:
    def reset_request_state(self): pass
    def execute_research(self, state):
        state.status = ResearchStatus.FAILED
        return state


class _BrokenSynthesizer:
    def synthesize(self, **_kwargs):
        raise TimeoutError("DeepResearcher synthesis timed out")


class TestResearchPartialSynthesis(unittest.TestCase):
    def test_synthesis_failure_preserves_findings_sources_and_partial_status(self):
        agent = ResearchAgent.__new__(ResearchAgent)
        agent.llm = _LLM()
        agent.search_tool = _Search()
        agent.events = _Events()
        agent.planner = _Planner()
        agent.executor = _Executor()
        agent.synthesizer = _BrokenSynthesizer()

        result = agent.run("Research Model A")
        self.assertEqual(result.status, ResearchStatus.PARTIAL_RESULT.value)
        self.assertIn("Model A supports feature X", result.report)
        self.assertIn("[Source 1]", result.report)
        self.assertEqual(len(result.sources), 1)
        self.assertIn("synthesis timed out", result.state["status_reason"])

    def test_empty_search_evidence_skips_synthesis(self):
        agent = ResearchAgent.__new__(ResearchAgent)
        agent.llm = _LLM()
        agent.search_tool = _Search()
        agent.events = _Events()
        agent.planner = _Planner()
        agent.executor = _EmptyExecutor()
        agent.synthesizer = MagicMock()
        result = agent.run("What is an AI model?")
        self.assertEqual(result.status, ResearchStatus.FAILED.value)
        self.assertIn("can’t provide a research answer", result.report)
        agent.synthesizer.synthesize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
