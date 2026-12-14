"""Tests for Report Synthesizer across modes."""

import unittest
from unittest.mock import MagicMock
from types import SimpleNamespace
from jarvis.agents.research.synthesizer import ReportSynthesizer
from jarvis.agents.research.synthesizer import SourceSupportReview
from jarvis.agents.research.models import ResearchMode, ResearchState, ResearchStatus, Source, Finding


class TestReportSynthesizer(unittest.TestCase):

    def test_synthesizer_modes(self):
        mock_llm = MagicMock()
        mock_llm.generate_text.return_value = "Synthesized response with [Source 1] citations."
        synthesizer = ReportSynthesizer(mock_llm)

        sources = [Source(id=1, title="AWS Docs", url="https://aws.amazon.com", snippet="Cloud platform")]
        findings = [Finding(content="AWS provides compute services [Source 1]", source_ids=[1])]

        # 1. Simple factual
        report_simple = synthesizer.synthesize("What is AWS?", ResearchMode.SIMPLE_FACTUAL, sources, findings)
        self.assertIn("Synthesized response", report_simple)

        # 2. Normal research
        report_normal = synthesizer.synthesize("Explain AWS.", ResearchMode.NORMAL_RESEARCH, sources, findings)
        self.assertIn("Synthesized response", report_normal)

        # 3. Deep research
        report_deep = synthesizer.synthesize("Deep research AWS.", ResearchMode.DEEP_RESEARCH, sources, findings)
        self.assertIn("Synthesized response", report_deep)

    def test_invalid_model_citations_fall_back_to_extracted_evidence(self):
        llm = MagicMock()
        llm.generate_structured.return_value = SimpleNamespace(
            parsed=SourceSupportReview(verdict="SUPPORTED")
        )
        synthesizer = ReportSynthesizer(llm)
        source = Source(id=1, title="Docs", url="https://example.com", snippet="Evidence snippet")
        state = ResearchState(
            task="test",
            sources={source.url: source},
            findings=["Supported claim [Source 1]"],
        )
        result = synthesizer._validated_report(
            "Unsupported answer [Source 99]", state, state.constraints
        )
        self.assertIn("Supported claim [Source 1]", result)
        self.assertNotIn("Source 99", result)

    def test_unsupported_claims_are_returned_as_partial_evidence(self):
        llm = MagicMock()
        llm.generate_structured.return_value = SimpleNamespace(parsed=SourceSupportReview(
            verdict="UNSUPPORTED", unsupported_claims=["A made-up validation assertion."],
        ))
        synthesizer = ReportSynthesizer(llm)
        source = Source(id=1, title="NASA", url="https://nasa.gov/mission", snippet="Mission ended.")
        state = ResearchState(
            task="Find the latest mission status", sources={source.url: source},
            findings=["The mission is ongoing [Source 1]."],
        )
        report = synthesizer._validated_report("The mission is ongoing [Source 1].", state, state.constraints)
        self.assertEqual(state.status, ResearchStatus.PARTIAL_RESULT)
        self.assertIn("did not pass source-support validation", report)
        self.assertIn("Mission ended", report)
        self.assertNotIn("made-up validation assertion", report)

    def test_unavailable_semantic_verifier_fails_closed(self):
        llm = MagicMock()
        llm.generate_structured.return_value = SimpleNamespace(parsed=None)
        synthesizer = ReportSynthesizer(llm)
        source = Source(id=1, title="NASA", url="https://nasa.gov/mission", snippet="Mission ended.")
        state = ResearchState(task="Current status", sources={source.url: source})
        report = synthesizer._validated_report("It is still planned [Source 1].", state, state.constraints)
        self.assertEqual(state.status, ResearchStatus.PARTIAL_RESULT)
        self.assertIn("did not pass source-support validation", report)


if __name__ == "__main__":
    unittest.main()
