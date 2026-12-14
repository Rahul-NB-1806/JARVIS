"""
Research Evaluator Component for DeepResearcher.

Uses DeepResearcher to evaluate whether accumulated evidence is sufficient to answer the research task.
Returns structured evaluation with status and follow-up suggestions.

Only used for DEEP_RESEARCH (optional for NORMAL, skipped for SIMPLE).
Uses simplified schema: status + reason only.
"""

from dataclasses import dataclass
from typing import List, Optional
from .models import (
    ResearchPlanModel,
    ResearchState,
    ResearchStatus,
    ResearchEvaluationModel,
    EvaluationSimpleModel,
)
from jarvis.llm.ollama import OllamaResearchLLM, LLMResponse


EVALUATOR_SYSTEM_PROMPT = """You are the Research Evaluator for Jarvis AI.

Assess whether the accumulated research evidence is sufficient to answer the task.

Respond ONLY with JSON:
{"status": "SUFFICIENT" or "MORE_RESEARCH_NEEDED" or "LIMIT_REACHED",
 "reason": "one short sentence",
 "missing_information": ["gap1", "gap2"]}

Status rules:
- SUFFICIENT: evidence adequately answers the task
- MORE_RESEARCH_NEEDED: clear gaps remain
- LIMIT_REACHED: safety limits hit

Be decisive. If evidence is good enough, mark SUFFICIENT."""


class ResearchEvaluator:
    """Evaluates research sufficiency using DeepResearcher (deep research only)."""

    def __init__(self, llm: OllamaResearchLLM):
        self.llm = llm

    def evaluate(
        self,
        state: ResearchState,
        plan: ResearchPlanModel,
    ) -> ResearchEvaluationModel:
        """
        Evaluate whether current evidence is sufficient.
        Returns ResearchEvaluationModel with status and follow-up suggestions.
        """
        evidence_summary = self._prepare_evidence_summary(state)

        prompt = f"""Evaluate research sufficiency for this task.

TASK: "{state.task}"
SOURCES: {len(state.sources)}
FINDINGS: {len(state.findings)}
ROUND: {state.current_round}

EVIDENCE:
{evidence_summary}

Is the evidence sufficient? Respond with JSON {{"status": "...", "reason": "...", "missing_information": [...]}}"""

        response: LLMResponse = self.llm.generate_structured(
            prompt=prompt,
            response_model=EvaluationSimpleModel,
            system_prompt=EVALUATOR_SYSTEM_PROMPT,
            temperature=0.1,
        )

        if response.parsed is None:
            return self._fallback_evaluation(state, plan)

        # Map simple model to full ResearchEvaluationModel
        raw_status = str(getattr(response.parsed, 'status', 'PARTIAL_RESULT'))
        try:
            status = ResearchStatus(raw_status)
        except ValueError:
            status = ResearchStatus.PARTIAL_RESULT

        reason_str = str(getattr(response.parsed, 'reason', ''))
        missing_info = list(getattr(response.parsed, 'missing_information', []))

        return ResearchEvaluationModel(
            status=status.value if hasattr(status, 'value') else str(status),
            reason=reason_str,
            missing_information=missing_info,
            additional_research_needed=(status == ResearchStatus.MORE_RESEARCH_NEEDED),
            suggested_follow_up_questions=missing_info[:3],
            confidence=0.8,
        )

    def _prepare_evidence_summary(self, state: ResearchState) -> str:
        """Prepare a concise evidence summary for the evaluator."""
        if not state.findings:
            return "No findings yet."
        lines = []
        for finding in state.findings[-15:]:
            lines.append(f"- {finding[:200]}")
        return "\n".join(lines)

    def _fallback_evaluation(self, state: ResearchState, plan: ResearchPlanModel) -> ResearchEvaluationModel:
        """Simple heuristic fallback if DeepResearcher fails."""
        source_count = len(state.sources)
        finding_count = len(state.findings)

        min_sources = {
            "FACTUAL": 2,
            "DEFINITION": 2,
            "TECHNICAL_EXPLANATION": 3,
            "COMPARISON": 4,
            "CURRENT_RESEARCH": 4,
        }.get(str(plan.task_type).upper(), 2)

        if source_count >= min_sources and finding_count >= min_sources + 1:
            return ResearchEvaluationModel(
                status=ResearchStatus.SUFFICIENT.value,
                reason=f"Collected {source_count} sources with {finding_count} findings",
                missing_information=[],
                additional_research_needed=False,
                confidence=0.7,
            )
        elif source_count == 0 and state.current_round >= 1:
            return ResearchEvaluationModel(
                status=ResearchStatus.SEARCH_FAILURE.value,
                reason="No sources retrieved after search attempts",
                missing_information=["All research questions"],
                additional_research_needed=False,
                confidence=0.9,
            )
        else:
            return ResearchEvaluationModel(
                status=ResearchStatus.MORE_RESEARCH_NEEDED.value,
                reason=f"Only {source_count} sources, need at least {min_sources}",
                missing_information=[f"Need {min_sources - source_count} more authoritative sources"],
                additional_research_needed=True,
                suggested_follow_up_questions=[f"More details on {plan.subject}"],
                confidence=0.5,
            )


def create_evaluator(llm: Optional[OllamaResearchLLM] = None) -> ResearchEvaluator:
    """Factory function to create ResearchEvaluator with default DeepResearcher LLM."""
    if llm is None:
        llm = OllamaResearchLLM()
    return ResearchEvaluator(llm)