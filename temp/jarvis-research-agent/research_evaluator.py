"""
Research Evaluator Component for DeepResearcher.

Uses DeepResearcher to evaluate whether accumulated evidence is sufficient to answer the research task.
Returns structured evaluation with status and follow-up suggestions.
"""

from dataclasses import dataclass
from typing import List, Optional
from research_models import (
    ResearchPlanModel,
    ResearchState,
    ResearchStatus,
    ResearchEvaluationModel,
)
from ollama_llm import OllamaResearchLLM, LLMResponse


EVALUATOR_SYSTEM_PROMPT = """You are the Research Evaluator for Jarvis AI.

Your job is to assess whether the accumulated research evidence is sufficient to answer the user's task.

You will receive:
1. The original research plan
2. All accumulated findings with sources
3. The current research round

Evaluate based on:
- Task type requirements (different types need different evidence)
- Whether all research questions have been addressed
- Evidence quality and authority
- Whether gaps remain that could be filled with more research

Status Definitions:
- SUFFICIENT: Evidence adequately answers the task. Stop researching.
- MORE_RESEARCH_NEEDED: Clear gaps exist that more research would fill. Continue.
- NO_MORE_USEFUL_RESEARCH: Searched thoroughly but no new info found. Stop.
- LIMIT_REACHED: Safety limits hit (max rounds, time, calls). Stop.
- SEARCH_FAILURE: No sources could be retrieved. Stop.
- PARTIAL_RESULT: Some evidence but incomplete. Stop (limits reached).
- NOT_RESEARCHABLE: Task type doesn't need research. Stop.

Task-Type Specific Criteria:

FACTUAL / DEFINITION:
- At least 2 authoritative sources
- Clear definition/fact stated
- Key attributes covered

TECHNICAL_EXPLANATION:
- Architecture/mechanism explained
- Key components described
- How-it-works covered
- At least 3 authoritative sources

COMPARISON:
- Both/all subjects covered
- Explicit differences identified
- Trade-offs discussed
- At least 3 sources per subject

CURRENT_RESEARCH:
- Current year information present
- Multiple angles covered (adoption, tools, use cases, limitations)
- At least 4 authoritative sources
- Recent sources (within 6-12 months)

PERSONAL_PREDICTION / CREATIVE / OPINION_ADVICE:
- Should not reach evaluator (research_required=False)

Be decisive. If evidence is good enough, mark SUFFICIENT.
If specific gaps exist, mark MORE_RESEARCH_NEEDED with specific follow-up questions."""


class ResearchEvaluator:
    """Evaluates research sufficiency using DeepResearcher."""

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
        # Prepare evidence summary for DeepResearcher
        evidence_summary = self._prepare_evidence_summary(state)

        prompt = f"""Evaluate research sufficiency for this task.

ORIGINAL TASK: "{state.task}"
TASK TYPE: {plan.task_type}
RESEARCH QUESTIONS: {plan.research_questions}
FRESHNESS REQUIREMENT: {plan.freshness_requirement}
EXPECTED DEPTH: {plan.expected_depth}
CURRENT ROUND: {state.current_round}
TOTAL SOURCES: {len(state.sources)}
TOTAL FINDINGS: {len(state.findings)}

ACCUMULATED EVIDENCE:
{evidence_summary}

OUTPUT CONSTRAINTS: {state.constraints.summary()}

Determine if evidence is sufficient. If not, specify what's missing and suggest follow-up questions."""

        response: LLMResponse = self.llm.generate_structured(
            prompt=prompt,
            response_model=ResearchEvaluationModel,
            system_prompt=EVALUATOR_SYSTEM_PROMPT,
            temperature=0.1,
        )

        if response.parsed is None:
            # Fallback evaluation based on simple heuristics
            return self._fallback_evaluation(state, plan)

        return response.parsed

    def _prepare_evidence_summary(self, state: ResearchState) -> str:
        """Prepare a concise evidence summary for the evaluator."""
        if not state.findings:
            return "No findings yet."

        # Group by source for readability
        by_source = {}
        for finding in state.findings[-20:]:  # Last 20 findings
            # Extract source citation
            import re
            match = re.search(r"\[Source\s+(\d+)\]", finding)
            if match:
                src_id = match.group(1)
                if src_id not in by_source:
                    by_source[src_id] = []
                by_source[src_id].append(finding)

        lines = []
        for src_id, findings in by_source.items():
            try:
                src = next((s for s in state.sources.values() if s.id == int(src_id)), None)
                src_title = src.title if src else f"Source {src_id}"
                src_url = src.url if src else ""
                lines.append(f"\n--- {src_title} ({src_url}) ---")
                for f in findings[:3]:  # Top 3 per source
                    lines.append(f"  - {f}")
            except ValueError:
                # Skip invalid source IDs
                continue

        return "\n".join(lines) if lines else "No findings yet."

    def _fallback_evaluation(self, state: ResearchState, plan: ResearchPlanModel) -> ResearchEvaluationModel:
        """Simple heuristic fallback if DeepResearcher fails."""
        source_count = len(state.sources)
        finding_count = len(state.findings)

        # Minimum thresholds by task type (string comparison now)
        min_sources = {
            "FACTUAL": 2,
            "DEFINITION": 2,
            "TECHNICAL_EXPLANATION": 3,
            "COMPARISON": 4,
            "CURRENT_RESEARCH": 4,
        }.get(plan.task_type.upper(), 2)

        if source_count >= min_sources and finding_count >= min_sources + 1:
            return ResearchEvaluationModel(
                status=ResearchStatus.SUFFICIENT,
                reason=f"Collected {source_count} sources with {finding_count} findings, meeting minimum for {plan.task_type}",
                missing_information=[],
                additional_research_needed=False,
                confidence=0.7,
            )
        elif source_count == 0 and state.current_round >= 1:
            return ResearchEvaluationModel(
                status=ResearchStatus.SEARCH_FAILURE,
                reason="No sources retrieved after search attempts",
                missing_information=["All research questions"],
                additional_research_needed=False,
                confidence=0.9,
            )
        else:
            return ResearchEvaluationModel(
                status=ResearchStatus.MORE_RESEARCH_NEEDED,
                reason=f"Only {source_count} sources, need at least {min_sources} for {plan.task_type}",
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