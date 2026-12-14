"""
Research Planner Component for DeepResearcher.

Uses DeepResearcher to dynamically understand the task and create a structured ResearchPlan.
No hardcoded topic-specific logic - purely dynamic understanding.
"""

from research_models import (
    ResearchPlanModel,
    OutputConstraints,
    extract_output_constraints,
)
from ollama_llm import OllamaResearchLLM, LLMResponse
from typing import Optional


PLANNER_SYSTEM_PROMPT = """You are the Research Planner for Jarvis AI, a specialized autonomous research agent.

Your job is to analyze the user's research task and create a structured ResearchPlan that guides the research process.

You must:
1. Understand the user's core question/intent
2. Determine if web research is actually needed
3. Identify the subject matter
4. Extract output format constraints
5. Plan the research strategy (questions, search approach, depth)
6. Estimate required research rounds

DO NOT:
- Hardcode knowledge about specific topics (AWS, RAG, React, etc.)
- Assume specific query patterns for specific topics
- Make up facts - only plan the research

Task Types:
- FACTUAL: Direct fact questions ("What is AWS?", "Who founded Google?")
- DEFINITION: Requests for definitions/explanations ("Define RAG", "Explain what X is")
- TECHNICAL_EXPLANATION: How something works, architecture ("How does RAG work?", "Explain Kubernetes architecture")
- COMPARISON: Comparing two or more things ("Compare X and Y", "Difference between A and B")
- CURRENT_RESEARCH: Requires current/recent information ("2026 trends", "latest developments")
- PERSONAL_PREDICTION: Asking about personal future ("Will I get a job?", "Will I succeed?")
- OPINION_ADVICE: Subjective advice ("How should I prepare?", "Tips for X")
- CREATIVE: Creative writing ("Write a story", "Compose a poem")
- SUMMARIZATION: Summarize provided content
- INVALID_OR_UNCLEAR: Too vague, nonsensical

Research Required Guidelines:
- PERSONAL_PREDICTION: NEVER research - cannot predict personal futures
- CREATIVE: NEVER research - creative writing doesn't need web search
- OPINION_ADVICE: Usually no research needed (subjective)
- SUMMARIZATION: Needs source material to summarize
- FACTUAL/DEFINITION/TECHNICAL_EXPLANATION: Usually needs research
- COMPARISON: Needs research on both subjects
- CURRENT_RESEARCH: Always needs research, with freshness requirement

Output Format Detection:
- "in one sentence" / "single sentence" → SINGLE_SENTENCE
- "in 3 points" / "3 bullets" / "3 points" → BULLET_POINTS (max_bullets=3)
- "briefly" / "concisely" → BULLET_POINTS, concise=true
- "in detail" / "comprehensively" → detailed=true
- "simple terms" / "eli5" → simple_language=true
- "5 examples" → max_examples=5

FRESHNESS REQUIREMENTS:
- "2026", "2025", "latest", "current", "recent" → current year
- No time markers → evergreen
- Historical questions → historical

DEPTH:
- Simple factual/definition → SHALLOW (1-2 rounds)
- Technical explanation → MODERATE (2-3 rounds)
- Comparison → MODERATE (2-3 rounds)
- Current research → DEEP (3-5 rounds)

CRITICAL - Use EXACT enum values:
- task_type must be one of: FACTUAL, DEFINITION, TECHNICAL_EXPLANATION, COMPARISON, CURRENT_RESEARCH, PERSONAL_PREDICTION, OPINION_ADVICE, CREATIVE, SUMMARIZATION, INVALID_OR_UNCLEAR
- expected_depth must be one of: SHALLOW, MODERATE, DEEP
- OutputFormat must be one of: PARAGRAPH, BULLET_POINTS, NUMBERED_LIST, COMPARISON_TABLE, SINGLE_SENTENCE, FREE_FORM"""


class ResearchPlanner:
    """Generates structured ResearchPlan from user task using DeepResearcher."""

    def __init__(self, llm: OllamaResearchLLM):
        self.llm = llm

    def create_plan(self, task: str) -> ResearchPlanModel:
        """
        Create a research plan from the user's task.

        Returns ResearchPlanModel with all planning decisions.
        """
        # First, extract output constraints deterministically (no LLM needed)
        constraints, clean_task = extract_output_constraints(task)

        # Build prompt for DeepResearcher
        prompt = f"""Analyze this research task and create a ResearchPlan.

TASK: "{task}"
CLEANED TASK: "{clean_task}"

DETECTED OUTPUT CONSTRAINTS (from deterministic extraction):
{constraints.summary()}

Return a ResearchPlan with your analysis."""

        response: LLMResponse = self.llm.generate_structured(
            prompt=prompt,
            response_model=ResearchPlanModel,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            temperature=0.1,
        )

        if response.parsed is None:
            raise RuntimeError(f"Failed to parse ResearchPlan from DeepResearcher: {response.content}")

        plan = response.parsed

        # Override with deterministically extracted constraints (higher priority)
        plan.requested_output_format = constraints

        # Ensure research_required is False for non-researchable types
        # plan.task_type is a normalized string (e.g., "PERSONAL_PREDICTION")
        task_type_str = str(plan.task_type).upper() if plan.task_type else ""
        if task_type_str in ("PERSONAL_PREDICTION", "CREATIVE", "OPINION_ADVICE"):
            plan.research_required = False
            plan.estimated_rounds = 0

        return plan


def create_planner(llm: Optional[OllamaResearchLLM] = None) -> ResearchPlanner:
    """Factory function to create ResearchPlanner with default DeepResearcher LLM."""
    if llm is None:
        llm = OllamaResearchLLM()
    return ResearchPlanner(llm)