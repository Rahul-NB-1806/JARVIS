"""
Research Planner Component for DeepResearcher.

Uses DeepResearcher to dynamically understand the task and create a structured ResearchPlan.
No hardcoded topic-specific logic - purely dynamic understanding.

Complexity-aware:
- SIMPLE_FACTUAL: Python-side plan (no LLM call)
- NORMAL_RESEARCH: simplified LLM plan (research_questions only)
- DEEP_RESEARCH: full LLM plan
"""

import re
import logging
from .models import (
    ResearchPlanModel,
    ResearchComplexity,
    OutputConstraints,
    OutputFormat,
    ResearchQuestionsModel,
    extract_output_constraints,
)
from jarvis.llm.ollama import OllamaResearchLLM, LLMResponse
from typing import List, Optional

logger = logging.getLogger(__name__)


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


NORMAL_PLANNER_SYSTEM_PROMPT = """You are a focused Research Planner. Given a task, produce 2-3 focused research questions that would help answer it.

Respond ONLY with JSON: {"research_questions": ["question 1", "question 2"]}

Rules:
- Maximum 3 questions
- Each question should be specific and searchable
- Questions should cover different angles of the task"""


def _classify_task_type(task: str) -> str:
    """Python-side task type classification (no LLM)."""
    lower = task.lower().strip()
    if re.search(r"\b(compare|versus|vs\.?|difference between)\b", lower):
        return "COMPARISON"
    if re.search(r"\b(how does|how do|explain how|architecture|mechanism)\b", lower):
        return "TECHNICAL_EXPLANATION"
    if re.search(r"\b(20\d{2}|latest|current|recent|trends?)\b", lower):
        return "CURRENT_RESEARCH"
    if re.match(r"^(what (is|are)|who (is|founded|created)|define)\b", lower):
        return "DEFINITION" if re.match(r"^define\b", lower) else "FACTUAL"
    if re.match(r"^(will i|should i|can i)\b", lower):
        return "PERSONAL_PREDICTION"
    if re.match(r"^(how should|tips for|advice)\b", lower):
        return "OPINION_ADVICE"
    return "FACTUAL"


def _extract_subject(task: str) -> str:
    """Extract core subject from task (Python-side)."""
    # Remove common prefixes
    cleaned = re.sub(
        r"^(what (is|are)|who (is|founded|created)|define|explain|describe|tell me about|how does|how do)\s+",
        "",
        task.strip(),
        flags=re.IGNORECASE,
    )
    # Remove trailing question marks and extra words
    cleaned = re.sub(r"[?.!]+$", "", cleaned).strip()
    # Take first chunk (up to first comma or "and" for comparisons, keep it simple)
    parts = re.split(r",|\band\b", cleaned, maxsplit=1)
    subject = parts[0].strip() if parts else cleaned
    return subject[:100]


def _detect_freshness(task: str) -> str:
    """Detect freshness requirement (Python-side)."""
    lower = task.lower()
    year_match = re.search(r"\b(20\d{2})\b", lower)
    if year_match:
        return f"current {year_match.group(1)}"
    if re.search(r"\b(latest|current|recent|now|today|trends?)\b", lower):
        return "current"
    if re.search(r"\b(history|historical|originally|founded in)\b", lower):
        return "historical"
    return "evergreen"


class ResearchPlanner:
    """Generates structured ResearchPlan from user task using DeepResearcher."""

    def __init__(self, llm: OllamaResearchLLM):
        self.llm = llm

    def create_plan(
        self,
        task: str,
        complexity: ResearchComplexity = ResearchComplexity.NORMAL_RESEARCH,
    ) -> ResearchPlanModel:
        """
        Create a research plan from the user's task, routed by complexity.
        """
        constraints, clean_task = extract_output_constraints(task)

        if complexity == ResearchComplexity.CONVERSATIONAL:
            # Agent should return early before calling planner; safe fallback
            return ResearchPlanModel(
                original_task=task,
                task_type="INVALID_OR_UNCLEAR",
                research_required=False,
                user_intent="Conversational greeting",
                subject="",
                requested_output_format=constraints,
                important_constraints=[],
                research_questions=[],
                search_strategy="none",
                freshness_requirement="evergreen",
                expected_depth="SHALLOW",
                estimated_rounds=0,
            )
        elif complexity == ResearchComplexity.SIMPLE_FACTUAL:
            return self._create_simple_plan(task, clean_task, constraints)
        elif complexity == ResearchComplexity.NORMAL_RESEARCH:
            return self._create_normal_plan(task, clean_task, constraints)
        else:
            return self._create_deep_plan(task, clean_task, constraints)

    def _create_simple_plan(
        self, task: str, clean_task: str, constraints: OutputConstraints
    ) -> ResearchPlanModel:
        """Python-side plan for SIMPLE_FACTUAL — zero LLM calls."""
        task_type = _classify_task_type(task)
        subject = _extract_subject(task)

        plan = ResearchPlanModel(
            original_task=task,
            task_type=task_type,
            research_required=True,
            user_intent="Get a concise factual answer",
            subject=subject,
            requested_output_format=constraints,
            important_constraints=[],
            research_questions=[clean_task or task],
            search_strategy="single authoritative lookup",
            freshness_requirement=_detect_freshness(task),
            expected_depth="SHALLOW",
            estimated_rounds=1,
        )

        # Non-researchable types
        if task_type in ("PERSONAL_PREDICTION", "CREATIVE", "OPINION_ADVICE"):
            plan.research_required = False
            plan.estimated_rounds = 0

        plan.requested_output_format = constraints
        return plan

    def _create_normal_plan(
        self, task: str, clean_task: str, constraints: OutputConstraints
    ) -> ResearchPlanModel:
        """Limited plan for NORMAL_RESEARCH: 1 LLM call for questions, Python fills rest."""
        task_type = _classify_task_type(task)
        subject = _extract_subject(task)
        freshness = _detect_freshness(task)

        # Python-side defaults
        research_questions: List[str] = []

# One simplified LLM call for research questions (2-3 max)
        try:
            prompt = f"""Task: "{task}"

Produce 2-3 focused research questions that would help answer this task.
Return ONLY JSON: {{"research_questions": ["q1", "q2"]}}"""

            response: LLMResponse = self.llm.generate_structured(
                prompt=prompt,
                response_model=ResearchQuestionsModel,
                system_prompt=NORMAL_PLANNER_SYSTEM_PROMPT,
                temperature=0.1,
            )
            if response.parsed and response.parsed.research_questions:
                research_questions = response.parsed.research_questions[:3]
        except Exception as e:
            logger.warning("Normal research plan generation failed; using fallback (%s)", type(e).__name__)

        # Fallback: derive questions from task in Python
        if not research_questions:
            research_questions = [clean_task or task]
            if task_type == "COMPARISON":
                research_questions.append(f"key differences and trade-offs in {subject}")

        plan = ResearchPlanModel(
            original_task=task,
            task_type=task_type,
            research_required=True,
            user_intent="Explain and provide supporting details",
            subject=subject,
            requested_output_format=constraints,
            important_constraints=[],
            research_questions=research_questions,
            search_strategy="focused multi-angle lookup",
            freshness_requirement=freshness,
            expected_depth="MODERATE",
            estimated_rounds=2,
        )

        if task_type in ("PERSONAL_PREDICTION", "CREATIVE", "OPINION_ADVICE"):
            plan.research_required = False
            plan.estimated_rounds = 0

        plan.requested_output_format = constraints
        return plan

    def _create_deep_plan(
        self, task: str, clean_task: str, constraints: OutputConstraints
    ) -> ResearchPlanModel:
        """Full LLM plan for DEEP_RESEARCH (existing behavior)."""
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
            # Python fallback so pipeline never hard-fails on malformed planner JSON
            logger.warning("Deep research plan parsing failed; using fallback plan")
            return self._create_deep_plan_fallback(task, clean_task, constraints)

        plan = response.parsed

        # Override with deterministically extracted constraints (higher priority)
        plan.requested_output_format = constraints

        # Ensure research_required is False for non-researchable types
        task_type_str = str(plan.task_type).upper() if plan.task_type else ""
        if task_type_str in ("PERSONAL_PREDICTION", "CREATIVE", "OPINION_ADVICE"):
            plan.research_required = False
            plan.estimated_rounds = 0

        # Cap research questions for DEEP
        if len(plan.research_questions) > 6:
            plan.research_questions = plan.research_questions[:6]

        return plan

    def _create_deep_plan_fallback(
        self, task: str, clean_task: str, constraints: OutputConstraints
    ) -> ResearchPlanModel:
        """Deterministic fallback plan when LLM planner fails."""
        task_type = _classify_task_type(task)
        subject = _extract_subject(task)
        freshness = _detect_freshness(task)

        questions = [clean_task or task]
        if task_type == "COMPARISON":
            questions.append(f"strengths and weaknesses of {subject}")
            questions.append(f"use cases and pricing of {subject}")
        elif task_type == "CURRENT_RESEARCH":
            questions.append(f"latest developments in {subject}")
            questions.append(f"future outlook for {subject}")

        plan = ResearchPlanModel(
            original_task=task,
            task_type=task_type,
            research_required=task_type not in ("PERSONAL_PREDICTION", "CREATIVE", "OPINION_ADVICE"),
            user_intent="Comprehensive research",
            subject=subject,
            requested_output_format=constraints,
            important_constraints=[],
            research_questions=questions[:6],
            search_strategy="broad multi-angle",
            freshness_requirement=freshness,
            expected_depth="DEEP",
            estimated_rounds=3,
        )
        plan.requested_output_format = constraints
        return plan


def create_planner(llm: Optional[OllamaResearchLLM] = None) -> ResearchPlanner:
    """Factory function to create ResearchPlanner with default DeepResearcher LLM."""
    if llm is None:
        llm = OllamaResearchLLM()
    return ResearchPlanner(llm)

