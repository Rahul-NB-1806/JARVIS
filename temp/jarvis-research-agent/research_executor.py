"""
Research Executor Component for DeepResearcher + Tavily Architecture.

Executes the research plan using DeepResearcher to decide searches,
Tavily to perform web searches, and DeepResearcher to analyze results.
"""

import time
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from urllib.parse import urlparse

from research_models import (
    ResearchPlanModel,
    ResearchState,
    Source,
    ResearchStatus,
    TaskType,
)
from ollama_llm import OllamaResearchLLM, LLMResponse
from tavily_search import TavilySearchTool, TavilySearchResult, TavilySearchError, TavilyTimeoutError


EXECUTOR_SYSTEM_PROMPT = """You are the Research Executor for Jarvis AI.

Your job is to analyze research questions and determine what information to search for.
You do NOT perform the actual web search - that is done by a separate tool.

You will receive:
1. The research plan
2. Specific research questions to investigate
3. Previously gathered evidence (if any)

Your tasks:
1. Analyze each research question
2. Determine the optimal search queries to answer each question
3. Return structured search queries with reasoning

Guidelines:
- Generate specific, targeted search queries
- Prefer authoritative sources (official docs, .gov, .edu, reputable publications)
- Consider freshness requirements
- Return multiple search queries per question if needed
- Be thorough but focused on the research questions

For each research question, provide:
- Search queries to execute
- Reasoning for each query
- Expected source types"""


@dataclass
class SearchPlan:
    """Plan for executing searches for a research question."""
    question: str
    search_queries: List[str]
    reasoning: str
    expected_source_types: List[str]


@dataclass
class SearchExecutionResult:
    """Result of executing searches for a question."""
    question: str
    search_queries: List[str]
    all_results: List[TavilySearchResult]
    new_sources: List[Source]
    findings: List[str]
    errors: List[str] = field(default_factory=list)


class ResearchExecutor:
    """Executes research using DeepResearcher for reasoning + Tavily for search."""

    def __init__(
        self,
        llm: OllamaResearchLLM,
        search_tool: TavilySearchTool,
        evaluator=None,
    ):
        self.llm = llm
        self.search_tool = search_tool
        self.evaluator = evaluator
        self._source_counter = 0

    def execute_research(
        self,
        state: ResearchState,
        max_rounds: int = 5,
    ) -> ResearchState:
        """
        Execute the research plan, accumulating evidence until sufficient.

        Returns updated ResearchState with accumulated sources and findings.
        """
        if not state.plan or not state.plan.research_required:
            state.status = ResearchStatus.NOT_RESEARCHABLE
            state.is_sufficient = True
            state.status_reason = "No research required for this task type"
            return state

        plan = state.plan
        research_questions = plan.research_questions.copy()

        while (
            state.current_round < max_rounds
            and state.model_calls < 20
            and not state.is_sufficient
            and research_questions
        ):
            state.current_round += 1
            state.agent_status = "SEARCHING"

            # Take questions for this round (up to 3)
            questions_this_round = research_questions[:3]
            research_questions = research_questions[3:]

            # Execute searches for each question
            for question in questions_this_round:
                if state.model_calls >= 20:
                    break

                result = self._execute_search_for_question(question, state)
                state.model_calls += 1

                # Add sources to state
                for src in result.new_sources:
                    if src.url not in state.sources:
                        state.sources[src.url] = src

                # Add findings to state
                state.findings.extend(result.findings)
                state.executed_searches.extend(result.search_queries)

            # Evaluate sufficiency after each round
            if self.evaluator:
                evaluation = self.evaluator.evaluate(state, plan)
                # Convert string status to ResearchStatus enum
                try:
                    state.status = ResearchStatus(evaluation.status)
                except ValueError:
                    state.status = ResearchStatus.PARTIAL_RESULT
                state.status_reason = evaluation.reason
                state.unresolved_questions = evaluation.missing_information
                state.is_sufficient = state.status in (
                    ResearchStatus.SUFFICIENT,
                    ResearchStatus.LIMIT_REACHED,
                    ResearchStatus.NO_MORE_USEFUL_RESEARCH,
                )

                if not state.is_sufficient and evaluation.suggested_follow_up_questions:
                    # Add follow-up questions to research queue
                    for q in evaluation.suggested_follow_up_questions:
                        if q not in state.executed_searches and q not in research_questions:
                            research_questions.append(q)

            # Check for stagnation
            if state.current_round > 1 and len(state.sources) == getattr(state, '_prev_source_count', 0):
                state.status = ResearchStatus.NO_MORE_USEFUL_RESEARCH
                state.is_sufficient = True
                state.status_reason = "No new sources found in latest round"

            state._prev_source_count = len(state.sources)

            # Check source limit
            if len(state.sources) >= 50:
                state.status = ResearchStatus.LIMIT_REACHED
                state.is_sufficient = True
                state.status_reason = "Maximum sources (50) reached"

        # Final status if loop ended without sufficiency
        if not state.is_sufficient:
            if state.current_round >= max_rounds:
                state.status = ResearchStatus.LIMIT_REACHED
                state.status_reason = f"Maximum research rounds ({max_rounds}) reached"
            elif state.model_calls >= 20:
                state.status = ResearchStatus.LIMIT_REACHED
                state.status_reason = "Maximum model calls reached"
            else:
                state.status = ResearchStatus.PARTIAL_RESULT
                state.status_reason = "Research incomplete"

        state.is_sufficient = True
        return state

    def _execute_search_for_question(self, question: str, state: ResearchState) -> SearchExecutionResult:
        """Execute search for a single research question using DeepResearcher + Tavily."""
        # Step 1: DeepResearcher creates search plan
        search_plan = self._create_search_plan(question, state)

        # Step 2: Execute searches via Tavily
        all_results = []
        errors = []
        for query in search_plan.search_queries:
            try:
                response = self.search_tool.search(query)
                all_results.extend(response.results)
            except TavilyTimeoutError as e:
                errors.append(f"Timeout for query '{query}': {e}")
            except TavilySearchError as e:
                errors.append(f"Search failed for query '{query}': {e}")

        # Step 3: DeepResearcher analyzes results and extracts findings
        new_sources, findings = self._analyze_results(question, search_plan.search_queries, all_results, state)

        return SearchExecutionResult(
            question=question,
            search_queries=search_plan.search_queries,
            all_results=all_results,
            new_sources=new_sources,
            findings=findings,
            errors=errors,
        )

    def _create_search_plan(self, question: str, state: ResearchState) -> SearchPlan:
        """Use DeepResearcher to create a search plan for the question."""
        # Build context from existing findings
        context = ""
        if state.findings:
            context = f"\n\nPREVIOUS FINDINGS:\n" + "\n".join(f"- {f}" for f in state.findings[-10:])

        prompt = f"""Create a search plan for this research question.

RESEARCH QUESTION: "{question}"
TASK CONTEXT: "{state.task}"
SUBJECT: "{state.core_subject}"
FRESHNESS REQUIREMENT: {state.plan.freshness_requirement if state.plan else 'current'}
{context}

Generate specific search queries that will find authoritative, current information.
Return structured search plan with queries and reasoning.

IMPORTANT: search_queries must be a simple array of strings, e.g. ["query1", "query2"]"""

        response: LLMResponse = self.llm.generate_structured(
            prompt=prompt,
            response_model=SearchPlanModel,
            system_prompt=EXECUTOR_SYSTEM_PROMPT,
            temperature=0.2,
        )

        if response.parsed is None:
            # Fallback: simple search
            return SearchPlan(
                question=question,
                search_queries=[question],
                reasoning="Fallback: using question as search query",
                expected_source_types=["web"],
            )

        # Handle flexible search_queries format (strings or objects with 'query' field)
        queries = []
        for q in response.parsed.search_queries:
            if isinstance(q, str):
                queries.append(q)
            elif isinstance(q, dict) and 'query' in q:
                queries.append(q['query'])
            else:
                queries.append(str(q))
        
        return SearchPlan(
            question=response.parsed.question,
            search_queries=queries,
            reasoning=response.parsed.reasoning,
            expected_source_types=response.parsed.expected_source_types,
        )

    def _analyze_results(
        self,
        question: str,
        search_queries: List[str],
        results: List[TavilySearchResult],
        state: ResearchState,
    ) -> tuple[List[Source], List[str]]:
        """Use DeepResearcher to analyze Tavily results and extract findings."""
        if not results:
            return [], []

        # Format results for DeepResearcher
        results_text = self._format_results_for_analysis(results)

        prompt = f"""Analyze these search results and extract key findings for the research question.

RESEARCH QUESTION: "{question}"
TASK CONTEXT: "{state.task}"
SUBJECT: "{state.core_subject}"
SEARCH QUERIES USED: {search_queries}

SEARCH RESULTS:
{results_text}

Extract specific facts, figures, quotes with source citations.
Focus on authoritative sources and current information.
Return structured findings with source references.

IMPORTANT: findings must be a simple array of strings, e.g. ["finding 1 [Source 1]", "finding 2 [Source 2]"]
IMPORTANT: each source must have a snippet field"""

        response: LLMResponse = self.llm.generate_structured(
            prompt=prompt,
            response_model=AnalysisResultModel,
            system_prompt=ANALYZER_SYSTEM_PROMPT,
            temperature=0.2,
        )

        if response.parsed is None:
            # Fallback: create basic sources from results
            return self._fallback_create_sources(results, state), []

        result = response.parsed

        # Handle flexible findings format (strings or objects with 'finding' field)
        findings = []
        for f in result.findings:
            if isinstance(f, str):
                findings.append(f)
            elif isinstance(f, dict) and 'finding' in f:
                findings.append(f['finding'])
            else:
                findings.append(str(f))

        # Convert to internal Source objects
        sources = []
        for i, src_model in enumerate(result.sources):
            self._source_counter += 1
            snippet = src_model.snippet or src_model.finding or ""
            source = Source(
                id=self._source_counter,
                title=src_model.title,
                url=src_model.url,
                snippet=snippet[:300],
                domain=src_model.domain or self._extract_domain(src_model.url),
                authority_score=src_model.authority_score,
                round_discovered=state.current_round,
            )
            sources.append(source)

        return sources, findings

    def _format_results_for_analysis(self, results: List[TavilySearchResult]) -> str:
        """Format Tavily results for DeepResearcher analysis."""
        lines = []
        for i, r in enumerate(results[:20]):  # Limit to top 20
            lines.append(f"\n--- Result {i+1} ---")
            lines.append(f"Title: {r.title}")
            lines.append(f"URL: {r.url}")
            lines.append(f"Content: {r.content[:500]}")
            lines.append(f"Score: {r.score}")
        return "\n".join(lines)

    def _fallback_create_sources(self, results: List[TavilySearchResult], state: ResearchState) -> List[Source]:
        """Create basic sources when DeepResearcher analysis fails."""
        sources = []
        for r in results[:10]:
            self._source_counter += 1
            source = Source(
                id=self._source_counter,
                title=r.title,
                url=r.url,
                snippet=r.content[:300],
                domain=self._extract_domain(r.url),
                authority_score=r.score,
                round_discovered=state.current_round,
            )
            sources.append(source)
        return sources

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            if domain.startswith("www."):
                domain = domain[4:]
            return domain
        except Exception:
            return ""


ANALYZER_SYSTEM_PROMPT = """You are the Evidence Analyzer for Jarvis AI.

Your job is to analyze web search results and extract key findings with citations.

You will receive:
1. The research question
2. Search results from Tavily (title, URL, content, score)

Your tasks:
1. Identify authoritative, relevant sources
2. Extract specific facts, figures, quotes
3. Assign citations to each finding
4. Filter out low-quality or irrelevant results

Guidelines:
- Prioritize official documentation, government sources, universities, reputable publications
- Extract specific, verifiable claims
- Note when information is outdated or conflicting
- Each finding should include a source reference like [Source N]
- Return structured findings and source metadata"""


from pydantic import BaseModel, Field


class SearchPlanModel(BaseModel):
    """Structured search plan from DeepResearcher."""
    question: str
    search_queries: List[Any] = Field(description="Specific search queries to execute")
    reasoning: str = Field(description="Why these queries were chosen")
    expected_source_types: List[str] = Field(default_factory=list)


class SourceAnalysisModel(BaseModel):
    """Source metadata for analysis."""
    title: str = ""
    url: str = ""
    snippet: str = ""
    domain: str = ""
    authority_score: float = 1.0
    finding: str = ""
    citation: str = ""


class AnalysisResultModel(BaseModel):
    """Analysis result from DeepResearcher."""
    findings: List[Any] = Field(description="Each finding with [Source N] citation")
    sources: List[SourceAnalysisModel]