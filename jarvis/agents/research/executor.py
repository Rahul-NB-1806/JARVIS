"""
Research Executor Component for DeepResearcher + Tavily Architecture.

Executes the research plan using DeepResearcher to decide searches,
Tavily to perform web searches, and DeepResearcher to analyze results.

Complexity-aware:
- SIMPLE_FACTUAL: Python-built query -> Tavily -> sources directly (no LLM analysis)
- NORMAL_RESEARCH: questions as queries -> Tavily -> one analysis call per round -> claims
- DEEP_RESEARCH: adaptive iterative engine (search -> evidence -> claims -> gap check -> follow-up)
"""

import time
import re
import logging
from datetime import date
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Set, Tuple
from urllib.parse import urlparse

from .models import (
    ResearchPlanModel,
    ResearchState,
    Source,
    Claim,
    ResearchStatus,
    ResearchMode,
    TaskType,
    SearchQueriesModel,
    FindingsModel,
    COMPLEXITY_LIMITS,
    normalize_url,
    normalize_title,
)
from jarvis.llm.ollama import OllamaResearchLLM, LLMResponse
from .search import TavilySearchTool, TavilySearchResult, TavilySearchError, TavilyTimeoutError

logger = logging.getLogger(__name__)


EXECUTOR_SYSTEM_PROMPT = """You are the Research Executor for Jarvis AI.

Your job is to analyze research questions and determine what information to search for.
You do NOT perform the actual web search - that is done by a separate tool.

Your tasks:
1. Analyze each research question
2. Determine the optimal search queries to answer each question
3. Return structured search queries

Guidelines:
- Generate specific, targeted search queries
- Prefer authoritative sources (official docs, .gov, .edu, reputable publications)
- Return 2-3 specific search queries per question"""


ANALYZER_SYSTEM_PROMPT = """You are the Evidence Analyzer for Jarvis AI.

Your job is to analyze web search results and extract key factual findings with citations.

You will receive:
1. The research question
2. Search results from Tavily (title, URL, content)

Your tasks:
1. Identify authoritative, relevant sources
2. Extract specific facts, figures, technical mechanisms, and comparisons
3. Assign citations to each finding using [Source N] format
4. Filter out low-quality or irrelevant results

Return JSON only: {"findings": ["finding one [Source 1]", "finding two [Source 2]"]}"""


@dataclass
class SearchPlan:
    """Plan for executing searches for a research question."""
    question: str
    search_queries: List[str]
    reasoning: str = ""
    expected_source_types: List[str] = field(default_factory=lambda: ["web"])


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
        self._seen_urls: Set[str] = set()
        self._seen_titles: Set[str] = set()
    def reset_request_state(self) -> None:
        """Reset all request-scoped counters and seen sets to prevent cross-request contamination."""
        self._source_counter = 0
        self._seen_urls = set()
        self._seen_titles = set()
    def execute_research(
        self,
        state: ResearchState,
        max_rounds: int = 5,
        max_sources: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> ResearchState:
        """
        Execute the research plan, routed by mode/complexity.
        Ensures complete state isolation per request.
        """
        self.reset_request_state()

        if not state.plan or not state.plan.research_required:
            state.status = ResearchStatus.NO_RESEARCH_REQUIRED
            state.is_sufficient = True
            state.status_reason = "No research required for this task type"
            return state

        mode = state.mode or state.complexity

        if mode == ResearchMode.CONVERSATIONAL:
            state.status = ResearchStatus.NO_RESEARCH_REQUIRED
            state.is_sufficient = True
            state.status_reason = "Conversational — no research required"
            return state
        elif mode == ResearchMode.SIMPLE_FACTUAL:
            return self._execute_simple(state, max_sources=max_sources)
        elif mode == ResearchMode.NORMAL_RESEARCH:
            from .models import is_long_form
            if is_long_form(state.requested_output_words or state.requested_output_length):
                normal_rounds = max_rounds
            else:
                normal_rounds = min(max_rounds, 2)
            return self._execute_normal(
                state,
                max_rounds=normal_rounds,
                max_sources=max_sources,
                max_questions=max_questions,
            )
        else:
            return self._execute_deep(
                state,
                max_rounds=max_rounds,
                max_sources=max_sources,
                max_questions=max_questions,
            )

    # ------------------------------------------------------------------
    # SIMPLE_FACTUAL: 1-2 Tavily calls, 3-5 sources, NO LLM analysis
    # ------------------------------------------------------------------
    def _execute_simple(self, state: ResearchState, max_sources: Optional[int] = None) -> ResearchState:
        """Simple factual: 1 Python-built query -> Tavily -> 3-5 sources. Zero LLM calls."""
        plan = state.plan
        limits = COMPLEXITY_LIMITS[ResearchMode.SIMPLE_FACTUAL]
        max_sources = max_sources or limits["max_sources"]
        max_results = limits["tavily_max_results"]

        query = self._freshness_qualified_query(state.clean_task or state.task or plan.subject, state)
        state.current_round = 1
        state.agent_status = "SEARCHING"
        state.executed_searches.append(query)
        state.search_queries.append(query)

        queries = [query]
        if self._requires_current_sources(state) and re.search(
            r"\b(status|launch window|schedule|planned|latest|current|update)\b",
            state.task,
            re.IGNORECASE,
        ):
            outcome_query = self._freshness_qualified_query(
                f"{state.clean_task or state.task} actual outcome completion date latest status",
                state,
            )
            if outcome_query != query:
                queries.append(outcome_query)

        results: List[TavilySearchResult] = []
        errors = []
        for search_query in queries:
            if search_query not in state.executed_searches:
                state.executed_searches.append(search_query)
            if search_query not in state.search_queries:
                state.search_queries.append(search_query)
            try:
                response = self.search_tool.search(
                    search_query,
                    max_results=min(8, max_results + 3) if self._requires_current_sources(state) else max_results,
                    search_depth="advanced" if self._requires_current_sources(state) else "basic",
                )
                state.tavily_calls += 1
                results.extend(response.results)
            except (TavilyTimeoutError, TavilySearchError) as e:
                errors.append(f"{type(e).__name__}")

        if not results:
            state.status = ResearchStatus.FAILED
            state.status_reason = "All search requests failed" + (f": {', '.join(errors)}" if errors else "")
            state.is_sufficient = True
            return state

        # Collect top results directly as sources (Python-side URL + title dedup)
        for r in self._prioritize_results(results, state):
            if len(state.sources) >= max_sources:
                break
            norm_url = normalize_url(r.url)
            norm_title = normalize_title(r.title)
            if not norm_url or not r.title:
                continue
            if norm_url in self._seen_urls or norm_title in self._seen_titles or r.url in state.sources:
                continue

            self._source_counter += 1
            self._seen_urls.add(norm_url)
            self._seen_titles.add(norm_title)

            src = Source(
                id=self._source_counter,
                title=r.title.strip(),
                url=r.url.strip(),
                snippet=(r.content or "")[:350],
                domain=self._extract_domain(r.url),
                authority_score=r.score,
                source_type="web",
                round_discovered=1,
            )
            state.sources[r.url] = src

        # Python-built findings from snippets (no LLM analysis call)
        for src in list(state.sources.values())[:max_sources]:
            finding = f"{src.title}: {src.snippet[:200]} {src.citation_tag()}"
            state.findings.append(finding)
            src.evidence_extracted.append(finding)

        state.current_round = 1
        state.is_sufficient = True
        if state.sources:
            state.status = ResearchStatus.SUFFICIENT
            state.status_reason = f"Simple factual: collected {len(state.sources)} sources directly"
        else:
            state.status = ResearchStatus.FAILED
            state.status_reason = "No results returned for simple factual query"
        return state

    # ------------------------------------------------------------------
    # NORMAL_RESEARCH: limited rounds, questions-as-queries, 1 analysis/round
    # ------------------------------------------------------------------
    def _execute_normal(
        self,
        state: ResearchState,
        max_rounds: int = 2,
        max_sources: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> ResearchState:
        """Normal research: max 2 rounds, 5 sources/query, one analysis LLM call per round."""
        plan = state.plan
        limits = COMPLEXITY_LIMITS[ResearchMode.NORMAL_RESEARCH]
        max_sources = max_sources or limits["max_sources"]
        max_results = limits["tavily_max_results"]
        max_questions = max_questions or limits["max_questions"]
        research_questions = plan.research_questions[:max_questions]

        while (
            state.current_round < max_rounds
            and not state.is_sufficient
            and research_questions
        ):
            state.current_round += 1
            state.agent_status = "SEARCHING"

            questions_this_round = research_questions[:3]
            research_questions = research_questions[3:]
            if self._requires_current_sources(state) and re.search(
                r"\b(status|launch window|schedule|planned|latest|current|update)\b",
                state.task,
                re.IGNORECASE,
            ):
                outcome_query = self._freshness_qualified_query(
                    f"{state.clean_task or state.task} actual outcome completion date latest status",
                    state,
                )
                if outcome_query not in state.executed_searches:
                    questions_this_round.append(outcome_query)

            all_results: List[TavilySearchResult] = []
            used_queries: List[str] = []

            for question in questions_this_round:
                qualified_question = self._freshness_qualified_query(question, state)
                if qualified_question in state.executed_searches:
                    continue
                state.executed_searches.append(qualified_question)
                state.search_queries.append(qualified_question)
                used_queries.append(qualified_question)
                try:
                    response = self.search_tool.search(
                        qualified_question,
                        max_results=max_results,
                        search_depth="advanced" if self._requires_current_sources(state) else "basic",
                    )
                    state.tavily_calls += 1
                    all_results.extend(response.results)
                except (TavilyTimeoutError, TavilySearchError) as e:
                    logger.warning("Research search request failed (%s)", type(e).__name__)

            # Deduplicate results by URL and title before analysis
            deduped = []
            for r in all_results:
                norm_u = normalize_url(r.url)
                norm_t = normalize_title(r.title)
                if norm_u and norm_u not in self._seen_urls and norm_t not in self._seen_titles:
                    deduped.append(r)
            deduped = self._prioritize_results(deduped, state)

            # Analysis LLM call for this round
            if deduped:
                new_sources, findings = self._analyze_results(
                    "; ".join(used_queries), used_queries, deduped, state
                )
                state.model_calls += 1

                for src in new_sources:
                    if src.url not in state.sources and len(state.sources) < max_sources:
                        state.sources[src.url] = src
                state.findings.extend(findings)

                # Extract claims from findings
                self._extract_and_link_claims(findings, state)

            # Record round metadata
            state.rounds.append({
                "round": state.current_round,
                "queries": used_queries,
                "sources_count": len(state.sources),
                "findings_count": len(state.findings),
            })

            # Check stopping conditions
            if len(state.sources) >= max_sources:
                state.is_sufficient = True
                state.status = ResearchStatus.SUFFICIENT
                state.status_reason = f"Source budget ({max_sources}) reached"
                break

            if state.current_round > 1 and len(state.sources) == getattr(state, "_prev_source_count", -1):
                state.is_sufficient = True
                state.status = ResearchStatus.SUFFICIENT
                state.status_reason = "Sufficient evidence collected (no new sources)"
                break
            state._prev_source_count = len(state.sources)

        # Finalize status
        if not state.is_sufficient:
            if state.sources:
                state.status = ResearchStatus.SUFFICIENT
                state.status_reason = f"Collected {len(state.sources)} sources"
            else:
                state.status = ResearchStatus.FAILED
                state.status_reason = "No sources retrieved"
        state.is_sufficient = True
        return state

    @staticmethod
    def _requires_current_sources(state: ResearchState) -> bool:
        plan = getattr(state, "plan", None)
        freshness = str(getattr(plan, "freshness_requirement", "") or "").lower()
        task_type = str(getattr(plan, "task_type", "") or "").upper()
        task = str(getattr(state, "task", "") or "").lower()
        return (
            "current" in freshness
            or task_type == "CURRENT_RESEARCH"
            or bool(re.search(r"\b(latest|current|recent|today|now|most recent|as of)\b", task))
        )

    @classmethod
    def _freshness_qualified_query(cls, query: str, state: ResearchState) -> str:
        """Preserve the request and make freshness/authority explicit to search."""
        query = (query or state.task or "").strip()
        if not cls._requires_current_sources(state):
            return query
        date_text = date.today().isoformat()
        extras = [f"latest information as of {date_text}"]
        if re.search(r"\bofficial|primary source|government\b", state.task, re.IGNORECASE):
            extras.append(
                "prefer official primary sources, include publication/update dates, and verify actual outcomes and event dates rather than relying only on earlier plans"
            )
        return " ".join([query, *extras])

    @staticmethod
    def _prioritize_results(results: List[TavilySearchResult], state: ResearchState) -> List[TavilySearchResult]:
        """Place primary public sources first when the user explicitly requests official material."""
        if not re.search(r"\b(official|primary source|government|authoritative)\b", state.task, re.IGNORECASE):
            return results

        def rank(item: tuple[int, TavilySearchResult]) -> tuple[int, float, int]:
            index, result = item
            host = (urlparse(result.url).hostname or "").lower().split(":", 1)[0]
            host = host.removeprefix("www.")
            is_public_primary = host.endswith(".gov") or host.endswith(".edu") or host.endswith(".int")
            return (0 if is_public_primary else 1, -float(result.score or 0.0), index)

        return [item for _, item in sorted(enumerate(results), key=rank)]

    # ------------------------------------------------------------------
    # DEEP_RESEARCH: Adaptive multi-round loop with claim verification & gap checks
    # ------------------------------------------------------------------
    def _execute_deep(
        self,
        state: ResearchState,
        max_rounds: int = 5,
        max_sources: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> ResearchState:
        """
        Deep research engine: adaptive iterative loop.
        Plan -> Search -> Extract Evidence & Claims -> Evaluate Gaps -> Targeted Follow-up -> Stop on Sufficiency.
        """
        plan = state.plan
        limits = COMPLEXITY_LIMITS[ResearchMode.DEEP_RESEARCH]
        max_sources = max_sources or limits["max_sources"]
        max_questions = max_questions or limits["max_questions"]
        max_results = limits["tavily_max_results"]
        active_questions = list(plan.research_questions[:max_questions])

        while (
            state.current_round < max_rounds
            and state.model_calls < 15
            and not state.is_sufficient
            and active_questions
        ):
            state.current_round += 1
            state.agent_status = "SEARCHING"

            questions_this_round = active_questions[:3]
            active_questions = active_questions[3:]

            all_round_results: List[TavilySearchResult] = []
            used_queries_this_round: List[str] = []

            for question in questions_this_round:
                if state.model_calls >= 15 or len(state.sources) >= max_sources:
                    break
                if question in state.executed_searches:
                    continue

                # Create search plan for question
                search_plan = self._create_search_plan(question, state)
                state.model_calls += 1

                for query in search_plan.search_queries:
                    if query in state.executed_searches:
                        continue
                    state.executed_searches.append(query)
                    state.search_queries.append(query)
                    used_queries_this_round.append(query)
                    try:
                        resp = self.search_tool.search(
                            query,
                            max_results=max_results,
                            search_depth="advanced" if state.current_round > 1 else "basic",
                        )
                        state.tavily_calls += 1
                        all_round_results.extend(resp.results)
                    except (TavilyTimeoutError, TavilySearchError) as e:
                        logger.warning("Deep research search failed (%s)", type(e).__name__)

            # Deduplicate by URL & title
            deduped_results = []
            for r in all_round_results:
                norm_u = normalize_url(r.url)
                norm_t = normalize_title(r.title)
                if norm_u and norm_u not in self._seen_urls and norm_t not in self._seen_titles:
                    deduped_results.append(r)

            # Analyze results and extract findings
            if deduped_results:
                new_srcs, new_findings = self._analyze_results(
                    "; ".join(used_queries_this_round),
                    used_queries_this_round,
                    deduped_results,
                    state,
                )
                state.model_calls += 1

                for s in new_srcs:
                    if s.url not in state.sources and len(state.sources) < max_sources:
                        state.sources[s.url] = s
                state.findings.extend(new_findings)

                # Extract and cross-verify claims
                self._extract_and_link_claims(new_findings, state)

            # Evaluate research sufficiency and detect gaps (Deep only)
            if self.evaluator:
                evaluation = self.evaluator.evaluate(state, plan)
                state.model_calls += 1

                eval_status_str = str(evaluation.status).upper()
                if "SUFFICIENT" in eval_status_str:
                    state.status = ResearchStatus.SUFFICIENT
                    state.is_sufficient = True
                    state.status_reason = evaluation.reason or f"Sufficient evidence gathered ({len(state.sources)} sources, {len(state.claims)} claims)"
                elif "LIMIT_REACHED" in eval_status_str:
                    state.status = ResearchStatus.LIMIT_REACHED
                    state.is_sufficient = True
                    state.status_reason = evaluation.reason
                else:
                    state.status = ResearchStatus.MORE_RESEARCH_NEEDED
                    state.status_reason = evaluation.reason
                    state.research_gaps = evaluation.missing_information
                    state.unresolved_questions = evaluation.missing_information

                # If gaps detected and rounds remain, queue targeted follow-up queries
                if not state.is_sufficient and evaluation.suggested_follow_up_questions:
                    for follow_up in evaluation.suggested_follow_up_questions:
                        if (
                            follow_up
                            and follow_up not in state.executed_searches
                            and follow_up not in active_questions
                            and len(active_questions) < 4
                        ):
                            active_questions.append(follow_up)

            # Record round metadata
            state.rounds.append({
                "round": state.current_round,
                "queries": used_queries_this_round,
                "sources_count": len(state.sources),
                "findings_count": len(state.findings),
                "claims_count": len(state.claims),
            })

            # Check source limit
            if len(state.sources) >= max_sources:
                state.status = ResearchStatus.SUFFICIENT
                state.is_sufficient = True
                state.status_reason = f"Target source count reached ({len(state.sources)} sources)"
                break

            # Check stagnation
            if state.current_round > 1 and len(state.sources) == getattr(state, "_prev_source_count", 0):
                state.status = ResearchStatus.SUFFICIENT
                state.is_sufficient = True
                state.status_reason = "Evidence saturation reached (no new sources discovered)"
                break
            state._prev_source_count = len(state.sources)

        # Final status
        if not state.is_sufficient:
            if state.sources and len(state.sources) >= 3:
                state.status = ResearchStatus.SUFFICIENT
                state.status_reason = f"Research completed with {len(state.sources)} sources and {len(state.claims)} claims"
            elif state.sources:
                state.status = ResearchStatus.LIMIT_REACHED
                state.status_reason = "Budget limits reached with partial evidence"
            else:
                state.status = ResearchStatus.FAILED
                state.status_reason = "No authoritative sources found"
        state.is_sufficient = True
        return state

    def _create_search_plan(self, question: str, state: ResearchState) -> SearchPlan:
        """Use DeepResearcher to generate focused search queries."""
        context = ""
        if state.findings:
            context = "\nPREVIOUS FINDINGS:\n" + "\n".join(f"- {f}" for f in state.findings[-4:])

        prompt = f"""Create 2-3 specific web search queries for this research question.

QUESTION: "{question}"
SUBJECT: "{state.core_subject or state.subject or state.clean_task}"
TASK: "{state.task}"
{context}

Return JSON: {{\"search_queries\": [\"query 1\", \"query 2\"]}}"""

        response: LLMResponse = self.llm.generate_structured(
            prompt=prompt,
            response_model=SearchQueriesModel,
            system_prompt=EXECUTOR_SYSTEM_PROMPT,
            temperature=0.2,
        )

        queries_list = getattr(response.parsed, 'search_queries', None)
        if response.parsed is None or not queries_list:
            return SearchPlan(
                question=question,
                search_queries=[question],
                reasoning="Fallback: using question as search query",
            )
        queries = [q.strip() for q in queries_list if isinstance(q, str) and q.strip()]
        return SearchPlan(
            question=question,
            search_queries=queries[:3] if queries else [question],
        )
    def _analyze_results(
        self,
        question: str,
        search_queries: List[str],
        results: List[TavilySearchResult],
        state: ResearchState,
    ) -> Tuple[List[Source], List[str]]:
        """Analyze search results and extract structured findings."""
        if not results:
            return [], []

        # Create Source objects in Python with sequential IDs and deduplication
        sources = []
        for r in results[:10]:
            norm_u = normalize_url(r.url)
            norm_t = normalize_title(r.title)
            if not norm_u or not r.title:
                continue
            if norm_u in self._seen_urls or norm_t in self._seen_titles or r.url in state.sources:
                continue

            self._source_counter += 1
            self._seen_urls.add(norm_u)
            self._seen_titles.add(norm_t)

            src = Source(
                id=self._source_counter,
                title=r.title.strip(),
                url=r.url.strip(),
                snippet=(r.content or "")[:350],
                domain=self._extract_domain(r.url),
                authority_score=r.score,
                source_type="web",
                round_discovered=state.current_round,
            )
            sources.append(src)

        if not sources:
            return [], []

        # Format sources text with explicit IDs for LLM analysis
        results_text = self._format_sources_for_analysis(sources)

        prompt = f"""Analyze these search results and extract key factual findings with [Source N] citations.

QUESTION: "{question}"
TASK: "{state.task}"

SEARCH RESULTS:
{results_text}

Extract 3-5 specific findings. Every finding MUST cite its source like [Source 1].
Return JSON: {{"findings": ["finding one [Source 1]", "finding two [Source 2]"]}}"""

        response: LLMResponse = self.llm.generate_structured(
            prompt=prompt,
            response_model=FindingsModel,
            system_prompt=ANALYZER_SYSTEM_PROMPT,
            temperature=0.2,
        )

        findings = []
        if response.parsed and response.parsed.findings:
            for f in response.parsed.findings[:10]:
                if isinstance(f, str) and f.strip():
                    findings.append(f.strip())
        else:
            # Fallback: construct findings from source snippets
            for src in sources:
                f_text = f"{src.title}: {src.snippet[:200]} {src.citation_tag()}"
                findings.append(f_text)

        # Link findings back to sources
        for f in findings:
            matches = re.findall(r"\[Source\s+(\d+)\]", f)
            for m in matches:
                try:
                    s_id = int(m)
                    for s in sources:
                        if s.id == s_id:
                            s.evidence_extracted.append(f)
                except ValueError:
                    pass

        return sources, findings

    def _extract_and_link_claims(self, findings: List[str], state: ResearchState) -> None:
        """Extract claims from findings and perform multi-source verification."""
        for f in findings:
            clean_text = re.sub(r"\s*\[Source\s+\d+\]", "", f).strip()
            if not clean_text:
                continue

            matches = re.findall(r"\[Source\s+(\d+)\]", f)
            source_ids = [int(m) for m in matches if m.isdigit()]

            # Look for existing similar claim to link multiple sources
            existing_claim = None
            clean_lower = clean_text.lower()
            for c in state.claims:
                if c.text.lower() == clean_lower or (len(clean_lower) > 20 and clean_lower[:30] in c.text.lower()):
                    existing_claim = c
                    break

            if existing_claim:
                for sid in source_ids:
                    if sid not in existing_claim.source_ids:
                        existing_claim.source_ids.append(sid)
                existing_claim.supporting_sources_count = len(existing_claim.source_ids)
                if existing_claim.supporting_sources_count >= 2:
                    existing_claim.is_verified = True
                    if existing_claim not in state.verified_claims:
                        state.verified_claims.append(existing_claim)
            else:
                claim_id = len(state.claims) + 1
                claim = Claim(
                    id=claim_id,
                    text=clean_text,
                    source_ids=source_ids,
                    supporting_sources_count=len(source_ids),
                    is_verified=(len(source_ids) >= 2),
                    confidence=0.9 if len(source_ids) >= 2 else 0.8,
                )
                state.claims.append(claim)
                if claim.is_verified:
                    state.verified_claims.append(claim)
    def _format_sources_for_analysis(self, sources: List[Source]) -> str:
        """Format sources for analysis prompt with citations."""
        lines = []
        for s in sources:
            lines.append(f"\n--- [Source {s.id}] ---")
            lines.append(f"Title: {s.title}")
            lines.append(f"URL: {s.url}")
            lines.append(f"Content: {s.snippet}")
        return "\n".join(lines)
    def _extract_domain(self, url: str) -> str:
        """Extract clean domain from URL."""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            if domain.startswith("www."):
                domain = domain[4:]
            return domain
        except Exception:
            return ""

