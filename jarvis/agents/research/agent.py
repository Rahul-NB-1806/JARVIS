"""Autonomous Specialized Research Agent for Jarvis AI."""

import time
import logging
from typing import Any, Dict, Optional

from jarvis.common.events import EventEmitter, LifecycleEvent
from jarvis.common.logger import JarvisLogger
from jarvis.agents.research.models import (
    ResearchMode,
    ResearchStatus,
    ResearchState,
    ResearchResult,
)
from jarvis.agents.research.router import ResearchRouter
from jarvis.agents.research.state import StateManager
from jarvis.agents.research.planner import ResearchPlanner
from jarvis.agents.research.evaluator import ResearchEvaluator
from jarvis.agents.research.synthesizer import ReportSynthesizer
from jarvis.agents.research.executor import ResearchExecutor
from jarvis.llm.ollama import OllamaResearchLLM
from jarvis.agents.research.search.providers import SearchProvider, create_search_tool

logger = logging.getLogger(__name__)


class ResearchAgent:
    """
    Autonomous Specialized Research Agent for Jarvis AI.

    Responsibilities:
    - Route complexity & intent (CONVERSATIONAL, SIMPLE_FACTUAL, NORMAL_RESEARCH, DEEP_RESEARCH)
    - Ensure zero cross-task state contamination with request-scoped state
    - Fast path for SIMPLE_FACTUAL (1 query, direct sources, 1 synthesis LLM call)
    - Adaptive multi-round loop for DEEP_RESEARCH (evidence, claims, gap checks)
    - Provide clean ResearchResult interface to the Jarvis Brain/Supervisor
    """

    def __init__(
        self,
        llm: Optional[OllamaResearchLLM] = None,
        search_tool: Optional[SearchProvider] = None,
        event_emitter: Optional[EventEmitter] = None,
        config: Optional[Any] = None,
        **kwargs: Any,
    ):
        self.config = config
        self.llm = llm or OllamaResearchLLM()
        self.search_tool = search_tool or create_search_tool()

        self.events = event_emitter or EventEmitter()
        self.events.add_listener(JarvisLogger.log_lifecycle)

        self.planner = ResearchPlanner(self.llm)
        self.evaluator = ResearchEvaluator(self.llm)
        self.executor = ResearchExecutor(
            llm=self.llm,
            search_tool=self.search_tool,
            evaluator=self.evaluator,
        )
        self.synthesizer = ReportSynthesizer(self.llm)

    def research(self, task: str) -> ResearchResult:
        """Standard public contract for the Jarvis Brain/Supervisor."""
        return self.run(task)

    def run(self, task: str) -> ResearchResult:
        """Execute complete autonomous research cycle with fresh request-scoped state."""
        start_time = time.time()

        # Reset any per-request mutable state
        self.executor.reset_request_state()
        if self.llm:
            self.llm.reset_metrics()

        self.events.emit(LifecycleEvent.TASK_RECEIVED, {"task": task})

        # 1. Intent & Complexity Routing
        mode, constraints, req_length = ResearchRouter.route(task)
        logger.info("Research route selected mode=%s", mode.value)

        state = StateManager.create_fresh_state(
            task=task,
            mode=mode,
            constraints=constraints,
            requested_output_length=req_length,
        )

        # Fast path: Conversational queries require zero research
        if mode == ResearchMode.CONVERSATIONAL:
            state.research_required = False
            state.status = ResearchStatus.NO_RESEARCH_REQUIRED
            state.status_reason = "Conversational query does not require web research."
            state.final_report = ""

            metrics = self._build_metrics(state, start_time, 0.0, 0.0, 0.0, 0.0, 0.0)
            state.metrics = metrics
            self._print_performance_metrics(metrics)

            return ResearchResult(
                task=task,
                mode=mode.value,
                status=state.status.value,
                report="",
                sources=[],
                findings=[],
                claims=[],
                metrics=metrics,
                requested_output_length=req_length,
                actual_output_length=0,
                state=state.to_dict(),
            )

        # 2. Planning
        t_plan_start = time.time()
        self.events.emit(LifecycleEvent.RESEARCH_PLANNING, {
            "mode": mode.value,
            "subject": task,
        })
        plan = self.planner.create_plan(task, complexity=mode)
        state.plan = plan
        state.subject = plan.subject
        t_planner = time.time() - t_plan_start

        # 3. Execution
        t_exec_start = time.time()
        try:
            state = self.executor.execute_research(state)
        except Exception as exc:
            # Keep any evidence accumulated before the failing operation.
            logger.exception("Research execution failed; preserving collected evidence")
            state.status = ResearchStatus.PARTIAL_RESULT if (state.findings or state.sources) else ResearchStatus.FAILED
            state.status_reason = f"Research execution failed: {exc}"
        t_exec = time.time() - t_exec_start

        # Timing breakdown estimates
        t_search = sum(self.search_tool.call_durations) if hasattr(self.search_tool, "call_durations") else 0.0
        t_analysis = 0.0
        t_eval = 0.0
        if self.llm and hasattr(self.llm, "timing_metrics"):
            for m in self.llm.timing_metrics:
                op = m.get("operation", "")
                if "ANALYSIS" in op:
                    t_analysis += m.get("latency_sec", 0.0)
                elif "EVALUATION" in op:
                    t_eval += m.get("latency_sec", 0.0)

        # 4. Report Synthesis
        t_synth_start = time.time()
        self.events.emit(LifecycleEvent.REPORT_GENERATION, {
            "findings_count": len(state.findings),
            "sources_count": len(state.sources),
        })

        try:
            if not state.findings and not state.sources:
                state.status = ResearchStatus.FAILED
                state.status_reason = "Search returned no usable evidence; synthesis was skipped."
                report = "I couldn’t find reliable sources for this request, so I can’t provide a research answer."
            else:
                report = self.synthesizer.synthesize(
                    state=state,
                    plan=state.plan,
                    requested_words=req_length,
                )
        except Exception as exc:
            logger.exception("Research synthesis failed; building a source-backed partial report")
            state.status_reason = f"Report synthesis failed: {exc}"
            report = self._partial_report(state, str(exc))
            state.status = (
                ResearchStatus.PARTIAL_RESULT
                if state.findings or state.sources
                else ResearchStatus.FAILED
            )
        state.final_report = report
        state.actual_output_length = len(report.split()) if report else 0
        state.actual_characters = len(report) if report else 0
        if state.constraints.max_characters is not None and state.actual_characters >= state.constraints.max_characters:
            state.is_truncated = True
        t_synthesis = time.time() - t_synth_start

        # 5. Metrics & Final Result
        metrics = self._build_metrics(
            state, start_time, t_planner, t_search, t_analysis, t_eval, t_synthesis
        )
        state.metrics = metrics
        self._print_performance_metrics(metrics)

        self.events.emit(LifecycleEvent.TASK_COMPLETED, {"metrics": metrics})
        self.events.emit(LifecycleEvent.REPORT_SENT, {})

        return ResearchResult(
            task=task,
            mode=mode.value,
            status=state.status.value,
            report=report,
            sources=[s.to_dict() for s in state.sources.values()],
            findings=list(state.findings),
            claims=[c.to_dict() for c in state.claims],
            metrics=metrics,
            requested_output_length=req_length,
            requested_characters=state.requested_characters,
            actual_output_length=state.actual_output_length,
            actual_characters=state.actual_characters,
            is_truncated=state.is_truncated,
            state=state.to_dict(),
        )

    def _partial_report(self, state: ResearchState, error: str) -> str:
        """Return collected evidence and citations if final synthesis times out/fails."""
        if not state.findings and not state.sources:
            return f"Research could not produce a report: {error}"
        lines = [
            "## Partial research results",
            "Synthesis did not complete. The evidence gathered so far is preserved below.",
            "",
        ]
        if state.findings:
            lines.append("### Findings")
            lines.extend(f"- {finding}" for finding in state.findings)
            lines.append("")
        if state.sources:
            lines.append("### Sources")
            for index, source in enumerate(state.sources.values(), start=1):
                title = getattr(source, "title", "Source") or "Source"
                url = getattr(source, "url", "")
                snippet = getattr(source, "snippet", "")
                lines.append(f"- [Source {index}] {title}: {snippet} {url}".strip())
        raw_report = "\n".join(lines)
        if state.constraints and state.constraints.max_characters:
            raw_report = self.synthesizer._enforce_constraints_on_text(raw_report, state.constraints)
        return raw_report

    def _build_metrics(
        self,
        state: ResearchState,
        start_time: float,
        t_planner: float,
        t_search: float,
        t_analysis: float,
        t_eval: float,
        t_synthesis: float,
    ) -> Dict[str, Any]:
        total_time = round(time.time() - start_time, 2)
        llm_metrics = self.llm.get_metrics() if self.llm else {}
        tavily_metrics = self.search_tool.get_metrics() if self.search_tool else {}
        primary_search_metrics = tavily_metrics.get("primary", tavily_metrics)
        if not isinstance(primary_search_metrics, dict):
            primary_search_metrics = {}

        req_length_str = (
            f"{state.requested_characters} chars"
            if state.requested_characters
            else (f"{state.requested_output_length} words" if state.requested_output_length else "default")
        )
        actual_length_str = (
            f"{state.actual_characters} chars"
            if state.requested_characters
            else f"{state.actual_output_length or 0} words"
        )

        return {
            "task": state.task,
            "mode": state.mode.value,
            "research_required": state.research_required,
            "requested_length": req_length_str,
            "actual_length": actual_length_str,
            "requested_characters": state.requested_characters,
            "actual_characters": state.actual_characters,
            "is_truncated": state.is_truncated,
            "model_calls_count": llm_metrics.get("total_calls", 0),
            "tavily_calls": primary_search_metrics.get("total_calls", 0),
            "search_provider_calls": (
                tavily_metrics.get("primary", {}).get("total_calls", tavily_metrics.get("total_calls", 0))
                + tavily_metrics.get("fallback", {}).get("total_calls", 0)
                if isinstance(tavily_metrics.get("primary"), dict)
                else tavily_metrics.get("total_calls", 0)
            ),
            "search_provider_attempts": tavily_metrics.get(
                "provider_attempts", tavily_metrics.get("provider_attempts", 0)
            ),
            "search_metrics": tavily_metrics,
            "sources_collected": len(state.sources),
            "research_rounds": state.current_round,
            "planner_time_sec": round(t_planner, 2),
            "search_time_sec": round(t_search, 2),
            "analysis_time_sec": round(t_analysis, 2),
            "evaluation_time_sec": round(t_eval, 2),
            "synthesis_time_sec": round(t_synthesis, 2),
            "total_execution_time": total_time,
            "status": state.status.value,
            "status_reason": state.status_reason,
            "tavily_rotations": primary_search_metrics.get("quota_rotations", 0),
            "tavily_keys_in_cooldown": primary_search_metrics.get("keys_in_cooldown", 0),
            "llm_calls_detail": llm_metrics.get("calls", []),
            "llm_timings": llm_metrics.get("operation_totals_sec", {}),
        }

    def _print_performance_metrics(self, m: Dict[str, Any]) -> None:
        logger.info("Research metrics mode=%s status=%s total=%.2fs search=%.2fs synthesis=%.2fs sources=%s llm_calls=%s",
                    m.get("mode", "unknown"), m.get("status", "UNKNOWN"),
                    m.get("total_execution_time", 0.0), m.get("search_time_sec", 0.0),
                    m.get("synthesis_time_sec", 0.0), m.get("sources_collected", 0),
                    m.get("model_calls_count", 0))


# Compatibility alias
AutonomousResearchAgent = ResearchAgent
