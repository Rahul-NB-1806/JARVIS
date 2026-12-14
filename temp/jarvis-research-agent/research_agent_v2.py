"""
Jarvis Autonomous Research Agent - DeepResearcher + Tavily Architecture.

Main orchestrator that coordinates the research workflow:
Planner (DeepResearcher) -> Executor (DeepResearcher + Tavily) -> Evaluator (DeepResearcher) -> Synthesizer (DeepResearcher)

Preserves all existing lifecycle events, metrics, and public API.
"""

import time
import json
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable

from research_models import (
    ResearchConfig,
    ResearchState,
    ResearchResult,
    ResearchStatus,
    LifecycleEvent,
    OutputConstraints,
    extract_output_constraints,
)
from ollama_llm import OllamaResearchLLM
from research_planner import ResearchPlanner
from research_executor import ResearchExecutor
from research_evaluator import ResearchEvaluator
from report_synthesizer import ReportSynthesizer
from tavily_search import TavilySearchTool, TavilySearchError, TavilyTimeoutError


class EventEmitter:
    """Dispatches lifecycle events to registered listeners."""

    def __init__(self):
        self._listeners: List[Callable[[LifecycleEvent, Dict[str, Any]], None]] = []

    def add_listener(self, callback: Callable[[LifecycleEvent, Dict[str, Any]], None]) -> None:
        self._listeners.append(callback)

    def emit(self, event: LifecycleEvent, data: Optional[Dict[str, Any]] = None) -> None:
        payload = data or {}
        payload.setdefault("timestamp", datetime.now().isoformat())
        for listener in self._listeners:
            try:
                listener(event, payload)
            except Exception as e:
                print(f"[EventEmitter Warning] Listener failed on {event}: {e}", file=__import__("sys").stderr)


def default_terminal_logger(event: LifecycleEvent, data: Dict[str, Any]) -> None:
    """Clean, formatted terminal logger for lifecycle events."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    tag = f"[{event.value}]"

    if event == LifecycleEvent.TASK_RECEIVED:
        print(f"\n* [{timestamp}] {tag} Task received: \"{data.get('task')}\"")
    elif event == LifecycleEvent.RESEARCH_PLANNING:
        plan = data.get("plan")
        if plan:
            constraints = plan.requested_output_format.summary() if plan.requested_output_format else ""
            task_type = plan.task_type.value if hasattr(plan.task_type, 'value') else plan.task_type
            print(f"* [{timestamp}] {tag} Planning: type={task_type}, research_required={plan.research_required}, "
                  f"subject='{plan.subject}', depth={plan.expected_depth}, rounds~{plan.estimated_rounds}"
                  f"{f', constraints=[{constraints}]' if constraints else ''}")
    elif event == LifecycleEvent.SEARCHING:
        round_num = data.get("round", 1)
        questions = data.get("questions", [])
        print(f"* [{timestamp}] {tag} (Round {round_num}) Researching {len(questions)} question(s):")
        for q in questions:
            print(f"    -> {q[:80]}")
    elif event == LifecycleEvent.ANALYZING:
        new_src = data.get("new_sources_count", 0)
        total_src = data.get("total_sources_count", 0)
        print(f"* [{timestamp}] {tag} Analyzing: +{new_src} sources (total: {total_src})")
    elif event == LifecycleEvent.VALIDATING:
        status = data.get("status", "UNKNOWN")
        reason = data.get("reason", "")
        print(f"* [{timestamp}] {tag} Evaluating: {status.value if hasattr(status, 'value') else status} - {reason[:100]}")
    elif event == LifecycleEvent.MORE_RESEARCH_REQUIRED:
        gaps = data.get("missing_information", [])
        print(f"* [{timestamp}] {tag} Gaps detected, queuing follow-up research:")
        for g in gaps[:3]:
            print(f"    - {g}")
    elif event == LifecycleEvent.REPORT_GENERATION:
        src_count = data.get("sources_count", 0)
        findings_count = data.get("findings_count", 0)
        print(f"* [{timestamp}] {tag} Synthesizing report ({findings_count} findings, {src_count} sources)...")
    elif event == LifecycleEvent.TASK_COMPLETED:
        metrics = data.get("metrics", {})
        print(f"* [{timestamp}] {tag} Completed: {metrics.get('status', 'DONE')} in "
              f"{metrics.get('total_execution_time', 0):.2f}s, "
              f"{metrics.get('model_calls_count', 0)} model calls, "
              f"{metrics.get('research_rounds', 0)} rounds")
    elif event == LifecycleEvent.REPORT_SENT:
        print(f"* [{timestamp}] {tag} Report ready for Supervisor.")
    elif event == LifecycleEvent.SEARCH_DECISION:
        queries = data.get("queries", [])
        print(f"* [{timestamp}] {tag} DeepResearcher decided on {len(queries)} search queries")
    elif event == LifecycleEvent.EVIDENCE_EVALUATION:
        print(f"* [{timestamp}] {tag} DeepResearcher evaluating evidence...")
    elif event == LifecycleEvent.RESEARCH_STOPPED:
        reason = data.get("reason", "")
        print(f"* [{timestamp}] {tag} Research stopped: {reason}")


class AutonomousResearchAgent:
    """
    Autonomous Specialized Research Agent for Jarvis AI.

    Dynamic, DeepResearcher-driven research workflow:
    1. PLAN: DeepResearcher understands task, creates ResearchPlan
    2. EXECUTE: DeepResearcher decides searches -> Tavily executes -> DeepResearcher analyzes
    3. EVALUATE: DeepResearcher assesses sufficiency, suggests follow-ups
    4. SYNTHESIZE: DeepResearcher creates final report respecting constraints

    No hardcoded topic logic. Fully dynamic.
    """

    def __init__(
        self,
        config: Optional[ResearchConfig] = None,
        event_emitter: Optional[EventEmitter] = None,
        llm: Optional[OllamaResearchLLM] = None,
        search_tool: Optional[TavilySearchTool] = None,
    ):
        self.config = config or ResearchConfig()

        # Use provided LLM or create default DeepResearcher
        self.llm = llm or OllamaResearchLLM(
            model=self.config.ollama_model,
            host=self.config.ollama_host,
        )

        # Use provided search tool or create default Tavily
        self.search_tool = search_tool or TavilySearchTool(
            api_key=self.config.tavily_api_key,
        )

        self.events = event_emitter or EventEmitter()
        self.events.add_listener(default_terminal_logger)

        # Initialize components
        self.planner = ResearchPlanner(self.llm)
        self.executor = ResearchExecutor(self.llm, self.search_tool)
        self.evaluator = ResearchEvaluator(self.llm)
        self.synthesizer = ReportSynthesizer(self.llm)

        # Link evaluator to executor for round-by-round evaluation
        self.executor.evaluator = self.evaluator

    def run(self, task: str) -> ResearchResult:
        """
        Execute complete autonomous research cycle.

        Returns ResearchResult with report, sources, metrics, and state.
        """
        total_start = time.time()
        timing_metrics: Dict[str, float] = {}

        # Initialize state
        state = ResearchState(task=task, status=ResearchStatus.PARTIAL_RESULT)
        constraints, clean_task = extract_output_constraints(task)
        state.constraints = constraints
        state.clean_task = clean_task

        # 1. Lifecycle: Task Received
        print(f"[DEBUG] Emitting TASK_RECEIVED")
        self.events.emit(LifecycleEvent.TASK_RECEIVED, {"task": task})

        try:
            # 2. Lifecycle: Research Planning
            t_plan_start = time.time()
            state.agent_status = "PLANNING"
            plan = self.planner.create_plan(task)
            state.plan = plan
            state.requires_search = plan.research_required
            state.core_subject = plan.subject
            timing_metrics["planning_time_sec"] = round(time.time() - t_plan_start, 3)

            self.events.emit(LifecycleEvent.RESEARCH_PLANNING, {
                "task": task,
                "plan": plan,
                "constraints_summary": constraints.summary(),
            })

            # 3. Handle non-search intents immediately
            if not plan.research_required:
                state.is_sufficient = True
                state.status = ResearchStatus.NOT_RESEARCHABLE
                state.status_reason = f"No research required for {plan.task_type}"
                state.agent_status = "SYNTHESIZING"

                self.events.emit(LifecycleEvent.REPORT_GENERATION, {
                    "sources_count": 0,
                    "findings_count": 0,
                })

                t_synth_start = time.time()
                report = self.synthesizer.synthesize(state, plan)
                timing_metrics["report_generation_time_sec"] = round(time.time() - t_synth_start, 3)

                return self._build_result(task, state, report, timing_metrics, total_start)

            # 4. Execute Research (with iterative evaluation)
            t_search_start = time.time()
            state = self.executor.execute_research(
                state,
                max_rounds=self.config.max_research_rounds,
            )
            timing_metrics["search_time_sec"] = round(time.time() - t_search_start, 3)

            # 5. Lifecycle: Report Generation
            state.agent_status = "SYNTHESIZING"
            self.events.emit(LifecycleEvent.REPORT_GENERATION, {
                "sources_count": len(state.sources),
                "findings_count": len(state.findings),
            })

            t_synth_start = time.time()
            report = self.synthesizer.synthesize(state, plan)
            timing_metrics["report_generation_time_sec"] = round(time.time() - t_synth_start, 3)

            return self._build_result(task, state, report, timing_metrics, total_start)

        except TavilyTimeoutError as e:
            # Tavily timeout - handle gracefully
            state.status = ResearchStatus.SEARCH_FAILURE
            state.status_reason = f"Tavily search timeout: {e}"
            state.is_sufficient = True
            state.agent_status = "SYNTHESIZING"

            self.events.emit(LifecycleEvent.TASK_COMPLETED, {
                "task": task,
                "status": ResearchStatus.SEARCH_FAILURE.value,
                "error": str(e),
            })

            fallback_report = (
                f"Research could not be completed due to search timeout.\n\n"
                f"Task: {task}\n"
                f"Error: {e}\n\n"
                f"Please try again or check your Tavily API configuration."
            )
            return self._build_result(task, state, fallback_report, timing_metrics, total_start, emit_completion_events=False)

        except TavilySearchError as e:
            # Tavily API failure - handle gracefully
            state.status = ResearchStatus.SEARCH_FAILURE
            state.status_reason = f"Tavily search failed: {e}"
            state.is_sufficient = True
            state.agent_status = "SYNTHESIZING"

            self.events.emit(LifecycleEvent.TASK_COMPLETED, {
                "task": task,
                "status": ResearchStatus.SEARCH_FAILURE.value,
                "error": str(e),
            })

            fallback_report = (
                f"Research could not be completed due to search API error.\n\n"
                f"Task: {task}\n"
                f"Error: {e}\n\n"
                f"Please check your Tavily API key and configuration."
            )
            return self._build_result(task, state, fallback_report, timing_metrics, total_start, emit_completion_events=False)

        except Exception as e:
            # Generic error handling (e.g., Ollama connection failure)
            error_str = str(e).lower()
            if "connection" in error_str or "refused" in error_str:
                state.status = ResearchStatus.SEARCH_FAILURE
                state.status_reason = f"Model connection failed: {e}"
            else:
                state.status = ResearchStatus.PARTIAL_RESULT
                state.status_reason = f"Research failed: {e}"
            state.is_sufficient = True
            state.agent_status = "SYNTHESIZING"

            self.events.emit(LifecycleEvent.TASK_COMPLETED, {
                "task": task,
                "status": state.status.value,
                "error": str(e),
            })

            fallback_report = (
                f"Research could not be completed due to an error.\n\n"
                f"Task: {task}\n"
                f"Error: {e}\n\n"
                f"Please check your Ollama and Tavily configurations."
            )
            return self._build_result(task, state, fallback_report, timing_metrics, total_start, emit_completion_events=False)

    def _build_result(
        self,
        task: str,
        state: ResearchState,
        report: str,
        timing_metrics: Dict[str, float],
        total_start: float,
        emit_completion_events: bool = True,
    ) -> ResearchResult:
        """Build final ResearchResult."""
        total_elapsed = round(time.time() - total_start, 3)
        timing_metrics["total_execution_time"] = total_elapsed

        # Count model calls from state
        total_model_calls = state.model_calls + 1  # +1 for planner

        task_type_val = state.plan.task_type if state.plan else "UNKNOWN"
        if hasattr(task_type_val, 'value'):
            task_type_val = task_type_val.value
        
        metrics = {
            "total_execution_time": total_elapsed,
            "planning_time_sec": timing_metrics.get("planning_time_sec", 0.0),
            "search_time_sec": timing_metrics.get("search_time_sec", 0.0),
            "report_generation_time_sec": timing_metrics.get("report_generation_time_sec", 0.0),
            "research_rounds": state.current_round,
            "sources_collected": len(state.sources),
            "findings_count": len(state.findings),
            "model_calls_count": total_model_calls,
            "stopped_early": state.stopped_early,
            "status": state.status.value,
            "task_type": task_type_val,
            "research_required": state.requires_search,
        }

        # Emit completion events only on successful completion
        if emit_completion_events:
            self.events.emit(LifecycleEvent.TASK_COMPLETED, metrics)
            self.events.emit(LifecycleEvent.REPORT_SENT, {"task": task, "metrics": metrics})

        state.agent_status = "COMPLETED"
        state.completed_at = datetime.now().isoformat()

        return ResearchResult(
            task=task,
            report=report,
            status=state.status.value,
            sources=[asdict(s) for s in state.sources.values()],
            metrics=metrics,
            state=state.to_dict(),
        )


def research_topic(task: str, config: Optional[ResearchConfig] = None) -> ResearchResult:
    """
    Public entry point for the Qwen Supervisor to delegate research tasks.

    The Research Agent executes the complete research workflow independently
    and returns the completed ResearchResult.

    Example:
        result = research_topic("What is RAG?")
        print(result.report)
    """
    agent = AutonomousResearchAgent(config=config)
    return agent.run(task)


# Backward compatibility exports
__all__ = [
    "AutonomousResearchAgent",
    "research_topic",
    "ResearchConfig",
    "ResearchResult",
    "LifecycleEvent",
    "ResearchStatus",
    "EventEmitter",
    "default_terminal_logger",
]


# CLI Entry Point
def main():
    import sys
    print("==================================================")
    print("       JARVIS AUTONOMOUS RESEARCH AGENT")
    print("       DeepResearcher-7B + Tavily Architecture")
    print("==================================================")

    if len(sys.argv) > 1:
        task = " ".join(sys.argv[1:])
    else:
        task = input("\nWhat should I research?\n> ").strip()

    if not task:
        print("No task provided. Exiting.")
        return

    result = research_topic(task)

    print("\n==================================================")
    print("               FINAL RESEARCH REPORT")
    print("==================================================\n")
    print(result.report)
    print("\n==================================================")
    m = result.metrics
    print(f"[Metrics] Status: {m['status']} | "
          f"Type: {m['task_type']} | "
          f"{m['research_rounds']} round(s) | "
          f"{m['sources_collected']} sources | "
          f"{m['model_calls_count']} model calls | "
          f"Time: {m['total_execution_time']:.2f}s")
    print("==================================================")


if __name__ == "__main__":
    main()