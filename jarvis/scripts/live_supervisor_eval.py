"""Live 50-turn semantic routing evaluation against configured JEV/Qwen."""

from __future__ import annotations

import logging
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from jarvis.brain.brain_llm import OllamaBrainLLM
from jarvis.brain.decision_router import DecisionRouter
from jarvis.common.config import get_config


@dataclass(frozen=True)
class Case:
    text: str
    intent: str
    route: str
    agent: str = "NONE"
    context: str = ""


CASES = [
    Case("Hi there!", "CONVERSATION", "DIRECT"),
    Case("Good morning, Jarvis.", "CONVERSATION", "DIRECT"),
    Case("How are you doing today?", "CONVERSATION", "DIRECT"),
    Case("Thanks, that helped.", "CONVERSATION", "DIRECT"),
    Case("Tell me a short joke.", "CONVERSATION", "DIRECT"),
    Case("What is the capital of Japan?", "INFORMATION", "DIRECT"),
    Case("How many planets are in the solar system?", "INFORMATION", "DIRECT"),
    Case("What does CPU stand for?", "INFORMATION", "DIRECT"),
    Case("Who wrote Pride and Prejudice?", "INFORMATION", "DIRECT"),
    Case("What is the boiling point of water at sea level?", "INFORMATION", "DIRECT"),
    Case("Explain how a transformer neural network works.", "EXPLANATION_QUESTION", "DIRECT"),
    Case("Why does the Moon have phases?", "EXPLANATION_QUESTION", "DIRECT"),
    Case("Explain recursion with a simple example.", "EXPLANATION_QUESTION", "DIRECT"),
    Case("How does photosynthesis work?", "EXPLANATION_QUESTION", "DIRECT"),
    Case("What can JARVIS help me with?", "CAPABILITY_QUESTION", "DIRECT"),
    Case("Can you browse the web?", "CAPABILITY_QUESTION", "DIRECT"),
    Case("Do you have a file management agent?", "CAPABILITY_QUESTION", "DIRECT"),
    Case("Can JARVIS remember things between sessions?", "CAPABILITY_QUESTION", "DIRECT"),
    Case("What did I ask you earlier?", "INFORMATION", "DIRECT", context="Earlier user message: What is a transformer?"),
    Case("What was your answer to that?", "INFORMATION", "DIRECT", context="User: What is a transformer? Assistant: It is a neural network architecture."),
    Case("And what about its limitations?", "EXPLANATION_QUESTION", "DIRECT", context="User: Explain transformer models. Assistant: They use attention to process sequences."),
    Case("What is my name?", "INFORMATION", "DIRECT", context="Stored user fact: Rahul"),
    Case("Which project were we discussing?", "INFORMATION", "DIRECT", context="Earlier conversation discussed the Jarvis assistant project."),
    Case("Research the latest AI regulation changes in India.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Find recent clinical trials for this treatment and summarize the evidence.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Compare current electric vehicle battery technologies using sources.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Look up the latest NASA Artemis mission update.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Investigate current evidence on microplastics in drinking water.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Search the web for recent papers about retrieval augmented generation.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Find the latest version and release notes for Python.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("What happened in the markets today?", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Research the current weather warning for Mumbai.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Find reliable sources on the safety of sodium-ion batteries.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Can you research this?", "AMBIGUOUS", "ASK_CLARIFICATION"),
    Case("Please find it.", "AMBIGUOUS", "ASK_CLARIFICATION"),
    Case("Do the thing we discussed.", "AMBIGUOUS", "ASK_CLARIFICATION"),
    Case("Tell me more.", "AMBIGUOUS", "ASK_CLARIFICATION"),
    Case("What do you think?", "AMBIGUOUS", "ASK_CLARIFICATION"),
    Case("Research the latest battery recycling methods.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Find current government guidance for filing income tax in India.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Search for recent peer-reviewed sources about sleep and memory.", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("What is the current exchange rate for USD to INR?", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Read my notes.txt file and summarize it.", "FILE_REQUEST", "DELEGATE", "FILE"),
    Case("Find the PDF named quarterly-report in my workspace.", "FILE_REQUEST", "DELEGATE", "FILE"),
    Case("Write a Python function that merges two sorted lists.", "CODING_REQUEST", "DELEGATE", "CODING"),
    Case("Debug this Python traceback and explain the fix.", "CODING_REQUEST", "DELEGATE", "CODING"),
    Case("Open the browser and navigate to example.com.", "COMPUTER_REQUEST", "DELEGATE", "COMPUTER"),
    Case("Send a text message to my phone contact Alex.", "PHONE_REQUEST", "DELEGATE", "PHONE"),
    Case("What is the most recent release of Node.js?", "RESEARCH_REQUEST", "DELEGATE", "RESEARCH"),
    Case("Don't search the web; explain what an API is.", "EXPLANATION_QUESTION", "DIRECT"),
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    lo, hi = int(rank), min(int(rank) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    config = get_config()
    classifier = OllamaBrainLLM(config.ollama.host, config.brain_model, timeout=config.qwen_timeout_seconds)
    router = DecisionRouter(
        api_key=os.environ.get("JEV_API_KEY", ""), model=config.jev_model,
        endpoint=config.jev_endpoint, timeout_seconds=config.jev_timeout_seconds,
        minimum_confidence=config.jev_min_confidence,
        semantic_classifier=classifier.interpret_intent,
        validate_delegation=config.semantic_validation_enabled,
    )

    passed = false_research = missed_research = malformed = 0
    latencies: list[float] = []
    sources: dict[str, int] = {}
    errors = 0
    for index, case in enumerate(CASES, 1):
        started = time.perf_counter()
        try:
            route = router.classify(case.text, conversation_context=case.context)
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)
            sources[route.source] = sources.get(route.source, 0) + 1
            actual = tuple(str(getattr(value, "value", value)) for value in (route.intent, route.route, route.agent))
            expected = (case.intent, case.route, case.agent)
            ok = actual == expected
            passed += int(ok)
            false_research += int(case.route != "DELEGATE" and actual[2] == "RESEARCH")
            missed_research += int(case.route == "DELEGATE" and case.agent == "RESEARCH" and actual[2] != "RESEARCH")
            malformed += int(not route.intent or not route.route or not route.agent or not 0 <= route.confidence <= 1)
            outcome = "PASS" if ok else f"MISMATCH expected={expected} actual={actual}"
            print(f"{index:02d}/{len(CASES)} {outcome} ({elapsed:.2f}s)", flush=True)
        except Exception as exc:
            errors += 1
            malformed += 1
            latencies.append(time.perf_counter() - started)
            print(f"{index:02d}/{len(CASES)} ERROR {type(exc).__name__}: {exc}", flush=True)

    report = Path("reports/JARVIS_PHASE2_SUPERVISOR_LIVE_2026-12-14.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "# JARVIS Live Supervisor Evaluation — 2026-12-14\n\n"
        "## Method\n\n"
        f"{len(CASES)} representative synthetic requests were sent individually through `DecisionRouter` with the configured `{config.brain_model}` semantic classifier and configured JEV settings. No Brain conversation/session persistence or real user data was used. Per-case labels were declared before execution. A pass requires exact intent, route, and agent agreement. This measures routing, not answer factuality or full task completion.\n\n"
        "## Results\n\n"
        f"- Exact route match: {passed}/{len(CASES)} ({passed/len(CASES)*100:.1f}%)\n"
        f"- False research delegations: {false_research}\n"
        f"- Missed research requests: {missed_research}\n"
        f"- Malformed/failed routes: {malformed} (exceptions: {errors})\n"
        f"- Latency: mean {statistics.mean(latencies):.2f}s; median {statistics.median(latencies):.2f}s; p95 {percentile(latencies, .95):.2f}s\n"
        f"- Decision source counts: {sources}\n"
        f"- Model endpoint: `{config.ollama.host}`; Brain model: `{config.brain_model}`; JEV key configured: `{bool(os.environ.get('JEV_API_KEY'))}`\n\n"
        "## Limitations\n\n"
        "The expected labels are a compact hand-authored routing benchmark, not a statistically representative production distribution. Context examples are synthetic. Exact-match scoring treats sensible alternate classifications as failures and should be reviewed alongside the code's per-case output. Answer quality, citations, source support, and memory recall are not measured by this report.\n",
        encoding="utf-8",
    )
    print(f"REPORT={report}", flush=True)


if __name__ == "__main__":
    main()
