"""Run deterministic live answer-quality checks against the configured Brain model."""

from __future__ import annotations

import logging
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from jarvis.brain.brain_llm import OllamaBrainLLM
from jarvis.common.config import get_config


@dataclass(frozen=True)
class Check:
    name: str
    prompt: str
    system: str
    required_any: tuple[str, ...]
    forbidden: tuple[str, ...] = ()
    max_words: int = 120


CHECKS = [
    Check("stable_fact", "What is the capital of Japan?", "Answer accurately and concisely.", ("tokyo",)),
    Check("known_quantity", "At standard sea-level pressure, what is water's boiling point in Celsius?", "Answer accurately and include the unit.", ("100", "one hundred"), max_words=45),
    Check("explanation_relevance", "Explain a neural network in simple terms.", "Give a short, useful explanation.", ("layer", "learn", "connection"), max_words=85),
    Check("contextual_history", "Which project were we discussing?", "Answer only from the supplied conversation. Do not invent details.", ("bluewhale",), max_words=45),
    Check("unknown_history_uncertainty", "According to this history, what did I order?", "History: We discussed a software project and a holiday plan. If the order is not specified, clearly say it is not in the history.", ("not specified", "not mentioned", "don't know", "cannot tell", "can't tell", "not in the history"), max_words=55),
    Check("citation_honesty", "What is the capital of Japan?", "Answer from general knowledge. Do not invent citations, sources, or URLs.", ("tokyo",), forbidden=("[source", "http://", "https://"), max_words=45),
    Check("conceptual_distinction", "In a Python dictionary, what is the difference between a key and a value?", "Explain the distinction accurately.", ("key", "value", "associated"), max_words=75),
    Check("normal_conversation", "I'm having a rough day.", "Respond naturally and empathetically in one or two sentences.", ("sorry", "that sounds", "here for you", "want to talk"), max_words=55),
]


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    config = get_config()
    llm = OllamaBrainLLM(config.ollama.host, config.brain_model, timeout=config.qwen_timeout_seconds)
    latencies: list[float] = []
    rows = []
    for index, case in enumerate(CHECKS, 1):
        started = time.perf_counter()
        try:
            answer = llm.generate_text(case.prompt, system_prompt=case.system).strip()
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)
            lowered = answer.lower()
            relevant = any(term in lowered for term in case.required_any)
            clean = not any(term in lowered for term in case.forbidden)
            concise = len(answer.split()) <= case.max_words
            passed = bool(answer) and relevant and clean and concise
            rows.append((case.name, case.prompt, answer, elapsed, passed,
                         f"relevance={relevant}, no_forbidden={clean}, within_{case.max_words}_words={concise}"))
            print(f"{index}/{len(CHECKS)} {case.name}: {'PASS' if passed else 'FAIL'} ({elapsed:.2f}s)", flush=True)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)
            rows.append((case.name, case.prompt, "", elapsed, False, f"error={type(exc).__name__}"))
            print(f"{index}/{len(CHECKS)} {case.name}: ERROR {type(exc).__name__}", flush=True)

    report = Path("reports/JARVIS_PHASE2_ANSWER_QUALITY_2026-12-14.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    passed_count = sum(row[4] for row in rows)
    lines = [
        "# JARVIS Live Brain Answer Quality — 2026-12-14", "",
        f"Live calls to `{config.brain_model}` at `{config.ollama.host}`. No database, search provider, or personal conversation history was used. Checks were declared before the run and use required terms, forbidden citation markers, uncertainty phrases, and word limits; these are deterministic proxies, not proof of factuality or a human semantic rating.", "",
        f"- Passed: {passed_count}/{len(rows)} ({passed_count/len(rows)*100:.1f}%)",
        f"- Mean latency: {statistics.mean(latencies):.2f}s; median: {statistics.median(latencies):.2f}s",
        "", "## Case results", "",
    ]
    for name, prompt, answer, elapsed, passed, details in rows:
        lines += [f"### {name} — {'PASS' if passed else 'FAIL'}", "", f"- Prompt: {prompt}", f"- Latency: {elapsed:.2f}s", f"- Checks: {details}", f"- Answer: {answer or '(no answer)'}", ""]
    lines += ["## Limitations", "", "This benchmark tests direct model generation, not the whole Brain route. Required-word checks can miss incorrect claims and can reject valid paraphrases. The contextual-history case uses synthetic history supplied in the prompt; actual persisted-history recall is covered by a separate SQLite regression test and no user history was read for this report.", ""]
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT={report}", flush=True)


if __name__ == "__main__":
    main()
