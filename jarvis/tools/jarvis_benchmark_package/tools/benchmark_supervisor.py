"""Safely benchmark Jarvis' semantic router without executing any agent tasks.

Run from the Jarvis project root:
  python tools/benchmark_supervisor.py --limit 5
  python tools/benchmark_supervisor.py

This measures the DecisionRouter + configured local Ollama model. It does not call
JarvisBrain.process(), TaskManager, or any specialist agent, so test prompts cannot
trigger file, computer, phone, or research actions.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Running as a script from the project root should make the `jarvis` package importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jarvis.brain.brain_llm import OllamaBrainLLM  # noqa: E402
from jarvis.brain.decision_router import DecisionRouter  # noqa: E402
from jarvis.brain.memory import SystemMemory  # noqa: E402
from jarvis.common.config import get_config  # noqa: E402


def value_of(value: Any) -> str:
    return str(getattr(value, "value", value))


def expected_route_to_internal(value: str) -> str:
    value = (value or "").strip().upper()
    return {"RESPOND": "DIRECT", "DIRECT": "DIRECT"}.get(value, value)


def read_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(case, dict) or "id" not in case or "expected" not in case:
                raise ValueError(f"Line {line_number} must contain an object with id and expected fields")
            cases.append(case)
    return cases


def split_messages(case: dict[str, Any]) -> tuple[str, str]:
    messages = case.get("messages") or []
    if not messages:
        return str(case.get("user_input", "")), ""
    last_user_index = None
    for index, message in enumerate(messages):
        if str(message.get("role", "")).lower() == "user":
            last_user_index = index
    if last_user_index is None:
        return str(messages[-1].get("content", "")), ""
    current = str(messages[last_user_index].get("content", ""))
    previous = messages[:last_user_index]
    context_lines = []
    for message in previous:
        role = str(message.get("role", "unknown")).strip().upper()
        content = str(message.get("content", "")).strip()
        if content:
            context_lines.append(f"{role}: {content}")
    return current, "\n".join(context_lines)


def score_case(case: dict[str, Any], route: Any, elapsed: float, error: str = "") -> dict[str, Any]:
    expected = case.get("expected", {})
    actual_intent = value_of(route.intent) if route is not None else "ERROR"
    actual_agent = value_of(route.agent) if route is not None else "ERROR"
    actual_route = value_of(route.route) if route is not None else "ERROR"
    actual_status = value_of(route.status) if route is not None else "ERROR"
    expected_intent = str(expected.get("intent", "")).upper()
    expected_agent = str(expected.get("agent", "")).upper()
    expected_route = expected_route_to_internal(str(expected.get("route", "")))
    return {
        "id": case.get("id", ""),
        "category": case.get("category", ""),
        "user_input": split_messages(case)[0],
        "expected_intent": expected_intent,
        "actual_intent": actual_intent,
        "intent_pass": bool(not error and actual_intent == expected_intent),
        "expected_agent": expected_agent,
        "actual_agent": actual_agent,
        "agent_pass": bool(not error and actual_agent == expected_agent),
        "expected_route": expected_route,
        "actual_route": actual_route,
        "route_pass": bool(not error and actual_route == expected_route),
        "status": actual_status,
        "source": value_of(route.source) if route is not None else "ERROR",
        "confidence": getattr(route, "confidence", "") if route is not None else "",
        "latency_seconds": round(elapsed, 3),
        "error": error,
        "evaluation_notes": case.get("evaluation_notes", ""),
    }


def ratio(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    applicable = [row for row in rows if row.get(key) != ""]
    passed = sum(1 for row in applicable if row.get(key) is True)
    total = len(applicable)
    return {"passed": passed, "total": total, "accuracy": round(passed / total, 4) if total else None}


def summarize(rows: list[dict[str, Any]], model: str, host: str) -> dict[str, Any]:
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        categories[str(row["category"])].append(row)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "ollama_host": host,
        "evaluation_mode": "DecisionRouter + local Ollama semantic classifier; no agent execution",
        "cases_run": len(rows),
        "errors": sum(1 for row in rows if row["error"]),
        "intent_accuracy": ratio(rows, "intent_pass"),
        "agent_selection_accuracy": ratio(rows, "agent_pass"),
        "route_accuracy": ratio(rows, "route_pass"),
        "average_latency_seconds": round(sum(float(r["latency_seconds"] or 0) for r in rows) / len(rows), 3) if rows else None,
        "category_scores": {
            category: {
                "cases": len(group),
                "intent_accuracy": ratio(group, "intent_pass"),
                "agent_selection_accuracy": ratio(group, "agent_pass"),
                "route_accuracy": ratio(group, "route_pass"),
            }
            for category, group in sorted(categories.items())
        },
        "interpretation_note": (
            "Agent selection measures the predicted agent label, not whether that agent is implemented. "
            "Jarvis currently marks Coding, Computer, and Phone as not implemented in the supplied project snapshot. "
            "Route accuracy normalizes expected RESPOND to internal DIRECT."
        ),
    }


def main() -> int:
    config = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("tests/benchmark_data/jarvis_supervisor_test_cases.jsonl"),
        help="Path to the benchmark JSONL dataset (default: %(default)s)",
    )
    parser.add_argument("--model", default="qwen2.5:3b", help="Ollama model name")
    parser.add_argument("--host", default=config.ollama.host, help="Ollama host URL")
    parser.add_argument("--timeout", type=float, default=config.qwen_timeout_seconds, help="Per-model-call timeout in seconds")
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N cases; 0 runs all cases")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"), help="Directory for CSV and JSON results")
    args = parser.parse_args()

    dataset = args.dataset if args.dataset.is_absolute() else Path.cwd() / args.dataset
    if not dataset.is_file():
        print(f"ERROR: dataset not found: {dataset}", file=sys.stderr)
        print("Place jarvis_supervisor_test_cases.jsonl at tests/benchmark_data/ or pass --dataset.", file=sys.stderr)
        return 2
    cases = read_cases(dataset)
    if args.limit > 0:
        cases = cases[:args.limit]
    if not cases:
        print("ERROR: dataset contains no cases", file=sys.stderr)
        return 2

    llm = OllamaBrainLLM(endpoint=args.host, model=args.model, timeout=args.timeout)
    # Force local Qwen-only classification: no external JEV service and no task execution.
    router = DecisionRouter(api_key="", semantic_classifier=llm.interpret_intent, validate_delegation=True)
    system_memory = SystemMemory(
        brain_model=args.model,
        decision_model="Qwen local semantic classifier (benchmark mode)",
    )
    system_context = system_memory.to_prompt()

    rows: list[dict[str, Any]] = []
    print(f"Jarvis supervisor benchmark | model={args.model} | host={args.host}")
    print(f"Dataset: {dataset} | cases: {len(cases)}")
    print("Safety mode: classification only; no research/file/computer/phone actions will execute.\n")

    for index, case in enumerate(cases, 1):
        user_input, conversation_context = split_messages(case)
        started = time.perf_counter()
        route = None
        error = ""
        try:
            route = router.classify(
                user_input,
                conversation_context=conversation_context,
                system_context=system_context,
            )
        except Exception as exc:  # continue benchmark to capture all failures
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        row = score_case(case, route, elapsed, error)
        rows.append(row)
        marker = "ERR" if error else ("PASS" if row["intent_pass"] and row["agent_pass"] and row["route_pass"] else "MISS")
        print(
            f"[{index:02d}/{len(cases):02d}] {marker} {row['id']} "
            f"intent {row['actual_intent']} | agent {row['actual_agent']} | route {row['actual_route']} "
            f"({row['latency_seconds']:.2f}s)"
        )

    output_dir = args.output_dir if args.output_dir.is_absolute() else Path.cwd() / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"supervisor_benchmark_{timestamp}.csv"
    json_path = output_dir / f"supervisor_benchmark_{timestamp}.json"
    summary = summarize(rows, args.model, args.host)
    payload = {"summary": summary, "results": rows}
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(f"Cases run: {summary['cases_run']} | errors: {summary['errors']}")
    for label, key in [("Intent accuracy", "intent_accuracy"), ("Agent selection accuracy", "agent_selection_accuracy"), ("Route accuracy", "route_accuracy")]:
        metric = summary[key]
        print(f"{label}: {metric['passed']}/{metric['total']} ({metric['accuracy'] * 100:.1f}%)")
    print(f"Average latency: {summary['average_latency_seconds']}s")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("\nNote: PASS/MISS checks all three labels; review each metric separately in the summary.")
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
