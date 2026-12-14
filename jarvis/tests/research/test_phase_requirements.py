"""
Comprehensive Test Suite for JARVIS Research Agent (Phases 1-20).

Tests:
1. "hi" -> CONVERSATIONAL (no research, 0 calls)
2. "hello what are you doing" -> CONVERSATIONAL (no research, 0 calls)
3. "thanks" -> CONVERSATIONAL (no research, 0 calls)
4. "What is AWS?" -> SIMPLE_FACTUAL (1 search, <=2 LLM calls, 1 round)
5. "What is an AI agent?" -> SIMPLE_FACTUAL
6. "Explain AI agents in detail." -> NORMAL_RESEARCH (<=2 rounds)
7. "Explain AI agents in 10000 words." -> DEEP_RESEARCH, requested_output_length = 10000
8. Comprehensive multi-topic research request -> DEEP_RESEARCH
9. Tavily exhausted key -> cooldown + immediate rotation
10. Duplicate sources -> URL and Title deduplication
11. Malformed LLM JSON -> max 1 retry with safe parsing/fallback
12. State isolation: Task A ("What is Qwen?") then Task B ("hello what are you doing") -> zero contamination
13. Multiple sequential unrelated tasks -> independent fresh state
14. Deep research gap detection -> adaptive follow-up
15. Brain integration contract -> research() returns ResearchResult with all fields
"""

import sys
import time
from unittest.mock import MagicMock, patch
from jarvis.agents.research.models import (
    ResearchMode,
    ResearchComplexity,
    ResearchStatus,
    ResearchConfig,
    ResearchState,
    ResearchPlanModel,
    SearchQueriesModel,
    FindingsModel,
    EvaluationSimpleModel,
    Source,
    Claim,
    classify_mode,
    classify_complexity,
    is_conversational,
    extract_requested_output_words,
    normalize_url,
    normalize_title,
)
from jarvis.agents.research.agent import AutonomousResearchAgent
AutonomousAutonomousResearchAgent = AutonomousResearchAgent
from jarvis.agents.research.search.tavily import TavilySearchResult, TavilySearchError, TavilySearchTool

PASS = 0
FAIL = 0
RESULTS = []


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        RESULTS.append(f"  PASS: {name}")
        print(f"  PASS: {name}", flush=True)
    else:
        FAIL += 1
        RESULTS.append(f"  FAIL: {name} -- {detail}")
        print(f"  FAIL: {name} -- {detail}", flush=True)


# ============================================================
# Tests 1-3: Conversational Requests
# ============================================================
def test_conversational_requests():
    print("\n--- Tests 1-3: Conversational Requests ---", flush=True)

    mock_llm = MagicMock()
    mock_search = MagicMock()
    mock_search.get_metrics.return_value = {"total_calls": 0, "quota_rotations": 0, "keys_in_cooldown": 0}
    mock_llm.get_metrics.return_value = {"total_calls": 0, "operation_totals_sec": {}, "calls": []}

    config = ResearchConfig(tavily_api_key="test-key")
    agent = AutonomousAutonomousResearchAgent(config=config, llm=mock_llm, search_tool=mock_search, event_emitter=None)

    # Test 1: "hi"
    res1 = agent.research("hi")
    check("Test 1a: 'hi' mode is CONVERSATIONAL", res1.mode == "CONVERSATIONAL", f"got {res1.mode}")
    check("Test 1b: 'hi' status is NO_RESEARCH_REQUIRED", res1.status == "NO_RESEARCH_REQUIRED", f"got {res1.status}")
    check("Test 1c: 'hi' research_required is False", res1.metrics["research_required"] is False)
    check("Test 1d: 'hi' Tavily calls == 0", mock_search.search.call_count == 0)
    check("Test 1e: 'hi' LLM calls == 0", mock_llm.generate_text.call_count == 0 and mock_llm.generate_structured.call_count == 0)

    # Test 2: "hello what are you doing"
    res2 = agent.research("hello what are you doing")
    check("Test 2a: 'hello what are you doing' mode is CONVERSATIONAL", res2.mode == "CONVERSATIONAL", f"got {res2.mode}")
    check("Test 2b: 'hello what are you doing' status is NO_RESEARCH_REQUIRED", res2.status == "NO_RESEARCH_REQUIRED", f"got {res2.status}")
    check("Test 2c: 'hello what are you doing' research_required is False", res2.metrics["research_required"] is False)

    # Test 3: "thanks"
    res3 = agent.research("thanks")
    check("Test 3a: 'thanks' mode is CONVERSATIONAL", res3.mode == "CONVERSATIONAL", f"got {res3.mode}")
    check("Test 3b: 'thanks' status is NO_RESEARCH_REQUIRED", res3.status == "NO_RESEARCH_REQUIRED", f"got {res3.status}")

    # Additional conversational variants
    for q in ["what are you doing?", "how are you?", "good morning", "thank you", "bye", "hi there"]:
        mode = classify_mode(q)
        check(f"Conversational variant: '{q}'", mode == ResearchMode.CONVERSATIONAL, f"got {mode}")


# ============================================================
# Tests 4-5: Simple Factual Requests
# ============================================================
def test_simple_factual_requests():
    print("\n--- Tests 4-5: Simple Factual Requests ---", flush=True)

    # Test 4: "What is AWS?"
    mode4 = classify_mode("What is AWS?")
    check("Test 4a: 'What is AWS?' mode is SIMPLE_FACTUAL", mode4 == ResearchMode.SIMPLE_FACTUAL, f"got {mode4}")

    # Test 5: "What is an AI agent?"
    mode5 = classify_mode("What is an AI agent?")
    check("Test 5a: 'What is an AI agent?' mode is SIMPLE_FACTUAL", mode5 == ResearchMode.SIMPLE_FACTUAL, f"got {mode5}")

    # Test 5b: "Who created Linux?"
    mode5b = classify_mode("Who created Linux?")
    check("Test 5b: 'Who created Linux?' mode is SIMPLE_FACTUAL", mode5b == ResearchMode.SIMPLE_FACTUAL, f"got {mode5b}")

    # Test execution flow with mock
    mock_llm = MagicMock()
    mock_llm.get_metrics.return_value = {"total_calls": 1, "operation_totals_sec": {"SYNTHESIS": 0.5}, "calls": []}
    mock_llm.generate_text.return_value = "Amazon Web Services (AWS) is a comprehensive cloud platform [Source 1]."

    mock_search = MagicMock()
    mock_search.get_metrics.return_value = {"total_calls": 1, "quota_rotations": 0, "keys_in_cooldown": 0}
    mock_search.search.return_value = MagicMock(
        results=[
            TavilySearchResult(title="Amazon Web Services", url="https://aws.amazon.com", content="AWS Cloud computing services", score=0.95),
            TavilySearchResult(title="What is AWS?", url="https://aws.amazon.com/what-is-aws", content="Overview of AWS cloud platform", score=0.90),
        ]
    )

    config = ResearchConfig(tavily_api_key="test-key")
    agent = AutonomousAutonomousResearchAgent(config=config, llm=mock_llm, search_tool=mock_search, event_emitter=None)

    result = agent.research("What is AWS?")
    check("Test 4b: Simple factual execution status is SUFFICIENT", result.status == "SUFFICIENT", f"got {result.status}")
    check("Test 4c: Simple factual rounds == 1", result.metrics["research_rounds"] == 1, f"got {result.metrics['research_rounds']}")
    check("Test 4d: Simple factual Tavily search called once", mock_search.search.call_count == 1, f"got {mock_search.search.call_count}")
    check("Test 4e: Planner LLM not called (Python planner used)", mock_llm.generate_structured.call_count == 0)
    check("Test 4f: Exactly 1 synthesis LLM call", mock_llm.generate_text.call_count == 1)
    check("Test 4g: Sources extracted correctly", len(result.sources) == 2, f"got {len(result.sources)}")


# ============================================================
# Tests 6: Normal Research
# ============================================================
def test_normal_research():
    print("\n--- Test 6: Normal Research ---", flush=True)

    mode6 = classify_mode("Explain AI agents in detail.")
    check("Test 6a: 'Explain AI agents in detail.' mode is NORMAL_RESEARCH", mode6 == ResearchMode.NORMAL_RESEARCH, f"got {mode6}")

    mode6b = classify_mode("How does RAG work?")
    check("Test 6b: 'How does RAG work?' mode is NORMAL_RESEARCH", mode6b == ResearchMode.NORMAL_RESEARCH, f"got {mode6b}")

    mode6c = classify_mode("Explain the architecture of coding agents.")
    check("Test 6c: 'Explain the architecture of coding agents.' mode is NORMAL_RESEARCH", mode6c == ResearchMode.NORMAL_RESEARCH, f"got {mode6c}")


# ============================================================
# Tests 7-8: Deep Research & Explicit Requested Length
# ============================================================
def test_deep_research_and_length():
    print("\n--- Tests 7-8: Deep Research & Output Length ---", flush=True)

    # Test 7: "Explain AI agents in 10000 words."
    task7 = "Explain AI agents in 10000 words."
    words7 = extract_requested_output_words(task7)
    mode7 = classify_mode(task7)
    check("Test 7a: Requested length 10000 extracted", words7 == 10000, f"got {words7}")
    check("Test 7b: 'Explain AI agents in 10000 words.' upgraded to DEEP_RESEARCH", mode7 == ResearchMode.DEEP_RESEARCH, f"got {mode7}")

    # Test 8: Comprehensive multi-topic research request
    task8a = "Do a comprehensive analysis of autonomous coding agents."
    mode8a = classify_mode(task8a)
    check("Test 8a: 'comprehensive analysis...' mode is DEEP_RESEARCH", mode8a == ResearchMode.DEEP_RESEARCH, f"got {mode8a}")

    task8b = "Deep research AI agent architectures."
    mode8b = classify_mode(task8b)
    check("Test 8b: 'Deep research...' mode is DEEP_RESEARCH", mode8b == ResearchMode.DEEP_RESEARCH, f"got {mode8b}")

    task8c = "Compare coding agents, models, tools, benchmarks, limitations and security risks."
    mode8c = classify_mode(task8c)
    check("Test 8c: Multi-topic comparison mode is DEEP_RESEARCH", mode8c == ResearchMode.DEEP_RESEARCH, f"got {mode8c}")


# ============================================================
# Test 9: Tavily Exhausted Key Cooldown + Rotation
# ============================================================
def test_tavily_key_exhaustion():
    print("\n--- Test 9: Tavily Quota Exhaustion & Cooldown ---", flush=True)
    tool = TavilySearchTool.__new__(TavilySearchTool)
    tool.api_keys = ["key_A", "key_B", "key_C"]
    tool.current_key_index = 0
    tool.max_results = 5
    tool.search_depth = "basic"
    tool.include_answer = False
    tool.include_images = False
    tool.include_follow_up = False
    tool.timeout = 15
    tool._client = None
    tool.call_count = 0
    tool.quota_rotations = 0
    tool.timing_metrics = []
    tool.key_cooldown_until = {}
    tool.quota_cooldown_sec = 600.0

    # Key A gets quota error -> put in cooldown -> rotate to Key B
    tool._mark_key_quota_exhausted(0)
    check("Test 9a: Key A marked in cooldown", tool._is_key_available(0) is False)
    check("Test 9b: Key B available", tool._is_key_available(1) is True)

    rotated = tool._rotate_key()
    check("Test 9c: Rotate moves to Key B (index 1)", rotated is True and tool.current_key_index == 1)

    # Next search must never attempt Key A during cooldown
    call_log = []
    def mock_search_fn(**kwargs):
        call_log.append(tool.current_key_index)
        return {"results": [{"title": "Doc", "url": "https://example.com", "content": "Content", "score": 0.9}]}

    mock_client = MagicMock()
    mock_client.search.side_effect = mock_search_fn

    with patch.object(tool, "_get_client", return_value=mock_client):
        tool.current_key_index = 0  # reset pointer, should skip to 1
        tool._client = None
        resp = tool.search("query")
        check("Test 9d: Search skips cooling key 0 and calls key 1", call_log == [1], f"calls={call_log}")
        check("Test 9e: Results returned successfully", len(resp.results) == 1)


# ============================================================
# Test 10: Duplicate Sources Deduplication
# ============================================================
def test_duplicate_sources_dedup():
    print("\n--- Test 10: Duplicate Sources Deduplication ---", flush=True)
    from jarvis.agents.research.executor import ResearchExecutor

    mock_llm = MagicMock()
    mock_search = MagicMock()
    executor = ResearchExecutor(mock_llm, mock_search)

    # Test URL normalizer
    u1 = normalize_url("https://www.example.com/path/?utm_source=twitter&ref=123")
    u2 = normalize_url("https://example.com/path")
    check("Test 10a: URLs normalized and tracking stripped", u1 == u2, f"{u1} vs {u2}")

    # Test Title normalizer
    t1 = normalize_title("AWS Overview: Amazon Cloud Services!")
    t2 = normalize_title("aws overview amazon cloud services")
    check("Test 10b: Titles normalized for near-duplicate check", t1 == t2, f"{t1} vs {t2}")

    # Execute research with duplicates
    plan = ResearchPlanModel(
        original_task="What is AWS?",
        task_type="FACTUAL",
        research_required=True,
        user_intent="fact",
        subject="AWS",
        search_strategy="direct",
        freshness_requirement="evergreen",
        research_questions=["What is AWS?"],
    )
    state = ResearchState(task="What is AWS?", plan=plan, mode=ResearchMode.SIMPLE_FACTUAL)

    mock_search.search.return_value = MagicMock(
        results=[
            TavilySearchResult(title="Amazon Web Services", url="https://aws.amazon.com", content="AWS Cloud", score=0.9),
            TavilySearchResult(title="Amazon Web Services", url="https://aws.amazon.com/", content="Duplicate AWS", score=0.8),
            TavilySearchResult(title="What is AWS?", url="https://aws.amazon.com/what-is-aws", content="Overview", score=0.85),
            TavilySearchResult(title="What is AWS?", url="https://aws.amazon.com/what-is-aws?ref=abc", content="Dup Overview", score=0.7),
        ]
    )

    state = executor.execute_research(state)
    check("Test 10c: Duplicates deduplicated (2 unique kept from 4)", len(state.sources) == 2, f"got {len(state.sources)}")
    source_ids = [s.id for s in state.sources.values()]
    check("Test 10d: Source IDs are sequential [1, 2]", source_ids == [1, 2], f"got {source_ids}")


# ============================================================
# Test 11: Malformed LLM JSON
# ============================================================
def test_malformed_llm_json():
    print("\n--- Test 11: Malformed LLM JSON ---", flush=True)
    from jarvis.agents.research.llm.ollama import OllamaResearchLLM
    from jarvis.agents.research.models import SearchQueriesModel

    llm = OllamaResearchLLM.__new__(OllamaResearchLLM)
    llm.model = "test"
    llm.host = "http://localhost"
    llm.default_temperature = 0.2
    llm._client = None
    llm.call_count = 0
    llm.timing_metrics = []
    llm.operation_totals = {}

    # Valid JSON
    p1 = llm._parse_structured_response('{"search_queries": ["q1", "q2"]}', SearchQueriesModel)
    check("Test 11a: Valid JSON parses", p1 is not None and len(p1.search_queries) == 2)

    # Trailing comma repaired
    p2 = llm._parse_structured_response('{"search_queries": ["q1", "q2",],}', SearchQueriesModel)
    check("Test 11b: Trailing comma repaired", p2 is not None and len(p2.search_queries) == 2)

    # Text wrapping JSON
    p3 = llm._parse_structured_response('Here are queries: {"search_queries": ["q1"]} Done.', SearchQueriesModel)
    check("Test 11c: Embedded JSON extracted", p3 is not None and len(p3.search_queries) == 1)

    # Broken JSON gracefully returns None
    p4 = llm._parse_structured_response('Broken {json only', SearchQueriesModel)
    check("Test 11d: Malformed JSON returns None (no unhandled exception)", p4 is None)


# ============================================================
# Test 12-13: State Isolation & Cross-Task Contamination
# ============================================================
def test_state_isolation():
    print("\n--- Tests 12-13: State Isolation & No Cross-Task Contamination ---", flush=True)

    mock_llm = MagicMock()
    mock_llm.get_metrics.return_value = {"total_calls": 1, "operation_totals_sec": {"SYNTHESIS": 0.5}, "calls": []}
    mock_llm.generate_text.return_value = "Qwen is a series of large language models developed by Alibaba Cloud [Source 1]."

    mock_search = MagicMock()
    mock_search.get_metrics.return_value = {"total_calls": 1, "quota_rotations": 0, "keys_in_cooldown": 0}
    mock_search.search.return_value = MagicMock(
        results=[
            TavilySearchResult(title="Qwen LLM", url="https://qwen.aliyun.com", content="Qwen is an open LLM by Alibaba", score=0.9),
        ]
    )

    config = ResearchConfig(tavily_api_key="test-key")
    agent = AutonomousAutonomousResearchAgent(config=config, llm=mock_llm, search_tool=mock_search, event_emitter=None)

    # Task A: "What is Qwen?"
    res_a = agent.research("What is Qwen?")
    check("Test 12a: Task A executed", res_a.status == "SUFFICIENT" and len(res_a.sources) == 1)
    check("Test 12b: Task A has Qwen in report", "qwen" in res_a.report.lower())

    # Task B: "hello what are you doing" (Immediately following Task A on SAME agent instance)
    res_b = agent.research("hello what are you doing")
    check("Test 12c: Task B mode is CONVERSATIONAL", res_b.mode == "CONVERSATIONAL", f"got {res_b.mode}")
    check("Test 12d: Task B status is NO_RESEARCH_REQUIRED", res_b.status == "NO_RESEARCH_REQUIRED", f"got {res_b.status}")
    check("Test 12e: Task B has ZERO sources (no Qwen sources)", len(res_b.sources) == 0, f"got {len(res_b.sources)}")
    check("Test 12f: Task B has ZERO findings (no Qwen findings)", len(res_b.findings) == 0, f"got {len(res_b.findings)}")
    check("Test 12g: Task B has NO Qwen text in report", "qwen" not in res_b.report.lower(), f"got {res_b.report}")

    # Task C: "What is Python?" (Immediately following Task B on SAME agent instance)
    mock_llm.generate_text.return_value = "Python is a high-level programming language created by Guido van Rossum [Source 1]."
    mock_search.search.return_value = MagicMock(
        results=[
            TavilySearchResult(title="Python Programming", url="https://python.org", content="Python language", score=0.9),
        ]
    )
    res_c = agent.research("What is Python?")
    check("Test 13a: Task C executed independently", res_c.status == "SUFFICIENT")
    check("Test 13b: Task C has 1 Python source (no Qwen sources)", len(res_c.sources) == 1 and "python" in res_c.sources[0]["url"].lower())
    check("Test 13c: Task C source ID started at 1 (fresh counter)", res_c.sources[0]["id"] == 1, f"got {res_c.sources[0]['id']}")
    check("Test 13d: Task C has no Qwen content", "qwen" not in res_c.report.lower())


# ============================================================
# Test 14: Deep Research Gap Detection
# ============================================================
def test_deep_research_gap_detection():
    print("\n--- Test 14: Deep Research Gap Detection ---", flush=True)
    from jarvis.agents.research.executor import ResearchExecutor
    from jarvis.agents.research.evaluator import ResearchEvaluator

    mock_llm = MagicMock()
    mock_search = MagicMock()

    evaluator = ResearchEvaluator(mock_llm)
    executor = ResearchExecutor(mock_llm, mock_search, evaluator=evaluator)

    plan = ResearchPlanModel(
        original_task="Do a comprehensive analysis of autonomous coding agents.",
        task_type="TECHNICAL_EXPLANATION",
        research_required=True,
        user_intent="comprehensive analysis",
        subject="autonomous coding agents",
        search_strategy="broad multi-angle",
        freshness_requirement="current",
        research_questions=["coding agent architectures", "coding agent benchmarks"],
    )
    state = ResearchState(task=plan.original_task, plan=plan, mode=ResearchMode.DEEP_RESEARCH)

    # Round 1: Returns partial evidence -> Evaluator returns MORE_RESEARCH_NEEDED with gap
    # Round 2: Follow-up search addresses gap -> Evaluator returns SUFFICIENT
    mock_search.search.side_effect = [
        MagicMock(results=[TavilySearchResult(title="Agent Arch", url="https://agent.ai", content="Architecture info", score=0.9)]),
        MagicMock(results=[TavilySearchResult(title="Agent Benchmarks", url="https://bench.ai", content="SWE-bench scores", score=0.9)]),
        MagicMock(results=[TavilySearchResult(title="Agent Security", url="https://security.ai", content="Security sandboxing info", score=0.9)]),
    ]

    # Round 1:
    # Question 1: _create_search_plan -> SearchQueriesModel
    # Question 2: _create_search_plan -> SearchQueriesModel
    # Round 1 analysis: _analyze_results -> FindingsModel
    # Round 1 evaluator: evaluate -> EvaluationSimpleModel (status=MORE_RESEARCH_NEEDED with gap)
    # Round 2:
    # Question 3 (follow-up): _create_search_plan -> SearchQueriesModel
    # Round 2 analysis: _analyze_results -> FindingsModel
    # Round 2 evaluator: evaluate -> EvaluationSimpleModel (status=SUFFICIENT)
    mock_llm.generate_structured.side_effect = [
        MagicMock(parsed=SearchQueriesModel(search_queries=["coding agent architectures"])),
        MagicMock(parsed=SearchQueriesModel(search_queries=["coding agent benchmarks"])),
        MagicMock(parsed=FindingsModel(findings=["Coding agents use LLMs and tool calling [Source 1]"])),
        MagicMock(parsed=EvaluationSimpleModel(status="MORE_RESEARCH_NEEDED", reason="Missing security evaluation", missing_information=["security vulnerabilities in coding agents"])),
        MagicMock(parsed=SearchQueriesModel(search_queries=["security vulnerabilities in coding agents"])),
        MagicMock(parsed=FindingsModel(findings=["Coding agents have sandboxing security risks [Source 2]"])),
        MagicMock(parsed=EvaluationSimpleModel(status="SUFFICIENT", reason="All core areas covered", missing_information=[])),
    ]

    final_state = executor.execute_research(state, max_rounds=3)
    check("Test 14a: Deep research executed adaptive rounds", final_state.current_round == 2, f"rounds={final_state.current_round}")
    check("Test 14b: Final state is SUFFICIENT", final_state.status == ResearchStatus.SUFFICIENT, f"status={final_state.status}")
    check("Test 14c: Sources gathered across rounds", len(final_state.sources) == 3, f"sources={len(final_state.sources)}")
    check("Test 14d: Claims extracted and linked", len(final_state.claims) >= 1, f"claims={len(final_state.claims)}")


# ============================================================
# Test 15: Brain Integration Contract
# ============================================================
def test_brain_contract():
    print("\n--- Test 15: Brain Integration Contract ---", flush=True)

    mock_llm = MagicMock()
    mock_llm.get_metrics.return_value = {"total_calls": 1, "operation_totals_sec": {"SYNTHESIS": 0.2}, "calls": []}
    mock_llm.generate_text.return_value = "Definition of AI Agent [Source 1]."
    mock_search = MagicMock()
    mock_search.get_metrics.return_value = {"total_calls": 1, "quota_rotations": 0, "keys_in_cooldown": 0}
    mock_search.search.return_value = MagicMock(
        results=[TavilySearchResult(title="AI Agent", url="https://ai.org", content="Agent definition", score=0.9)]
    )

    config = ResearchConfig(tavily_api_key="test-key")
    agent = AutonomousAutonomousResearchAgent(config=config, llm=mock_llm, search_tool=mock_search, event_emitter=None)

    # Calling agent.research()
    res = agent.research("What is an AI agent?")

    # Verify all expected contract fields
    check("Test 15a: task field present", hasattr(res, "task") and res.task == "What is an AI agent?")
    check("Test 15b: mode field present", hasattr(res, "mode") and res.mode == "SIMPLE_FACTUAL")
    check("Test 15c: status field present", hasattr(res, "status") and res.status == "SUFFICIENT")
    check("Test 15d: report field present", hasattr(res, "report") and isinstance(res.report, str))
    check("Test 15e: answer property works", res.answer == res.report)
    check("Test 15f: sources list present", isinstance(res.sources, list) and len(res.sources) == 1)
    check("Test 15g: findings list present", isinstance(res.findings, list))
    check("Test 15h: claims list present", isinstance(res.claims, list))
    check("Test 15i: metrics dict present", isinstance(res.metrics, dict) and "total_execution_time" in res.metrics)
    check("Test 15j: state dict present", isinstance(res.state, dict))


# ============================================================
# Main Runner
# ============================================================
def main():
    global PASS, FAIL
    print("=" * 60, flush=True)
    print("JARVIS RESEARCH AGENT COMPLETE PHASE VALIDATION SUITE", flush=True)
    print("=" * 60, flush=True)

    tests = [
        test_conversational_requests,
        test_simple_factual_requests,
        test_normal_research,
        test_deep_research_and_length,
        test_tavily_key_exhaustion,
        test_duplicate_sources_dedup,
        test_malformed_llm_json,
        test_state_isolation,
        test_deep_research_gap_detection,
        test_brain_contract,
    ]

    for t in tests:
        try:
            t()
        except Exception as e:
            import traceback
            print(f"  ERROR in {t.__name__}: {e}", flush=True)
            traceback.print_exc()
            FAIL += 1

    print("\n" + "=" * 60, flush=True)
    print(f"PHASE TEST RESULTS: {PASS} passed, {FAIL} failed, {PASS + FAIL} total", flush=True)
    print("=" * 60, flush=True)

    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
