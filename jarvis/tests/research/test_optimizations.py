"""
Comprehensive tests for Research Agent optimizations.

Covers:
A. SIMPLE_FACTUAL classification - "What is AWS?"
B. SIMPLE_FACTUAL classification - "What is Python?"
C. NORMAL_RESEARCH classification - "Explain how AWS Lambda works."
D. DEEP_RESEARCH classification - "Compare AWS, Azure and GCP..."
E. Malformed Ollama JSON handling
F. Tavily quota failure handling
G. Tavily key rotation
H. Duplicate source deduplication
I. Maximum research rounds enforcement
J. Maximum model calls enforcement
"""

import json
import sys
import time
from unittest.mock import MagicMock, patch, PropertyMock

import jarvis.llm.ollama as ollama_llm
import jarvis.agents.research.search.tavily as tavily_search
sys.modules["ollama_llm"] = ollama_llm
sys.modules["tavily_search"] = tavily_search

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
# Test A & B & C & D: Complexity Classification
# ============================================================
def test_complexity_classification():
    print("\n--- A/B/C/D: Complexity Classification ---", flush=True)
    from jarvis.agents.research.models import classify_complexity, ResearchComplexity

    # A: SIMPLE_FACTUAL
    a = classify_complexity("What is AWS?")
    check("A: 'What is AWS?' => SIMPLE_FACTUAL", a == ResearchComplexity.SIMPLE_FACTUAL, f"got {a}")

    # B: SIMPLE_FACTUAL
    b = classify_complexity("What is Python?")
    check("B: 'What is Python?' => SIMPLE_FACTUAL", b == ResearchComplexity.SIMPLE_FACTUAL, f"got {b}")

    # Extra simple cases
    b2 = classify_complexity("What is REST API?")
    check("B2: 'What is REST API?' => SIMPLE_FACTUAL", b2 == ResearchComplexity.SIMPLE_FACTUAL, f"got {b2}")

    # C: NORMAL_RESEARCH
    c = classify_complexity("Explain how AWS Lambda works.")
    check("C: 'Explain how AWS Lambda works.' => NORMAL_RESEARCH", c == ResearchComplexity.NORMAL_RESEARCH, f"got {c}")

    c2 = classify_complexity("Explain how AWS Lambda works and its advantages.")
    check("C2: '...works and its advantages' => NORMAL_RESEARCH", c2 == ResearchComplexity.NORMAL_RESEARCH, f"got {c2}")

    # D: DEEP_RESEARCH
    d = classify_complexity("Compare AWS, Azure and GCP for enterprise cloud workloads in 2026.")
    check("D: 'Compare AWS, Azure and GCP...' => DEEP_RESEARCH", d == ResearchComplexity.DEEP_RESEARCH, f"got {d}")

    d2 = classify_complexity("Compare AWS, Azure and GCP for enterprise workloads in 2026.")
    check("D2: '...enterprise workloads in 2026' => DEEP_RESEARCH", d2 == ResearchComplexity.DEEP_RESEARCH, f"got {d2}")


# ============================================================
# Test E: Malformed Ollama JSON
# ============================================================
def test_malformed_json():
    print("\n--- E: Malformed Ollama JSON ---", flush=True)
    from ollama_llm import OllamaResearchLLM
    from jarvis.agents.research.models import SearchQueriesModel

    llm = OllamaResearchLLM.__new__(OllamaResearchLLM)
    llm.model = "test"
    llm.host = "http://localhost"
    llm.default_temperature = 0.2
    llm._client = None
    llm.call_count = 0
    llm.timing_metrics = []
    llm.operation_totals = {}

    # E1: Valid JSON parses
    valid = '{"search_queries": ["AWS overview", "AWS services"]}'
    parsed = llm._parse_structured_response(valid, SearchQueriesModel)
    check("E1: Valid JSON parses", parsed is not None and len(parsed.search_queries) == 2)

    # E2: Trailing comma (common LLM issue) gets repaired
    trailing = '{"search_queries": ["query1", "query2",]}'
    parsed2 = llm._parse_structured_response(trailing, SearchQueriesModel)
    check("E2: Trailing comma repaired", parsed2 is not None and len(parsed2.search_queries) == 2)

    # E3: Completely malformed returns None (no crash)
    malformed = 'This is not JSON at all {broken'
    parsed3 = llm._parse_structured_response(malformed, SearchQueriesModel)
    check("E3: Malformed JSON returns None gracefully", parsed3 is None)

    # E4: JSON with extra text around it
    wrapped = 'Here is my answer:\n{"search_queries": ["q1"]}\nDone.'
    parsed4 = llm._parse_structured_response(wrapped, SearchQueriesModel)
    check("E4: JSON embedded in text extracts", parsed4 is not None and len(parsed4.search_queries) == 1)

    # E5: Single quotes (common LLM issue)
    single_q = "{'search_queries': ['query1']}"
    parsed5 = llm._parse_structured_response(single_q, SearchQueriesModel)
    # May or may not parse depending on repair - at minimum should not crash
    check("E5: Single-quote JSON does not crash", True)

    # E6: max_retries default is 2 (1 retry)
    import inspect
    sig = inspect.signature(llm.generate_structured)
    default_retries = sig.parameters["max_retries"].default
    check("E6: generate_structured max_retries defaults to 2 (1 retry)", default_retries == 2,
          f"got {default_retries}")


# ============================================================
# Test F & G: Tavily Quota Failure and Key Rotation
# ============================================================
def test_tavily_quota_and_rotation():
    print("\n--- F/G: Tavily Quota Failure & Key Rotation ---", flush=True)
    from tavily_search import TavilySearchTool, TavilySearchError

    # Setup tool with multiple keys (mock env, clear any pre-loaded keys)
    with patch.dict("os.environ", {"TAVILY_API_KEY": "key_0", "TAVILY_API_KEY_2": "key_1",
                                    "TAVILY_API_KEY_3": "", "TAVILY_API_KEY_4": ""}, clear=False):
        # Remove any empty-string fallback keys by explicitly deleting them
        import os
        for k in ["TAVILY_API_KEY_3", "TAVILY_API_KEY_4", "TAVILY_API_KEY_5"]:
            if os.environ.get(k) == "":
                del os.environ[k]
        tool = TavilySearchTool(api_key=None)

        check("G0: At least two keys loaded", len(tool.api_keys) >= 2, f"got {len(tool.api_keys)}")
        check("G0: Lightweight defaults", tool.max_results == 5 and tool.search_depth == "basic",
              f"max_results={tool.max_results}, depth={tool.search_depth}")
        check("G0: include_answer=False default", tool.include_answer is False)
        check("G0: include_images=False default", tool.include_images is False)
        check("G0: include_follow_up=False default", tool.include_follow_up is False)

        # G: Key rotation
        check("G1: Initial key index 0", tool.current_key_index == 0)
        rotated = tool._rotate_key()
        check("G2: Rotate succeeds", rotated is True)
        check("G3: Key index now 1", tool.current_key_index == 1)
        check("G4: quota_rotations incremented", tool.quota_rotations == 1)

        # F: Quota error detection
        check("F1: Quota error detected (exceeds plan)",
              tool._is_quota_error(Exception("Your account exceeds your plan's usage limit")))
        check("F2: Quota error detected (429)",
              tool._is_quota_error(Exception("429 Too Many Requests")))
        check("F3: Quota error detected (rate limit)",
              tool._is_quota_error(Exception("rate limit exceeded")))
        check("F4: Non-quota error not detected",
              not tool._is_quota_error(Exception("connection timeout")))

        # F/G: Simulate quota error -> rotate -> succeed on next key
        tool.current_key_index = 0
        tool._client = None
        call_log = []

        def fake_search(**kwargs):
            idx = tool.current_key_index
            call_log.append(idx)
            if idx == 0:
                raise Exception("429: usage limit exceeded, upgrade your plan")
            return {"results": [{"title": "T", "url": "https://x.com", "content": "C", "score": 0.9}]}

        mock_client = MagicMock()
        mock_client.search.side_effect = fake_search

        with patch.object(tool, "_get_client", return_value=mock_client):
            # First call gets quota error on key 0, rotates, retries key 1
            # Note: _get_client is patched but rotation sets _client=None; our mock bypasses that
            # We simulate by having side_effect check current_key_index
            try:
                resp = tool.search("test query")
                check("F5/G5: Quota rotation recovers and returns results",
                      len(resp.results) == 1, f"results={len(resp.results)}")
                check("F6/G6: Quota error caused key rotation (not same-key retry)",
                      tool.current_key_index == 1, f"index={tool.current_key_index}")
                check("F7: Only 1 attempt per key (no wasted retries)",
                      call_log == [0, 1], f"calls={call_log}")
            except Exception as e:
                check("F5/G5: Quota rotation recovers", False, str(e))

        # G: Exhaustion of all keys
        tool2 = TavilySearchTool.__new__(TavilySearchTool)
        tool2.api_keys = ["only_key"]
        tool2.current_key_index = 0
        tool2.max_results = 5
        tool2.search_depth = "basic"
        tool2.include_answer = False
        tool2.include_images = False
        tool2.include_follow_up = False
        tool2.timeout = 15
        tool2._client = None
        tool2.call_count = 0
        tool2.quota_rotations = 0
        tool2.timing_metrics = []
        tool2.key_cooldown_until = {}
        tool2.quota_cooldown_sec = 600.0

        exhausted_client = MagicMock()
        exhausted_client.search.side_effect = Exception("429 usage limit exceeded")

        with patch.object(tool2, "_get_client", return_value=exhausted_client):
            try:
                tool2.search("test")
                check("F8: Exhausted keys raise TavilySearchError", False, "no exception raised")
            except TavilySearchError:
                check("F8: Exhausted keys raise TavilySearchError", True)
            except Exception as e:
                check("F8: Exhausted keys raise TavilySearchError", False, f"got {type(e).__name__}: {e}")


# ============================================================
# Test H: Duplicate Sources Deduplication
# ============================================================
def test_duplicate_sources():
    print("\n--- H: Duplicate Sources Deduplication ---", flush=True)
    from jarvis.agents.research.executor import ResearchExecutor
    from jarvis.agents.research.models import ResearchState, ResearchPlanModel, ResearchComplexity, ResearchStatus, Source
    from tavily_search import TavilySearchResult

    llm = MagicMock()
    search_tool = MagicMock()
    executor = ResearchExecutor(llm, search_tool)

    # Create state with SIMPLE_FACTUAL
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
    state = ResearchState(task="What is AWS?", plan=plan, complexity=ResearchComplexity.SIMPLE_FACTUAL)

    # Mock Tavily returning duplicate URLs
    dup_results = [
        TavilySearchResult(title="AWS", url="https://aws.amazon.com", content="Amazon Web Services", score=0.9),
        TavilySearchResult(title="AWS dup", url="https://aws.amazon.com", content="duplicate", score=0.8),
        TavilySearchResult(title="AWS 2", url="https://aws.amazon.com/what-is-aws", content="What is AWS", score=0.85),
        TavilySearchResult(title="AWS dup2", url="https://aws.amazon.com/what-is-aws", content="dup again", score=0.7),
        TavilySearchResult(title="AWS 3", url="https://docs.aws.amazon.com", content="Docs", score=0.8),
    ]

    mock_response = MagicMock()
    mock_response.results = dup_results
    search_tool.search.return_value = mock_response

    state = executor.execute_research(state)

    urls = list(state.sources.keys())
    check("H1: Duplicate URLs deduplicated", len(urls) == len(set(urls)),
          f"urls={urls}")
    check("H2: Only unique sources kept (3 unique of 5)", len(state.sources) == 3,
          f"got {len(state.sources)}")
    check("H3: Source IDs are sequential starting at 1",
          sorted(s.id for s in state.sources.values()) == [1, 2, 3],
          f"ids={sorted(s.id for s in state.sources.values())}")


# ============================================================
# Test I: Maximum Research Rounds
# ============================================================
def test_max_research_rounds():
    print("\n--- I: Maximum Research Rounds ---", flush=True)
    from jarvis.agents.research.executor import ResearchExecutor
    from jarvis.agents.research.models import (
        ResearchState, ResearchPlanModel, ResearchComplexity, ResearchStatus, COMPLEXITY_LIMITS
    )
    from tavily_search import TavilySearchResult

    # Check limits defined
    simple_limits = COMPLEXITY_LIMITS[ResearchComplexity.SIMPLE_FACTUAL]
    normal_limits = COMPLEXITY_LIMITS[ResearchComplexity.NORMAL_RESEARCH]
    deep_limits = COMPLEXITY_LIMITS[ResearchComplexity.DEEP_RESEARCH]

    check("I1: SIMPLE max_rounds == 1", simple_limits["max_rounds"] == 1)
    check("I2: NORMAL max_rounds == 2", normal_limits["max_rounds"] == 2)
    check("I3: DEEP max_rounds == 5", deep_limits["max_rounds"] == 5)

    # Test that SIMPLE always does exactly 1 round
    llm = MagicMock()
    search_tool = MagicMock()
    executor = ResearchExecutor(llm, search_tool)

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
    state = ResearchState(task="What is AWS?", plan=plan, complexity=ResearchComplexity.SIMPLE_FACTUAL)

    mock_response = MagicMock()
    mock_response.results = [
        TavilySearchResult(title="AWS", url="https://aws.amazon.com", content="info", score=0.9),
    ]
    search_tool.search.return_value = mock_response

    state = executor.execute_research(state, max_rounds=5)  # even if asked for 5 rounds
    check("I4: SIMPLE_FACTUAL does exactly 1 round", state.current_round == 1,
          f"got {state.current_round}")

    # Test NORMAL capped at 2 rounds
    plan2 = ResearchPlanModel(
        original_task="Explain how AWS Lambda works.",
        task_type="TECHNICAL_EXPLANATION",
        research_required=True,
        user_intent="explain",
        subject="AWS Lambda",
        search_strategy="focused",
        freshness_requirement="current",
        research_questions=["How does Lambda work", "Lambda use cases", "Lambda pricing", "Lambda limits", "Lambda vs EC2"],
    )
    state2 = ResearchState(task="Explain how AWS Lambda works.", plan=plan2, complexity=ResearchComplexity.NORMAL_RESEARCH)
    search_tool.search.return_value = mock_response
    llm.generate_structured.return_value = MagicMock(parsed=MagicMock(findings=["finding [Source 1]"]))

    state2 = executor.execute_research(state2, max_rounds=5)
    check("I5: NORMAL_RESEARCH capped at 2 rounds", state2.current_round <= 2,
          f"got {state2.current_round}")


# ============================================================
# Test J: Maximum Model Calls
# ============================================================
def test_max_model_calls():
    print("\n--- J: Maximum Model Calls ---", flush=True)
    from jarvis.agents.research.models import COMPLEXITY_LIMITS, ResearchComplexity

    simple = COMPLEXITY_LIMITS[ResearchComplexity.SIMPLE_FACTUAL]
    normal = COMPLEXITY_LIMITS[ResearchComplexity.NORMAL_RESEARCH]
    deep = COMPLEXITY_LIMITS[ResearchComplexity.DEEP_RESEARCH]

    check("J1: SIMPLE max_model_calls <= 2", simple["max_model_calls"] <= 2,
          f"got {simple['max_model_calls']}")
    check("J2: NORMAL max_model_calls <= 5", normal["max_model_calls"] <= 5,
          f"got {normal['max_model_calls']}")
    check("J3: DEEP max_model_calls <= 15", deep["max_model_calls"] <= 15,
          f"got {deep['max_model_calls']}")
    check("J4: SIMPLE uses fewer calls than NORMAL", simple["max_model_calls"] < normal["max_model_calls"])
    check("J5: NORMAL uses fewer calls than DEEP", normal["max_model_calls"] < deep["max_model_calls"])

    # Verify SIMPLE has tavily source limits
    check("J6: SIMPLE max_sources == 5", simple["max_sources"] == 5)
    check("J7: NORMAL max_sources == 8", normal["max_sources"] == 8)
    check("J8: DEEP max_sources == 15", deep["max_sources"] == 15)


# ============================================================
# Test: Planner Python-side (no LLM for SIMPLE)
# ============================================================
def test_simple_planner_no_llm():
    print("\n--- Planner: SIMPLE uses no LLM ---", flush=True)
    from jarvis.agents.research.planner import ResearchPlanner
    from jarvis.agents.research.models import ResearchComplexity
    from unittest.mock import MagicMock

    llm = MagicMock()
    planner = ResearchPlanner(llm)

    plan = planner.create_plan("What is AWS?", complexity=ResearchComplexity.SIMPLE_FACTUAL)

    check("Planner-S1: LLM not called for SIMPLE", llm.generate_structured.call_count == 0,
          f"called {llm.generate_structured.call_count} times")
    check("Planner-S2: Plan has research_questions", len(plan.research_questions) >= 1)
    check("Planner-S3: Plan subject extracted", "AWS" in plan.subject or "aws" in plan.subject.lower(),
          f"subject={plan.subject}")
    check("Planner-S4: research_required True", plan.research_required is True)
    check("Planner-S5: expected_depth SHALLOW", plan.expected_depth == "SHALLOW",
          f"got {plan.expected_depth}")


# ============================================================
# Test: Ollama timing metrics
# ============================================================
def test_ollama_timing_metrics():
    print("\n--- Ollama Timing Metrics ---", flush=True)
    from ollama_llm import OllamaResearchLLM

    llm = OllamaResearchLLM(model="test-model")
    check("M1: call_count starts at 0", llm.call_count == 0)
    check("M2: timing_metrics empty", len(llm.timing_metrics) == 0)

    llm._record_timing("PLANNER", 1.5, 500, 200, True)
    llm._record_timing("ANALYSIS", 3.2, 800, 400, False)
    llm._record_timing("PLANNER", 0.8, 500, 180, True)

    check("M3: call_count == 3", llm.call_count == 3, f"got {llm.call_count}")
    check("M4: timing_metrics has 3 entries", len(llm.timing_metrics) == 3)
    check("M5: operation totals tracked",
          "PLANNER" in llm.operation_totals and "ANALYSIS" in llm.operation_totals)
    check("M6: PLANNER total ~= 2.3s", abs(llm.operation_totals["PLANNER"] - 2.3) < 0.01,
          f"got {llm.operation_totals['PLANNER']}")

    metrics = llm.get_metrics()
    check("M7: get_metrics returns total_calls", metrics["total_calls"] == 3)
    check("M8: get_metrics includes operation_totals_sec", "PLANNER" in metrics["operation_totals_sec"])
    check("M9: call entries include operation", metrics["calls"][0]["operation"] == "PLANNER")
    check("M10: call entries include parse_success", metrics["calls"][1]["parse_success"] is False)

    llm.reset_metrics()
    check("M11: reset_metrics clears count", llm.call_count == 0)
    check("M12: reset_metrics clears timings", len(llm.timing_metrics) == 0)


# ============================================================
# Test: ResearchConfig limits_for
# ============================================================
def test_config_limits():
    print("\n--- ResearchConfig limits_for ---", flush=True)
    from jarvis.agents.research.models import ResearchConfig, ResearchComplexity
    import os

    with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
        config = ResearchConfig(tavily_api_key="test-key")

        simple = config.limits_for(ResearchComplexity.SIMPLE_FACTUAL)
        normal = config.limits_for(ResearchComplexity.NORMAL_RESEARCH)
        deep = config.limits_for(ResearchComplexity.DEEP_RESEARCH)

        check("C1: SIMPLE rounds <= global max", simple["max_rounds"] <= config.max_research_rounds)
        check("C2: NORMAL rounds <= global max", normal["max_rounds"] <= config.max_research_rounds)
        check("C3: SIMPLE rounds < NORMAL rounds", simple["max_rounds"] < normal["max_rounds"])
        check("C4: All limits have tavily_max_results", all("tavily_max_results" in d for d in [simple, normal, deep]))


# ============================================================
# Test K: Conversational Intent Routing
# ============================================================
def test_conversational_routing():
    print("\n--- K: Conversational Intent Routing ---", flush=True)
    from jarvis.agents.research.models import classify_complexity, is_conversational, ResearchComplexity

    greetings = ["hi", "hello", "hey", "thanks", "thank you", "good morning",
                 "how are you?", "bye", "ok", "great", "hi there"]
    for g in greetings:
        c = classify_complexity(g)
        check(f"K: '{g}' => CONVERSATIONAL", c == ResearchComplexity.CONVERSATIONAL, f"got {c}")

    # Research questions must NOT be conversational
    research_qs = ["What is AWS?", "Explain AI agents in detail",
                   "Compare AWS and Azure", "How does Docker work?"]
    for q in research_qs:
        c = classify_complexity(q)
        check(f"K: '{q}' NOT CONVERSATIONAL", c != ResearchComplexity.CONVERSATIONAL, f"got {c}")


# ============================================================
# Test L: Output-Length Budget (long-form)
# ============================================================
def test_output_length_budget():
    print("\n--- L: Output-Length Budget ---", flush=True)
    from jarvis.agents.research.models import (
        extract_requested_output_words, extract_output_constraints,
        is_long_form, ResearchConfig, ResearchComplexity
    )
    import os

    # L1: Extract requested words
    w1 = extract_requested_output_words("Explain X using 10000 words")
    check("L1: 'Explain X using 10000 words' => 10000", w1 == 10000, f"got {w1}")

    w2 = extract_requested_output_words("Explain AI agents in detail")
    check("L2: No word count => None", w2 is None, f"got {w2}")

    w3 = extract_requested_output_words("Write a 500-word summary of RAG")
    check("L3: '500-word' => 500", w3 == 500, f"got {w3}")

    # L4: is_long_form threshold
    check("L4: 10000 is long-form", is_long_form(10000) is True)
    check("L5: 500 is not long-form", is_long_form(500) is False)
    check("L6: None is not long-form", is_long_form(None) is False)

    # L7: extract_output_constraints captures max_words
    constraints, clean = extract_output_constraints("Explain X using 10000 words")
    check("L7: constraints.max_words == 10000", constraints.max_words == 10000,
          f"got {constraints.max_words}")

    # L8: Long-form budget scales limits
    with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
        config = ResearchConfig(tavily_api_key="test-key")
        base_normal = config.limits_for(ResearchComplexity.NORMAL_RESEARCH)
        long_normal = config.limits_for(ResearchComplexity.NORMAL_RESEARCH, requested_words=10000)
        check("L8: Long-form NORMAL max_sources > base",
              long_normal["max_sources"] > base_normal["max_sources"],
              f"base={base_normal['max_sources']}, long={long_normal['max_sources']}")
        check("L9: Long-form flag set", long_normal.get("long_form") is True)
        check("L10: requested_words recorded", long_normal.get("requested_words") == 10000)

        base_deep = config.limits_for(ResearchComplexity.DEEP_RESEARCH)
        long_deep = config.limits_for(ResearchComplexity.DEEP_RESEARCH, requested_words=10000)
        check("L11: Long-form DEEP max_sources >= base",
              long_deep["max_sources"] >= base_deep["max_sources"],
              f"base={base_deep['max_sources']}, long={long_deep['max_sources']}")

        # L12: SIMPLE with long-form still capped by global max_sources but scales
        base_simple = config.limits_for(ResearchComplexity.SIMPLE_FACTUAL)
        long_simple = config.limits_for(ResearchComplexity.SIMPLE_FACTUAL, requested_words=10000)
        check("L12: Long-form SIMPLE max_sources >= base",
              long_simple["max_sources"] >= base_simple["max_sources"],
              f"base={base_simple['max_sources']}, long={long_simple['max_sources']}")


# ============================================================
# Test M: Tavily Cooldown / Session Disable
# ============================================================
def test_tavily_cooldown():
    print("\n--- M: Tavily Key Cooldown ---", flush=True)
    from tavily_search import TavilySearchTool, TavilySearchError

    tool = TavilySearchTool.__new__(TavilySearchTool)
    tool.api_keys = ["k0", "k1", "k2"]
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

    # M1: Mark key 0 exhausted -> not available
    tool._mark_key_quota_exhausted(0)
    check("M1: Key 0 not available after quota", tool._is_key_available(0) is False)

    # M2: Keys 1,2 still available
    check("M2: Key 1 available", tool._is_key_available(1) is True)
    check("M3: Key 2 available", tool._is_key_available(2) is True)

    # M4: _next_available_key skips cooldown key 0
    nxt = tool._next_available_key(0)
    check("M4: next available from 0 is 1", nxt == 1, f"got {nxt}")

    # M5: Rotate skips cooldown keys
    tool.current_key_index = 0
    tool._client = None
    rotated = tool._rotate_key()
    check("M5: Rotate from cooldown key succeeds", rotated is True)
    check("M6: Rotated to key 1 (not staying on 0)", tool.current_key_index == 1,
          f"got {tool.current_key_index}")

    # M7: Second search must NOT retry exhausted key 0
    # Simulate: key 0 already in cooldown, current is 1; search should only touch key 1
    call_log = []
    def fake_search(**kwargs):
        idx = tool.current_key_index
        call_log.append(idx)
        return {"results": [{"title": "T", "url": "https://x.com", "content": "C", "score": 0.9}]}
    mock_client = MagicMock()
    mock_client.search.side_effect = fake_search

    with patch.object(tool, "_get_client", return_value=mock_client):
        # Ensure current starts at cooldown key 0 to prove skip
        tool.current_key_index = 0
        tool._client = None
        try:
            resp = tool.search("test")
            check("M7: Search succeeds skipping cooldown key", len(resp.results) == 1)
            check("M8: Only key 1 was called (key 0 skipped)", call_log == [1],
                  f"calls={call_log}")
        except Exception as e:
            check("M7: Search succeeds skipping cooldown key", False, str(e))

    # M9: Session-level disable (cooldown = inf)
    tool2 = TavilySearchTool.__new__(TavilySearchTool)
    tool2.api_keys = ["a", "b"]
    tool2.current_key_index = 0
    tool2.key_cooldown_until = {}
    tool2.quota_cooldown_sec = float("inf")
    tool2._mark_key_quota_exhausted(0)
    check("M9: Session-level disable (inf cooldown)", tool2.key_cooldown_until[0] == float("inf"))
    check("M10: Inf-cooldown key not available", tool2._is_key_available(0) is False)
    nxt2 = tool2._next_available_key(0)
    check("M11: Session disable rotates to key 1", nxt2 == 1, f"got {nxt2}")

    # M12: All keys cooling -> search raises
    tool3 = TavilySearchTool.__new__(TavilySearchTool)
    tool3.api_keys = ["only"]
    tool3.current_key_index = 0
    tool3.max_results = 5
    tool3.search_depth = "basic"
    tool3.include_answer = False
    tool3.include_images = False
    tool3.include_follow_up = False
    tool3.timeout = 15
    tool3._client = None
    tool3.call_count = 0
    tool3.quota_rotations = 0
    tool3.timing_metrics = []
    tool3.key_cooldown_until = {}
    tool3.quota_cooldown_sec = float("inf")
    tool3._mark_key_quota_exhausted(0)
    try:
        tool3.search("test")
        check("M12: All-cooling raises TavilySearchError", False, "no exception")
    except TavilySearchError:
        check("M12: All-cooling raises TavilySearchError", True)
    except Exception as e:
        check("M12: All-cooling raises TavilySearchError", False, f"{type(e).__name__}: {e}")


# ============================================================
# Main
# ============================================================
def main():
    global PASS, FAIL
    print("=" * 60, flush=True)
    print("RESEARCH AGENT OPTIMIZATION TESTS", flush=True)
    print("=" * 60, flush=True)

    tests = [
        test_complexity_classification,
        test_conversational_routing,
        test_output_length_budget,
        test_malformed_json,
        test_tavily_quota_and_rotation,
        test_tavily_cooldown,
        test_duplicate_sources,
        test_max_research_rounds,
        test_max_model_calls,
        test_simple_planner_no_llm,
        test_ollama_timing_metrics,
        test_config_limits,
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
    print(f"RESULTS: {PASS} passed, {FAIL} failed, {PASS + FAIL} total", flush=True)
    print("=" * 60, flush=True)

    if FAIL > 0:
        print("\nFailures:", flush=True)
        for r in RESULTS:
            if "FAIL" in r:
                print(r, flush=True)

    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
