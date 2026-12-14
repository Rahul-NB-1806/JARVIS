# JARVIS Complete Audit — 2026-12-12

## Scope and method

Audited the existing Python CLI/API, Brain routing, TaskManager, Research Agent, Ollama calls, Tavily integration, SQLite memory, and vector retrieval. Used the ECC agent-architecture-audit and Python-testing workflows. Regression tests use temporary databases and mocked provider responses; live provider checks are called out separately.

## Architecture

- `jarvis/main.py` starts the interactive application and wires the Brain, TaskManager, and MemoryService.
- `JarvisBrain` asks `DecisionRouter` for intent; direct requests are answered locally and specialist work is handed to TaskManager.
- The Research Agent plans, searches, extracts findings, and synthesizes a cited report. Tavily was the only configured live provider during this audit.
- SQLite is the authoritative store for conversations, facts, tasks, and summaries. Chroma holds vectors that are asynchronously reconciled from SQLite records.
- The local Ollama models provide Brain/research generation and embeddings. The Ollama endpoint was unavailable during live checks.

## Root causes and repairs

1. Tavily had a `timeout` field but did not pass it to the SDK; the SDK therefore used its own longer default. The configured deadline is now passed to every request. Failed requests now contribute timing and provider-attempt metrics.
2. Explicit history questions queried the latest messages globally and could mix unrelated sessions. Retrieval now uses the current session when answering explicit in-chat history questions.
3. Memory recall returned nothing when Ollama embeddings were down. When semantic recall yields no hits, a bounded SQLite keyword lookup now supplies timestamped, session-labeled matching turns and nearby turns. It requires token overlap and labels the material as history to be checked for relevance.
4. Brain turn-persistence exceptions were swallowed. They now emit warnings without logging user message contents.
5. “Why did you search?” asserted an unrecorded cause. It now reports the recorded task and says the reason was not saved; a possible misread is explicitly presented as uncertain.
6. Failed research synthesis was absent from LLM metrics, and the partial report described every failure as a timeout. Failed calls are measured, and partial reports now state only that synthesis did not complete.
7. Empty search results could still be sent to the model for synthesis. Synthesis is skipped when no evidence or sources exist, and the result is an honest failure message. If a generated citation ID does not map to a returned source, the response falls back to extracted findings with valid source IDs.
8. The former slow memory test depended on a live embedding service. It now supplies a deterministic test vector, so it tests stale-vector filtering independently of local Ollama availability.

## Search providers

Added one normalized `SearchProvider` contract and configurable Tavily, Brave, Exa, and SearXNG adapters. Configure `SEARCH_PROVIDER`, optional `SEARCH_FALLBACK_PROVIDER`, provider credentials/endpoints, `SEARCH_TIMEOUT_SECONDS`, retry/backoff settings, and `SEARCH_CACHE_TTL_SECONDS` in `.env`. Failover only calls the configured alternate. Successful nonempty results are cached in memory for 120 seconds by default, capped at 128 entries; repeated in-request queries are already deduplicated by the research executor.

| Provider | Audit finding | Live benchmark |
|---|---|---|
| Tavily | Current provider; AI-oriented snippets and normalized citations; free tier currently lists 1,000 API credits/month, paid usage lists $0.008/credit. | Yes; three live samples below. |
| Brave | Independent web index and simple REST integration; current Search plan page lists $5/1,000 requests and $5 monthly credits; its docs say a card is required to activate. | No credentials configured; mocked adapter/failover tests only. |
| Exa | Search API returns page highlights/text suited to model context; current pricing lists $4/1,000 Lite searches and $10 Starter credits/month. | No credentials configured; mocked adapter test only. |
| SearXNG | No hosted search fee, but requires operating an instance and enabling JSON output; public instances may disable JSON. | No instance configured; mocked adapter test only. |
| DuckDuckGo | Not integrated. Its official help describes consumer search results and Instant Answers, but this audit did not find a supported general-purpose API contract suitable for a dependable adapter. | Not tested. |

Official references: [Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search), [Tavily pricing](https://www.tavily.com/pricing), [Brave Web Search](https://api-dashboard.search.brave.com/documentation/services/web-search), [Brave plans](https://api-dashboard.search.brave.com/app/plans?tab=normal), [Brave rate limits](https://api-dashboard.search.brave.com/documentation/guides/rate-limiting), [Exa Search API](https://exa.ai/docs/reference/search), [Exa pricing](https://exa.ai/pricing), [SearXNG Search API](https://docs.searxng.org/dev/search_api.html), [DuckDuckGo search results](https://duckduckgo.com/duckduckgo-help-pages/results).

**Recommendation:** keep Tavily primary because it is the only configured and live-verified provider here. Configure Brave as fallback if you provision a key; it has a clear REST contract and can be activated without changing the app. The current results do not establish that Brave or Exa is faster for this workload. SearXNG is a fit when self-hosting/privacy control matters more than operating an additional service.

## Before/after measurements

| Metric | Before | After | Interpretation |
|---|---:|---:|---|
| Tavily latency, same 3 queries, average | 1.898 s | 0.895 s | Observed sample improved; three requests are too few to attribute this to code. |
| Tavily latency, same 3 queries, median | 1.835 s | 0.828 s | Network variance is material; no provider comparison is possible yet. |
| Live research “What is an AI model?” total | 6.34 s | 6.07 s | One run each; both had Ollama synthesis fail. |
| Live research search portion | 2.08 s | 1.84 s | One run each; Tavily returned five sources and five extracted findings after the change. |
| Live synthesis | Ollama unavailable; old metric omitted the failed call | 4.23 s; one failed call recorded | The endpoint refused the connection; Jarvis preserved evidence as `PARTIAL_RESULT`. |
| Normal conversation latency | Not repeatably measured | Not repeatably measured | Local Ollama was unavailable; the existing instant greeting path is not representative of general conversation. |
| Routing accuracy | No live labeled benchmark | No live labeled benchmark | Deterministic semantic-router regression scenarios pass, but model accuracy cannot be scored with Ollama unavailable. |

The initial Tavily sample timings were: 2.627 s, 1.232 s, and 1.835 s. The after sample was: 1.273 s, 0.583 s, and 0.828 s. All six calls returned three results. The end-to-end after-run took 6.07 s, used one search call, returned five sources/findings, and ended `PARTIAL_RESULT` because `localhost:11434` refused synthesis. No result from Brave, Exa, or SearXNG was benchmarked live.

## Database and memory integrity

- Before and after read-only checks: `PRAGMA integrity_check=ok`, WAL mode, and zero foreign-key violations.
- Baseline counts: 44 conversations, 78 messages, 2 facts, 1 task, 1 task result, and 3 summaries.
- Full-suite runs increased the conversation-table count from 44 to 62 while the message count stayed 78. Root cause: the user environment has `JARVIS_ENABLE_MEMORY=1`; a few tests reload `.env` while creating default API/Brain memory. `jarvis/tests/conftest.py` now disables implicit memory and redirects any default memory path into a disposable system-temp directory before test-module imports, then repeats the guard per test. The final full run left the live counts unchanged at 62 conversations and 78 messages. The 18 session rows created in earlier runs were preserved; no database rows were deleted.
- The SQLite schema and restart/memory regression suite passed. Citation ID validation is deterministic; it does not prove that every generated claim is semantically entailed by its cited page.

## Automated verification

Final command: `python -m pytest jarvis/tests -q`.

Result: **394 passed, 1 skipped, 1 third-party deprecation warning, and 23 subtests passed**. Coverage includes semantic routing, normal-vs-research behavior, history context, session isolation, offline keyword retrieval, Tavily timeout and failed-call metrics, mocked Brave/Exa/SearXNG responses, primary/fallback selection, result caching, citation ID validation, no-evidence behavior, SQLite restart/integrity behaviors, and existing regressions. The skipped test remains skipped by the project suite. The warning is from Starlette’s deprecated `anyio.abc.BlockingPortal` alias.

| Test | Expected | Actual |
|---|---|---|
| `test_required_semantic_cases` | Conversation stays direct; explicit/latest search delegates; ambiguous reference clarifies or uses provided context. | PASS (12 subcases) |
| `test_c_follow_up_context` | Follow-up uses the prior answer context without unnecessary research. | PASS |
| `test_recent_messages_can_be_scoped_to_one_session` | Session query returns only that session’s messages. | PASS |
| `test_keyword_history_recall_works_when_embeddings_are_unavailable` | Relevant SQLite turns remain available with failed semantic embeddings. | PASS |
| `test_configured_timeout_is_passed_to_tavily_and_failure_is_measured` | SDK receives configured timeout; failed request is counted and timed. | PASS |
| `test_configured_provider_falls_back_only_after_primary_fails` | Fallback is called after primary failure; both attempts are counted. | PASS |
| `test_brave_results_are_normalized_and_timeout_is_applied` | Mocked Brave response maps to the shared result contract with a deadline. | PASS |
| `test_exa_results_are_normalized` | Mocked Exa highlights map to normalized evidence. | PASS |
| `test_searxng_results_are_normalized` | Mocked JSON-enabled SearXNG response maps to normalized evidence. | PASS |
| `test_configured_provider_caches_successful_identical_queries` | Repeat query returns cached results without another provider request. | PASS |
| `test_invalid_model_citations_fall_back_to_extracted_evidence` | Unknown source IDs are not shown as valid citations; verified findings are used. | PASS |
| `test_empty_search_evidence_skips_synthesis` | No evidence means no synthesis call and an honest failed result. | PASS |

Focused checks during implementation also passed, including 41 memory/provider/partial-synthesis tests and 12 provider/partial-synthesis tests.

## Files changed

- `.env.example`
- `jarvis/agents/research/agent.py`
- `jarvis/agents/research/search/__init__.py`
- `jarvis/agents/research/search/providers.py` (new)
- `jarvis/agents/research/search/tavily.py`
- `jarvis/agents/research/synthesizer.py`
- `jarvis/brain/brain.py`
- `jarvis/brain/task_manager.py`
- `jarvis/llm/ollama.py`
- `jarvis/memory/service.py`
- `jarvis/tests/conftest.py` (new; disables implicit live-memory initialization in tests)
- `jarvis/tests/brain/test_safe_memory_architecture.py`
- `jarvis/tests/research/test_partial_synthesis.py`
- `jarvis/tests/research/test_synthesis.py`
- `jarvis/tests/research/test_tavily.py`

## Remaining limits

- Ollama (`localhost:11434`) was unavailable, so live supervisor response quality, general conversation speed, and complete synthesized research could not be evaluated.
- Brave and Exa require credentials; SearXNG requires a reachable JSON-enabled instance. Their adapters were mocked, not live-tested.
- Provider comparisons for result quality and latency require a larger, labeled, same-query benchmark.
- Keyword recall is a fallback, not semantic ranking; it searches a bounded recent message window. Historical queries older than that window depend on the vector index.
- The 18-row increase from the original baseline came from earlier unisolated test runs; the final guarded suite did not add rows. Those rows remain in place by design.
