# Jarvis Architecture Audit

Date: 2026-11-23

## Scope

Audited the source under `jarvis/`, root scripts and tests, runtime requirements, `.env.example`, and README claims. The workspace directory has no `.git` metadata, so this audit does not rely on repository history or a Git diff. No secrets from `.env` were inspected or copied into reports.

## Current system shape

Jarvis is a Python backend and CLI, not a complete desktop/web product in this checkout. The active stack is FastAPI, Pydantic, local Ollama clients, SQLite, Chroma, and Python background threads. No frontend source, dashboard package, WebSocket route, Phone Agent, Computer Agent, or Coding Agent implementation is present. The README's web dashboard and WebSocket descriptions were stale; REST-only documentation was corrected.

### Main components

| Component | Current implementation |
|---|---|
| Entry points | `jarvis/main.py` starts the CLI and initializes config, `MemoryService`, migration, router, and `JarvisBrain`. `jarvis/api/server.py` exposes a FastAPI app and CLI server. |
| Supervisor | `jarvis/brain/brain.py` coordinates routing, short/long-term context, direct responses, task delegation, and synthesis. `decision_router.py` uses JEV when a key is configured and Qwen semantic interpretation otherwise/for validation. |
| Planning and execution | `BrainPlanner`, `ResultEvaluator`, and `TaskManager` coordinate requests. `TaskManager` uses a thread pool, per-agent semaphores, cancellation, retries, task status, and timeouts. |
| Research | `jarvis/agents/research/` includes routing, planning, Tavily search, Ollama analysis/evaluation, source evidence, synthesis, and state. It needs external Tavily search credentials for real web results. |
| File operations | `jarvis/agents/file/` implements read/list/search/write/copy/move/rename/metadata and PDF reading. `FileSecurityPolicy` confines paths to allowed roots and rejects unsafe symlink targets. |
| Other agents | `TaskManager` has response stubs for Coding, Computer, and Phone; no implementation directories exist. These are roadmap capabilities, not active agents. |
| Memory | `jarvis/memory/` stores authoritative records in SQLite, vectors in Chroma, creates embeddings with Ollama, and runs asynchronous ingestion. `MemoryService` exposes retrieval, facts, sessions, interaction data, and shutdown. |
| Model execution | Brain and research Ollama calls use `ModelScheduler`. Embedding calls were missing from that arbiter; they now acquire the background priority. Scheduler leases are now serialized to preserve the cross-model exclusion invariant. |
| API | REST routes cover chat, health, tasks, task cancel/retry, and memory. Sensitive routes require an API key unless local unauthenticated development is explicitly enabled. Host binding defaults to loopback. No `/ws/chat` endpoint exists. |
| Communication | Voice-to-text and text-to-speech modules exist but are not wired into the CLI/API request lifecycle in this repository. |
| Configuration | `jarvis/common/config.py`, `jarvis/memory/config.py`, and root/package `.env.example` files use environment variables; default model names are centralized. Runtime dependencies are in `jarvis/requirements.txt`. |
| Tests | `jarvis/tests/` mixes `unittest.TestCase` and pytest functions. Running unittest discovery alone misses pytest-style functions. The README now documents pytest. |

## Request lifecycle

```text
CLI (`jarvis/main.py`) or REST (`jarvis/api/server.py`)
  → request validation / API authentication
  → `JarvisBrain.process()` interaction rules and pending file flow
  → memory retrieval and conversation/task context assembly
  → `DecisionRouter.classify()` (local Qwen; optional external JEV)
  → route translated to `BrainDecision`
  → direct response or `TaskManager` background task
      → Research Agent (Ollama + Tavily) or File Agent (confined filesystem)
  → result evaluation/synthesis and memory persistence
  → CLI text or REST JSON response
```

The actual flow has deterministic interaction-rule and multi-turn file handling before semantic routing. File and Research are the only active specialized agents. Coding/Computer/Phone routes are marked unavailable. Background memory indexing is independent of request completion.

## Privacy and product wording

Qwen inference is local through Ollama. Tavily is an external web-search service. If `JEV_API_KEY` is configured, the router sends the user message, up to 6,000 characters of conversation context, and system capability context to the external JEV endpoint. The README now describes these optional network boundaries instead of promising that all reasoning is cloud-free.

## Findings reflected in code changes

- Same-model inference could overlap and clear one another's scheduler state, allowing a different model to overlap. The scheduler now serializes inference calls; embedding requests join as background priority.
- An unset Tavily key created a fake high-confidence source. Missing credentials now produce a clear `TavilySearchError`.
- File LIST/SEARCH followed outside-root file symlinks for metadata. Those entries are now omitted after policy validation.
- Ingestion shutdown could forget a still-running worker and close its database/vector stores. Shutdown now preserves the live thread reference and leaves stores open until the worker exits.
- Chat error logs and Brain request logs included raw user text. They now log no prompt contents.
- `get_session_messages(limit=0)` returned full history; zero is now treated as a zero-row limit and negative limits are rejected.
- Setup and test instructions were corrected, including the stale WebSocket claim and hardcoded historical test counts.

## Operational limitations

- Local Ollama was unavailable during the first complete test run; one test incorrectly assumed it was online. The test now uses a deterministic route fixture. The complete rerun is in progress.
- Windows did not permit creation of a real file symlink in the integration test, so that case is skipped on this machine. A deterministic mocked policy test covers shallow list, recursive list, and search omission paths.
- The workspace has no `.git` directory; change history and a repository-scoped diff are unavailable.
