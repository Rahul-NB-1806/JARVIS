# Jarvis Parallel Audit Report

Date: 2026-11-23

Six independent Codex subagents performed read-only investigations in parallel, in two batches of three. The parent agent consolidated evidence, made all source changes sequentially, and retained responsibility for final decisions. A separate fresh subagent was assigned the post-change ECC code review; its result will be incorporated after completion.

The ECC repository includes agent profiles, including `code-explorer`, `python-reviewer`, `security-reviewer`, and `code-reviewer`. This Codex runtime does not expose those profiles as a direct Agent tool. ECC agent profiles and skills were used as review guidance; native delegation used Codex `collaboration.spawn_agent` and its result/wait interface.

## Audit assignments and findings

| Assignment | Result |
|---|---|
| Supervisor and architecture | Confirmed a scheduler lease race that could permit cross-model overlap; fixed. Confirmed optional JEV routing transmits the message and recent context to a remote service; documented as an explicit privacy boundary. Traced `JarvisBrain.process()` → router → task manager. |
| Agent implementations | Confirmed File LIST/SEARCH leaked metadata for out-of-root file symlinks; fixed and regression-covered. Found Research and File implementations; Coding, Computer, and Phone remain stubs/roadmap entries. |
| Memory and database | Confirmed worker shutdown could clear a live thread reference and close stores underneath it; fixed. Confirmed `limit=0` returned unbounded history; fixed. Flagged a stale-vector update race and advisory retrieval budget as potentials. |
| LLM/provider integration | Confirmed the active Tavily adapter returned a fabricated high-confidence source when no key was configured; fixed. Flagged the adapter timeout as potentially unused pending provider-specific proof. |
| Security | Confirmed user prompts could appear in API exception logs, Brain DEBUG logs, and console request logs; fixed by removing prompt content from those log messages. Confirmed file symlink metadata leak (fixed). Found no runtime shell execution. API auth and loopback binding guards are present. |
| Test and quality | Confirmed root README installed dependencies from a nonexistent root `requirements.txt`, used unittest discovery as the complete test command despite pytest tests, advertised an absent WebSocket endpoint, and reported stale counts/coverage. Corrected those docs. Identified a capability test that unintentionally required live Ollama; it now injects a deterministic route. |

## Evidence and unresolved concerns

- Optional JEV sends user text, up to 6,000 characters of conversation context, and system capabilities in `jarvis/brain/decision_router.py`; this is documented as a remote boundary in README.
- `MemoryRetriever` performs embedding/vector work before checking its retrieval budget. Whether that budget is meant as a hard deadline is not established; it remains a potential performance issue.
- The ingestion worker embeds a snapshot and later marks records embedded by ID. Concurrent fact updates can potentially cause stale vectors; an update-version guard was not included in this repair batch.
- `TavilySearchTool.timeout` is set but the active SDK call does not visibly consume it. The provider SDK's effective timeout behavior was not verified; potential only.
- `JarvisApiServer` accepts `session_id` in chat input but `JarvisBrain.process()` has no session parameter, so API clients may share the server's one in-memory conversation. This requires product/API contract clarification and remains potential.

## Coordination

- First batch: Supervisor/architecture, Agents, Memory/database.
- Second batch: Providers, Security, Testing/quality.
- Final independent code review: fresh Code Reviewer subagent, after implementation and regression tests.
- No delegated agent edited files or ran tests. No commit or push was made.
