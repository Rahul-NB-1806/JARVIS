# Jarvis Post-Repair Implementation Audit

**Audit date:** 2026-11-23  
**Scope:** `jarvis/brain/brain.py`, `jarvis/brain/task_manager.py`, `jarvis/main.py`, and `jarvis/tests/brain/test_pasted_conversation_regression.py`, with read-only supporting inspection of the memory service, retriever, and database layer. No working code was modified for this audit.

## Executive finding

The repair added a deterministic pre-router for a short list of phrases. It fixed the exact transcript cases covered by the regression tests, but it is not a semantic conversation-recall system. It mixes in-memory turns with a global recent-event tail, then uses substring matching; session identity, conversational turn pairing, and competing discussions are not resolved. Unmatched messages still fall through to the JEV/Qwen semantic router.

The SQLite change adds an in-call retry loop and corrects when the task ID is marked recorded. Shutdown ordering is improved. Persistence is still best-effort: if all attempts fail, terminal task state prevents a later `_set_task_status()` retry. The regression test mocks the lock error and does not exercise real database contention or shutdown ordering.

## 1. Actual implementation techniques

The new handlers live in [`brain.py`](C:/Users/rahul/OneDrive/Desktop/Jarvis/jarvis/brain/brain.py), in `_handle_conversation_followup()` at lines 505–628. `process()` calls it at lines 347–361 after memory-command handling and before task-status handling and the normal semantic router.

| Handler | Exact implementation | Technique and limits |
|---|---|---|
| Codex answer | `_handle_conversation_followup()`, lines 511–521 | `re.fullmatch` regex after lowercase/whitespace normalization. Deterministic phrase rule; not LLM or retrieval. |
| Acknowledgement | Same function, lines 523–530 | `re.fullmatch` over a small allowlist: `ok/okay good`, `good answer`, `thanks`, `thank you`, `great`; trailing punctuation is tolerated. Deterministic phrase rule. |
| “Why research?” | Same function, lines 532–565 | Regex cue for a few word orders, then deterministic lookup of the most recent in-memory Research task. No semantic attribution or task reference resolution. |
| History intent | Same function, lines 535–539 | Regex cues for `previous/prior/earlier/last` plus a limited set of conversation/discussion words, or “what did we discuss” variants. It accommodates a few hard-coded misspellings. |
| “What happened?” / “What did you find?” | Same function, lines 540–542 and 567–582 | Regex match gated on any in-memory task record, then reports the last task. It does not establish that the question refers to that task. |
| History lookup/response | Same function, lines 584–628 | Deterministic combination of short-term messages and recent SQLite event rows, exact-message deduplication, then substring matching for one extracted topic token. No vector/embedding query in this handler. |
| All other input | `process()`, after line 361; normal routing around lines 385–434 | Hybrid behavior: deterministic rules bypass routing when they match; otherwise memory retrieval and the JEV/Qwen semantic router remain responsible. Thus the app is hybrid, but the new recall path itself is not semantic. |

`MemoryRetriever.should_retrieve()` in `jarvis/memory/retrieve.py:42–54` gates the later memory-recall path, while `MemoryRetriever.recall()` at `:127` uses vector retrieval. That is a separate long-term-memory mechanism. The new history handler runs before that path and does not invoke it.

## 2. Generalization probe

I invoked the actual `_handle_conversation_followup()` function with a read-only phrase probe. “Matched” means the handler returned a direct decision. “Fallback” means it returned `None`, after which `process()` proceeds to the normal semantic router; it does not mean the overall app necessarily fails.

| Variation | Handler result | Assessment |
|---|---|---|
| `Great!` | Conversation acknowledgement | Matches because `great` is on the allowlist; punctuation is accepted. |
| `thanks, that helps` | Fallback | Meaning is not recognized by the deterministic handler. |
| `got it` | Fallback | Despite being a conventional acknowledgement (and listed as trivial by the separate memory retriever), it does not match this handler. |
| `okay` | Fallback | The short acknowledgement rule only matches `okay good`, not standalone `okay`. |
| `recap our chat` | Fallback | No history regex matches. |
| `remind me what we covered about Postman` | Fallback | A natural paraphrase of history recall is not recognized. |
| `what did we discuss about Postman` | Conversation recall | Matches the explicit regex form. |
| `and that?` | Fallback | An elliptical/contextual follow-up is left to semantic routing. |
| `why did you open the browser?` | Fallback | Prior actions other than the narrow “research” wording are not handled. |
| `why did u start a research?` | Task explanation | Matches the phrase regex and picks the most recent Research record. |

This establishes phrase recognition, not generalized understanding, for the new deterministic paths. Fallback cases may still be understood by the LLM router, so they should be tested end-to-end with deterministic model stubs and task-submission assertions before claiming conversational support.

## 3. Conversation retrieval and memory boundaries

The history handler reads:

- `ConversationMemory.get_messages()` for the current process’s short-term message list (`brain.py:584–588`).
- `MemoryService.get_recent_messages(limit=300)` for persisted conversation events (`brain.py:589–598`; service wrapper at `jarvis/memory/service.py:158–160`). This calls `MemoryDB.get_recent_events(session_id=None, ...)`, so it is global across sessions, not scoped to `self.session_id`.
- It excludes the current persisted event by `source_event_id`, but excludes in-memory messages by exact text equality. An older identical user message can therefore be discarded too (`brain.py:584–595`).
- It deduplicates exact `(role, content)` pairs (`brain.py:600–608`), extracts the last `about/abt/on/regarding + token` match (`:610–613`), and selects every message containing that token (`:614–619`). If no topic is extracted, it takes the last six messages (`:615–616`).

This is keyword/substring lookup over a recent event tail plus short-term memory. It is not semantic retrieval and does not use embeddings. Although database events are returned chronologically, the handler does not reconstruct adjacent user/assistant turns or use timestamps/session IDs to join and rank a particular discussion. Same-topic discussions can be mixed, and a topic that appears in unrelated sessions can match. A query with a single common token may select irrelevant messages. A returned set can contain only user messages, only assistant messages, or fragments from different exchanges.

The vector store and semantic embeddings belong to long-term recall in `MemoryService.recall()` / `MemoryRetriever.recall()`; they are not the source of these conversation-history answers. Likewise, task explanation reads `ConversationMemory` task records, not the persistent `tasks` table. These stores and scopes are distinct, despite sharing the word “memory.”

## 4. SQLite, transaction, and shutdown audit

### What changed

- `TaskManager._set_task_status()` in `task_manager.py:784–844` retries `sqlite3.OperationalError` messages containing `locked` up to six total calls, with backoff delays of 0.1, 0.2, 0.4, 0.8, and 1.6 seconds (`:831–840`). The task ID is added to `_recorded_memory_tasks` only after `log_task()` returns successfully (`:833–835`).
- `JarvisBrain.close()` in `brain.py:2160–2180` waits for `task_manager.shutdown(wait=True)` before ending the session and closing the memory service.
- `main.py:119–123` now calls only `brain.close()` in its `finally` block.
- TaskManager’s executor shutdown waits for pending work without cancelling futures (`task_manager.py:846–855`).

### Remaining risks

1. **Outcome loss after exhausted retry.** Task state is set terminal before writing memory (`task_manager.py:736–761`). If all six writes fail, only a warning is logged (`:841–844`). A later `_set_task_status()` exits immediately for terminal tasks (`:742–743`), and there is no durable retry queue. The revised code fixes premature “recorded” marking but not eventual persistence.
2. **Backoff is not a strict time bound.** The cached connection is opened with SQLite `timeout=30.0` in `memory/db.py:275–284`. Each attempt may itself wait on the busy timeout before the explicit backoff, so six attempts can block far longer than the 3.1 seconds of nominal sleeps.
3. **No explicit rollback on this write path.** `MemoryDB.insert_or_replace_task()` in `memory/db.py:571–619` writes the `tasks` row and optional `task_results` row, then commits. The writes are under the DB instance’s `RLock`, and they are atomic on successful commit. There is no exception handler/rollback around this operation. A lock/error during a transaction can leave transaction state on the cached connection before the retry reuses it.
4. **Connection ownership is per `MemoryDB` instance.** `MemoryDB` caches one connection with `check_same_thread=False` and a per-instance `RLock` (`db.py:275–285`). Main passes one `MemoryService` to Brain and TaskManager, and that service shares its `MemoryDB` with the ingestion worker; its methods serialize within that instance. Separate service instances or other processes have separate locks/connections and can still contend on the file. WAL is requested by the schema (`db.py:35`).
5. **Shutdown can wait indefinitely.** `shutdown(wait=True)` drains executor work (`task_manager.py:846–855`), and Python cannot force-stop a hung worker. If `shutdown()` raises, `Brain.close()` logs the error and continues to close memory (`brain.py:2163–2167`), so the ordering guarantee is not hard-enforced in that failure path. MemoryService also leaves its stores open when its ingestion worker fails to stop within its timeout (`service.py:759–777`), which is safer for concurrent access but means close may not complete.

### Integrity and concurrency evidence

I ran a read-only SQLite check against the configured local database at `C:\Users\rahul\.jarvis\memory\memory.db`: `PRAGMA integrity_check` returned **`ok`**, and `PRAGMA journal_mode` returned **`wal`**. This is a point-in-time structural check, not proof that concurrent writes are race-free or that the transcript’s historical lock has been identified. No concurrent reader/writer test was run.

## 5. Regression-test quality

The new file is [`test_pasted_conversation_regression.py`](C:/Users/rahul/OneDrive/Desktop/Jarvis/jarvis/tests/brain/test_pasted_conversation_regression.py). It contains the pasted strings at lines 14–24, but the test does not replay the full conversation: `what is my name` (index 0) is not executed. The Postman “history” is a hard-coded in-memory pair at lines 35–39, not loaded from persistent history or recovered from the user’s prior session. The tests cover exact transcript phrases and a synthetic happy path, not broad intent behavior.

Specific limitations:

- `submit_task.assert_not_called()` checks one TaskManager API only (`:63–65`, `:75–79`); it does not assert the router/model was bypassed, count actual web calls, or detect other delegation paths.
- The task-result test manually seeds an `AgentTaskRecord` (`:83–101`); it does not exercise actual agent completion and task-history hydration.
- The SQLite test mocks `log_task` to raise twice and then succeed (`:103–123`). It calls private `_set_task_status()` using a hand-built task entry. It verifies the retry branch, but not real SQLite locking, rollback, integrity, retry exhaustion, idempotency, or concurrent reads/writes.
- There is no test for `Brain.close()` waiting for a live task before `MemoryService.close()`.
- No test distinguishes two Postman conversations in separate sessions, checks no-history behavior, tests duplicate text in history, or confirms that unrelated global events do not contaminate a result.

The regression file plus existing conversation-routing and TaskManager suites previously passed **25 tests** in this workspace. This audit’s additional phrase probe directly exercised the handler; the live DB integrity check was read-only.

## 6. Fixed causes versus unresolved causes

**Genuinely fixed in the current implementation:**

- Exact acknowledgement, Codex, history, task-result, and “why research” phrases now have deterministic pre-router handling. This prevents those specific transcript inputs from triggering the former research route when the regex matches.
- Task outcome recording no longer marks a task persisted before `log_task()` succeeds; transient lock exceptions get a bounded in-call retry.
- Normal shutdown now waits for task executor work before it ends the session and closes memory.

**Not established or not fully fixed:**

- The original transcript proves an SQLite lock occurred but cannot identify the lock owner. The report/test do not reproduce the original contention source.
- There is no durable retry or operator-visible failure for a task outcome after all attempts fail.
- History recall is not session-aware or discussion-aware; it can return a blended set of same-topic messages.
- Prior-action explanation is not causally grounded: the handler always calls the last Research task a misread and says it should have been treated as conversational feedback (`brain.py:545–565`), even if research had actually been requested correctly. It ignores non-research agents and does not identify a specific task from the question.
- Unsupported phrasings still depend on the semantic router and can regress to LLM misrouting.

## Recommended next improvements

1. Build a dedicated conversation-history query that scopes by session when requested, ranks/selects a specific exchange, and reconstructs paired turns using event IDs/timestamps. Use semantic retrieval only as a candidate finder, then return the source turns as evidence.
2. Resolve “why did you do that?” against a specific task/event and explain the actual request and routing decision; do not label every latest research task a mistake.
3. Replace test-only mocks with tests using a temporary SQLite file and a second real connection holding a write lock. Verify bounded total latency, rollback/recovery, exactly-once task/result rows, integrity, and concurrent readers/writers.
4. Add a shutdown-order test with a blocked task worker and a spy memory service. Define a finite shutdown policy for hung workers and ensure memory is not closed while a writer remains active.
5. Expand the phrase tests into a routing matrix: acknowledgements/paraphrases, history paraphrases, multi-session same-topic discussions, no-history fallback, contextual pronouns, previous file/browser/research actions, valid prior research requests, and ambiguous requests. Assert both decisions and that no specialist/web task was submitted on non-action requests.

## Independent review

ECC `agent-architecture-audit` and `security-review` guidance were applied to the agent routing, context/memory boundaries, task persistence, SQLite operations, and shutdown lifecycle. Three Codex subagents independently audited routing, SQLite/lifecycle, and tests. Their findings agreed with the code inspection above; no subagent changed files.
