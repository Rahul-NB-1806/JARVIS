# Jarvis Memory Regression Report

Date: 2026-11-23

## New and updated coverage

`jarvis/tests/brain/test_natural_language_memory.py` now covers:

1. Standalone name save and authoritative correction.
2. Preferred-address updates including “You can address me as Sir.”
3. Combined update from the reproduced “overwrite this … name … address me as” wording.
4. Name and address retrieval after creating a fresh MemoryService/Brain against the same SQLite directory.
5. Conflicting names are superseded; unrelated project/preference memories stay active.
6. One active canonical record and no duplicate historical row after repeating the same name.
7. Provenance via the originating event ID and preservation of the original `created_at` on same-value updates.
8. Clarification when the update target is missing.
9. Identity retrieval is deterministic, makes no LLM/router/retrieval call, and reads the profile once.
10. Direct memory-awareness response with no LLM/router/retrieval call.
11. Short conversational turns skip memory recall.
12. Positive and negated address wording, including “I don't want people to call me Sir.”
13. Atomic rollback when one field of a combined update fails.
14. A production-path integration flow using the default JarvisBrain and real temporary SQLite/Chroma wiring, no mocked LLM, and a restart before retrieval.

## Test outcomes

- Focused identity/memory lifecycle group: **57 passed** across natural language memory, memory bugfixes, live discrepancy, and service tests.
- Full project suite: `python -m pytest jarvis/tests` — **380 passed, 1 skipped, 1 warning** in 76.39 seconds.
- Skip: Windows did not permit creating a real symlink; mocked policy coverage ran.
- Warning: Starlette test client uses a deprecated AnyIO alias.

## Independent review

ECC-guided Codex review found and drove fixes for the negated-address variant and duplicate profile lookup. It approved the final changes with no remaining actionable findings.
