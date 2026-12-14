# Jarvis Memory Fix Report

Date: 2026-11-23

## Changes made

- Added deterministic “do you know my name?” parsing and direct profile answers. Identity responses no longer go through a generative rewrite; the name query reads the profile once.
- Added a direct memory-capability answer for “do u have memory?” that describes explicit facts, name/address, preferences, and interaction rules.
- Added structured `SET_IDENTITY_PROFILE` intent fields for name and preferred address, deterministic parsing of combined requests, indirect address wording, and clarification for an incomplete name update.
- Added negation checks in both deterministic parsing and passive extraction so “I don't want you to call me Sir” cannot store Sir as the preferred address.
- Added `MemoryDB._set_authoritative_identity_fact()` to canonicalize same-valued name/address facts in place, preserve `created_at`, refresh `updated_at` and provenance, and supersede conflicting records. Repeating the same name now reuses one fact row.
- Added atomic SQLite combined-profile updates with rollback if either identity field fails.
- Threaded the originating user turn ID (`source_event`) into authoritative name/address facts. Removed duplicate facade/service writes and the discarded LLM call after name updates.
- Narrowed the memory-intent cue that treated any “name is” phrase as a user memory request. File/task clarifications with object names no longer invoke memory interpretation.
- Skipped full memory retrieval for the existing small-talk trivial-query set; simple requests avoid facts lookup, embedding, and vector search.
- Updated/add regression coverage in `jarvis/tests/brain/test_natural_language_memory.py`, and updated earlier tests for the direct identity response and new acknowledgments.

## User data handling

The configured live database was queried read only to verify the active identity profile. No live profile records were changed. Repair verification and persistence/restart tests use isolated temporary databases.

## Verification summary

- Production-path integration with default `JarvisBrain`, `MemoryService`, SQLite, and vector-store configuration persisted name and preferred address across restart without calling the LLM.
- Independent review approved the final changes with no remaining actionable findings.
- Full suite: 380 passed, 1 skipped, 1 warning. See `JARVIS_MEMORY_REGRESSION_REPORT.md`.
