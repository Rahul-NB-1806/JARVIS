# Jarvis Memory Root Cause Report

Date: 2026-11-23

## Confirmed causes

1. **Identity answer contradiction and “As”** — `MemoryIntentInterpreter.parse_deterministic()` did not recognize “do u know my name?” (`jarvis/brain/memory_intent.py:301` before this fix), so the request could fall through to memory interpretation and general routing. For recognized identity retrieval, `JarvisBrain._handle_memory_command()` formatted an answer from the profile and then passed it to `llm.generate_text()` (`jarvis/brain/brain.py`, identity retrieval branch). The second model call could contradict or invent details. The configured SQLite database was inspected read only: active identity facts are `User Name: Rahul` and `Preferred Address: Sir`, both confidence 0.7; no active `As` fact exists. The displayed “As” is therefore not supported by the current configured authoritative records; the LLM rewrite is the direct code path that could introduce it.

2. **Combined identity update** — the parser and `MemoryIntent` supported one operation and one `new_value`; ordinary name/address patterns were whole-input anchored. The observed “overwrite this my name is Rahul u can address me as sir” did not map deterministically to two fields and could fall through to a single LLM-selected operation. The address handler rejected an empty or invalid capture.

3. **Duplicate and weak identity records** — `ConversationMemory` passive extraction stored identity facts at default confidence before command handling. The name command then called `ConversationMemory.set_authoritative_name()` and called `MemoryService.set_authoritative_name()` again even though the facade already delegates to that service. `MemoryDB.set_authoritative_name()` inserted a new fact on every call and could leave identical active rows. This explains duplicate low-confidence data and unnecessary writes.

4. **Generic memory-awareness response** — “do u have memory?” had no deterministic response and was routed as a general conversation, so the model returned generic prose instead of Jarvis’s actual capabilities.

5. **Latency** — memory-cued identity/capability questions could invoke memory-intent interpretation, embedding/retrieval, then decision routing. Name updates also made a `generate_text()` call whose result was discarded. Identity retrieval made another LLM call after building a deterministic answer. The broad `name is` memory cue also caused unrelated file clarifications to enter memory interpretation.

## Relevant implementation path

Input enters `JarvisBrain.process()` (`jarvis/brain/brain.py`) → `_handle_memory_command()` → `MemoryIntentInterpreter.interpret()` / `parse_deterministic()` (`jarvis/brain/memory_intent.py`) → `ConversationMemory` (`jarvis/brain/memory.py`) → `MemoryService` (`jarvis/memory/service.py`) → SQLite facts in `MemoryDB` (`jarvis/memory/db.py`). `MemoryRetriever`/`MemoryService.recall_prompt_context()` provide semantic/vector context to the general router (`jarvis/memory/retrieve.py`, `jarvis/memory/service.py`). SQLite is the authoritative profile source; JSON is a short-term snapshot and Chroma is a retrieval index.

## Evidence boundary

The active default database contains Rahul/Sir and no As fact. Both records currently have confidence 0.7 and no `source_event`, consistent with the passive extraction path. This establishes the current profile and rules out an active `As` row in this configured database. It cannot establish which response-generation model behavior or historic database state produced the earlier “As” text; the former identity LLM rewrite is a concrete mechanism capable of producing it.
