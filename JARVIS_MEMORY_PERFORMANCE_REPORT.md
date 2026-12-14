# Jarvis Memory Performance Report

Date: 2026-11-23

## Baseline from the reproduced terminal session

| Stage | Reported time |
|---|---:|
| Memory retrieval | 2.65–3.61 s |
| Intent interpretation | 0.39–4.74 s |
| Total processing | 2.99–7.67 s |

The code path allowed sequential intent LLM interpretation, embedding/vector retrieval, then general decision routing for memory-cued questions that had no deterministic handler. A user-name update additionally made an unused LLM generation call. Identity retrieval rewrote the deterministic profile answer through another LLM call.

## Post-fix measurement

The production `JarvisBrain`, SQLite `MemoryService`, and vector-store wiring were exercised against an isolated temporary data directory, with the default LLM adapter present and not called for deterministic memory operations. Captured Brain stage logs showed:

| Request | Total/memory-command time |
|---|---:|
| Set name | 5.5 ms |
| Set preferred address | 1.8 ms |
| Combined profile update | 14.3 ms |
| Retrieve name after restart | 0.5 ms |
| Retrieve preferred address after restart | 0.3 ms |
| Memory capability question | 0.2 ms |

For these direct memory paths, memory retrieval and decision intent interpretation stages are absent; the direct answer tests also assert no router, recall, or LLM generation call. An exact `How are you?` test confirms the Brain skips `recall_prompt_context()` altogether. These timings are from one local run, not a general latency guarantee.

## Remaining performance boundary

Ordinary non-trivial questions still use the general decision router when needed to answer them. This repair removes redundant memory interpretation/retrieval and identity generation from the reported memory paths; it does not replace the model needed for open-ended conversation.
