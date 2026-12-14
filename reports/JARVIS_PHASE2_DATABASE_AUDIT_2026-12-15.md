# JARVIS Memory Database Audit — 2026-12-15

## Scope and method

The user's SQLite memory database and Chroma index were opened in read-only mode. The audit inspected table counts, integrity checks, session links, and vector source-type/source-ID metadata. It did not read conversation text or modify either store. Repeatable audit code: `jarvis/scripts/read_only_memory_audit.py`.

## SQLite findings

| Record type | Count |
|---|---:|
| Conversations | 62 |
| Conversation messages | 78 |
| Events | 78 |
| Facts | 2 |
| Tasks | 1 |
| Task results | 1 |
| Summaries | 3 |

- `PRAGMA integrity_check`: `ok`.
- Foreign-key violations: 0.
- Messages without a conversation: 0.
- Conversations with no messages: 53 (9 conversations contain the 78 messages).
- The previously recorded baseline was 44 conversations and 78 messages. The 18-row increase consisted of empty sessions; the database itself does not identify the exact test process that created each row. Their clustered timestamps and unchanged transcript count are consistent with earlier tests initializing and closing memory sessions without logging turns.
- SQLite remains the authoritative source for conversation and memory records.

## Chroma vector reconciliation

The `jarvis_memory` collection has 86 records. Chroma metadata was compared with SQLite primary-key sets without reading stored text:

| Source type | SQLite records | Vector records | Missing vectors | Vectors without SQLite source |
|---|---:|---:|---:|---:|
| Events | 78 | 76 | 2 | 0 |
| Facts | 2 | 7 | 0 | 5 |
| Tasks | 1 | 1 | 0 | 0 |
| Summaries | 3 | 2 | 1 | 0 |

The vector index is not fully reconciled: it is missing two event vectors and one summary vector, and contains five fact vectors whose source IDs no longer exist in SQLite. These are derived-index inconsistencies; no cleanup or rebuild was performed. Before any repair, back up the stores and use SQLite IDs as the reconciliation authority.

## Recommendation

Keep the current records intact. If cleanup is desired, first create verified backups, then rebuild or reconcile the Chroma collection from live SQLite records and confirm counts and retrieval quality. The five empty-session excess rows can be reviewed separately; this audit does not establish user value or authorize deletion.
