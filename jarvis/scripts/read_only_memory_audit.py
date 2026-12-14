"""Read-only count and index reconciliation for the local Jarvis memory stores."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def _readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=5)


def main() -> None:
    root = Path.home() / ".jarvis" / "memory"
    db = _readonly(root / "memory.db")
    db.row_factory = sqlite3.Row
    counts = {
        table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in (
            "conversations", "conversation_messages", "events", "facts",
            "tasks", "task_results", "summaries",
        )
    }
    empty_sessions = db.execute(
        "SELECT COUNT(*) FROM conversations c LEFT JOIN conversation_messages m USING(session_id) "
        "WHERE m.session_id IS NULL"
    ).fetchone()[0]
    orphan_messages = db.execute(
        "SELECT COUNT(*) FROM conversation_messages m LEFT JOIN conversations c USING(session_id) "
        "WHERE c.session_id IS NULL"
    ).fetchone()[0]
    sql_ids = {
        "events": {row[0] for row in db.execute("SELECT event_id FROM events")},
        "facts": {row[0] for row in db.execute("SELECT fact_id FROM facts")},
        "tasks": {row[0] for row in db.execute("SELECT task_id FROM tasks")},
        "summaries": {row[0] for row in db.execute("SELECT summary_id FROM summaries")},
    }

    vectors = _readonly(root / "chroma" / "chroma.sqlite3")
    metadata = vectors.execute(
        "SELECT e.embedding_id, t.string_value AS source_table, s.string_value AS source_id "
        "FROM embeddings e "
        "LEFT JOIN embedding_metadata t ON t.id=e.id AND t.key='source_table' "
        "LEFT JOIN embedding_metadata s ON s.id=e.id AND s.key='source_id'"
    ).fetchall()
    vector_ids: dict[str, set[str]] = {}
    for _embedding_id, table, source_id in metadata:
        if table and source_id:
            vector_ids.setdefault(table, set()).add(source_id)

    reconciliation = {}
    for table, ids in sql_ids.items():
        indexed = vector_ids.get(table, set())
        reconciliation[table] = {
            "sqlite_records": len(ids),
            "vector_records": len(indexed),
            "missing_from_vector_index": len(ids - indexed),
            "vector_ids_without_sql_record": len(indexed - ids),
        }

    result = {
        "database": str(root / "memory.db"),
        "integrity_check": db.execute("PRAGMA integrity_check").fetchone()[0],
        "foreign_key_violations": len(db.execute("PRAGMA foreign_key_check").fetchall()),
        "counts": counts,
        "empty_sessions": empty_sessions,
        "orphan_messages": orphan_messages,
        "vector_total": vectors.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0],
        "vector_reconciliation": reconciliation,
        "writes_performed": False,
    }
    print(json.dumps(result, indent=2))
    vectors.close()
    db.close()


if __name__ == "__main__":
    main()
