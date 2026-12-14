"""Phase F Verification: Agent Event Records.

Tests cover:
1. Agent event insertion and retrieval by event_id.
2. Filtering by agent, task_id, event_type, session_id, and limit ordering.
3. Secret scrubbing on agent event payloads/details.
4. MemoryService API integration (kwargs & record methods, session association).
5. Persistence across process restarts / DB reconnections.
6. Cascade delete / delete_by_id and history reset.
"""

from __future__ import annotations

import gc
import json
import tempfile
from pathlib import Path
from typing import Generator

import pytest

from jarvis.memory.config import MemoryConfig
from jarvis.memory.db import MemoryDB
from jarvis.memory.models import AgentEventRecord
from jarvis.memory.service import MemoryService


@pytest.fixture
def temp_memory_dir() -> Generator[Path, None, None]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        yield Path(td)
    gc.collect()


class TestAgentEventRecords:
    """Phase F test suite for agent event records."""

    def test_agent_event_insert_and_retrieve(self, temp_memory_dir: Path) -> None:
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)
        try:
            event = AgentEventRecord(
                event_id="evt_001",
                agent="research",
                event_type="dispatch",
                task_id="task_001",
                session_id="sess_001",
                details_json=json.dumps({"query": "quantum computing", "step": 1}),
            )
            returned_id = db.insert_agent_event(event)
            assert returned_id == "evt_001"

            # Retrieve by ID
            retrieved = db.get_agent_event("evt_001")
            assert retrieved is not None
            assert retrieved.event_id == "evt_001"
            assert retrieved.agent == "research"
            assert retrieved.event_type == "dispatch"
            assert retrieved.task_id == "task_001"
            assert retrieved.session_id == "sess_001"
            assert retrieved.details["query"] == "quantum computing"

            # Non-existent ID returns None
            assert db.get_agent_event("evt_non_existent") is None
        finally:
            db.close()

    def test_agent_event_filtering(self, temp_memory_dir: Path) -> None:
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)
        try:
            # Insert several distinct events
            events = [
                AgentEventRecord(
                    event_id="e1",
                    agent="research",
                    event_type="lifecycle",
                    task_id="t1",
                    session_id="s1",
                    ts="2026-10-17T10:00:00",
                ),
                AgentEventRecord(
                    event_id="e2",
                    agent="research",
                    event_type="dispatch",
                    task_id="t1",
                    session_id="s1",
                    ts="2026-10-17T10:01:00",
                ),
                AgentEventRecord(
                    event_id="e3",
                    agent="file_op",
                    event_type="dispatch",
                    task_id="t2",
                    session_id="s1",
                    ts="2026-10-17T10:02:00",
                ),
                AgentEventRecord(
                    event_id="e4",
                    agent="research",
                    event_type="error",
                    task_id="t1",
                    session_id="s2",
                    ts="2026-10-17T10:03:00",
                ),
            ]
            for ev in events:
                db.insert_agent_event(ev)

            # Filter by agent
            research_events = db.get_agent_events(agent="research")
            assert len(research_events) == 3
            assert [e.event_id for e in research_events] == ["e4", "e2", "e1"]  # desc order

            # Filter by event_type
            dispatch_events = db.get_agent_events(event_type="dispatch")
            assert len(dispatch_events) == 2
            assert {e.event_id for e in dispatch_events} == {"e2", "e3"}

            # Filter by task_id
            t1_events = db.get_agent_events(task_id="t1")
            assert len(t1_events) == 3
            assert {e.event_id for e in t1_events} == {"e1", "e2", "e4"}

            # Filter by session_id
            s2_events = db.get_agent_events(session_id="s2")
            assert len(s2_events) == 1
            assert s2_events[0].event_id == "e4"

            # Combined filter
            res_disp = db.get_agent_events(agent="research", event_type="dispatch")
            assert len(res_disp) == 1
            assert res_disp[0].event_id == "e2"

            # Limit
            limited = db.get_agent_events(limit=2)
            assert len(limited) == 2
            assert [e.event_id for e in limited] == ["e4", "e3"]
        finally:
            db.close()

    def test_agent_event_secret_redaction(self, temp_memory_dir: Path) -> None:
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path, redact=True)
        try:
            sensitive_payload = {
                "api_key": "sk-1234567890abcdef1234567890abcdef",
                "bearer": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.doNotLeakThis",
                "normal": "regular data",
            }
            ev = AgentEventRecord(
                event_id="sec_01",
                agent="brain",
                event_type="dispatch",
                details_json=json.dumps(sensitive_payload),
            )
            db.insert_agent_event(ev)

            retrieved = db.get_agent_event("sec_01")
            assert retrieved is not None
            assert "sk-1234567890abcdef1234567890abcdef" not in retrieved.details_json
            assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in retrieved.details_json
            assert "[REDACTED_API_KEY]" in retrieved.details_json
            assert "[REDACTED_TOKEN]" in retrieved.details_json
            assert "regular data" in retrieved.details_json
        finally:
            db.close()

    def test_memory_service_api(self, temp_memory_dir: Path) -> None:
        cfg = MemoryConfig(data_dir=temp_memory_dir, enable_background_indexing=False)
        service = MemoryService(cfg)
        try:
            # 1. Log using keyword arguments
            eid1 = service.log_agent_event(
                agent="folder",
                event_type="dispatch",
                task_id="tsk_fld_1",
                details={"action": "list_files", "path": "/docs"},
            )
            assert eid1 is not None

            # 2. Log using an explicit AgentEventRecord
            rec = AgentEventRecord(
                agent="brain",
                event_type="checkpoint",
                task_id="tsk_fld_1",
            )
            rec.details = {"memory_state": "saved"}
            eid2 = service.log_agent_event(rec)
            assert eid2 == rec.event_id

            # 3. Retrieve through service
            events = service.get_agent_events(task_id="tsk_fld_1")
            assert len(events) == 2

            single = service.get_agent_event(eid1)
            assert single is not None
            assert single.agent == "folder"
            assert single.details["action"] == "list_files"
        finally:
            service.close()

    def test_agent_events_persistence_across_restart(self, temp_memory_dir: Path) -> None:
        db_path = temp_memory_dir / "memory.db"
        # First process
        db1 = MemoryDB(db_path)
        try:
            db1.insert_agent_event(
                AgentEventRecord(
                    event_id="persist_01",
                    agent="mobile",
                    event_type="lifecycle",
                    task_id="call_99",
                    details_json=json.dumps({"status": "dialing"}),
                )
            )
        finally:
            db1.close()

        # Second process (simulated restart)
        db2 = MemoryDB(db_path)
        try:
            ev = db2.get_agent_event("persist_01")
            assert ev is not None
            assert ev.agent == "mobile"
            assert ev.event_type == "lifecycle"
            assert ev.details["status"] == "dialing"
        finally:
            db2.close()

    def test_agent_events_deletion_and_history_reset(self, temp_memory_dir: Path) -> None:
        db_path = temp_memory_dir / "memory.db"
        db = MemoryDB(db_path)
        try:
            db.insert_agent_event(
                AgentEventRecord(event_id="del_01", agent="research", event_type="checkpoint")
            )
            db.insert_agent_event(
                AgentEventRecord(event_id="del_02", agent="research", event_type="checkpoint")
            )

            # delete_by_id removes specific event
            deleted = db.delete_by_id("del_01")
            assert deleted is True
            assert db.get_agent_event("del_01") is None
            assert db.get_agent_event("del_02") is not None

            # reset_history_records deletes remaining agent events
            res = db.reset_history_records()
            assert res.get("agent_events_deleted", 0) >= 1
            assert len(db.get_agent_events()) == 0
        finally:
            db.close()
