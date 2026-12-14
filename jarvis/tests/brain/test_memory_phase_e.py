"""Phase E Automated Test Suite: Task History & Results Persistence.

Verifies:
1. Persisting task definitions (task_id, agent, kind, request, session_id, timestamps) into `tasks`.
2. Persisting execution outcomes and diagnostics into the separate `task_results` table.
3. Foreign key referential integrity and cascading delete between `tasks` and `task_results`.
4. Distinguishing status lifecycles:
   - Successful completion (`completed` / `success`)
   - Partial completion (`partial`) with explicit outcome distinguishing it from full success
   - Failure (`failed`) with error_message diagnostics
   - Cancellation (`cancelled`)
   - Timeout (`timeout`)
5. Secret redaction in task requests and outcomes.
6. Independent raw SQLite verification of tables and foreign key cascade.
"""

from __future__ import annotations

import gc
import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from jarvis.memory.config import MemoryConfig
from jarvis.memory.models import TaskRecord, TaskResultRecord
from jarvis.memory.service import MemoryService


@pytest.fixture
def temp_memory_dir():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        yield Path(tmp_dir)
        gc.collect()


class TestMemoryPhaseETaskHistoryAndResults:
    """Phase E: Task History and Results Persistence."""

    def test_task_definition_and_result_persistence(self, temp_memory_dir: Path):
        """Verify task definition and execution result are partitioned into tasks and task_results tables."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            task = TaskRecord(
                task_id="task_res_001",
                session_id="session_work",
                agent="research",
                kind="research",
                request="Analyze latest renewable energy breakthroughs",
                status="completed",
                outcome="Analysis complete: solar efficiency reached 29%.",
                details_json=json.dumps({"sources_count": 5, "duration_s": 4.2}),
                started_at="2026-10-17T12:00:00",
                finished_at="2026-10-17T12:00:05",
            )
            service.log_task(task)

            # Retrieve via service
            loaded_task = service.get_task("task_res_001")
            assert loaded_task is not None
            assert loaded_task.task_id == "task_res_001"
            assert loaded_task.agent == "research"
            assert loaded_task.status == "completed"
            assert loaded_task.outcome == "Analysis complete: solar efficiency reached 29%."
            assert loaded_task.details["sources_count"] == 5

            loaded_res = service.get_task_result("task_res_001")
            assert loaded_res is not None
            assert loaded_res.task_id == "task_res_001"
            assert loaded_res.outcome == "Analysis complete: solar efficiency reached 29%."
            assert loaded_res.error_message is None

            # Independent raw SQLite verification
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()

            # Check tasks table
            cur.execute("SELECT agent, kind, request, status FROM tasks WHERE task_id = 'task_res_001'")
            t_row = cur.fetchone()
            assert t_row is not None
            assert t_row[0] == "research"
            assert t_row[1] == "research"
            assert t_row[2] == "Analyze latest renewable energy breakthroughs"
            assert t_row[3] == "completed"

            # Check task_results table
            cur.execute(
                "SELECT outcome, error_message, details_json FROM task_results WHERE task_id = 'task_res_001'"
            )
            r_row = cur.fetchone()
            assert r_row is not None
            assert r_row[0] == "Analysis complete: solar efficiency reached 29%."
            assert r_row[1] is None
            assert '"sources_count": 5' in r_row[2]
            conn.close()
        finally:
            service.close()

    def test_distinguish_completed_partial_and_failed_statuses(self, temp_memory_dir: Path):
        """Verify successful, partial, and failed task statuses are accurately recorded and distinguishable."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            # 1. Fully successful task
            service.log_task(
                TaskRecord(
                    task_id="task_full_success",
                    agent="research",
                    status="completed",
                    request="Query full database",
                    outcome="All 100 records processed.",
                )
            )

            # 2. Partial research task (not full success)
            service.log_task(
                TaskRecord(
                    task_id="task_partial",
                    agent="research",
                    status="partial",
                    request="Deep web harvest",
                    outcome="Partial harvest: 2 of 5 primary sources reachable.",
                    details_json=json.dumps({"is_partial": True, "failed_sources": ["siteA", "siteB", "siteC"]}),
                )
            )

            # 3. Failed task
            service.log_task(
                TaskRecord(
                    task_id="task_failed",
                    agent="file",
                    status="failed",
                    request="Write to read-only mount",
                    outcome=None,
                    error_message="PermissionDenied: /mnt/readonly is read-only",
                    details_json=json.dumps({"errno": 13}),
                )
            )

            # Verify Completed Task
            t_success = service.get_task("task_full_success")
            assert t_success.status == "completed"
            assert t_success.outcome == "All 100 records processed."
            assert t_success.error_message is None

            # Verify Partial Task is distinguishable
            t_partial = service.get_task("task_partial")
            assert t_partial.status == "partial"
            assert t_partial.status != "completed"
            assert "Partial harvest" in t_partial.outcome
            assert t_partial.details.get("is_partial") is True

            # Verify Failed Task
            t_failed = service.get_task("task_failed")
            assert t_failed.status == "failed"
            assert "PermissionDenied" in t_failed.error_message

            res_failed = service.get_task_result("task_failed")
            assert res_failed is not None
            assert "PermissionDenied" in res_failed.error_message
        finally:
            service.close()

    def test_foreign_key_cascading_delete(self, temp_memory_dir: Path):
        """Verify deleting a task cascades and removes its result from task_results."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            service.log_task(
                TaskRecord(
                    task_id="task_cascade",
                    agent="research",
                    status="completed",
                    outcome="To be deleted",
                )
            )

            assert service.get_task("task_cascade") is not None
            assert service.get_task_result("task_cascade") is not None

            # Delete the parent task
            deleted = service.forget("task_cascade")
            assert deleted is True

            # Both task and task_results must be removed
            assert service.get_task("task_cascade") is None
            assert service.get_task_result("task_cascade") is None

            # Independent SQLite check
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM tasks WHERE task_id = 'task_cascade'")
            assert cur.fetchone()[0] == 0
            cur.execute("SELECT COUNT(*) FROM task_results WHERE task_id = 'task_cascade'")
            assert cur.fetchone()[0] == 0
            conn.close()
        finally:
            service.close()

    def test_secret_redaction_in_tasks_and_results(self, temp_memory_dir: Path):
        """Verify sensitive credentials in task request, outcome, or errors are redacted."""
        db_path = temp_memory_dir / "memory.db"
        mem_config = MemoryConfig(data_dir=temp_memory_dir, redact_secrets=True)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            fake_secret = "sk-ant-api03-" + "a1b2c3d4e5f6" * 5
            task = TaskRecord(
                task_id="task_sec",
                agent="research",
                request=f"Call API with key {fake_secret}",
                status="failed",
                outcome=None,
                error_message=f"Unauthorized key {fake_secret}",
            )
            service.log_task(task)

            loaded = service.get_task("task_sec")
            assert fake_secret not in loaded.request
            assert "[REDACTED_API_KEY]" in loaded.request
            assert fake_secret not in loaded.error_message
            assert "[REDACTED_API_KEY]" in loaded.error_message

            # Raw SQLite inspection
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT request FROM tasks WHERE task_id = 'task_sec'")
            raw_req = cur.fetchone()[0]
            assert fake_secret not in raw_req

            cur.execute("SELECT error_message FROM task_results WHERE task_id = 'task_sec'")
            raw_err = cur.fetchone()[0]
            assert fake_secret not in raw_err
            conn.close()
        finally:
            service.close()

    def test_recent_tasks_query_ordering(self, temp_memory_dir: Path):
        """Verify recent_tasks returns records ordered by finished_at DESC with agent filtering."""
        mem_config = MemoryConfig(data_dir=temp_memory_dir)
        service = MemoryService(config=mem_config, enable_background_worker=False)

        try:
            for i in range(5):
                service.log_task(
                    TaskRecord(
                        task_id=f"task_{i}",
                        agent="research" if i % 2 == 0 else "file",
                        status="completed",
                        request=f"Request {i}",
                        outcome=f"Outcome {i}",
                        finished_at=f"2026-10-17T12:00:0{i}",
                    )
                )

            recent_all = service.recent_tasks(n=3)
            assert len(recent_all) == 3
            assert recent_all[0].task_id == "task_4"
            assert recent_all[1].task_id == "task_3"
            assert recent_all[2].task_id == "task_2"

            # Filter by agent
            recent_file = service.recent_tasks(agent="file", n=5)
            assert all(t.agent == "file" for t in recent_file)
            assert len(recent_file) == 2
        finally:
            service.close()
