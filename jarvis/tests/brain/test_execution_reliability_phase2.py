"""Phase 2 Verification Tests: Security & Execution Reliability.

Tests cover:
1. Backup and Restore resilience: staging-first validation, safety snapshots, Windows lock handling,
   failure injection during staging, failure injection during swap with complete rollback.
2. TaskManager safe retries and execution reliability: idempotency keys, duplicate submissions,
   concurrent retry race prevention, attempt tracking, max retries limit, retryable vs permanent
   failure classification, cooperative cancellation propagation, and side-effect checkpointing.
"""

import json
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

from jarvis.brain.models import (
    AgentType,
    BrainAction,
    ResourceLimits,
    TaskRequest,
    TaskResult,
)
from jarvis.brain.task_manager import TaskManager
from jarvis.memory.backup import MemoryBackupManager, _compute_sha256, _safe_rmtree, _safe_unlink


class TestBackupRestoreResilience(unittest.TestCase):
    """Verifies staging-first restoration, failure recovery, and Windows file lock safety."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.temp_dir.name)
        self.data_dir = self.base_dir / "memory"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "memory.db"
        self.vector_dir = self.data_dir / "vectors"
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.legacy_json_path = self.base_dir / ".jarvis_memory.json"
        self.backups_dir = self.data_dir / "backups"
        self.backups_dir.mkdir(parents=True, exist_ok=True)

        # Initialize mock live SQLite DB
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("CREATE TABLE facts (id TEXT PRIMARY KEY, value TEXT, superseded_by TEXT)")
        conn.execute("CREATE TABLE events (id TEXT PRIMARY KEY, event TEXT)")
        conn.execute("INSERT INTO facts VALUES ('f1', 'Live Fact 1', NULL)")
        conn.execute("INSERT INTO events VALUES ('e1', 'Live Event 1')")
        conn.commit()
        conn.close()

        # Initialize live vector file
        (self.vector_dir / "index.bin").write_text("live_vector_binary_content", encoding="utf-8")

        # Initialize live legacy JSON
        with open(self.legacy_json_path, "w", encoding="utf-8") as f:
            json.dump({"facts": {"f1": "Live Fact 1"}}, f)

        self.backup_mgr = MemoryBackupManager(
            data_dir=self.data_dir,
            db_filename="memory.db",
            vector_dir_name="vectors",
            legacy_json_path=self.legacy_json_path,
            backups_dir=self.backups_dir,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_backup_creation_and_successful_staged_restoration(self):
        """Test backup creation with checksums and successful staged restoration."""
        # 1. Create a backup
        backup_res = self.backup_mgr.create_backup(backup_name="good_snap", note="Test snap")
        self.assertTrue(backup_res["success"])
        backup_dir = Path(backup_res["backup_dir"])
        self.assertTrue((backup_dir / "manifest.json").is_file())

        # 2. Mutate live state
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("INSERT INTO facts VALUES ('f2', 'Mutated Live Fact', NULL)")
        conn.commit()
        conn.close()
        (self.vector_dir / "index.bin").write_text("mutated_vector_content", encoding="utf-8")
        with open(self.legacy_json_path, "w", encoding="utf-8") as f:
            json.dump({"facts": {"f2": "Mutated Live Fact"}}, f)

        # 3. Restore backup
        restore_res = self.backup_mgr.restore_backup(backup_dir)
        self.assertTrue(restore_res["success"])
        self.assertEqual(restore_res["status"], "SUCCESS")

        # 4. Verify live database restored to initial state
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        cur.execute("SELECT id, value FROM facts")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "f1")

        # 5. Verify live vector and JSON restored
        self.assertEqual((self.vector_dir / "index.bin").read_text(encoding="utf-8"), "live_vector_binary_content")
        with open(self.legacy_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("f1", data["facts"])
        self.assertNotIn("f2", data["facts"])

    def test_staging_failure_leaves_live_files_completely_untouched(self):
        """If failure occurs during staging copy or validation, live files remain untouched."""
        # Create initial verified backup
        backup_res = self.backup_mgr.create_backup("staging_fail_test")
        backup_dir = Path(backup_res["backup_dir"])

        # Mutate live state with a sentinel
        (self.vector_dir / "live_sentinel.txt").write_text("sentinel_untouched", encoding="utf-8")

        # Inject error when staging files
        orig_copy2 = shutil.copy2

        def faulty_copy_staging(src, dst, *args, **kwargs):
            if "_staging_restore_" in str(dst):
                raise IOError("Simulated disk error writing to staging directory")
            return orig_copy2(src, dst, *args, **kwargs)

        with patch("shutil.copy2", side_effect=faulty_copy_staging):
            res = self.backup_mgr.restore_backup(backup_dir)
            self.assertEqual(res["status"], "FAILED")
            self.assertFalse(res["success"])
            self.assertIn("Staging restoration failed", res["reason"])

        # Verify live sentinel remains intact and live data was not touched
        self.assertTrue((self.vector_dir / "live_sentinel.txt").is_file())
        self.assertEqual(
            (self.vector_dir / "live_sentinel.txt").read_text(encoding="utf-8"), "sentinel_untouched"
        )

        # Verify staging directories were cleaned up
        staging_dirs = [p for p in self.backups_dir.iterdir() if "_staging_restore_" in p.name]
        self.assertEqual(len(staging_dirs), 0)

    def test_final_swap_failure_triggers_complete_safety_snapshot_rollback(self):
        """If failure occurs during the final swap into live storage, full rollback recovers live state."""
        # 1. State A: Create backup
        backup_res = self.backup_mgr.create_backup("state_a")
        backup_dir = Path(backup_res["backup_dir"])

        # 2. State B: Live has updated data
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("INSERT INTO facts VALUES ('state_b_fact', 'State B content', NULL)")
        conn.commit()
        conn.close()
        (self.vector_dir / "state_b.txt").write_text("state_b_vectors", encoding="utf-8")

        # 3. Inject error when swapping staged DB into live DB path
        orig_copy2 = shutil.copy2

        def faulty_copy_swap(src, dst, *args, **kwargs):
            if "_staging_restore_" in str(src) and str(dst) == str(self.db_path):
                raise IOError("Simulated disk fault during live swap")
            return orig_copy2(src, dst, *args, **kwargs)

        with patch("shutil.copy2", side_effect=faulty_copy_swap):
            res = self.backup_mgr.restore_backup(backup_dir)
            self.assertEqual(res["status"], "FAILED")
            self.assertTrue(res.get("recovered"))
            self.assertIn("Restoration failed midway", res["reason"])

        # 4. Verify live DB and vector store were recovered to State B from safety snapshot
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        cur.execute("SELECT id FROM facts WHERE id='state_b_fact'")
        row = cur.fetchone()
        conn.close()
        self.assertIsNotNone(row, "Live DB was not restored to pre-restoration State B")
        self.assertTrue((self.vector_dir / "state_b.txt").is_file())

    def test_manifest_checksum_mismatch_rejected_prior_to_staging(self):
        """A corrupted backup file fails checksum verification before staging or touching live files."""
        backup_res = self.backup_mgr.create_backup("tampered_snap")
        backup_dir = Path(backup_res["backup_dir"])

        # Tamper with backup DB file
        with open(backup_dir / "memory.db", "ab") as f:
            f.write(b"\x00\xffCORRUPT_BYTES")

        res = self.backup_mgr.restore_backup(backup_dir)
        self.assertEqual(res["status"], "FAILED")
        self.assertIn("checksum mismatch", res["reason"].lower())

    def test_windows_safe_unlink_and_rmtree(self):
        """Verify Windows lock retry helpers handle temporary contention and unlink files cleanly."""
        test_file = self.base_dir / "lock_test.txt"
        test_file.write_text("test_lock", encoding="utf-8")

        # Unlink succeeds
        _safe_unlink(test_file)
        self.assertFalse(test_file.is_file())

        # Calling on nonexistent file does not raise
        _safe_unlink(test_file)

        # Test safe rmtree
        test_subdir = self.base_dir / "lock_subdir"
        test_subdir.mkdir()
        (test_subdir / "sub.txt").write_text("content", encoding="utf-8")
        _safe_rmtree(test_subdir)
        self.assertFalse(test_subdir.is_dir())


class ControlledAgent:
    """Helper agent allowing deterministic synchronization for concurrency and cancellation tests."""

    def __init__(self, error: Optional[str] = None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.error = error

    def research(self, task: str):
        self.started.set()
        if not self.release.is_set():
            self.release.wait(timeout=5.0)
        if self.error:
            raise RuntimeError(self.error)
        return {"status": "SUFFICIENT", "report": "controlled research output"}


class TestTaskManagerPhase2(unittest.TestCase):
    """Verifies TaskManager retry safety, idempotency, failure classification, and cancellation."""

    def setUp(self):
        self.limits = ResourceLimits(
            max_concurrent_research=2,
            max_concurrent_coding=1,
            default_timeout_seconds=30,
        )
        self.tm = TaskManager(resource_limits=self.limits)

    def tearDown(self):
        self.tm._executor.shutdown(wait=False, cancel_futures=True)

    def wait_for_status(self, task_id: str, expected_status: str, timeout: float = 3.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            st = self.tm.get_task_status(task_id)
            if st and st["status"] == expected_status:
                return st
            time.sleep(0.02)
        actual = self.tm.get_task_status(task_id)
        self.fail(f"Task {task_id} did not reach {expected_status}; current status is {actual}")

    def test_idempotent_task_submission(self):
        """Submitting tasks with the same idempotency_key returns existing TaskResult without rerun."""
        req1 = TaskRequest(
            task_id="task_idem_1",
            user_input="Research quantum computing",
            task_description="Research quantum computing",
            agent=AgentType.NONE,
            action=BrainAction.RESPOND,
            idempotency_key="unique_idem_key_42",
        )
        res1 = self.tm.submit_task(req1)
        self.assertEqual(res1.task_id, "task_idem_1")

        # Second submission with same idempotency key but different task_id
        req2 = TaskRequest(
            task_id="task_idem_2_different",
            user_input="Research quantum computing",
            task_description="Research quantum computing",
            agent=AgentType.NONE,
            action=BrainAction.RESPOND,
            idempotency_key="unique_idem_key_42",
        )
        res2 = self.tm.submit_task(req2)
        # Must map to first task ID and return existing result
        self.assertEqual(res2.task_id, "task_idem_1")

    def test_failure_classification_retryable_vs_permanent(self):
        """TaskManager correctly classifies transient errors as retryable and logical errors as permanent."""
        # 1. Permanent failures
        ret, reason = self.tm.classify_failure(NotImplementedError("Coding Agent not implemented"))
        self.assertFalse(ret)
        self.assertEqual(reason, "NOT_IMPLEMENTED")

        ret, reason = self.tm.classify_failure(ValueError("Invalid user input parameter"))
        self.assertFalse(ret)
        self.assertEqual(reason, "VALIDATION_OR_LOGIC_ERROR")

        ret, reason = self.tm.classify_failure(Exception("Task cancelled by user"))
        self.assertFalse(ret)
        self.assertEqual(reason, "CANCELLED")

        # 2. Retryable failures
        ret, reason = self.tm.classify_failure(TimeoutError("Connection to Ollama timed out"))
        self.assertTrue(ret)
        self.assertEqual(reason, "TRANSIENT_NETWORK_OR_TIMEOUT")

        ret, reason = self.tm.classify_failure(ConnectionError("Failed to establish a new connection"))
        self.assertTrue(ret)
        self.assertEqual(reason, "TRANSIENT_NETWORK_OR_TIMEOUT")

        ret, reason = self.tm.classify_failure(RuntimeError("HTTP 429 Too Many Requests"))
        self.assertTrue(ret)
        self.assertEqual(reason, "TRANSIENT_NETWORK_OR_TIMEOUT")

    def test_attempt_counting_and_max_retries_enforcement(self):
        """TaskManager tracks attempt numbers and rejects retries exceeding max_retries."""
        agent = ControlledAgent(error="Connection to Ollama timed out")
        agent.release.set()  # Don't block, fail immediately

        req = TaskRequest(
            task_id="task_retry_limit",
            user_input="Test task",
            task_description="Test task",
            agent=AgentType.RESEARCH,
            action=BrainAction.DELEGATE,
            max_retries=2,
            context={"research_agent": agent},
        )
        self.tm.submit_task(req)

        # Wait for Attempt 1 to fail
        st1 = self.wait_for_status("task_retry_limit", "FAILED")
        self.assertEqual(st1["attempts"], 1)
        self.assertTrue(st1["retryable"])
        self.assertEqual(st1["failure_reason"], "TRANSIENT_NETWORK_OR_TIMEOUT")

        # Retry 1 (Attempt 2)
        r1 = self.tm.retry_task("task_retry_limit")
        self.assertIsNotNone(r1)
        self.assertEqual(r1.attempts, 2)
        st2 = self.wait_for_status("task_retry_limit", "FAILED")
        self.assertEqual(st2["attempts"], 2)

        # Retry 2 (Attempt 3)
        r2 = self.tm.retry_task("task_retry_limit")
        self.assertIsNotNone(r2)
        self.assertEqual(r2.attempts, 3)
        st3 = self.wait_for_status("task_retry_limit", "FAILED")
        self.assertEqual(st3["attempts"], 3)

        # Retry 3 exceeds max_retries=2 (total attempts allowed: 1 + 2 = 3) -> rejected
        r3 = self.tm.retry_task("task_retry_limit")
        self.assertIsNone(r3, "Retry exceeding max_retries was not rejected")

    def test_permanent_failure_cannot_be_retried(self):
        """Tasks failing with permanent non-retryable errors are rejected from retry."""
        req = TaskRequest(
            task_id="task_permanent_fail",
            user_input="Test task",
            task_description="Test task",
            agent=AgentType.CODING,
            action=BrainAction.RESPOND,
        )
        self.tm.submit_task(req)
        st = self.wait_for_status("task_permanent_fail", "FAILED")
        self.assertFalse(st["retryable"])
        self.assertEqual(st["failure_reason"], "NOT_IMPLEMENTED")

        # Retry must be rejected
        retry_res = self.tm.retry_task("task_permanent_fail")
        self.assertIsNone(retry_res)

    def test_concurrent_retry_race_prevention(self):
        """Concurrent calls to retry_task for the same task ID cannot execute twice."""
        agent = ControlledAgent(error="Connection to Ollama timed out")
        agent.release.set()

        req = TaskRequest(
            task_id="task_race_1",
            user_input="Test task",
            task_description="Test task",
            agent=AgentType.RESEARCH,
            action=BrainAction.DELEGATE,
            max_retries=5,
            context={"research_agent": agent},
        )
        self.tm.submit_task(req)
        self.wait_for_status("task_race_1", "FAILED")

        results = []
        barrier = threading.Barrier(5)

        def worker():
            barrier.wait()
            res = self.tm.retry_task("task_race_1")
            results.append(res)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Exactly ONE retry must have succeeded (status QUEUED), others rejected (None)
        successful_retries = [r for r in results if r is not None and r.status == "QUEUED"]
        self.assertEqual(len(successful_retries), 1)

    def test_cancellation_event_propagation(self):
        """Cancelling a running task signals the task's cancel_event and transitions to CANCELLED."""
        agent = ControlledAgent()
        req = TaskRequest(
            task_id="task_cancel_test",
            user_input="Long running task",
            task_description="Long running task",
            agent=AgentType.RESEARCH,
            action=BrainAction.DELEGATE,
            context={"research_agent": agent},
        )
        self.tm.submit_task(req)

        # Wait until agent has started and is running
        started = agent.started.wait(timeout=3.0)
        self.assertTrue(started, "Agent did not start within timeout")

        cancel_event = self.tm._cancel_events.get("task_cancel_test")
        self.assertIsNotNone(cancel_event)
        self.assertFalse(cancel_event.is_set())

        # Cancel the running task
        cancelled = self.tm.cancel_task("task_cancel_test")
        self.assertTrue(cancelled)
        self.assertTrue(cancel_event.is_set())

        status = self.tm.get_task_status("task_cancel_test")
        self.assertEqual(status["status"], "CANCELLED")

        # Unblock worker thread to finish cleanly
        agent.release.set()

    def test_side_effect_checkpointing_prevents_duplicate_actions(self):
        """Side-effect checkpoints recorded during an attempt are preserved and queried."""
        agent = ControlledAgent(error="Connection timed out")
        agent.release.set()

        req = TaskRequest(
            task_id="task_side_effect_1",
            user_input="Send notification and research",
            task_description="Send notification and research",
            agent=AgentType.RESEARCH,
            action=BrainAction.DELEGATE,
            context={"research_agent": agent},
        )
        self.tm.submit_task(req)

        self.assertFalse(self.tm.is_side_effect_completed("task_side_effect_1", "email_notification_sent"))

        # Record completed side effect
        self.tm.record_side_effect("task_side_effect_1", "email_notification_sent")
        self.assertTrue(self.tm.is_side_effect_completed("task_side_effect_1", "email_notification_sent"))

        # Wait for failure
        self.wait_for_status("task_side_effect_1", "FAILED")

        # Retry
        self.tm.retry_task("task_side_effect_1")

        # Completed side effect checkpoint must persist across retries
        self.assertTrue(
            self.tm.is_side_effect_completed("task_side_effect_1", "email_notification_sent"),
            "Side effect checkpoint was lost during retry",
        )


if __name__ == "__main__":
    unittest.main()

