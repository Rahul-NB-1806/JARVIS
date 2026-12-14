"""Task lifecycle, background execution, timeout, and cancellation coverage."""

import threading
import time
import unittest
from types import SimpleNamespace

from jarvis.brain.models import AgentType, BrainAction, ResourceLimits, TaskRequest
from jarvis.brain.task_manager import TaskManager


class FakeResearchAgent:
    def __init__(self, report="research complete", error=None, started=None, release=None,
                 status="SUFFICIENT", findings=None, sources=None):
        self.report = report
        self.error = error
        self.started = started
        self.release = release
        self.status = status
        self.findings = findings or []
        self.sources = sources or []

    def research(self, task):
        if self.started:
            self.started.set()
        if self.release:
            self.release.wait(5)
        if self.error:
            raise RuntimeError(self.error)
        return SimpleNamespace(status=self.status, report=self.report,
                               findings=self.findings, sources=self.sources)


class TestTaskManagerBackground(unittest.TestCase):
    def setUp(self):
        self.manager = TaskManager(ResourceLimits(max_concurrent_research=1, default_timeout_seconds=30))

    def tearDown(self):
        self.manager._executor.shutdown(wait=True, cancel_futures=True)

    def submit(self, task_id, agent, timeout=10):
        return self.manager.submit_task(TaskRequest(
            task_id=task_id,
            user_input="research this",
            agent=AgentType.RESEARCH,
            action=BrainAction.DELEGATE,
            task_description="research this",
            timeout_seconds=timeout,
            context={"research_agent": agent},
        ))

    def wait_for(self, task_id, expected, timeout=4):
        deadline = time.time() + timeout
        while time.time() < deadline:
            status = self.manager.get_task_status(task_id)
            if status and status["status"] == expected:
                return status
            time.sleep(0.02)
        self.fail(f"Task {task_id} did not reach {expected}: {self.manager.get_task_status(task_id)}")

    def test_research_runs_in_background_and_returns_result(self):
        started, release = threading.Event(), threading.Event()
        result = self.submit("task-background", FakeResearchAgent(started=started, release=release))
        self.assertEqual(result.status, "QUEUED")
        self.assertTrue(started.wait(1))
        self.assertEqual(self.manager.get_task_status("task-background")["status"], "RUNNING")
        release.set()
        self.wait_for("task-background", "COMPLETED")
        self.assertEqual(self.manager.get_task_result("task-background").result, "research complete")

    def test_agent_exception_marks_task_failed(self):
        self.submit("task-failed", FakeResearchAgent(error="network unavailable"))
        status = self.wait_for("task-failed", "FAILED")
        self.assertIn("network unavailable", status["error"])

    def test_partial_research_report_is_preserved_as_task_result(self):
        self.submit("task-partial", FakeResearchAgent(
            report="Collected findings with citations.",
            status="PARTIAL_RESULT", findings=["finding"], sources=[{"url": "https://example.com"}],
        ))
        status = self.wait_for("task-partial", "PARTIAL_RESULT")
        self.assertIn("Partial results", status["result"])
        self.assertIn("Collected findings", status["result"])
        self.assertEqual(self.manager.get_task_result("task-partial").status, "PARTIAL_RESULT")

    def test_failed_research_without_evidence_stays_failed(self):
        self.submit("task-failed-research", FakeResearchAgent(
            report="", status="FAILED", error="synthesis unavailable",
        ))
        status = self.wait_for("task-failed-research", "FAILED")
        self.assertIsNone(status["result"])
        self.assertIn("synthesis unavailable", status["error"])

    def test_timeout_is_terminal_and_late_completion_is_ignored(self):
        started, release = threading.Event(), threading.Event()
        self.submit("task-timeout", FakeResearchAgent(started=started, release=release), timeout=1)
        self.assertTrue(started.wait(1))
        status = self.wait_for("task-timeout", "TIMEOUT", timeout=2)
        self.assertIn("timeout", status["error"].lower())
        release.set()
        time.sleep(0.1)
        self.assertEqual(self.manager.get_task_status("task-timeout")["status"], "TIMEOUT")

    def test_running_task_can_be_cancelled_without_late_success(self):
        started, release = threading.Event(), threading.Event()
        self.submit("task-cancel", FakeResearchAgent(started=started, release=release))
        self.assertTrue(started.wait(1))
        self.assertTrue(self.manager.cancel_task("task-cancel"))
        self.assertEqual(self.manager.get_task_status("task-cancel")["status"], "CANCELLED")
        release.set()
        time.sleep(0.1)
        self.assertEqual(self.manager.get_task_status("task-cancel")["status"], "CANCELLED")

    def test_research_concurrency_is_limited_without_blocking_caller(self):
        started, release = threading.Event(), threading.Event()
        self.submit("task-one", FakeResearchAgent(started=started, release=release))
        self.assertTrue(started.wait(1))
        self.submit("task-two", FakeResearchAgent(report="second"))
        self.assertEqual(self.manager.get_task_status("task-two")["status"], "QUEUED")
        release.set()
        self.wait_for("task-one", "COMPLETED")
        self.wait_for("task-two", "COMPLETED")


if __name__ == "__main__":
    unittest.main()
