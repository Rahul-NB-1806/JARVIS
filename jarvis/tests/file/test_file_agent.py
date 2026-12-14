"""Comprehensive test suite for the File Handling Agent, security policy, and integration."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from pathlib import Path
from unittest.mock import MagicMock, patch

import pypdf

from jarvis.agents.file.agent import FileAgent
from jarvis.agents.file.models import FileInfo, FileMetadata, FileOperation, FileResult
from jarvis.agents.file.reader import SafeFileReader
from jarvis.agents.file.security import FileSecurityPolicy
from jarvis.brain.models import (
    AgentType,
    BrainAction,
    ExecutionStrategy,
    IntentCategory,
    IntentInterpretation,
    ResourceLimits,
    TaskRequest,
    TaskResult,
)
from jarvis.brain.decision_router import DecisionRouter
from jarvis.brain.task_manager import TaskManager


def _create_minimal_pdf(text: str = "") -> bytes:
    """Helper to generate a minimal valid PDF using pypdf."""
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    if text:
        # Add annotation or text
        pass
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestFileSecurityPolicy(unittest.TestCase):
    """Test filesystem confinement, traversal defenses, and overwrite controls."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root_path = Path(self.temp_dir.name).resolve()
        self.policy = FileSecurityPolicy(allowed_roots=[self.root_path])

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_allowed_path_resolves_cleanly(self):
        target = self.root_path / "documents" / "notes.txt"
        resolved = self.policy.validate_path(target, must_exist=False)
        self.assertEqual(resolved, target)

    def test_path_traversal_parent_escape_blocked(self):
        traversal = self.root_path / ".." / "outside.txt"
        with self.assertRaises(PermissionError) as ctx:
            self.policy.validate_path(traversal, must_exist=False)
        self.assertIn("Access denied", str(ctx.exception))

    def test_absolute_path_escape_blocked(self):
        outside = Path(tempfile.gettempdir()).resolve().parent / "forbidden.txt"
        if not self.policy.is_path_allowed(outside):
            with self.assertRaises(PermissionError):
                self.policy.validate_path(outside, must_exist=False)

    def test_must_exist_flag(self):
        non_existent = self.root_path / "does_not_exist.txt"
        with self.assertRaises(FileNotFoundError):
            self.policy.validate_path(non_existent, must_exist=True)

    def test_symlink_escape_blocked(self):
        outside_dir = tempfile.TemporaryDirectory()
        try:
            outside_file = Path(outside_dir.name) / "secret.txt"
            outside_file.write_text("classified data", encoding="utf-8")

            symlink_path = self.root_path / "leak_link.txt"
            try:
                symlink_path.symlink_to(outside_file)
            except OSError:
                return  # Privilege limitation on Windows unprivileged accounts

            with self.assertRaises(PermissionError) as ctx:
                self.policy.validate_path(symlink_path, must_exist=True)
            self.assertIn("Access denied", str(ctx.exception))

            with self.assertRaises(PermissionError):
                self.policy.validate_symlink(symlink_path)
        finally:
            outside_dir.cleanup()

    def test_default_allowed_roots_prefers_dedicated_workspace(self):
        # When no allowed roots are passed and no env var is set, uses dedicated workspace
        with patch.dict(os.environ, {}, clear=True):
            policy = FileSecurityPolicy()
            self.assertEqual(len(policy.allowed_roots), 1)
            default_root = policy.allowed_roots[0]
            # Default root should be 'workspace', not root drive or CWD root
            self.assertTrue(default_root.name.endswith("workspace") or "workspace" in str(default_root).lower())

    def test_empty_explicit_allowed_roots_rejected(self):
        with self.assertRaises(ValueError):
            FileSecurityPolicy(allowed_roots=[])

    def test_overwrite_protection_enforced(self):
        test_file = self.root_path / "existing.txt"
        test_file.write_text("original content", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            self.policy.check_overwrite_allowed(test_file, overwrite=False, confirm_overwrite=False)

        self.policy.check_overwrite_allowed(test_file, overwrite=True)
        self.policy.check_overwrite_allowed(test_file, confirm_overwrite=True)

    def test_directory_overwrite_requires_confirm_dir_overwrite(self):
        test_dir = self.root_path / "existing_dir"
        test_dir.mkdir(parents=True, exist_ok=True)

        # Standard file overwrite=True must not allow destroying directory tree
        with self.assertRaises(FileExistsError) as ctx:
            self.policy.check_overwrite_allowed(test_dir, overwrite=True, confirm_overwrite=False)
        self.assertIn("confirm_dir_overwrite=True", str(ctx.exception))

        # Must succeed with confirm_dir_overwrite=True
        self.policy.check_overwrite_allowed(test_dir, confirm_dir_overwrite=True)

    def test_secret_sanitization(self):
        raw = "Error accessing file with key tvly-abcdef1234567890 and bearer sk-1234567890abcdef"
        sanitized = FileSecurityPolicy.sanitize_text(raw)
        self.assertNotIn("tvly-abcdef1234567890", sanitized)
        self.assertNotIn("sk-1234567890abcdef", sanitized)
        self.assertIn("***REDACTED***", sanitized)


class TestSafeFileReader(unittest.TestCase):
    """Test text reading, limit validation, and defensive PDF extraction."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root_path = Path(self.temp_dir.name).resolve()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_read_standard_utf8_file(self):
        file_path = self.root_path / "sample.txt"
        file_path.write_text("Hello Jarvis!\nWelcome to autonomous computing.", encoding="utf-8")

        text, truncated, bytes_read = SafeFileReader.read_text_file(file_path)
        self.assertEqual(text, "Hello Jarvis!\nWelcome to autonomous computing.")
        self.assertFalse(truncated)
        self.assertGreater(bytes_read, 0)

    def test_read_non_utf8_file_without_crashing(self):
        file_path = self.root_path / "latin.txt"
        with open(file_path, "wb") as f:
            f.write(b"Caf\xe9 and Cr\xe8me \xff\xfe invalid")

        text, truncated, _ = SafeFileReader.read_text_file(file_path)
        self.assertIn("Caf", text)
        self.assertFalse(truncated)

    def test_read_size_truncation(self):
        file_path = self.root_path / "large.txt"
        content = "x" * 2000
        file_path.write_text(content, encoding="utf-8")

        text, truncated, bytes_read = SafeFileReader.read_text_file(file_path, max_bytes=500)
        self.assertEqual(len(text), 500)
        self.assertTrue(truncated)
        self.assertEqual(bytes_read, 500)

    def test_read_line_truncation(self):
        file_path = self.root_path / "lines.txt"
        lines = [f"Line {i}\n" for i in range(100)]
        file_path.write_text("".join(lines), encoding="utf-8")

        text, truncated, _ = SafeFileReader.read_text_file(file_path, max_lines=10)
        self.assertEqual(len(text.splitlines()), 10)
        self.assertTrue(truncated)

    def test_invalid_negative_limits_rejected(self):
        file_path = self.root_path / "file.txt"
        file_path.write_text("test", encoding="utf-8")

        with self.assertRaises(ValueError):
            SafeFileReader.read_text_file(file_path, max_bytes=-10)

        with self.assertRaises(ValueError):
            SafeFileReader.read_text_file(file_path, max_lines=0)

    def test_pdf_extraction_valid(self):
        pdf_path = self.root_path / "blank.pdf"
        pdf_bytes = _create_minimal_pdf()
        pdf_path.write_bytes(pdf_bytes)

        text, truncated, total_pages, pages_processed = SafeFileReader.extract_pdf_text(pdf_path)
        self.assertIsInstance(text, str)
        self.assertEqual(total_pages, 1)
        self.assertEqual(pages_processed, 1)

    def test_pdf_extraction_corrupted_file(self):
        bad_pdf = self.root_path / "corrupted.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4\ncorrupted bytes that fail parsing...")

        with self.assertRaises(ValueError) as ctx:
            SafeFileReader.extract_pdf_text(bad_pdf)
        self.assertIn("PDF", str(ctx.exception))

    def test_pdf_invalid_limits_rejected(self):
        pdf_path = self.root_path / "test.pdf"
        pdf_path.write_bytes(_create_minimal_pdf())

        with self.assertRaises(ValueError):
            SafeFileReader.extract_pdf_text(pdf_path, max_pages=-1)

        with self.assertRaises(ValueError):
            SafeFileReader.extract_pdf_text(pdf_path, max_bytes=0)


class TestFileAgentOperations(unittest.TestCase):
    """Test all core operations of FileAgent in isolation."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root_path = Path(self.temp_dir.name).resolve()
        self.agent = FileAgent(allowed_roots=[self.root_path])

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_write_and_read_file(self):
        rel_path = "notes/todo.txt"
        content = "1. Stabilize core\n2. Add security\n3. Add file agent"

        write_res = self.agent.write_file(rel_path, content)
        self.assertTrue(write_res.success)
        self.assertEqual(write_res.operation, FileOperation.WRITE)

        read_res = self.agent.read_file(rel_path)
        self.assertTrue(read_res.success)
        self.assertEqual(read_res.data, content)
        self.assertFalse(read_res.truncated)

    def test_write_overwrite_protection(self):
        rel_path = "protected.txt"
        self.agent.write_file(rel_path, "original")

        fail_res = self.agent.write_file(rel_path, "new content", overwrite=False)
        self.assertFalse(fail_res.success)
        self.assertIn("already exists", fail_res.error)

        ok_res = self.agent.write_file(rel_path, "new content", overwrite=True)
        self.assertTrue(ok_res.success)

        read_res = self.agent.read_file(rel_path)
        self.assertEqual(read_res.data, "new content")

    def test_atomic_write_leaves_no_temp_files(self):
        rel_path = "atomic.txt"
        self.agent.write_file(rel_path, "first version")
        self.agent.write_file(rel_path, "second version", overwrite=True)

        temp_files = list(self.root_path.glob(".tmp_write_*"))
        self.assertEqual(len(temp_files), 0)

    def test_create_dir_and_list_dir(self):
        self.agent.create_dir("docs/sub1")
        self.agent.create_dir("docs/sub2")
        self.agent.write_file("docs/file1.txt", "content1")
        self.agent.write_file("docs/file2.md", "content2")

        list_res = self.agent.list_dir("docs", recursive=False)
        self.assertTrue(list_res.success)
        self.assertEqual(len(list_res.data), 4)

        names = [item.name for item in list_res.data]
        self.assertIn("file1.txt", names)
        self.assertIn("file2.md", names)
        self.assertIn("sub1", names)
        self.assertIn("sub2", names)

    def test_search_files(self):
        self.agent.write_file("project/src/main.py", "print('hello')")
        self.agent.write_file("project/src/utils.py", "def add(): pass")
        self.agent.write_file("project/docs/guide.md", "# Guide")
        self.agent.write_file("project/tests/test_main.py", "assert True")

        res1 = self.agent.search_files(pattern="*main*.py", root_path="project")
        self.assertTrue(res1.success)
        names1 = [f.name for f in res1.data]
        self.assertIn("main.py", names1)
        self.assertIn("test_main.py", names1)
        self.assertNotIn("guide.md", names1)

        res2 = self.agent.search_files(extension=".md", root_path="project")
        self.assertTrue(res2.success)
        self.assertEqual(len(res2.data), 1)
        self.assertEqual(res2.data[0].name, "guide.md")

    def test_list_and_search_omit_external_file_symlinks(self):
        outside_dir = tempfile.TemporaryDirectory()
        try:
            outside_file = Path(outside_dir.name) / "outside.txt"
            outside_file.write_text("external content", encoding="utf-8")
            link = self.root_path / "outside-link.txt"
            try:
                link.symlink_to(outside_file)
            except (OSError, NotImplementedError):
                self.skipTest("File symlinks are unavailable on this platform")

            shallow = self.agent.list_dir(".")
            recursive = self.agent.list_dir(".", recursive=True)
            searched = self.agent.search_files(pattern="outside-link.txt", root_path=".")
            self.assertTrue(shallow.success)
            self.assertTrue(recursive.success)
            self.assertTrue(searched.success)
            self.assertNotIn("outside-link.txt", [item.name for item in shallow.data])
            self.assertNotIn("outside-link.txt", [item.name for item in recursive.data])
            self.assertEqual(searched.data, [])
        finally:
            outside_dir.cleanup()

    def test_listing_and_search_skip_symlinks_rejected_by_policy(self):
        self.agent.write_file("blocked-link.txt", "must not expose metadata")
        link = self.root_path / "blocked-link.txt"
        is_link = lambda path: Path(path) == link
        with patch("jarvis.agents.file.agent.os.path.islink", side_effect=is_link):
            with patch.object(self.agent.security, "validate_symlink", side_effect=PermissionError("blocked")):
                shallow = self.agent.list_dir(".")
                recursive = self.agent.list_dir(".", recursive=True)
                searched = self.agent.search_files(pattern="blocked-link.txt", root_path=".")

        self.assertNotIn("blocked-link.txt", [item.name for item in shallow.data])
        self.assertNotIn("blocked-link.txt", [item.name for item in recursive.data])
        self.assertEqual(searched.data, [])

    def test_copy_file(self):
        self.agent.write_file("original.txt", "copy me")
        res = self.agent.copy_file("original.txt", "copied.txt")
        self.assertTrue(res.success)

        read_orig = self.agent.read_file("original.txt")
        read_copy = self.agent.read_file("copied.txt")
        self.assertEqual(read_orig.data, read_copy.data)

        fail_copy = self.agent.copy_file("original.txt", "copied.txt", overwrite=False)
        self.assertFalse(fail_copy.success)

    def test_move_file(self):
        self.agent.write_file("move_source.txt", "move me")
        res = self.agent.move_file("move_source.txt", "moved/destination.txt")
        self.assertTrue(res.success)

        read_source = self.agent.read_file("move_source.txt")
        self.assertFalse(read_source.success)

        read_dest = self.agent.read_file("moved/destination.txt")
        self.assertTrue(read_dest.success)
        self.assertEqual(read_dest.data, "move me")

    def test_rename_file(self):
        self.agent.write_file("old_name.txt", "rename me")
        res = self.agent.rename_file("old_name.txt", "new_name.txt")
        self.assertTrue(res.success)

        self.assertFalse(self.agent.read_file("old_name.txt").success)
        new_res = self.agent.read_file("new_name.txt")
        self.assertTrue(new_res.success)
        self.assertEqual(new_res.data, "rename me")

    def test_get_metadata(self):
        content = "Line 1\nLine 2\nLine 3\n"
        self.agent.write_file("meta_test.txt", content)

        res = self.agent.get_metadata("meta_test.txt")
        self.assertTrue(res.success)
        meta = res.data
        self.assertIsInstance(meta, FileMetadata)
        self.assertEqual(meta.name, "meta_test.txt")
        self.assertEqual(meta.line_count, 3)
        self.assertEqual(meta.mime_hint, "text/plain")
        self.assertTrue(meta.is_file)
        self.assertFalse(meta.is_dir)

    def test_structured_summary_text(self):
        res = self.agent.write_file("summary.txt", "hello")
        summary = res.to_summary_text()
        self.assertIn("summary.txt", summary)
        self.assertIn("Wrote", summary)

    def test_recursive_copy_blocks_external_symlink(self):
        outside_dir = tempfile.TemporaryDirectory()
        try:
            outside_file = Path(outside_dir.name) / "external_secret.txt"
            outside_file.write_text("classified outside content", encoding="utf-8")

            src_folder = self.root_path / "src_folder"
            src_folder.mkdir(parents=True, exist_ok=True)
            (src_folder / "normal.txt").write_text("normal file", encoding="utf-8")

            symlink_entry = src_folder / "leak_link.txt"
            try:
                symlink_entry.symlink_to(outside_file)
            except OSError:
                return  # Privilege limitation on Windows unprivileged accounts

            dst_folder = self.root_path / "dst_folder"
            res = self.agent.copy_file("src_folder", "dst_folder")
            self.assertFalse(res.success)
            self.assertIn("Access denied", res.error)

            # Rollback: destination directory should not contain partial files
            self.assertFalse(dst_folder.exists())
        finally:
            outside_dir.cleanup()

    def test_directory_overwrite_requires_confirmation(self):
        self.agent.create_dir("dir_a")
        self.agent.write_file("dir_a/test.txt", "content a")
        self.agent.create_dir("dir_b")

        # Overwriting directory with overwrite=True but confirm_dir_overwrite=False must fail
        res = self.agent.copy_file("dir_a", "dir_b", overwrite=True, confirm_dir_overwrite=False)
        self.assertFalse(res.success)
        self.assertIn("confirm_dir_overwrite=True", res.error)

        # Overwriting with confirm_dir_overwrite=True succeeds
        ok_res = self.agent.copy_file("dir_a", "dir_b", overwrite=True, confirm_dir_overwrite=True)
        self.assertTrue(ok_res.success)


class TestFileAgentTaskIntegration(unittest.TestCase):
    """Test integration with TaskManager, cancellation, idempotency, and router."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root_path = Path(self.temp_dir.name).resolve()
        self.agent = FileAgent(allowed_roots=[self.root_path])
        self.limits = ResourceLimits(max_concurrent_file=2)
        self.tm = TaskManager(self.limits)

    def tearDown(self):
        self.tm._executor.shutdown(wait=False)
        self.temp_dir.cleanup()

    def test_task_manager_dispatches_file_agent(self):
        task_req = TaskRequest(
            task_id="task_file_001",
            user_input="Create file report.txt with content 'Jarvis online'",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="Write file report.txt",
            context={
                "operation": "WRITE",
                "path": "report.txt",
                "content": "Jarvis online",
                "file_agent": self.agent,
            },
        )

        res = self.tm.submit_task(task_req)
        self.assertEqual(res.status, "QUEUED")

        completed = None
        for _ in range(50):
            completed = self.tm.get_task_result("task_file_001")
            if completed:
                break
            time.sleep(0.05)

        self.assertIsNotNone(completed)
        self.assertEqual(completed.status, "COMPLETED")
        self.assertIn("report.txt", completed.result)

        read_res = self.agent.read_file("report.txt")
        self.assertTrue(read_res.success)
        self.assertEqual(read_res.data, "Jarvis online")

    def test_invalid_operation_name_rejected_without_fallback(self):
        task_req = TaskRequest(
            task_id="task_invalid_001",
            user_input="Do something unknown",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="Unknown operation",
            context={"operation": "NON_EXISTENT_OP", "file_agent": self.agent},
        )
        res = self.agent.handle_task(task_req)
        self.assertFalse(res.success)
        self.assertIn("Invalid or unsupported file operation", res.error)

    def test_missing_operation_rejected(self):
        task_req = TaskRequest(
            task_id="task_missing_op",
            user_input="gibberish with no identifiable file action",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="",
            context={"file_agent": self.agent},
        )
        res = self.agent.handle_task(task_req)
        self.assertFalse(res.success)
        self.assertIn("Missing operation", res.error)

    def test_missing_required_arguments_rejected(self):
        # READ without path
        req1 = TaskRequest(
            task_id="t1",
            user_input="read",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="read",
            context={"operation": "READ", "file_agent": self.agent},
        )
        res1 = self.agent.handle_task(req1)
        self.assertFalse(res1.success)
        self.assertIn("Missing required parameter 'path'", res1.error)

        # WRITE without content
        req2 = TaskRequest(
            task_id="t2",
            user_input="write",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="write",
            context={"operation": "WRITE", "path": "test.txt", "file_agent": self.agent},
        )
        res2 = self.agent.handle_task(req2)
        self.assertFalse(res2.success)
        self.assertIn("Missing required parameter 'content'", res2.error)

        # COPY without dst
        req3 = TaskRequest(
            task_id="t3",
            user_input="copy",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="copy",
            context={"operation": "COPY", "src": "test.txt", "file_agent": self.agent},
        )
        res3 = self.agent.handle_task(req3)
        self.assertFalse(res3.success)
        self.assertIn("Missing required parameter 'dst'", res3.error)

    def test_cooperative_cancellation_during_file_task(self):
        cancel_event = threading.Event()
        cancel_event.set()

        task_req = TaskRequest(
            task_id="task_cancel_001",
            user_input="List files",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="List files",
            context={"operation": "LIST", "path": ".", "cancel_event": cancel_event, "file_agent": self.agent},
        )

        res = self.agent.handle_task(task_req)
        self.assertFalse(res.success)
        self.assertIn("cancelled", res.error.lower())

    def test_idempotency_prevents_duplicate_destructive_file_operations(self):
        req1 = TaskRequest(
            task_id="task_idemp_1",
            idempotency_key="write-once-key",
            user_input="Write config.json",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="Write config",
            context={
                "operation": "WRITE",
                "path": "config.json",
                "content": '{"version": 1}',
                "file_agent": self.agent,
            },
        )
        res1 = self.tm.submit_task(req1)

        for _ in range(50):
            if self.tm.get_task_result("task_idemp_1"):
                break
            time.sleep(0.05)

        req2 = TaskRequest(
            task_id="task_idemp_2",
            idempotency_key="write-once-key",
            user_input="Write config.json again",
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description="Write config",
            context={
                "operation": "WRITE",
                "path": "config.json",
                "content": '{"version": 2}',
                "file_agent": self.agent,
            },
        )
        res2 = self.tm.submit_task(req2)
        self.assertEqual(res2.task_id, "task_idemp_1")

    def test_decision_router_routes_file_request_to_ready_status(self):
        output = IntentInterpretation(
            intent=IntentCategory.FILE_REQUEST,
            action=ExecutionStrategy.DELEGATE,
            agent=AgentType.FILE,
            confidence=0.95,
            requires_agent=True,
            task="Find resume in documents",
        )
        router = DecisionRouter(semantic_classifier=lambda *, user_input, **_: output)
        route = router.classify("Find my resume")

        self.assertEqual(route.intent, IntentCategory.FILE_REQUEST)
        self.assertEqual(route.agent, AgentType.FILE)
        self.assertEqual(route.route, ExecutionStrategy.DELEGATE)
        self.assertEqual(route.status, "READY")

    @patch("jarvis.brain.brain.OllamaBrainLLM")
    def test_brain_delegates_file_request_to_task_manager(self, mock_llm_class):
        from jarvis.brain.brain import JarvisBrain

        mock_llm = MagicMock()
        mock_llm_class.return_value = mock_llm

        brain = JarvisBrain()
        brain.router.semantic_classifier = lambda **_: IntentInterpretation(
            intent=IntentCategory.FILE_REQUEST,
            action=ExecutionStrategy.DELEGATE,
            agent=AgentType.FILE,
            confidence=0.95,
            requires_agent=True,
            task="List files in docs",
        )

        decision = brain.process("Find all my files")
        self.assertEqual(decision.agent, AgentType.FILE)
        self.assertEqual(decision.action, BrainAction.DELEGATE)
        self.assertIsNotNone(decision.task_id)
        self.assertIn("File task started", decision.response_text)


if __name__ == "__main__":
    unittest.main()
