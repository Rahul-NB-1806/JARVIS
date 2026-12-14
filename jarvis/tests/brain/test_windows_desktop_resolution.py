"""Tests for Windows Desktop Resolution, OneDrive Redirection, and Multi-Turn File Creation.

Verifies:
1. Authoritative Windows Registry Desktop resolution.
2. OneDrive environment variable redirection prioritization over standard profile.
3. Standard Desktop fallback when OneDrive is absent.
4. Nonexistent Desktop directory returns None without picking an arbitrary fallback.
5. Strict FileSecurityPolicy enforcement on resolved Desktop paths.
6. Exact multi-turn conversation sequence:
   Turn 1: "Can you create a file for me?"
   Turn 2: "Name the file hello and keep it on the Desktop."
   Turn 3: "The file should be empty and its name is hello."
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jarvis.agents.file.agent import FileAgent
from jarvis.agents.file.security import FileSecurityPolicy
from jarvis.brain.brain import JarvisBrain
from jarvis.brain.models import AgentType, BrainAction, ResourceLimits
from jarvis.brain.task_manager import TaskManager


def _process_text(brain: JarvisBrain, query: str) -> str:
    """Helper to process text through JarvisBrain and return the text response."""
    return brain.process(query).response_text or ""


class TestWindowsDesktopResolution:
    """Validate platform-aware Desktop resolution and OneDrive redirection."""

    def test_registry_desktop_resolution_authoritative(self, monkeypatch, tmp_path):
        """Authoritative Windows Registry Desktop path is preferred over all other paths."""
        reg_desktop = tmp_path / "RegistryOneDrive" / "Desktop"
        reg_desktop.mkdir(parents=True)

        home_desktop = tmp_path / "HomeDesktop"
        home_desktop.mkdir(parents=True)

        brain = JarvisBrain()
        # Mock registry lookup to return the authoritative registry path
        monkeypatch.setattr(brain, "_get_windows_desktop_from_registry", lambda: reg_desktop)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        resolved = brain._resolve_desktop_path("Desktop")
        assert resolved == reg_desktop
        assert resolved != home_desktop

    def test_onedrive_environment_redirection_preferred_over_standard(self, monkeypatch, tmp_path):
        """When registry is unavailable, OneDrive environment variable path is preferred over standard desktop."""
        od_root = tmp_path / "MyOneDrive"
        od_desktop = od_root / "Desktop"
        od_desktop.mkdir(parents=True)

        std_desktop = tmp_path / "StandardUser" / "Desktop"
        std_desktop.mkdir(parents=True)

        monkeypatch.setenv("OneDrive", str(od_root))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "StandardUser"))

        brain = JarvisBrain()
        # Simulate registry lookup returning None
        monkeypatch.setattr(brain, "_get_windows_desktop_from_registry", lambda: None)

        resolved = brain._resolve_desktop_path("Desktop")
        assert resolved == od_desktop
        assert resolved != std_desktop

    def test_standard_desktop_when_no_onedrive(self, monkeypatch, tmp_path):
        """When no OneDrive redirection exists, standard profile Desktop is resolved."""
        std_user = tmp_path / "StandardUser"
        std_desktop = std_user / "Desktop"
        std_desktop.mkdir(parents=True)

        monkeypatch.delenv("OneDrive", raising=False)
        monkeypatch.delenv("OneDriveConsumer", raising=False)
        monkeypatch.delenv("OneDriveCommercial", raising=False)
        monkeypatch.setenv("USERPROFILE", str(std_user))

        brain = JarvisBrain()
        monkeypatch.setattr(brain, "_get_windows_desktop_from_registry", lambda: None)

        resolved = brain._resolve_desktop_path("Desktop")
        assert resolved == std_desktop

    def test_missing_desktop_directory_returns_none(self, monkeypatch, tmp_path):
        """When no Desktop directory exists on the system, None is returned rather than guessing."""
        empty_root = tmp_path / "EmptySystem"
        empty_root.mkdir(parents=True)

        monkeypatch.delenv("OneDrive", raising=False)
        monkeypatch.delenv("OneDriveConsumer", raising=False)
        monkeypatch.delenv("OneDriveCommercial", raising=False)
        monkeypatch.delenv("XDG_DESKTOP_DIR", raising=False)
        monkeypatch.setenv("USERPROFILE", str(empty_root))
        monkeypatch.setattr(Path, "home", lambda: empty_root)

        brain = JarvisBrain()
        monkeypatch.setattr(brain, "_get_windows_desktop_from_registry", lambda: None)

        resolved = brain._resolve_desktop_path("Desktop")
        assert resolved is None

    def test_unresolved_desktop_returns_clear_explanation(self, monkeypatch, tmp_path):
        """When Desktop cannot be found, user receives a clear explanation."""
        empty_root = tmp_path / "EmptySystem"
        empty_root.mkdir(parents=True)

        monkeypatch.setattr(Path, "home", lambda: empty_root)
        monkeypatch.setenv("USERPROFILE", str(empty_root))
        monkeypatch.delenv("OneDrive", raising=False)
        monkeypatch.delenv("OneDriveConsumer", raising=False)
        monkeypatch.delenv("OneDriveCommercial", raising=False)
        monkeypatch.delenv("XDG_DESKTOP_DIR", raising=False)

        brain = JarvisBrain()
        monkeypatch.setattr(brain, "_get_windows_desktop_from_registry", lambda: None)

        # Trigger file request targeting missing Desktop
        brain.pending_file_request = {
            "operation": "WRITE",
            "name": "testfile.txt",
            "destination": "Desktop",
            "content": "",
            "is_empty": True,
            "extension": None,
        }
        res = brain._evaluate_and_progress_file_request("save on Desktop")
        assert res.action in (BrainAction.RESPOND, "RESPOND") or str(res.action).upper() == "RESPOND"
        assert "Could not locate an active directory" in res.response_text or "Desktop" in res.response_text


class TestMultiTurnFileCreationSequence:
    """Verify exact multi-turn file creation conversation sequence."""

    def test_exact_user_multi_turn_sequence_authorized(self, monkeypatch, tmp_path):
        """Test the exact multi-turn sequence specified in prompt:
        Turn 1: Can you create a file for me?
        Turn 2: Name the file hello and keep it on the Desktop.
        Turn 3: The file should be empty and its name is hello.
        """
        mock_desktop = tmp_path / "OneDrive" / "Desktop"
        mock_desktop.mkdir(parents=True)

        monkeypatch.setenv("JARVIS_ALLOWED_FILE_ROOTS", str(mock_desktop))

        task_mgr = TaskManager(ResourceLimits(default_timeout_seconds=30))
        brain = JarvisBrain(task_manager=task_mgr)
        # Mock registry lookup to return mock_desktop
        monkeypatch.setattr(brain, "_get_windows_desktop_from_registry", lambda: mock_desktop)

        # Turn 1: Vague request
        r1 = _process_text(brain, "Can you create a file for me?")
        assert "name" in r1.lower()
        assert brain.pending_file_request is not None

        # Turn 2: Name hello on Desktop
        r2 = _process_text(brain, "Name the file hello and keep it on the Desktop.")
        assert "empty" in r2.lower() or "content" in r2.lower()
        assert brain.pending_file_request["name"] == "hello"
        assert brain.pending_file_request["destination"] == "Desktop"

        # Turn 3: "The file should be empty and its name is hello." (Destination retained from Turn 2)
        r3 = _process_text(brain, "The file should be empty and its name is hello.")
        assert "created" in r3.lower() or "successfully" in r3.lower()
        assert brain.pending_file_request is None

        # Verify filesystem side effect
        time.sleep(0.5)
        created_file = mock_desktop / "hello"
        assert created_file.exists()
        assert created_file.read_text() == ""

    def test_exact_user_multi_turn_sequence_unauthorized_rejection(self, monkeypatch, tmp_path):
        """When Desktop is outside authorized roots, operation is rejected without bypassing security."""
        mock_desktop = tmp_path / "OneDrive" / "Desktop"
        mock_desktop.mkdir(parents=True)

        authorized_dir = tmp_path / "AllowedWorkspace"
        authorized_dir.mkdir(parents=True)

        # Only AllowedWorkspace is authorized; Desktop is NOT authorized
        monkeypatch.setenv("JARVIS_ALLOWED_FILE_ROOTS", str(authorized_dir))

        task_mgr = TaskManager(ResourceLimits(default_timeout_seconds=30))
        brain = JarvisBrain(task_manager=task_mgr)
        monkeypatch.setattr(brain, "_get_windows_desktop_from_registry", lambda: mock_desktop)

        # Turn 1
        _process_text(brain, "Can you create a file for me?")
        # Turn 2
        _process_text(brain, "Name the file hello and keep it on the Desktop.")
        # Turn 3
        r3 = _process_text(brain, "The file should be empty and its name is hello.")

        # Must reject with clear unauthorized explanation
        assert "access denied" in r3.lower() or "outside the configured" in r3.lower() or "not authorized" in r3.lower()
        assert brain.pending_file_request is None
        # Must NOT create file on Desktop
        assert not (mock_desktop / "hello").exists()
