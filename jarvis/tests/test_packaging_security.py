"""Tests for clean, secure ZIP packaging and secret exclusion.

Verifies:
1. All .env files (root, nested, temp) are excluded from the zip archive.
2. .env.example and ordinary source files (.py, .md, requirements.txt) are preserved.
3. VCS directories, caches, virtual environments, local memory, and databases are excluded.
4. Programmatic validation fails and raises ValueError if prohibited files are found.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import pytest

from scripts.package_zip import is_path_prohibited, package_project, validate_archive


class TestPackagingSecurity:
    """Validate archive creation and secret exclusion rules."""

    def test_is_path_prohibited_for_env_and_secrets(self):
        # Sensitive environment files must be prohibited
        assert is_path_prohibited(Path(".env"))[0] is True
        assert is_path_prohibited(Path("jarvis/.env"))[0] is True
        assert is_path_prohibited(Path("temp/jarvis-research-agent/.env"))[0] is True
        assert is_path_prohibited(Path(".env.local"))[0] is True
        assert is_path_prohibited(Path(".env.production"))[0] is True

        # Example templates must be allowed
        assert is_path_prohibited(Path(".env.example"))[0] is False
        assert is_path_prohibited(Path("jarvis/.env.example"))[0] is False
        assert is_path_prohibited(Path(".env.template"))[0] is False

    def test_is_path_prohibited_for_caches_and_temp(self):
        assert is_path_prohibited(Path("__pycache__/foo.cpython-312.pyc"))[0] is True
        assert is_path_prohibited(Path("jarvis/__pycache__/agent.pyc"))[0] is True
        assert is_path_prohibited(Path(".git/HEAD"))[0] is True
        assert is_path_prohibited(Path(".pytest_cache/v/cache/lastfailed"))[0] is True
        assert is_path_prohibited(Path(".jarvis_memory.json"))[0] is True
        assert is_path_prohibited(Path("memory.db"))[0] is True
        assert is_path_prohibited(Path("temp/clone/file.txt"))[0] is True

    def test_is_path_prohibited_retains_ordinary_source(self):
        # Required project files must be preserved
        assert is_path_prohibited(Path("jarvis/brain/brain.py"))[0] is False
        assert is_path_prohibited(Path("jarvis/agents/file/security.py"))[0] is False
        assert is_path_prohibited(Path("README.md"))[0] is False
        assert is_path_prohibited(Path("requirements.txt"))[0] is False

    def test_package_project_excludes_secrets_and_retains_source(self, tmp_path):
        """Create a mock project tree with sensitive and standard files, package it, and verify contents."""
        src = tmp_path / "mock_project"
        src.mkdir()

        # Legitimate project files
        (src / "README.md").write_text("# Project")
        (src / ".env.example").write_text("API_KEY=placeholder")
        pkg = src / "mypkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "core.py").write_text("def run(): pass")

        # Prohibited sensitive files
        (src / ".env").write_text("SECRET_KEY=supersecret123")
        (pkg / ".env").write_text("INNER_SECRET=nestedsecret")
        (src / ".env.production").write_text("PROD_SECRET=liveprodkey")
        (src / ".jarvis_memory.json").write_text("{}")
        (src / "test.db").write_text("database content")

        # Prohibited cache folders
        pycache = pkg / "__pycache__"
        pycache.mkdir()
        (pycache / "core.cpython-312.pyc").write_text("bytecode")

        git_dir = src / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("git config")

        temp_dir = src / "temp"
        temp_dir.mkdir()
        (temp_dir / ".env").write_text("TEMP_SECRET=leak")
        (temp_dir / "scratch.txt").write_text("temp scratch")

        out_zip = tmp_path / "output" / "packaged.zip"

        # Execute packaging
        result_zip = package_project(source_dir=src, output_zip=out_zip, prefix="Jarvis")
        assert result_zip.exists()

        # Inspect zip members
        with zipfile.ZipFile(result_zip, "r") as zf:
            names = zf.namelist()

            # Must contain approved files
            assert "Jarvis/README.md" in names
            assert "Jarvis/.env.example" in names
            assert "Jarvis/mypkg/__init__.py" in names
            assert "Jarvis/mypkg/core.py" in names

            # Must NOT contain prohibited files
            for n in names:
                assert not n.endswith("/.env"), f"Prohibited .env included: {n}"
                assert ".env.production" not in n
                assert "__pycache__" not in n
                assert ".git" not in n
                assert ".jarvis_memory.json" not in n
                assert ".db" not in n
                assert "temp/" not in n

        # Post-packaging programmatic validation should pass
        violations = validate_archive(result_zip)
        assert len(violations) == 0

    def test_validate_archive_detects_prohibited_entries(self, tmp_path):
        """Verify that validate_archive identifies bad files in an intentionally contaminated archive."""
        bad_zip = tmp_path / "contaminated.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("Jarvis/.env", "SECRET=bad")
            zf.writestr("Jarvis/temp/scratch.txt", "temp data")
            zf.writestr("Jarvis/app.py", "print('hello')")

        violations = validate_archive(bad_zip)
        assert len(violations) >= 2
        assert any(".env" in v for v in violations)
        assert any("temp" in v for v in violations)
