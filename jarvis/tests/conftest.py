"""Keep automated tests from connecting to the user's default memory database."""

import os
import tempfile

import pytest

# API modules may build their default app at import/collection time, before
# autouse fixtures execute. Disable the implicit opt-in before pytest imports tests.
os.environ["JARVIS_ENABLE_MEMORY"] = "0"
_TEST_MEMORY_DIR = tempfile.TemporaryDirectory(
    prefix="jarvis-pytest-memory-", ignore_cleanup_errors=True
)
os.environ["JARVIS_MEMORY_DIR"] = _TEST_MEMORY_DIR.name


@pytest.fixture(autouse=True)
def disable_implicit_live_memory(monkeypatch):
    """Tests that need memory must inject an explicit temporary MemoryService."""
    monkeypatch.setenv("JARVIS_ENABLE_MEMORY", "0")
    monkeypatch.setenv("JARVIS_MEMORY_DIR", _TEST_MEMORY_DIR.name)
