from io import StringIO
from types import SimpleNamespace

from rich.console import Console

from jarvis.cli.terminal_ui import ModelHealth, TerminalUI, inspect_models


def make_ui():
    stream = StringIO()
    console = Console(file=stream, width=72, color_system=None, force_terminal=False)
    return TerminalUI(console), stream


def test_multiline_long_response_wraps_and_keeps_panel_labels():
    ui, output = make_ui()
    ui.user_message("Explain it")
    ui.response("First line\n" + "long response " * 20)
    rendered = output.getvalue()
    assert "You" in rendered
    assert "JARVIS" in rendered
    assert "First line" in rendered
    assert "long response" in rendered


def test_status_dashboard_uses_actual_model_and_memory_states():
    ui, output = make_ui()
    config = SimpleNamespace(
        brain_model="qwen2.5:3b", research_model="deepresearcher:latest",
        embedding_model="nomic-embed-text:latest", ollama=SimpleNamespace(host="http://localhost:11434"),
    )
    health = {"database": "Available", "vector_store": "Unavailable", "semantic_retrieval": "Degraded"}
    ui.banner(config, health, ModelHealth(True, frozenset({"qwen2.5:3b", "nomic-embed-text:latest"})))
    rendered = output.getvalue()
    assert "qwen2.5:3b installed" in rendered
    assert "deepresearcher:latest missing" in rendered
    assert "Unavailable" in rendered
    assert "Runnable agents" in rendered


def test_model_health_normalizes_latest_tag():
    health = ModelHealth(True, frozenset({"deepresearcher:latest"}))
    assert health.has("deepresearcher")
    assert health.has("deepresearcher:latest")
    assert not health.has("qwen2.5:3b")


def test_ollama_probe_reports_unavailable_endpoint(monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr("jarvis.cli.terminal_ui.requests.get", fail)
    result = inspect_models("http://127.0.0.1:1", timeout=0.01)
    assert result.endpoint_available is False
    assert result.models == frozenset()
    assert "OSError" in result.error


def test_history_table_wraps_message_content():
    ui, output = make_ui()
    message = SimpleNamespace(ts="2026-12-14 10:00:00", role="user", content="earlier question " * 12)
    ui.history([message])
    rendered = output.getvalue()
    assert "Current session" in rendered
    assert "earlier question" in rendered
