"""Rich presentation helpers for Jarvis' interactive terminal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import requests
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.theme import Theme


THEME = Theme({
    "jarvis.title": "bold bright_cyan",
    "jarvis.good": "bold green",
    "jarvis.warn": "bold yellow",
    "jarvis.bad": "bold red",
    "jarvis.muted": "dim",
    "jarvis.user": "bold bright_magenta",
    "jarvis.ai": "bold bright_cyan",
})


@dataclass(frozen=True)
class ModelHealth:
    endpoint_available: bool
    models: frozenset[str]
    error: str = ""

    def has(self, model: str) -> bool:
        wanted = (model or "").strip().lower()
        if not wanted:
            return False
        names = {name.lower() for name in self.models}
        return wanted in names or wanted.removesuffix(":latest") in names or f"{wanted}:latest" in names


def inspect_models(endpoint: str, timeout: float = 1.5) -> ModelHealth:
    """Read installed model names from the actual Ollama tags endpoint."""
    try:
        response = requests.get(f"{endpoint.rstrip('/')}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        names = frozenset(str(item.get("name", "")) for item in payload.get("models", []) if item.get("name"))
        return ModelHealth(True, names)
    except Exception as exc:
        return ModelHealth(False, frozenset(), f"{type(exc).__name__}: {exc}")


class TerminalUI:
    """Terminal renderer; Rich automatically disables color for plain pipes."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(theme=THEME, highlight=False)
        self.console.push_theme(THEME)
        self.debug = False

    def banner(self, config: Any, memory_health: dict[str, Any], model_health: ModelHealth) -> None:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="jarvis.muted")
        table.add_column()
        table.add_row("Brain", self._model_state(config.brain_model, model_health))
        table.add_row("Research", self._model_state(config.research_model, model_health))
        table.add_row("Embeddings", self._model_state(config.embedding_model, model_health))
        table.add_row("Ollama", self._state(model_health.endpoint_available, config.ollama.host))
        table.add_row("Memory database:", self._state(memory_health.get("database") == "Available", memory_health.get("database", "Unknown")))
        table.add_row("Vector store", self._state(memory_health.get("vector_store") == "Available", memory_health.get("vector_store", "Unknown")))
        table.add_row("Semantic retrieval:", self._state(memory_health.get("semantic_retrieval") == "Operational", memory_health.get("semantic_retrieval", "Unknown")))
        search_name, search_ready = self._search_provider()
        table.add_row("Search", self._state(search_ready, f"{search_name} {'configured' if search_ready else 'not configured'}"))
        table.add_row("Runnable agents", "Research, File")
        online = (
            model_health.endpoint_available
            and model_health.has(config.brain_model)
            and memory_health.get("database") == "Available"
        )
        table.add_row("System status", self._state(online, "ONLINE" if online else "DEGRADED"))
        self.console.print(Panel(table, title="[jarvis.title]J.A.R.V.I.S[/jarvis.title]  [dim]Autonomous Multi-Agent Assistant[/dim]", subtitle="[dim]Type /help for commands · /quit to exit[/dim]", border_style="cyan", box=box.DOUBLE))
        if not model_health.endpoint_available:
            self.console.print("Ollama is unreachable; model calls may fail until it is running.", style="jarvis.warn")

    @staticmethod
    def _search_provider() -> tuple[str, bool]:
        import os
        name = os.getenv("SEARCH_PROVIDER", "tavily").strip().lower() or "tavily"
        configured = {
            "tavily": bool(os.getenv("TAVILY_API_KEY") or any(os.getenv(f"TAVILY_API_KEY_{i}") for i in range(1, 10))),
            "brave": bool(os.getenv("BRAVE_SEARCH_API_KEY")),
            "exa": bool(os.getenv("EXA_API_KEY")),
            "searxng": bool(os.getenv("SEARXNG_BASE_URL")),
            "searx": bool(os.getenv("SEARXNG_BASE_URL")),
        }
        return name, configured.get(name, False)

    def _state(self, ok: bool, text: str) -> str:
        return f"[{ 'jarvis.good' if ok else 'jarvis.bad' }]{'●' if ok else '○'} {text}[/]"

    def _model_state(self, model: str, health: ModelHealth) -> str:
        return self._state(health.has(model), f"{model} {'installed' if health.has(model) else 'missing'}")

    def prompt(self) -> str:
        return self.console.input("[jarvis.user]You[/jarvis.user] [dim]›[/dim] ").strip()

    def user_message(self, text: str) -> None:
        self.console.print(Panel(text, title="[jarvis.user]You[/jarvis.user]", border_style="magenta", box=box.ROUNDED, padding=(0, 1)))

    def response(self, text: str) -> None:
        self.console.print(Panel(text or "(No response)", title="[jarvis.ai]JARVIS[/jarvis.ai]", border_style="cyan", box=box.ROUNDED, padding=(0, 1)))

    def activity(self, message: str) -> None:
        """Render concise safe activity; detailed request text stays out of logs."""
        if self.debug or message.startswith(("[PERF]", "Decision:", "[BRAIN]")):
            safe = message
            if "User request received" in safe:
                safe = "Understanding request…"
            self.console.print(f"[dim]◈ {safe}[/dim]")

    def status(self, config: Any, memory_health: dict[str, Any], model_health: ModelHealth) -> None:
        self.banner(config, memory_health, model_health)

    def models(self, config: Any, health: ModelHealth) -> None:
        table = Table(title="Configured model availability", box=box.SIMPLE_HEAVY)
        table.add_column("Role")
        table.add_column("Model")
        table.add_column("Status")
        for role, name in (("Brain", config.brain_model), ("Research", config.research_model), ("Embeddings", config.embedding_model)):
            table.add_row(role, name, self._state(health.has(name), "Installed" if health.has(name) else "Missing"))
        table.add_row("Ollama endpoint", config.ollama.host, self._state(health.endpoint_available, "Connected" if health.endpoint_available else "Unavailable"))
        self.console.print(table)

    def memory(self, health: dict[str, Any]) -> None:
        table = Table(title="Memory subsystem", box=box.SIMPLE_HEAVY)
        table.add_column("Component")
        table.add_column("Status")
        for name, key in (("SQLite database", "database"), ("Vector store", "vector_store"), ("Semantic retrieval", "semantic_retrieval")):
            status = str(health.get(key, "Unknown"))
            table.add_row(name, self._state(status in {"Available", "Operational"}, status))
        self.console.print(table)

    def agents(self) -> None:
        table = Table(title="Agent availability", box=box.SIMPLE_HEAVY)
        table.add_column("Agent")
        table.add_column("Status")
        table.add_row("Research", "[jarvis.good]Runnable[/jarvis.good]")
        table.add_row("File", "[jarvis.good]Runnable[/jarvis.good]")
        for agent in ("Coding", "Computer", "Phone"):
            table.add_row(agent, "[jarvis.warn]Recognized by routing; implementation unavailable[/jarvis.warn]")
        self.console.print(table)

    def research_task(self, task_id: str, status: Any, provider: str) -> None:
        normalized = str(getattr(status, "value", status) or "UNKNOWN").upper()
        style = "jarvis.good" if normalized in {"COMPLETED", "SUCCESS"} else "jarvis.bad" if normalized in {"FAILED", "ERROR", "TIMEOUT"} else "jarvis.warn"
        table = Table.grid(padding=(0, 1))
        table.add_column(style="dim")
        table.add_column()
        table.add_row("Provider", provider)
        table.add_row("Task", task_id)
        table.add_row("Status", f"[{style}]{normalized}[/]")
        self.console.print(Panel(table, title="[jarvis.title]Web research[/jarvis.title]", border_style="cyan", box=box.ROUNDED))

    def history(self, messages: Iterable[Any]) -> None:
        table = Table(title="Current session · recent messages", box=box.SIMPLE_HEAVY, show_lines=True)
        table.add_column("Time", style="dim", no_wrap=True)
        table.add_column("Role", style="bold", no_wrap=True)
        table.add_column("Message", overflow="fold")
        for item in messages:
            table.add_row(str(getattr(item, "ts", ""))[:19], str(getattr(item, "role", "")), str(getattr(item, "content", "")))
        if not table.rows:
            self.console.print("No messages in this session yet.", style="dim")
        else:
            self.console.print(table)

    def help(self) -> None:
        table = Table(box=box.SIMPLE, show_header=False)
        table.add_column("Command", style="bold cyan")
        table.add_column("What it does")
        for command, description in (
            ("/help", "Show terminal commands"), ("/status", "Refresh service and memory health"),
            ("/models", "Show configured models and Ollama availability"), ("/agents", "Show implemented agents"),
            ("/memory", "Show database, vector and retrieval health"), ("/history", "Show recent messages from this session"),
            ("/clear", "Clear the terminal"), ("/debug", "Toggle detailed runtime activity"),
            ("/quit", "End the session"),
        ):
            table.add_row(command, description)
        self.console.print(Panel(table, title="Commands", border_style="cyan"))
