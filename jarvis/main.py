"""JARVIS: autonomous multi-agent assistant with a Rich terminal UI."""

from __future__ import annotations

import argparse
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rich.console import Console

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.decision_router import DecisionRouter
from jarvis.cli.terminal_ui import TerminalUI, inspect_models
from jarvis.common.config import get_config
from jarvis.memory import MemoryService


def _configure_logging() -> None:
    """Keep diagnostics in a bounded local log file, separate from the UI."""
    root = Path.cwd() / "logs"
    try:
        root.mkdir(parents=True, exist_ok=True)
        log_path = (root / "jarvis.log").resolve()
        root_logger = logging.getLogger()
        root_logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
        if not any(isinstance(h, RotatingFileHandler) and Path(h.baseFilename).resolve() == log_path for h in root_logger.handlers):
            handler = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            root_logger.addHandler(handler)
    except OSError:
        logging.getLogger().setLevel(os.getenv("LOG_LEVEL", "INFO").upper())


def _read_status(config, memory_service: MemoryService) -> tuple[dict, object]:
    try:
        memory_health = memory_service.check_health()
    except Exception:
        logging.getLogger(__name__).exception("Unable to inspect memory health")
        memory_health = {"database": "Unavailable", "vector_store": "Unavailable", "semantic_retrieval": "Degraded"}
    return memory_health, inspect_models(config.ollama.host)


def _show_status(ui: TerminalUI, config, memory_service: MemoryService) -> None:
    memory_health, model_health = _read_status(config, memory_service)
    ui.status(config, memory_health, model_health)


def _show_result(ui: TerminalUI, brain: JarvisBrain, result) -> None:
    if result and getattr(result, "task_id", None):
        task_status = brain.task_manager.get_task_status(result.task_id) or {}
        if isinstance(task_status, dict):
            status = task_status.get("status", "QUEUED")
        else:
            status = getattr(task_status, "status", "QUEUED")
        provider = os.getenv("SEARCH_PROVIDER", "tavily").strip().lower() or "tavily"
        ui.research_task(result.task_id, status, provider)
    ui.response(result.response_text if result else "I couldn't process that request.")


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS Autonomous AI Assistant")
    parser.add_argument("query", nargs="*", help="Direct task or question to execute")
    parser.add_argument("--interactive", "-i", action="store_true", help="Start interactive session")
    args = parser.parse_args()

    _configure_logging()
    logger = logging.getLogger(__name__)
    ui = TerminalUI()
    config = get_config()
    memory_service = MemoryService()
    try:
        memory_service.migrate_legacy()
    except Exception:
        logger.exception("Legacy memory migration failed")

    brain = JarvisBrain(
        ollama_endpoint=config.ollama.host,
        ollama_model=config.brain_model,
        ollama_timeout=config.qwen_timeout_seconds,
        memory_service=memory_service,
        decision_router=DecisionRouter(
            api_key=os.environ.get("JEV_API_KEY", ""),
            model=config.jev_model,
            endpoint=config.jev_endpoint,
            timeout_seconds=config.jev_timeout_seconds,
            minimum_confidence=config.jev_min_confidence,
            validate_delegation=config.semantic_validation_enabled,
        ),
    )
    brain._log_callback = ui.activity

    try:
        _show_status(ui, config, memory_service)
        if args.query:
            query_text = " ".join(args.query)
            ui.user_message(query_text)
            try:
                with ui.console.status("[cyan]Thinking…[/cyan]", spinner="dots"):
                    result = brain.process(query_text)
                _show_result(ui, brain, result)
            except Exception as exc:
                logger.exception("Direct request failed")
                ui.console.print(f"Request failed ({type(exc).__name__}). See logs/jarvis.log for details.", style="jarvis.bad")
                if ui.debug:
                    ui.console.print_exception(show_locals=False)
            return

        while True:
            try:
                user_input = ui.prompt()
                if not user_input:
                    continue
                command = user_input.lower().strip()
                if command in {"exit", "quit", "q", "/quit", "/exit"}:
                    logger.info("Interactive session ended normally by user exit command.")
                    ui.console.print("[jarvis.ai]JARVIS[/jarvis.ai] Goodbye, sir. Session ended.")
                    break
                if command == "/help":
                    ui.help()
                    continue
                if command in {"/status", "/models", "/agents", "/memory"}:
                    if command == "/status":
                        _show_status(ui, config, memory_service)
                    elif command == "/agents":
                        ui.agents()
                    else:
                        memory_health, model_health = _read_status(config, memory_service)
                        if command == "/models":
                            ui.models(config, model_health)
                        else:
                            ui.memory(memory_health)
                    continue
                if command == "/history":
                    ui.history(memory_service.get_session_messages(brain.session_id, limit=20))
                    continue
                if command == "/clear":
                    ui.console.clear()
                    continue
                if command == "/debug":
                    ui.debug = not ui.debug
                    ui.console.print(f"Detailed runtime activity {'enabled' if ui.debug else 'disabled'}.", style="jarvis.warn")
                    continue

                ui.user_message(user_input)
                with ui.console.status("[cyan]Thinking…[/cyan]", spinner="dots"):
                    result = brain.process(user_input)
                _show_result(ui, brain, result)

            except KeyboardInterrupt:
                logger.info("Interactive session ended due to KeyboardInterrupt (SIGINT / Ctrl+C).")
                ui.console.print("\n[jarvis.ai]JARVIS[/jarvis.ai] Session ended. Session interrupted.")
                break
            except EOFError:
                logger.info("Interactive session ended due to EOFError (input stream closed).")
                ui.console.print("\n[jarvis.ai]JARVIS[/jarvis.ai] Session ended. Input closed.")
                break
            except Exception as exc:
                logger.exception("Interactive request failed")
                ui.console.print(f"Request failed ({type(exc).__name__}). See logs/jarvis.log for details.", style="jarvis.bad")
                if ui.debug:
                    ui.console.print_exception(show_locals=False)
    finally:
        try:
            brain.close()
        except Exception:
            logger.exception("Error closing Jarvis resources")


if __name__ == "__main__":
    main()
