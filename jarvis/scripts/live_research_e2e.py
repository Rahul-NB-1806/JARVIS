"""Exercise the live Brain-to-research-to-search pipeline in disposable storage."""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import tempfile
import time
import gc
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.brain_llm import OllamaBrainLLM
from jarvis.brain.decision_router import DecisionRouter
from jarvis.common.config import get_config
from jarvis.memory import MemoryService
from jarvis.memory.config import EmbedderConfig, MemoryConfig


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    config = get_config()
    with tempfile.TemporaryDirectory(prefix="jarvis-live-e2e-", ignore_cleanup_errors=True) as temp_dir:
        data_dir = Path(temp_dir) / "memory"
        memory = MemoryService(config=MemoryConfig(
            data_dir=data_dir,
            embedder=EmbedderConfig(model=config.embedding_model, host=config.ollama.host, timeout_seconds=45),
        ))
        brain_llm = OllamaBrainLLM(config.ollama.host, config.brain_model, timeout=config.qwen_timeout_seconds)
        router = DecisionRouter(
            api_key=os.environ.get("JEV_API_KEY", ""), model=config.jev_model,
            endpoint=config.jev_endpoint, timeout_seconds=config.jev_timeout_seconds,
            minimum_confidence=config.jev_min_confidence,
            semantic_classifier=brain_llm.interpret_intent,
            validate_delegation=config.semantic_validation_enabled,
        )
        brain = JarvisBrain(
            ollama_endpoint=config.ollama.host, ollama_model=config.brain_model,
            ollama_timeout=config.qwen_timeout_seconds, memory_service=memory, decision_router=router,
        )
        brain._log_callback = lambda _message: None
        prompt = (
            "Research NASA's Artemis II mission: determine its current official status, including whether it has "
            "already launched or completed and whether any future launch window still applies. Use current NASA "
            "sources, state update and event dates, and cite every factual claim."
        )
        started = time.perf_counter()
        final_text = ""
        status = "NOT_STARTED"
        task_id = ""
        db_counts = {}
        vector_count = None
        error = ""
        try:
            initial = brain.process(prompt)
            task_id = initial.task_id or ""
            if not task_id:
                raise RuntimeError(f"Supervisor did not submit research; response={initial.response_text[:300]!r}")
            deadline = time.monotonic() + 300
            result = None
            while time.monotonic() < deadline:
                result = brain.task_manager.get_task_result(task_id)
                if result is not None:
                    break
                time.sleep(0.5)
            if result is None:
                raise TimeoutError("Research task did not reach a terminal state in 300 seconds")
            status = str(getattr(result.status, "value", result.status)).upper()
            final_text = result.result or ""
            if status in {"COMPLETED", "PARTIAL_RESULT"}:
                brain_decision = brain.process(f"result {task_id}")
                final_text = brain_decision.response_text or final_text
            vector_count = memory.vector_store.count() if hasattr(memory.vector_store, "count") else None
            db_counts = {
                "messages": memory.db._get_connection().execute("SELECT COUNT(*) FROM conversation_messages").fetchone()[0],
                "tasks": memory.db._get_connection().execute("SELECT COUNT(*) FROM tasks").fetchone()[0],
                "task_results": memory.db._get_connection().execute("SELECT COUNT(*) FROM task_results").fetchone()[0],
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            brain.close()
            gc.collect()

        elapsed = time.perf_counter() - started
        urls = sorted(set(re.findall(r"https?://[^\s)\]>]+", final_text)))
        valid_urls = [url for url in urls if urlparse(url).scheme in {"http", "https"} and urlparse(url).hostname]
        report_date = date.today().isoformat()
        report = Path(f"reports/JARVIS_PHASE2_RESEARCH_E2E_{report_date}.md")
        report.parent.mkdir(parents=True, exist_ok=True)
        output = [
            f"# JARVIS Live Research Pipeline — {report_date}", "",
            "## Run", "",
            "Live request: determine Artemis II's current official status, whether the mission has launched or completed, and whether a future launch window applies. Brain, Research Agent, configured search provider, DeepResearcher synthesis, task storage, and final result were exercised. All session/task/database writes used a disposable temporary directory; the user's memory database was not opened.", "",
            f"- Status: **{status}**", f"- Elapsed: {elapsed:.2f}s", f"- Provider: `{os.getenv('SEARCH_PROVIDER', 'tavily')}`",
            f"- Task ID: `{task_id or 'not created'}`", f"- Temp SQLite counts before shutdown: `{db_counts}`",
            f"- Vector store records before shutdown: `{vector_count}`", f"- HTTP(S) links found in final report: {len(valid_urls)}",
            f"- Pipeline error: `{error or 'none'}`", "",
            "## Final response", "", final_text or "(No report was returned.)", "",
            "## Citation check", "",
            "URLs are counted from the final task output and checked for an HTTP(S) scheme and hostname. This structural check does not verify that each cited page supports its associated claim. Source IDs are not treated as proof of factual support.", "",
        ]
        output.extend(f"- {url}" for url in valid_urls)
        report.write_text("\n".join(output), encoding="utf-8")
        print(f"STATUS={status} ELAPSED={elapsed:.2f}s LINKS={len(valid_urls)} DB={db_counts} VECTOR={vector_count}")
        if error:
            print(f"ERROR={error}")
        print(f"REPORT={report}")


if __name__ == "__main__":
    main()
