"""Exercise DecisionRouter -> TaskManager -> ResearchAgent -> Qwen response."""

import os
import sys
import time

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.decision_router import DecisionRouter
from jarvis.common.config import get_config


def main() -> int:
    config = get_config()
    brain = JarvisBrain(
        ollama_endpoint=config.ollama.host,
        ollama_model=config.brain_model,
        ollama_timeout=config.qwen_timeout_seconds,
        decision_router=DecisionRouter(
            api_key=os.environ.get("JEV_API_KEY", ""),
            model=config.jev_model,
            endpoint=config.jev_endpoint,
            timeout_seconds=config.jev_timeout_seconds,
            minimum_confidence=config.jev_min_confidence,
        ),
    )
    submitted = brain.process("research the latest AI models")
    if not submitted.task_id:
        print(submitted.response_text)
        return 1
    task_id = submitted.task_id
    print(submitted.response_text)
    deadline = time.monotonic() + config.ollama.timeout_seconds * 4
    while time.monotonic() < deadline:
        task = brain.task_manager.get_task_status(task_id)
        if task and task["status"] in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"}:
            print(f"[TASK] {task_id} -> {task['status']}")
            if task["status"] != "COMPLETED":
                print(task.get("error") or "No error details")
                return 1
            final = brain.process(f"result {task_id}")
            print(final.response_text)
            return 0
        time.sleep(0.5)
    print(f"Timed out waiting for background task {task_id}.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
