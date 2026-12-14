"""Structured lifecycle logging; the terminal UI owns user-facing output."""

import logging
from jarvis.common.events import LifecycleEvent


class JarvisLogger:
    @staticmethod
    def log_lifecycle(event: LifecycleEvent, data: dict = None) -> None:
        """Log lifecycle metadata without emitting prompts or search queries."""
        data = data or {}
        logger = logging.getLogger("jarvis.lifecycle")
        if event == LifecycleEvent.TASK_COMPLETED:
            metrics = data.get("metrics") or {}
            logger.info("Research completed status=%s elapsed=%.2fs sources=%s model_calls=%s rounds=%s mode=%s",
                        metrics.get("status", "UNKNOWN"), metrics.get("total_execution_time", 0),
                        metrics.get("sources_collected", 0), metrics.get("model_calls_count", 0),
                        metrics.get("research_rounds", 0), metrics.get("mode", "unknown"))
        else:
            logger.debug("Lifecycle event=%s metadata_keys=%s", event.value, sorted(data.keys()))


def get_logger():
    return JarvisLogger()
