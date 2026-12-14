"""Centralized Model Execution Scheduling for Jarvis AI.

Designed for resource-constrained environments:
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)
- RAM: 16 GB System Memory

Responsibilities:
1. Prioritize Supervisor (Qwen 2.5 3B) requests over background agent tasks.
2. Prevent concurrent inference collisions between large models (qwen2.5:3b and deepresearcher)
   that would exceed the 6.0 GB VRAM boundary.
3. Coordinate inference serialization so Ollama does not thrash or spill layers into CPU RAM.
4. Manage keep-alive lifetimes without blindly unloading the Brain model after each turn.
5. Permit lightweight embedding (nomic-embed-text) and non-LLM operations to proceed smoothly.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, Generator, Optional

logger = logging.getLogger(__name__)


class ModelPriority(IntEnum):
    """Priority levels for model execution."""
    CRITICAL_SUPERVISOR = 0   # Immediate Brain turns, intent routing, user responses
    HIGH_SUPERVISOR = 1       # Supervisor evaluation, synthesis, task planning
    STANDARD_AGENT = 2        # Research agent execution, multi-round queries
    BACKGROUND_EMBEDDING = 3  # Vector indexing, non-blocking ingest


@dataclass
class ModelUsageStats:
    model_name: str
    total_calls: int = 0
    total_inference_time_sec: float = 0.0
    last_used_timestamp: float = 0.0
    is_active: bool = False


class ModelScheduler:
    """Centralized inference execution scheduler and VRAM coordinator."""

    def __init__(self, ollama_host: Optional[str] = None) -> None:
        self.ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self._gpu_inference_lock = threading.RLock()
        self._priority_lock = threading.Condition(self._gpu_inference_lock)
        self._active_priority: Optional[ModelPriority] = None
        self._active_model: Optional[str] = None
        self._waiting_counts: Dict[ModelPriority, int] = {
            ModelPriority.CRITICAL_SUPERVISOR: 0,
            ModelPriority.HIGH_SUPERVISOR: 0,
            ModelPriority.STANDARD_AGENT: 0,
            ModelPriority.BACKGROUND_EMBEDDING: 0,
        }
        self._stats: Dict[str, ModelUsageStats] = {}
        self._qwen_keep_alive = os.getenv("QWEN_KEEP_ALIVE", "10m")
        self._research_keep_alive = os.getenv("RESEARCH_KEEP_ALIVE", "5m")

    def get_keep_alive(self, model_name: str) -> str:
        """Return configured keep_alive string for the given model."""
        name_lower = (model_name or "").lower()
        if "qwen" in name_lower:
            return self._qwen_keep_alive
        elif "deepresearcher" in name_lower or "research" in name_lower:
            return self._research_keep_alive
        return "5m"

    @contextmanager
    def acquire(
        self,
        model_name: str,
        priority: ModelPriority = ModelPriority.HIGH_SUPERVISOR,
        timeout_seconds: float = 120.0,
    ) -> Generator[None, None, None]:
        """Acquire permission to run inference on the target model according to priority."""
        deadline = time.time() + timeout_seconds

        with self._gpu_inference_lock:
            self._waiting_counts[priority] = self._waiting_counts.get(priority, 0) + 1
            try:
                while self._should_wait(priority, model_name):
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Model scheduler timed out waiting to acquire {model_name} (priority {priority.name})"
                        )
                    self._priority_lock.wait(timeout=min(remaining, 0.5))

                # Acquired
                self._active_priority = priority
                self._active_model = model_name
                stats = self._stats.setdefault(model_name, ModelUsageStats(model_name=model_name))
                stats.total_calls += 1
                stats.is_active = True
                stats.last_used_timestamp = time.time()
            finally:
                self._waiting_counts[priority] = max(0, self._waiting_counts.get(priority, 1) - 1)

        start_time = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start_time
            with self._gpu_inference_lock:
                stats = self._stats.get(model_name)
                if stats:
                    stats.total_inference_time_sec += elapsed
                    stats.is_active = False
                self._active_priority = None
                self._active_model = None
                self._priority_lock.notify_all()

    def _should_wait(self, priority: ModelPriority, model_name: str) -> bool:
        """Determine whether the incoming request must wait for active inference."""
        if self._active_priority is None:
            return False

        # If a higher priority task is already waiting, lower priority requests must yield
        for p in ModelPriority:
            if p < priority and self._waiting_counts.get(p, 0) > 0:
                return True

        # Keep one inference lease active at a time. Same-model calls used to
        # overlap and overwrite the single active-lease fields; when either
        # call exited, the other could then overlap a different model.
        return True

    def unload_model(self, model_name: str) -> bool:
        """Gracefully request Ollama to unload a model from VRAM by setting keep_alive=0."""
        try:
            import ollama
            client = ollama.Client(host=self.ollama_host)
            client.generate(model=model_name, keep_alive=0)
            logger.info("[SCHEDULER] Successfully unloaded model %s from VRAM", model_name)
            return True
        except Exception as e:
            logger.warning("[SCHEDULER] Could not unload model %s: %e", model_name, e)
            return False

    def get_status(self) -> Dict[str, Any]:
        """Return diagnostic status of model scheduler."""
        with self._gpu_inference_lock:
            return {
                "active_model": self._active_model,
                "active_priority": self._active_priority.name if self._active_priority else None,
                "waiting_counts": {p.name: c for p, c in self._waiting_counts.items()},
                "model_stats": {
                    name: {
                        "total_calls": s.total_calls,
                        "total_time_sec": round(s.total_inference_time_sec, 2),
                        "is_active": s.is_active,
                        "last_used": s.last_used_timestamp,
                    }
                    for name, s in self._stats.items()
                },
            }


_GLOBAL_SCHEDULER: Optional[ModelScheduler] = None
_SCHEDULER_LOCK = threading.Lock()


def get_model_scheduler() -> ModelScheduler:
    """Return singleton ModelScheduler instance."""
    global _GLOBAL_SCHEDULER
    if _GLOBAL_SCHEDULER is None:
        with _SCHEDULER_LOCK:
            if _GLOBAL_SCHEDULER is None:
                _GLOBAL_SCHEDULER = ModelScheduler()
    return _GLOBAL_SCHEDULER

