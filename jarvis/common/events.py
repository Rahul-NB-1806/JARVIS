"""Lifecycle events and event emitter for Jarvis architecture."""

from enum import Enum
from typing import Any, Callable, Dict, List


class LifecycleEvent(str, Enum):
    # System events
    SYSTEM_START = "SYSTEM_START"
    SYSTEM_SHUTDOWN = "SYSTEM_SHUTDOWN"

    # Brain events
    TASK_RECEIVED = "TASK_RECEIVED"
    BRAIN_ROUTING = "BRAIN_ROUTING"
    BRAIN_PLANNING = "BRAIN_PLANNING"
    BRAIN_EXECUTING = "BRAIN_EXECUTING"
    BRAIN_COMPLETED = "BRAIN_COMPLETED"

    # Agent Lifecycle events
    AGENT_STARTED = "AGENT_STARTED"
    AGENT_COMPLETED = "AGENT_COMPLETED"
    AGENT_FAILED = "AGENT_FAILED"

    # Research Agent specific events
    INTENT_ROUTING = "INTENT_ROUTING"
    RESEARCH_PLANNING = "RESEARCH_PLANNING"
    SEARCH_START = "SEARCH_START"
    SEARCH_COMPLETED = "SEARCH_COMPLETED"
    EVIDENCE_ANALYSIS = "EVIDENCE_ANALYSIS"
    EVALUATION_START = "EVALUATION_START"
    EVALUATION_COMPLETED = "EVALUATION_COMPLETED"
    MORE_RESEARCH_REQUIRED = "MORE_RESEARCH_REQUIRED"
    REPORT_GENERATION = "REPORT_GENERATION"
    TASK_COMPLETED = "TASK_COMPLETED"
    REPORT_SENT = "REPORT_SENT"


class EventEmitter:
    """Synchronous event emitter for decoupling components and metrics."""

    def __init__(self):
        self._listeners: List[Callable[[LifecycleEvent, Dict[str, Any]], None]] = []

    def add_listener(self, listener: Callable[[LifecycleEvent, Dict[str, Any]], None]) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_listener(self, listener: Callable[[LifecycleEvent, Dict[str, Any]], None]) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def emit(self, event: LifecycleEvent, data: Dict[str, Any] = None) -> None:
        payload = data or {}
        for listener in self._listeners:
            try:
                listener(event, payload)
            except Exception:
                # Observers must never crash the core flow
                pass
