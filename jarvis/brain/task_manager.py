"""
Task Manager - Responsible for task lifecycle management.

The Task Manager is responsible for:
- Creating task IDs
- Queueing tasks
- Starting background agent jobs
- Tracking task status
- Tracking running agents
- Managing concurrency
- Managing resource-aware execution
- Returning task results to the Brain
- Handling failures
- Handling timeouts
- Preventing duplicate tasks

This is normal Python code with deterministic logic - NOT an LLM-based manager.
"""

import json
import logging
import sqlite3
import uuid
import time
import threading
from typing import Dict, Optional, Any, List, Callable, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from .models import (
    TaskRequest,
    TaskResult,
    AgentType,
    ResourceLimits,
    ResourceSnapshot,
    BrainAction,
)

_TERMINAL_TASK_STATUSES = {"COMPLETED", "PARTIAL_RESULT", "FAILED", "CANCELLED", "TIMEOUT"}

from jarvis.agents.research.agent import ResearchAgent


logger = logging.getLogger(__name__)


class TaskManager:
    """
    Manages the lifecycle of tasks dispatched to specialized agents.

    Responsibilities:
    - Generate unique task IDs
    - Queue tasks for background execution
    - Start agent processes/threads
    - Track task status (QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT)
    - Track running agents and prevent duplicates
    - Enforce resource limits (concurrency, timeouts)
    - Collect results from agents and return them to the Brain
    - Handle task failures and cleanup
    """

    def __init__(self, resource_limits: ResourceLimits, memory_service: Optional[Any] = None):
        self.resource_limits = resource_limits
        self.memory_service = memory_service
        self._recorded_memory_tasks: set[str] = set()
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._task_lock = threading.RLock()
        self._status_callbacks: Dict[str, List[Callable[[TaskResult], None]]] = {}
        worker_count = max(
            2,
            resource_limits.max_concurrent_research
            + resource_limits.max_concurrent_coding
            + getattr(resource_limits, "max_concurrent_file", 2),
        )
        self._executor = ThreadPoolExecutor(max_workers=worker_count)
        self._active_locks: Dict[str, threading.Lock] = {}
        self._retry_locks: Dict[str, threading.Lock] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._idempotency_keys: Dict[str, str] = {}
        self._futures = {}
        self._agent_slots = {
            AgentType.RESEARCH: threading.BoundedSemaphore(resource_limits.max_concurrent_research),
            AgentType.CODING: threading.BoundedSemaphore(resource_limits.max_concurrent_coding),
            AgentType.FILE: threading.BoundedSemaphore(getattr(resource_limits, "max_concurrent_file", 2)),
        }
        self._timeout_timers: Dict[str, threading.Timer] = {}
        self._shutdown_event = threading.Event()
        self._shutdown_lock = threading.Lock()

        # Start the status monitoring thread
        self._monitor_thread = threading.Thread(
            target=self._status_monitoring_loop,
            daemon=True,
        )
        self._monitor_thread.start()

        logger.info("Task Manager initialized")

    @staticmethod
    def classify_failure(error: Any) -> Tuple[bool, str]:
        """Classify a task error into (is_retryable, failure_reason).

        Returns:
            Tuple of (retryable: bool, reason: str)
        """
        if isinstance(error, NotImplementedError):
            return False, "NOT_IMPLEMENTED"

        if isinstance(error, (ValueError, KeyError, TypeError)):
            return False, "VALIDATION_OR_LOGIC_ERROR"

        err_str = str(error).lower()
        if "cancelled by user" in err_str or "task cancelled" in err_str:
            return False, "CANCELLED"

        if "not implemented" in err_str:
            return False, "NOT_IMPLEMENTED"

        if "invalid key" in err_str or "unsupported" in err_str:
            return False, "UNSUPPORTED_OR_INVALID"

        # Transient network, socket, rate limits, or timeouts
        if any(
            token in err_str
            for token in [
                "timeout",
                "timed out",
                "connection",
                "connecterror",
                "network",
                "temporary",
                "rate limit",
                "429",
                "503",
                "execution slot",
            ]
        ):
            return True, "TRANSIENT_NETWORK_OR_TIMEOUT"

        exc_name = type(error).__name__ if isinstance(error, Exception) else ""
        if any(token in exc_name.lower() for token in ["timeout", "connection", "socket", "network"]):
            return True, "TRANSIENT_NETWORK_OR_TIMEOUT"

        return True, "RUNTIME_ERROR"

    def record_side_effect(self, task_id: str, effect_key: str) -> None:
        """Record an external side-effect checkpoint to ensure retries do not repeat completed external actions."""
        with self._task_lock:
            task_entry = self._tasks.get(task_id)
            if task_entry is not None:
                task_entry.setdefault("completed_side_effects", set()).add(effect_key)

    def is_side_effect_completed(self, task_id: str, effect_key: str) -> bool:
        """Query whether an external side-effect checkpoint has already completed for a task."""
        with self._task_lock:
            task_entry = self._tasks.get(task_id)
            if task_entry is not None:
                return effect_key in task_entry.get("completed_side_effects", set())
            return False

    def submit_task(self, task_request: TaskRequest) -> TaskResult:
        """
        Submit a task for execution with active deduplication and idempotency key support.

        Args:
            task_request: Structured TaskRequest containing all task details

        Returns:
            TaskResult with initial status (usually QUEUED)
        """
        idempotency_key = getattr(task_request, "idempotency_key", None)
        if idempotency_key:
            with self._task_lock:
                existing_id = self._idempotency_keys.get(idempotency_key)
                if existing_id and existing_id in self._tasks:
                    existing = self._tasks[existing_id]
                    logger.info(
                        "Idempotency key '%s' matched existing task %s (status=%s); returning existing result",
                        idempotency_key, existing_id, existing.get("status"),
                    )
                    return TaskResult(
                        task_id=existing_id,
                        status=existing.get("status"),
                        agent=existing.get("agent"),
                        result=existing.get("result"),
                        error=existing.get("error"),
                        completed_at=existing.get("completed_at"),
                        attempts=existing.get("attempts", 1),
                        retryable=existing.get("retryable"),
                        failure_reason=existing.get("failure_reason"),
                    )

        task_id = task_request.task_id or f"task_{uuid.uuid4().hex[:12]}"

        # Check for duplicate task IDs and prevent duplicate execution of active tasks
        with self._task_lock:
            if task_id in self._tasks:
                existing = self._tasks[task_id]
                if existing.get("status") in {"QUEUED", "RUNNING"}:
                    logger.warning(
                        "Task %s is already active with status %s; returning existing task to prevent duplicate execution",
                        task_id, existing.get("status"),
                    )
                    return TaskResult(
                        task_id=task_id,
                        status=existing.get("status"),
                        agent=existing.get("agent"),
                        result=existing.get("result"),
                        error=existing.get("error"),
                        completed_at=existing.get("completed_at"),
                        attempts=existing.get("attempts", 1),
                        retryable=existing.get("retryable"),
                        failure_reason=existing.get("failure_reason"),
                    )
                logger.warning(f"Duplicate task ID detected for non-active task: {task_id}")
                if not task_request.task_id:
                    task_id = f"task_{uuid.uuid4().hex[:12]}"

            if idempotency_key:
                self._idempotency_keys[idempotency_key] = task_id

            self._cancel_events[task_id] = threading.Event()
            max_retries = getattr(task_request, "max_retries", 2)

            # Create task tracking entry
            self._tasks[task_id] = {
                "task_id": task_id,
                "request": task_request,
                "status": "QUEUED",
                "created_at": time.time(),
                "started_at": None,
                "completed_at": None,
                "result": None,
                "error": None,
                "agent": task_request.agent,
                "context": task_request.context or {},
                "attempts": 1,
                "max_retries": max_retries,
                "retryable": None,
                "failure_reason": None,
                "completed_side_effects": set(),
            }

            # Initialize status callbacks if first task
            if task_id not in self._status_callbacks:
                self._status_callbacks[task_id] = []

        agent_name = getattr(task_request.agent, "value", task_request.agent)
        logger.info("[TASK] Submitted %s (agent: %s)", task_id, agent_name)
        
        timeout_seconds = task_request.timeout_seconds or self.resource_limits.default_timeout_seconds
        timer = threading.Timer(timeout_seconds, self._timeout_task, args=(task_id,))
        timer.daemon = True
        self._timeout_timers[task_id] = timer
        timer.start()

        # Start the task execution in background
        self._futures[task_id] = self._executor.submit(self._execute_task, task_id)

        # Return initial result
        result = TaskResult(
            task_id=task_id,
            status="QUEUED",
            agent=task_request.agent,
            attempts=1,
        )

        # Notify callbacks
        self._notify_callbacks(task_id, result)

        return result

    def retry_task(self, task_id: str) -> Optional[TaskResult]:
        """Retry a previously failed or timed-out task safely.

        Args:
            task_id: ID of the task to retry

        Returns:
            TaskResult with QUEUED status if retry succeeded, or None if task cannot be retried.
        """
        with self._task_lock:
            if task_id not in self._retry_locks:
                self._retry_locks[task_id] = threading.Lock()
            retry_lock = self._retry_locks[task_id]

        # Prevent concurrent retries on the same task ID
        if not retry_lock.acquire(blocking=False):
            logger.warning("Concurrent retry already in progress for task %s", task_id)
            return None

        try:
            with self._task_lock:
                task_entry = self._tasks.get(task_id)
                if not task_entry:
                    logger.warning("Retry requested for unknown task: %s", task_id)
                    return None

                current_status = task_entry.get("status")
                if current_status not in {"FAILED", "TIMEOUT"}:
                    logger.warning(
                        "Task %s cannot be retried: current status is %s (must be FAILED or TIMEOUT)",
                        task_id, current_status,
                    )
                    return None

                if task_entry.get("retryable") is False:
                    logger.warning(
                        "Task %s cannot be retried: permanent failure classified as non-retryable (%s)",
                        task_id, task_entry.get("failure_reason"),
                    )
                    return None

                attempts = task_entry.get("attempts", 1)
                max_retries = task_entry.get("max_retries", 2)
                if attempts > max_retries:
                    logger.warning(
                        "Task %s cannot be retried: maximum retry attempts exceeded (%d > %d)",
                        task_id, attempts, max_retries,
                    )
                    return None

                task_request = task_entry["request"]
                task_entry["attempts"] = attempts + 1
                task_entry["status"] = "QUEUED"
                task_entry["started_at"] = None
                task_entry["completed_at"] = None
                task_entry["result"] = None
                task_entry["error"] = None
                task_entry["retryable"] = None
                task_entry["failure_reason"] = None
                self._recorded_memory_tasks.discard(task_id)

                if task_id in self._cancel_events:
                    self._cancel_events[task_id].clear()
                else:
                    self._cancel_events[task_id] = threading.Event()

            timeout_seconds = task_request.timeout_seconds or self.resource_limits.default_timeout_seconds
            timer = threading.Timer(timeout_seconds, self._timeout_task, args=(task_id,))
            timer.daemon = True
            self._timeout_timers[task_id] = timer
            timer.start()

            self._futures[task_id] = self._executor.submit(self._execute_task, task_id)

            result = TaskResult(
                task_id=task_id,
                status="QUEUED",
                agent=task_request.agent,
                attempts=task_entry["attempts"],
            )
            self._notify_callbacks(task_id, result)
            logger.info("[TASK] %s -> RETRIED (QUEUED, attempt %d)", task_id, task_entry["attempts"])
            return result
        finally:
            retry_lock.release()

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current status of a task.

        Args:
            task_id: The task identifier

        Returns:
            Dict with task status information, or None if not found
        """
        with self._task_lock:
            task_entry = self._tasks.get(task_id)

        if task_entry is None:
            return None

        return {
            "task_id": task_id,
            "status": task_entry["status"],
            "agent": task_entry["agent"].value if hasattr(task_entry["agent"], 'value') else str(task_entry["agent"]),
            "created_at": task_entry["created_at"],
            "started_at": task_entry["started_at"],
            "completed_at": task_entry["completed_at"],
            "error": task_entry.get("error"),
            "result": task_entry.get("result"),
            "attempts": task_entry.get("attempts", 1),
            "retryable": task_entry.get("retryable"),
            "failure_reason": task_entry.get("failure_reason"),
            "user_input": task_entry["request"].user_input,
            "task_description": task_entry["request"].task_description,
        }

    def get_task_result(self, task_id: str) -> Optional[TaskResult]:
        """
        Get the full TaskResult for a completed task.

        Args:
            task_id: The task identifier

        Returns:
            TaskResult for any terminal task state, None while active or unknown
        """
        with self._task_lock:
            task_entry = self._tasks.get(task_id)

        if task_entry is None:
            return None

        if task_entry["status"] not in _TERMINAL_TASK_STATUSES:
            return None

        return TaskResult(
            task_id=task_entry["task_id"],
            status=task_entry["status"],
            agent=task_entry["agent"],
            result=task_entry.get("result"),
            error=task_entry.get("error"),
            completed_at=task_entry["completed_at"],
            execution_time_seconds=(
                task_entry["completed_at"] - task_entry["created_at"]
                if task_entry["completed_at"] and task_entry["created_at"]
                else None
            ),
            attempts=task_entry.get("attempts", 1),
            retryable=task_entry.get("retryable"),
            failure_reason=task_entry.get("failure_reason"),
        )

    def cancel_task(self, task_id: str) -> bool:
        """
        Cancel a queued or running task with cooperative cancellation propagation.

        Args:
            task_id: The task identifier to cancel

        Returns:
            True if task was successfully cancelled, False if not found
        """
        with self._task_lock:
            task_entry = self._tasks.get(task_id)
            if task_entry and task_entry["status"] in _TERMINAL_TASK_STATUSES:
                return False

            if task_entry is None:
                logger.warning(f"Task not found for cancellation: {task_id}")
                return False

            cancel_event = self._cancel_events.get(task_id)
            if cancel_event:
                cancel_event.set()

        future = self._futures.get(task_id)
        if future is not None:
            future.cancel()

        self._set_task_status(task_id, "CANCELLED", error="Cancelled by user")

        # Cancel any running agent thread if applicable
        self._cancel_agent_thread(task_id)

        logger.info("[TASK] %s -> CANCELLED", task_id)
        return True

    def list_tasks(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List tasks, optionally filtered by status.

        Args:
            status: Optional status filter (QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT)

        Returns:
            List of task info dicts
        """
        with self._task_lock:
            tasks = list(self._tasks.values())

        # Filter by status if specified
        if status:
            tasks = [t for t in tasks if t["status"] == status]

        return [
            {
                "task_id": t["task_id"],
                "status": t["status"],
                "agent": t["agent"].value if hasattr(t["agent"], 'value') else str(t["agent"]),
                "created_at": t["created_at"],
            }
            for t in tasks
        ]

    def get_all_tasks_status(self) -> List[Dict[str, Any]]:
        """Return all tasks status (alias for list_tasks)."""
        return self.list_tasks()

    def _execute_task(self, task_id: str) -> None:
        """
        Internal method: execute a task in the background thread.

        This is the core worker method that:
        1. Updates task status from QUEUED to RUNNING
        2. Determines which agent to run based on task request
        3. Executes the appropriate agent
        4. Collects the result
        5. Updates task status to COMPLETED/FAILED/TIMEOUT
        6. Notifies callbacks
        """
        cancel_event = self._cancel_events.get(task_id)
        if cancel_event and cancel_event.is_set():
            self._set_task_status(task_id, "CANCELLED", error="Cancelled by user")
            return

        with self._task_lock:
            task_entry = self._tasks.get(task_id)
            if task_entry is None:
                logger.error("[TASK] task_id=%s component=TaskManager error=task not found", task_id)
                return
            task_request = task_entry["request"]
            created_at = task_entry["created_at"]

        agent_type = task_request.agent
        if isinstance(agent_type, str):
            agent_type = AgentType(agent_type)
        slot = self._agent_slots.get(agent_type)
        timeout = task_request.timeout_seconds or self.resource_limits.default_timeout_seconds
        remaining = max(0.0, created_at + timeout - time.time())
        acquired = slot.acquire(timeout=remaining) if slot else True
        if not acquired:
            self._set_task_status(task_id, "TIMEOUT", error="Timed out waiting for an execution slot")
            return

        if cancel_event and cancel_event.is_set():
            if slot:
                slot.release()
            self._set_task_status(task_id, "CANCELLED", error="Cancelled by user")
            return

        started = time.time()
        try:
            with self._task_lock:
                task_entry = self._tasks.get(task_id)
                if task_entry is None or task_entry["status"] in {"CANCELLED", "TIMEOUT"}:
                    return
                task_entry["status"] = "RUNNING"
                task_entry["started_at"] = started
            logger.info("[TASK] %s -> RUNNING", task_id)

            # Inject cancellation event and task info into context for cooperative cancellation
            if task_request.context is None:
                task_request.context = {}
            task_request.context["cancel_event"] = cancel_event
            task_request.context["task_manager"] = self
            task_request.context["task_id"] = task_id

            # Get the task request
            if agent_type == AgentType.RESEARCH:
                result = self._execute_research_agent(task_request)
            elif agent_type == AgentType.FILE:
                result = self._execute_file_agent(task_request)
            elif agent_type == AgentType.NONE:
                self._set_task_status(task_id, "COMPLETED", result="No agent needed")
                return
            else:
                raise NotImplementedError(f"{agent_type.value.title()} Agent is not implemented")

            if cancel_event and cancel_event.is_set():
                self._set_task_status(task_id, "CANCELLED", error="Cancelled by user")
                return

            if time.time() - started >= timeout:
                self._set_task_status(task_id, "TIMEOUT", error=f"Task exceeded {timeout} second timeout")
                return
            if isinstance(result, tuple) and len(result) == 2 and result[0] == "PARTIAL_RESULT":
                self._set_task_status(task_id, "PARTIAL_RESULT", result=result[1])
            else:
                self._set_task_status(task_id, "COMPLETED", result=result)

        except Exception as e:
            duration = time.time() - started
            logger.error(
                "[TASK] timestamp=%.3f task_id=%s component=%s error=%s duration=%.2fs",
                time.time(), task_id, getattr(agent_type, "value", agent_type), e, duration,
                exc_info=True,
            )
            self._set_task_status(task_id, "FAILED", error=str(e))
        finally:
            timer = self._timeout_timers.pop(task_id, None)
            if timer:
                timer.cancel()
            if slot:
                slot.release()

    def _execute_research_agent(self, task_request: TaskRequest) -> str | tuple[str, str]:
        """
        Execute the Research Agent for a research task.
        """
        task_desc = task_request.task_description or "Research task"
        context = task_request.context or {}

        # Log the research task
        logger.info(f"Executing Research Agent task: {task_desc[:60]}...")

        # Get research agent from context or create a new one
        research_agent = context.get("research_agent")
        if research_agent is None:
            # Create Research Agent with LLM and search tool from context or create new ones
            llm = context.get("llm")
            search_tool = context.get("search_tool")
            
            if llm is None or search_tool is None:
                # Create default LLM and search tool if not provided
                from jarvis.llm.ollama import OllamaResearchLLM
                from jarvis.agents.research.search.providers import create_search_tool
                
                if llm is None:
                    from jarvis.common.config import get_config
                    ollama_cfg = get_config().ollama
                    llm = OllamaResearchLLM(
                        model=ollama_cfg.model,
                        host=ollama_cfg.host,
                        timeout_seconds=ollama_cfg.total_timeout_seconds,
                        connect_timeout_seconds=ollama_cfg.connect_timeout_seconds,
                        read_timeout_seconds=ollama_cfg.read_timeout_seconds,
                        total_timeout_seconds=ollama_cfg.total_timeout_seconds,
                    )
                if search_tool is None:
                    search_tool = create_search_tool()
            
            research_agent = ResearchAgent(
                llm=llm,
                search_tool=search_tool
            )

        # Execute the actual research agent
        try:
            research_result = research_agent.research(task_desc)

            status = getattr(research_result, "status", None)
            if isinstance(research_result, dict):
                status = research_result.get("status", status)
            normalized_status = str(getattr(status, "value", status)).upper()
            report = getattr(research_result, "report", None)
            if isinstance(research_result, dict):
                report = research_result.get("report", report)
            has_partial_evidence = bool(
                report and (
                    getattr(research_result, "findings", None)
                    or getattr(research_result, "sources", None)
                    or (isinstance(research_result, dict) and (
                        research_result.get("findings") or research_result.get("sources")
                    ))
                )
            )
            if normalized_status in {"FAILED", "ERROR"} and not has_partial_evidence:
                reason = getattr(research_result, "error", None)
                if isinstance(research_result, dict):
                    reason = research_result.get("error", reason)
                state = getattr(research_result, "state", None)
                if isinstance(state, dict):
                    reason = reason or state.get("status_reason")
                raise RuntimeError(reason or "Research Agent reported failure")
            
            # Extract the report from the research result
            if hasattr(research_result, 'report'):
                report = research_result.report
                if report:
                    if normalized_status in {"PARTIAL_RESULT", "FAILED", "ERROR"}:
                        report = "**Partial results:** Research did not complete fully.\n\n" + report
                        return "PARTIAL_RESULT", report
                    return report
                raise RuntimeError("Research Agent completed without producing a report")
            elif isinstance(research_result, dict) and 'report' in research_result:
                report = research_result['report']
                if report:
                    if normalized_status in {"PARTIAL_RESULT", "FAILED", "ERROR"}:
                        report = "**Partial results:** Research did not complete fully.\n\n" + report
                        return "PARTIAL_RESULT", report
                    return report
                raise RuntimeError("Research Agent completed without producing a report")
            else:
                # Fallback: convert to string
                return str(research_result)
                
        except Exception as e:
            logger.error(f"Research Agent execution error: {e}", exc_info=True)
            raise

    def _execute_file_agent(self, task_request: TaskRequest) -> str:
        """
        Execute the File Handling Agent for a file management task.
        """
        task_desc = task_request.task_description or "File task"
        context = task_request.context or {}
        logger.info(f"Executing File Agent task: {task_desc[:60]}...")

        file_agent = context.get("file_agent")
        if file_agent is None:
            from jarvis.agents.file.agent import FileAgent
            file_agent = FileAgent()

        file_result = file_agent.handle_task(task_request)
        if not file_result.success:
            err = file_result.error or file_result.message or "File operation failed"
            raise RuntimeError(err)

        return file_result.to_summary_text()


    def _execute_coding_agent(self, task_request: TaskRequest) -> str:
        """Execute the Coding Agent (not yet implemented)."""
        logger.info("Coding Agent not yet implemented - returning status")

        # Return a clear "not implemented" state rather than pretending
        return (
            "CODING AGENT NOT YET IMPLEMENTED: This feature is planned for "
            "a future version of Jarvis. The Coding Agent will use a separate "
            "coding model to generate, explain, and refactor code. For now, "
            "please use alternative approaches or wait for the Coding Agent "
            "to be implemented."
        )

    def _execute_computer_agent(self, task_request: TaskRequest) -> str:
        """Execute the Computer Agent (not yet implemented)."""
        return "COMPUTER AGENT NOT YET IMPLEMENTED"

    def _execute_phone_agent(self, task_request: TaskRequest) -> str:
        """Execute the Phone Agent (not yet implemented)."""
        return "PHONE AGENT NOT YET IMPLEMENTED"

    def _execute_unknown_agent(self, task_request: TaskRequest) -> str:
        """Execute an unknown/unsupported agent type."""
        return f"Agent type {getattr(task_request.agent, 'value', task_request.agent)} is not supported"

    def _set_task_status(
        self, task_id: str, status: str, result: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        """
        Update a task's status in the task store.

        Args:
            task_id: The task identifier
            status: New status string
            result: Result string (if completing)
            error: Error message (if failing)
        """
        with self._task_lock:
            task_entry = self._tasks.get(task_id)
            if task_entry is None:
                logger.error(f"Cannot set status: task {task_id} not found")
                return

            if task_entry["status"] in _TERMINAL_TASK_STATUSES:
                return

            # Update status
            task_entry["status"] = status

            # Update timestamps and failure classification
            if status in {"COMPLETED", "PARTIAL_RESULT"}:
                task_entry["completed_at"] = time.time()
                task_entry["result"] = result
            elif status in ("FAILED", "CANCELLED", "TIMEOUT"):
                task_entry["completed_at"] = time.time()
                task_entry["error"] = error
                retryable, failure_reason = self.classify_failure(error)
                task_entry["retryable"] = retryable
                task_entry["failure_reason"] = failure_reason
            completed_at = task_entry.get("completed_at")
            started_at = task_entry.get("started_at") or task_entry.get("created_at")
            duration = max(0.0, (completed_at or time.time()) - started_at)
            timer = self._timeout_timers.pop(task_id, None) if status in _TERMINAL_TASK_STATUSES else None

            logger.info("[TASK] %s -> %s", task_id, status)
            if status in {"COMPLETED", "PARTIAL_RESULT"} and task_entry["agent"] == AgentType.RESEARCH:
                logger.info("[RESEARCH] Completed in %.2f seconds (task_id=%s)", duration, task_id)

        if timer:
            timer.cancel()

        # Notify callbacks
        self._notify_callbacks(task_id, TaskResult(
            task_id=task_id,
            status=status,
            agent=task_entry["agent"],
            result=task_entry.get("result"),
            error=task_entry.get("error"),
            completed_at=completed_at,
            execution_time_seconds=duration,
            attempts=task_entry.get("attempts", 1),
            retryable=task_entry.get("retryable"),
            failure_reason=task_entry.get("failure_reason"),
        ))

        # Record terminal task outcome in long-term memory service
        if (
            getattr(self, "memory_service", None) is not None
            and status in _TERMINAL_TASK_STATUSES
            and task_id not in self._recorded_memory_tasks
        ):
            try:
                from datetime import datetime
                from jarvis.memory.models import TaskRecord
                import json as _json

                finished_ts = (
                    datetime.fromtimestamp(completed_at).isoformat()
                    if completed_at
                    else datetime.now().isoformat()
                )
                started_ts = (
                    datetime.fromtimestamp(started_at).isoformat()
                    if started_at
                    else None
                )
                agent_str = str(
                    getattr(task_entry["agent"], "value", task_entry["agent"])
                ).lower()
                req_text = (
                    task_entry["request"].user_input
                    or task_entry["request"].task_description
                    or ""
                )
                outcome_text = result or error
                task_record = TaskRecord(
                        task_id=task_id,
                        agent=agent_str,
                        kind="research" if "research" in agent_str else "general",
                        request=req_text,
                        status="partial" if status == "PARTIAL_RESULT" else status.lower(),
                        outcome=outcome_text,
                        details_json=_json.dumps(
                            {
                                k: v for k, v in task_entry.get("context", {}).items()
                                if k not in {"cancel_event", "task_manager"}
                            },
                            default=str,
                        ),
                        started_at=started_ts,
                        finished_at=finished_ts,
                    )
                for attempt in range(6):
                    try:
                        self.memory_service.log_task(task_record)
                        with self._task_lock:
                            self._recorded_memory_tasks.add(task_id)
                        break
                    except sqlite3.OperationalError as mem_err:
                        if "locked" not in str(mem_err).lower() or attempt == 5:
                            raise
                        time.sleep(0.1 * (2 ** attempt))
            except Exception as mem_err:
                logger.warning(
                    "Failed to record task outcome to MemoryService: %s", mem_err
                )

    def shutdown(self, wait: bool = True) -> None:
        """Wait for task writers before the shared memory database is closed."""
        with self._shutdown_lock:
            self._shutdown_event.set()
        self._executor.shutdown(wait=wait, cancel_futures=False)
        if wait:
            for timer in list(self._timeout_timers.values()):
                timer.cancel()
        if wait and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=1.0)

    def _timeout_task(self, task_id: str) -> None:
        """Mark a task timed out; Python worker threads cannot be force-killed."""
        with self._task_lock:
            entry = self._tasks.get(task_id)
            if not entry or entry["status"] in _TERMINAL_TASK_STATUSES:
                return
            elapsed = time.time() - (entry.get("started_at") or entry["created_at"])
        self._set_task_status(task_id, "TIMEOUT", error="Task exceeded its configured timeout")
        logger.error(
            "[TASK] timestamp=%.3f task_id=%s component=TaskManager error=timeout duration=%.2fs",
            time.time(), task_id, elapsed,
        )

    def _cancel_agent_thread(self, task_id: str) -> None:
        """Cancel any running agent thread for a task."""
        lock = self._active_locks.get(task_id)
        if lock:
            # Release the lock to signal cancellation
            with lock:
                pass
            self._active_locks.pop(task_id, None)
            logger.debug(f"Cancelled agent thread for task {task_id}")

    def _notify_callbacks(self, task_id: str, result: TaskResult) -> None:
        """
        Notify all registered callbacks about a task status change.

        Args:
            task_id: The task identifier
            result: The TaskResult with current status
        """
        callbacks = self._status_callbacks.get(task_id, [])
        for callback in callbacks:
            try:
                callback(result)
            except Exception as e:
                logger.warning(f"Callback error for task {task_id}: {e}")

    def add_status_callback(self, task_id: str, callback: Callable[[TaskResult], None]) -> None:
        """
        Add a callback function that will be notified when task status changes.

        Args:
            task_id: The task identifier to monitor
            callback: Function that accepts a TaskResult
        """
        with self._task_lock:
            if task_id not in self._status_callbacks:
                self._status_callbacks[task_id] = []
            self._status_callbacks[task_id].append(callback)

    def _status_monitoring_loop(self) -> None:
        """
        Background thread that monitors task statuses.

        This runs in a daemon thread and can be used for:
        - Cleaning up completed tasks
        - Resource management
        - Status persistence
        - Notification systems
        """
        while not self._shutdown_event.is_set():
            try:
                # Clean up very old completed tasks (older than 1 hour)
                current_time = time.time()
                with self._task_lock:
                    tasks_to_remove = []
                    for task_id, task_entry in self._tasks.items():
                        if (
                            task_entry["status"] == "COMPLETED"
                            and task_entry["completed_at"]
                            and (current_time - task_entry["completed_at"]) > 3600
                        ):
                            tasks_to_remove.append(task_id)

                    for task_id in tasks_to_remove:
                        # Be careful not to remove tasks still having active callbacks
                        if task_id not in self._status_callbacks:
                            self._tasks.pop(task_id, None)
                            logger.debug(f"Cleaned up old completed task: {task_id}")

                self._shutdown_event.wait(60)  # Interruptible minute interval

            except Exception as e:
                logger.error(f"Error in status monitoring loop: {e}")
                self._shutdown_event.wait(60)


# Convenience functions

def create_task_request(
    user_input: str,
    agent: AgentType,
    action: BrainAction = BrainAction.DELEGATE,
    priority: int = 1,
    timeout_seconds: Optional[int] = None,
    context: Optional[Dict[str, Any]] = None,
) -> TaskRequest:
    """
    Create a TaskRequest with a generated task ID.

    Args:
        user_input: Original user input
        agent: Target agent type
        action: Action to perform
        priority: Priority level (1-5)
        timeout_seconds: Optional timeout
        context: Additional context

    Returns:
        TaskRequest with generated task ID
    """
    import time as time_mod

    task_id = f"{agent.value}_{int(time_mod.time())}"

    return TaskRequest(
        task_id=task_id,
        user_input=user_input,
        agent=agent,
        action=action,
        task_description=user_input,
        priority=priority,
        timeout_seconds=timeout_seconds,
        context=context,
    )


def test_task_manager_basic():
    """Basic test of Task Manager functionality."""
    from .models import ResourceLimits

    rm = ResourceLimits()
    tm = TaskManager(rm)

    # Submit a simple research task
    task_req = TaskRequest(
        task_id="research_test_001",
        user_input="What is AWS?",
        agent=AgentType.RESEARCH,
        action=BrainAction.DELEGATE,
        task_description="What is AWS?",
        priority=4,
    )

    result = tm.submit_task(task_req)
    print(f"Task submitted: {result.task_id}, status: {result.status}")

    # Check status after a brief wait
    import time
    time.sleep(1)

    status = tm.get_task_status("research_test_001")
    print(f"Task status: {status}")

    # List tasks
    all_tasks = tm.list_tasks()
    print(f"Total tasks: {len(all_tasks)}")

    return True


if __name__ == "__main__":
    # Basic functionality test
    print("=== Task Manager Basic Test ===")
    test_task_manager_basic()
    print("=== Test Complete ===")


