"""Background Ingestion Worker and Text Chunk Builders for Jarvis Memory."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import List, Optional

from jarvis.memory.db import MemoryDB
from jarvis.memory.embedder import OllamaEmbedder
from jarvis.memory.models import EventRecord, Fact, SummaryRecord, TaskRecord, VectorRecord
from jarvis.memory.vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


def build_event_text(event: EventRecord, next_event: Optional[EventRecord] = None) -> str:
    """Build a compact, self-contained text chunk for a conversation event."""
    if event.role == "user" and next_event and next_event.role == "assistant":
        return f"User asked: {event.content}\nJarvis answered: {next_event.content}"
    elif event.role == "assistant":
        return f"Jarvis: {event.content}"
    else:
        return f"{event.role.capitalize()}: {event.content}"


def build_task_text(task: TaskRecord) -> str:
    """Build a natural language summary text chunk for a task record."""
    agent_name = task.agent.title()
    status_str = task.status.lower()
    outcome_str = f" Outcome: {task.outcome}" if task.outcome else ""
    return f"[{agent_name} Task] Request: {task.request}. Status: {status_str}.{outcome_str}"


def build_fact_text(fact: Fact) -> str:
    """Build a text chunk for a fact."""
    return f"Fact about {fact.subject}: {fact.statement}"


def build_summary_text(summary: SummaryRecord) -> str:
    """Build a text chunk for a periodic summary."""
    return f"Summary ({summary.scope}): {summary.text}"


class IngestionWorker:
    """Background worker that continuously indexes unembedded SQLite records into the vector store."""

    def __init__(
        self,
        db: MemoryDB,
        embedder: OllamaEmbedder,
        vector_store: BaseVectorStore,
        batch_size: int = 16,
        poll_interval: float = 1.0,
        outage_check_interval: float = 10.0,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.poll_interval = poll_interval
        self.outage_check_interval = outage_check_interval

        self._queue: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._in_outage = False

    def is_embedder_in_cooldown(self) -> bool:
        """Safely check if the embedder is in cooldown, handling mocks gracefully."""
        if hasattr(self.embedder, "is_in_cooldown") and callable(self.embedder.is_in_cooldown):
            try:
                res = self.embedder.is_in_cooldown()
                if isinstance(res, bool):
                    return res
                return False
            except Exception:
                return False
        return False

    def is_outage(self) -> bool:
        """Return True if background ingestion is paused due to embedder outage or cooldown."""
        return self._in_outage or self.is_embedder_in_cooldown()

    def start(self) -> None:
        """Start the background ingestion thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, name="JarvisMemoryIngestWorker", daemon=True)
            self._thread.start()
            logger.info("Memory Ingestion Worker started")

    def stop(self, timeout: float = 3.0) -> bool:
        """Signal the worker and return whether it fully stopped before timeout."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False

        if thread.is_alive():
            thread.join(timeout=timeout)
        if thread.is_alive():
            logger.warning("Memory Ingestion Worker did not stop within %.1f seconds", timeout)
            return False

        with self._lock:
            if self._thread is thread:
                self._thread = None
        logger.info("Memory Ingestion Worker stopped")
        return True

    def notify(self) -> None:
        """Notify the worker that new items are ready for embedding."""
        self._queue.put("work")

    def _run(self) -> None:
        """Main background loop."""
        while not self._stop_event.is_set():
            try:
                if self.is_outage():
                    # Paused during outage: wait on stop_event for outage_check_interval
                    if self._stop_event.wait(timeout=self.outage_check_interval):
                        break
                    # If embedder is still within cooldown, wait again
                    if self.is_embedder_in_cooldown():
                        continue
                    # Cooldown elapsed; attempt to process pending to see if service has recovered
                else:
                    # Normal polling: wait for notification or poll interval
                    try:
                        self._queue.get(timeout=self.poll_interval)
                    except queue.Empty:
                        pass

                if self._stop_event.is_set():
                    break

                indexed = self.process_pending()
                if indexed > 0 and self._in_outage:
                    logger.info("Memory Ingestion Worker: Ollama recovered, resumed indexing.")
                    self._in_outage = False

            except Exception as e:
                logger.error("Error in ingestion worker loop: %s", e, exc_info=True)
                if self._stop_event.wait(timeout=1.0):
                    break

    def process_pending(self) -> int:
        """Process a batch of pending unembedded records. Returns the number of indexed records."""
        if self.is_embedder_in_cooldown():
            self._in_outage = True
            return 0

        total_indexed = 0

        # 1. Process Facts
        unembedded_facts = self.db.get_unembedded_facts(limit=self.batch_size)
        if unembedded_facts:
            records_to_upsert: List[VectorRecord] = []
            embedded_ids: List[str] = []
            for fact in unembedded_facts:
                if self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break
                text = build_fact_text(fact)
                vec = self.embedder.embed_text(text)
                if vec:
                    records_to_upsert.append(
                        VectorRecord(
                            id=f"fact:{fact.fact_id}",
                            text=text,
                            vector=vec,
                            metadata={
                                "type": "semantic",
                                "subject": fact.subject,
                                "source_id": fact.fact_id,
                                "source_table": "facts",
                                "importance": 0.8,
                                "ts": fact.updated_at,
                            },
                        )
                    )
                    embedded_ids.append(fact.fact_id)
                elif self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break

            if records_to_upsert:
                try:
                    self.vector_store.upsert(records_to_upsert)
                    self.db.mark_facts_embedded(embedded_ids)
                    total_indexed += len(records_to_upsert)
                except Exception as e:
                    logger.error("Vector store insertion failed for facts: %s", e)
                    # Records remain unembedded in SQLite

        if self.is_embedder_in_cooldown():
            self._in_outage = True
            return total_indexed

        # 2. Process Tasks
        unembedded_tasks = self.db.get_unembedded_tasks(limit=self.batch_size)
        if unembedded_tasks:
            records_to_upsert = []
            embedded_ids = []
            for task in unembedded_tasks:
                if self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break
                text = build_task_text(task)
                vec = self.embedder.embed_text(text)
                if vec:
                    records_to_upsert.append(
                        VectorRecord(
                            id=f"task:{task.task_id}",
                            text=text,
                            vector=vec,
                            metadata={
                                "type": "task",
                                "agent": task.agent,
                                "kind": task.kind,
                                "status": task.status,
                                "session_id": task.session_id,
                                "source_id": task.task_id,
                                "source_table": "tasks",
                                "importance": 0.6,
                                "ts": task.finished_at or task.started_at or "",
                            },
                        )
                    )
                    embedded_ids.append(task.task_id)
                elif self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break

            if records_to_upsert:
                try:
                    self.vector_store.upsert(records_to_upsert)
                    self.db.mark_tasks_embedded(embedded_ids)
                    total_indexed += len(records_to_upsert)
                except Exception as e:
                    logger.error("Vector store insertion failed for tasks: %s", e)

        if self.is_embedder_in_cooldown():
            self._in_outage = True
            return total_indexed

        # 3. Process Events
        unembedded_events = self.db.get_unembedded_events(limit=self.batch_size)
        if unembedded_events:
            records_to_upsert = []
            embedded_ids = []
            for i, evt in enumerate(unembedded_events):
                if self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break
                next_evt = unembedded_events[i + 1] if i + 1 < len(unembedded_events) else None
                text = build_event_text(evt, next_evt)
                vec = self.embedder.embed_text(text)
                if vec:
                    records_to_upsert.append(
                        VectorRecord(
                            id=f"event:{evt.event_id}",
                            text=text,
                            vector=vec,
                            metadata={
                                "type": "episodic",
                                "role": evt.role,
                                "agent": evt.agent,
                                "session_id": evt.session_id,
                                "source_id": evt.event_id,
                                "source_table": "events",
                                "importance": 0.4,
                                "ts": evt.ts,
                            },
                        )
                    )
                    embedded_ids.append(evt.event_id)
                elif self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break

            if records_to_upsert:
                try:
                    self.vector_store.upsert(records_to_upsert)
                    self.db.mark_events_embedded(embedded_ids)
                    total_indexed += len(records_to_upsert)
                except Exception as e:
                    logger.error("Vector store insertion failed for events: %s", e)

        if self.is_embedder_in_cooldown():
            self._in_outage = True
            return total_indexed

        # 4. Process Summaries
        unembedded_summaries = self.db.get_unembedded_summaries(limit=self.batch_size)
        if unembedded_summaries:
            records_to_upsert = []
            embedded_ids = []
            for sum_rec in unembedded_summaries:
                if self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break
                text = build_summary_text(sum_rec)
                vec = self.embedder.embed_text(text)
                if vec:
                    records_to_upsert.append(
                        VectorRecord(
                            id=f"sum:{sum_rec.summary_id}",
                            text=text,
                            vector=vec,
                            metadata={
                                "type": "summary",
                                "scope": sum_rec.scope,
                                "source_id": sum_rec.summary_id,
                                "source_table": "summaries",
                                "importance": 0.7,
                                "ts": sum_rec.covers_to or sum_rec.covers_from or "",
                            },
                        )
                    )
                    embedded_ids.append(sum_rec.summary_id)
                elif self.is_embedder_in_cooldown():
                    self._in_outage = True
                    break

            if records_to_upsert:
                try:
                    self.vector_store.upsert(records_to_upsert)
                    self.db.mark_summaries_embedded(embedded_ids)
                    total_indexed += len(records_to_upsert)
                except Exception as e:
                    logger.error("Vector store insertion failed for summaries: %s", e)

        if not self.is_embedder_in_cooldown() and self._in_outage:
            self._in_outage = False

        return total_indexed

    def process_all_pending(self) -> int:
        """Process all unembedded records until none remain or outage occurs."""
        total = 0
        while True:
            if self.is_embedder_in_cooldown():
                break
            indexed = self.process_pending()
            total += indexed
            if indexed == 0:
                break
        return total
