"""MemoryService: Unified Facade for Jarvis Long-Term Memory."""

from __future__ import annotations

import json
import re
import logging
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from jarvis.memory.backup import MemoryBackupManager
from jarvis.memory.config import MemoryConfig
from jarvis.memory.consolidate import MemoryConsolidator
from jarvis.memory.db import MemoryDB
from jarvis.memory.embedder import OllamaEmbedder
from jarvis.memory.ingest import IngestionWorker
from jarvis.memory.migrate import MemoryMigrator
from jarvis.memory.models import (
    AgentEventRecord,
    ConversationMessage,
    ConversationRecord,
    EventRecord,
    Fact,
    InteractionRuleRecord,
    MemoryHit,
    SessionRecord,
    TaskRecord,
    TaskResultRecord,
)
from jarvis.memory.retrieve import MemoryRetriever
from jarvis.memory.vector_store import BaseVectorStore, ChromaVectorStore

logger = logging.getLogger(__name__)


class MemoryService:
    """The central unified facade through which Jarvis Brain and all agents interact with long-term memory."""

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        db: Optional[MemoryDB] = None,
        embedder: Optional[OllamaEmbedder] = None,
        vector_store: Optional[BaseVectorStore] = None,
        enable_background_worker: bool = True,
    ) -> None:
        self.config = config or MemoryConfig()
        self.config.ensure_directories()

        self.db = db or MemoryDB(self.config.db_path, redact=self.config.redact_secrets)
        self.embedder = embedder or OllamaEmbedder(self.config.embedder)
        self.vector_store = vector_store or ChromaVectorStore(
            persist_dir=self.config.vector_dir,
            config=self.config.vector_store,
        )

        self.backup_manager = MemoryBackupManager(
            data_dir=self.config.data_dir,
            db_filename=self.config.db_filename,
            vector_dir_name=self.config.vector_dir_name,
            db_instance=self.db,
        )

        self.retriever = MemoryRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            config=self.config.retrieval,
            db=self.db,
        )
        self.consolidator = MemoryConsolidator(self.db)
        self.ingest_worker = IngestionWorker(
            db=self.db,
            embedder=self.embedder,
            vector_store=self.vector_store,
            batch_size=self.config.embedder.batch_size,
        )

        self._active_session_id: Optional[str] = None
        self._last_recall_latency_ms: float = 0.0

        if enable_background_worker and self.config.enable_background_indexing:
            self.ingest_worker.start()

    @property
    def last_recall_latency_ms(self) -> float:
        return self._last_recall_latency_ms

    def start_session(self, session_id: Optional[str] = None) -> str:
        """Initialize and record a new interaction session."""
        sid = session_id or f"sess_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self._active_session_id = sid
        session_rec = SessionRecord(session_id=sid)
        self.db.insert_session(session_rec)
        logger.info("Started session: %s", sid)
        return sid

    def end_session(self, session_id: Optional[str] = None) -> None:
        """Conclude an interaction session and generate a session summary."""
        sid = session_id or self._active_session_id
        if not sid:
            return

        summary_id = None
        try:
            summary_id = self.consolidator.create_session_summary(sid)
            if summary_id:
                self.ingest_worker.notify()
        except Exception as e:
            logger.warning("Failed to create session summary: %s", e)

        self.db.end_session(sid, summary_id=summary_id)

        if self._active_session_id == sid:
            self._active_session_id = None
        logger.info("Ended session: %s", sid)

    def log_turn(
        self,
        session_id: Optional[str],
        role: str,
        agent: str,
        content: str,
        task_id: Optional[str] = None,
    ) -> str:
        """Record a single conversational turn in the authoritative event log."""
        sid = session_id or self._active_session_id or "default_session"
        event = EventRecord(
            session_id=sid,
            role=role,
            agent=agent,
            content=content,
            task_id=task_id,
        )
        event_id = self.db.insert_event(event)
        self.ingest_worker.notify()
        return event_id

    def list_conversations(self, limit: int = 50) -> List[ConversationRecord]:
        """List most recent conversation records."""
        return self.db.list_conversations(limit=limit)

    def get_session_messages(
        self,
        session_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[EventRecord]:
        """Retrieve chronological conversation messages for a session."""
        sid = session_id or self._active_session_id or "default_session"
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative")
            return self.db.get_recent_events(session_id=sid, limit=limit)
        return self.db.get_events_for_session(sid)

    def get_recent_messages(
        self, limit: int = 20, session_id: Optional[str] = None
    ) -> List[EventRecord]:
        """Retrieve recent messages, scoped to a session when one is supplied."""
        return self.db.get_recent_events(session_id=session_id, limit=limit)

    def log_task(self, task: TaskRecord) -> str:
        """Record a completed, failed, or cancelled task in authoritative storage."""
        if not task.session_id and self._active_session_id:
            task.session_id = self._active_session_id
        task_id = self.db.insert_or_replace_task(task)
        self.ingest_worker.notify()
        return task_id

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        """Fetch task record by task_id."""
        return self.db.get_task(task_id)

    def get_task_result(self, task_id: str) -> Optional[TaskResultRecord]:
        """Fetch task outcome and diagnostic result by task_id."""
        return self.db.get_task_result(task_id)

    def log_agent_event(
        self,
        event: Optional[AgentEventRecord] = None,
        *,
        agent: str = "brain",
        event_type: str = "lifecycle",
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Record an agent lifecycle, dispatch, error, or checkpoint event."""
        if event is None:
            sid = session_id or self._active_session_id or "default_session"
            details_str = json.dumps(details, ensure_ascii=False) if details else "{}"
            event = AgentEventRecord(
                agent=agent,
                event_type=event_type,
                task_id=task_id,
                session_id=sid,
                details_json=details_str,
            )
        else:
            if not event.session_id and self._active_session_id:
                event.session_id = self._active_session_id
        return self.db.insert_agent_event(event)

    def get_agent_events(
        self,
        agent: Optional[str] = None,
        task_id: Optional[str] = None,
        event_type: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[AgentEventRecord]:
        """Retrieve recent agent events with optional filtering."""
        return self.db.get_agent_events(
            agent=agent,
            task_id=task_id,
            event_type=event_type,
            session_id=session_id,
            limit=limit,
        )

    def get_agent_event(self, event_id: str) -> Optional[AgentEventRecord]:
        """Fetch a single agent event by event_id."""
        return self.db.get_agent_event(event_id)

    def add_fact(
        self,
        statement: str,
        subject: str = "user",
        source_event: Optional[str] = None,
        confidence: float = 0.7,
    ) -> str:
        """Record or update a durable user/project fact."""
        fact_id = self.consolidator.consolidate_fact(
            statement=statement,
            subject=subject,
            source_event=source_event,
            confidence=confidence,
        )
        self.ingest_worker.notify()
        return fact_id

    def recall(
        self,
        query: str,
        *,
        k: int = 5,
        agents: Optional[List[str]] = None,
        types: Optional[List[str]] = None,
        since: Optional[datetime] = None,
        budget_ms: int = 800,
        recent_context: Optional[str] = None,
    ) -> List[MemoryHit]:
        """Recall top relevant memories matching the query."""
        hits, latency = self.retriever.recall(
            query=query,
            k=k,
            agents=agents,
            types=types,
            recent_context=recent_context,
            budget_ms=budget_ms,
        )
        self._last_recall_latency_ms = latency
        return hits

    def recall_prompt_context(
        self,
        query: str,
        recent_context: Optional[str] = None,
        include_facts: bool = True,
    ) -> str:
        """One-stop recall method formatted for prompt injection into Brain/LLM."""
        active_facts = self.get_facts(subject=None) if include_facts else []
        if not self.retriever.should_retrieve(query):
            # Still provide active user facts even if past turns retrieval is skipped
            if active_facts:
                return self.retriever.format_context_for_prompt(hits=[], facts=active_facts)
            return ""

        hits = self.recall(query, recent_context=recent_context)
        recalled = self.retriever.format_context_for_prompt(hits=hits, facts=active_facts)
        if not hits:
            lexical_context = self._keyword_conversation_context(query)
            if lexical_context:
                recalled = "\n\n".join(part for part in (recalled, lexical_context) if part)
        return recalled

    def _keyword_conversation_context(self, query: str, limit: int = 5) -> str:
        """Search all SQLite history when semantic recall returns no relevant memories."""
        stop_words = {
            "about", "after", "again", "also", "answer", "before", "could", "does", "from",
            "have", "help", "into", "just", "more", "please", "said", "tell", "that", "their",
            "them", "there", "these", "they", "this", "what", "when", "where", "which", "while",
            "with", "would", "your", "were", "will", "been", "being", "does", "did", "how", "was",
            "the", "and", "for", "are", "you", "can", "not", "but", "all", "any", "who", "why",
            "our", "we", "i", "it", "is", "to", "of", "in", "on", "or", "as", "at", "by",
        }
        terms = {
            word for word in re.findall(r"[a-z0-9]{3,}", query.lower())
            if word not in stop_words
        }
        if not terms:
            return ""

        search_history = getattr(self.db, "search_history_terms", None)
        if callable(search_history):
            messages = search_history(sorted(terms), limit=limit)
            if not messages:
                return ""
            lines = [
                f"- ({message.ts[:10]}, session {message.session_id}, {message.role}) {message.content}"
                for message in messages if message.role in {"user", "assistant"}
            ]
            return "[Keyword-matched conversation history; verify relevance before using]\n" + "\n".join(lines) if lines else ""

        # Compatibility path for third-party DB implementations without full-history search.
        messages = self.get_recent_messages(limit=max(500, limit))
        scored = []
        for index, message in enumerate(messages):
            content_terms = set(re.findall(r"[a-z0-9]{3,}", message.content.lower()))
            matched = terms.intersection(content_terms)
            if len(matched) >= min(2, len(terms)):
                scored.append((len(matched) / len(terms), index, message))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected = []
        seen = set()
        for score, index, message in scored:
            if score <= 0 or message.event_id in seen:
                continue
            seen.add(message.event_id)
            selected.append((index, message))
            if len(selected) >= 5:
                break
        if not selected:
            return ""

        lines = []
        included = set()
        for index, message in sorted(selected, key=lambda item: item[0]):
            for paired in messages[max(0, index - 1):min(len(messages), index + 2)]:
                if paired.session_id != message.session_id or paired.role not in {"user", "assistant"}:
                    continue
                if paired.event_id in included:
                    continue
                included.add(paired.event_id)
                lines.append(
                    f"- ({paired.ts[:10]}, session {paired.session_id}, {paired.role}) {paired.content}"
                )
        return "[Keyword-matched conversation history; verify relevance before using]\n" + "\n".join(lines)

    def get_facts(self, subject: Optional[str] = None) -> List[Fact]:
        """Retrieve all currently active, non-superseded facts."""
        return self.db.get_active_facts(subject=subject)

    def get_fact(self, fact_id: str) -> Optional[Fact]:
        """Retrieve a fact by fact_id."""
        return self.db.get_fact(fact_id)

    def supersede_fact(self, old_fact_id: str, new_fact_id: str) -> None:
        """Mark an existing fact as superseded by another fact."""
        self.db.supersede_fact(old_fact_id, new_fact_id)
        if self.vector_store:
            try:
                self.vector_store.delete([old_fact_id, f"fact:{old_fact_id}"])
            except Exception:
                pass

    def delete_fact(self, fact_id: str) -> bool:
        """Delete or deactivate a fact by ID."""
        return self.forget(fact_id)

    def add_interaction_rule(
        self,
        trigger: str,
        response: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> InteractionRuleRecord:
        """Add or update an interaction rule in the dedicated interaction_rules table."""
        clean_trig = trigger.strip()
        clean_resp = response.strip()
        if not clean_trig or not clean_resp:
            raise ValueError("Trigger and response must not be empty.")

        now = datetime.now().isoformat()
        rule = InteractionRuleRecord(
            rule_id=f"rule_{uuid.uuid4().hex[:12]}",
            trigger=clean_trig,
            trigger_lower=clean_trig.lower(),
            response=clean_resp,
            is_active=1,
            created_at=now,
            updated_at=now,
            metadata_json=json.dumps(metadata) if metadata else "{}",
        )
        self.db.insert_or_update_rule(rule)
        return rule

    def match_interaction_rule(self, text: str) -> Optional[Dict[str, Any]]:
        """Find matching active interaction rule for user text and record match timestamp."""
        clean_text = text.strip()
        if not clean_text:
            return None
        rules = self.db.get_interaction_rules()
        for r in rules:
            trig = r.get("trigger", "").strip()
            if trig and clean_text.lower() == trig.lower():
                rule_id = r.get("rule_id")
                if rule_id and hasattr(self.db, "record_rule_matched"):
                    try:
                        self.db.record_rule_matched(rule_id)
                    except Exception:
                        pass
                return r
        return None

    def get_interaction_rules(self) -> List[Dict[str, Any]]:
        """Retrieve all active interaction rules with parsed trigger and response."""
        return self.db.get_interaction_rules()

    def delete_rule(self, trigger: str) -> bool:
        """Delete an active interaction rule by trigger."""
        return self.db.delete_interaction_rule(trigger)

    def get_identity_profile(self) -> Dict[str, Any]:
        """Retrieve structured active user profile (name, preferred address, relationship)."""
        return self.db.get_identity_profile()

    def set_authoritative_name(
        self, name: str, source_event: Optional[str] = None
    ) -> Dict[str, Any]:
        """Set authoritative user name and supersede conflicting name records."""
        fact, superseded = self.db.set_authoritative_name(name, source_event=source_event)
        # Remove corresponding vectors for superseded facts
        superseded_ids = self.db.get_superseded_fact_ids(fact.fact_id)
        vector_ids_to_delete: List[str] = []
        for fid in superseded_ids:
            vector_ids_to_delete.extend([fid, f"fact:{fid}"])
        for s in superseded:
            vector_ids_to_delete.extend([f"fact:{s}", s])
        vector_ids_to_delete = list(dict.fromkeys(vector_ids_to_delete))
        if vector_ids_to_delete:
            try:
                self.vector_store.delete(vector_ids_to_delete)
            except Exception:
                logger.warning("Failed to remove superseded name vectors", exc_info=True)
        self.ingest_worker.notify()
        return {
            "name": name,
            "fact_id": fact.fact_id,
            "superseded_statements": superseded,
        }

    def set_authoritative_preferred_address(
        self, address: str, source_event: Optional[str] = None
    ) -> Dict[str, Any]:
        """Set authoritative preferred address and supersede conflicting address records."""
        fact, superseded = self.db.set_authoritative_preferred_address(
            address, source_event=source_event
        )
        superseded_ids = self.db.get_superseded_fact_ids(fact.fact_id)
        vector_ids_to_delete: List[str] = []
        for fid in superseded_ids:
            vector_ids_to_delete.extend([fid, f"fact:{fid}"])
        for s in superseded:
            vector_ids_to_delete.extend([f"fact:{s}", s])
        vector_ids_to_delete = list(dict.fromkeys(vector_ids_to_delete))
        if vector_ids_to_delete:
            try:
                self.vector_store.delete(vector_ids_to_delete)
            except Exception:
                logger.warning("Failed to remove superseded address vectors", exc_info=True)
        self.ingest_worker.notify()
        return {
            "preferred_address": address,
            "fact_id": fact.fact_id,
            "superseded_statements": superseded,
        }

    def set_authoritative_identity_profile(
        self,
        name: str,
        preferred_address: str,
        source_event: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically update name and preferred address in authoritative storage."""
        name_fact, old_names, address_fact, old_addresses = (
            self.db.set_authoritative_identity_profile(
                name, preferred_address, source_event=source_event
            )
        )
        vector_ids_to_delete: List[str] = []
        for fact in (name_fact, address_fact):
            for fact_id in self.db.get_superseded_fact_ids(fact.fact_id):
                vector_ids_to_delete.extend([fact_id, f"fact:{fact_id}"])
        for statement in (*old_names, *old_addresses):
            vector_ids_to_delete.extend([f"fact:{statement}", statement])
        if vector_ids_to_delete:
            try:
                self.vector_store.delete(list(dict.fromkeys(vector_ids_to_delete)))
            except Exception:
                logger.warning("Failed to remove superseded identity vectors", exc_info=True)
        self.ingest_worker.notify()
        return {
            "name": name,
            "preferred_address": preferred_address,
            "name_fact_id": name_fact.fact_id,
            "preferred_address_fact_id": address_fact.fact_id,
            "superseded_name_statements": old_names,
            "superseded_address_statements": old_addresses,
        }

    def delete_preferred_address(self) -> List[str]:
        """Supersede/delete all active preferred address records."""
        removed_stmts, removed_ids = self.db.delete_preferred_address_records()
        vector_ids_to_delete: List[str] = []
        for fid in removed_ids:
            vector_ids_to_delete.extend([fid, f"fact:{fid}"])
        for r in removed_stmts:
            vector_ids_to_delete.extend([f"fact:{r}", r])
        vector_ids_to_delete = list(dict.fromkeys(vector_ids_to_delete))
        if vector_ids_to_delete:
            self.vector_store.delete(vector_ids_to_delete)
        return removed_stmts

    def delete_all_names(self) -> List[str]:
        """Supersede/delete all active name records."""
        removed_stmts, removed_ids = self.db.delete_all_names_records()
        vector_ids_to_delete: List[str] = []
        for fid in removed_ids:
            vector_ids_to_delete.extend([fid, f"fact:{fid}"])
        for r in removed_stmts:
            vector_ids_to_delete.extend([f"fact:{r}", r])
        vector_ids_to_delete = list(dict.fromkeys(vector_ids_to_delete))
        if vector_ids_to_delete:
            self.vector_store.delete(vector_ids_to_delete)
        return removed_stmts

    def get_name_records(self) -> Dict[str, List[str]]:
        """Return active and historical name records."""
        return self.db.get_name_records()

    def forget_fact(self, target: str) -> bool:
        """Find and delete facts matching target statement or subject."""
        facts = self.db.get_all_active_facts()
        forgotten = False
        target_lower = target.lower().strip()
        # Clean common conversational filler phrases like 'the preference about X' -> 'X'
        simplified_target = re.sub(
            r"^(?:the\s+)?(?:preference|fact|rule|memory)(?:\s+(?:about|regarding|for|on))?\s+",
            "",
            target_lower,
        ).strip()
        
        for f in facts:
            stmt_lower = f.statement.lower()
            subj_lower = f.subject.lower()
            matched = (
                target_lower in stmt_lower
                or target_lower in subj_lower
                or (simplified_target and (simplified_target in stmt_lower or simplified_target in subj_lower))
            )
            if matched:
                if self.forget(f.fact_id):
                    forgotten = True
        return forgotten

    def recent_tasks(self, agent: Optional[str] = None, n: int = 5) -> List[TaskRecord]:
        """Retrieve most recent task records."""
        return self.db.list_recent_tasks(agent=agent, limit=n)

    def forget(self, memory_id: str) -> bool:
        """Remove a record by ID from both authoritative SQLite storage and vector index."""
        deleted_from_db = self.db.delete_by_id(memory_id)
        # Attempt deleting corresponding vector index record IDs
        possible_vector_ids = [
            memory_id,
            f"event:{memory_id}",
            f"task:{memory_id}",
            f"fact:{memory_id}",
            f"sum:{memory_id}",
        ]
        self.vector_store.delete(possible_vector_ids)
        return deleted_from_db

    def reindex(self) -> int:
        """Rebuild the entire vector index from SQLite records."""
        logger.info("Rebuilding vector store index from SQLite...")
        self.vector_store.reset()
        self.db.reset_all_embedded_flags()
        total_indexed = self.ingest_worker.process_all_pending()
        logger.info("Reindex completed. Total indexed: %d", total_indexed)
        return total_indexed

    def migrate_legacy(self, legacy_file: Optional[Path | str] = None) -> Dict[str, Any]:
        """Run legacy migration from .jarvis_memory.json."""
        migrator = MemoryMigrator(self.db, legacy_file)
        report = migrator.migrate()
        if report.get("status") == "SUCCESS":
            self.ingest_worker.process_all_pending()
        return report

    def create_backup(self, backup_name: Optional[str] = None, note: str = "") -> Dict[str, Any]:
        """Create a complete, verified snapshot of SQLite, Chroma, and JSON stores."""
        return self.backup_manager.create_backup(backup_name, note=note)

    def restore_backup(self, backup_target: Path | str) -> Dict[str, Any]:
        """Safely restore all memory stores from an existing backup snapshot."""
        return self.backup_manager.restore_backup(backup_target)

    def list_backups(self) -> List[Dict[str, Any]]:
        """List all available backup snapshots."""
        return self.backup_manager.list_backups()

    def reset_memory(self, scope: str = "profile", create_backup: bool = True) -> Dict[str, Any]:
        """Safely execute a scoped memory reset.

        Scopes:
          - "profile": Resets profile facts and preferences (superseded_by='user_reset').
          - "rules": Resets interaction rules.
          - "history": Deletes episodic events, tasks, and summaries.
          - "all": Complete factory reset of all tables and vector stores.
        """
        valid_scopes = {"profile", "rules", "history", "all"}
        if scope not in valid_scopes:
            return {
                "status": "FAILED",
                "scope": scope,
                "reason": f"Invalid reset scope '{scope}'. Must be one of: {sorted(valid_scopes)}",
            }

        backup_report = None
        is_transient = False
        if create_backup:
            backup_report = self.create_backup(f"pre_reset_{scope}", note=f"Pre-reset snapshot for scope: {scope}")
            if not backup_report or backup_report.get("status") != "SUCCESS":
                return {
                    "status": "FAILED",
                    "scope": scope,
                    "reason": f"Pre-reset backup failed: {backup_report.get('reason') if backup_report else 'unknown error'}",
                    "backup": backup_report,
                }
            rollback_dir = backup_report["backup_dir"]
        else:
            transient_report = self.create_backup(f"_transient_pre_reset_{scope}", note="Transient snapshot for failure recovery")
            if not transient_report or transient_report.get("status") != "SUCCESS":
                return {
                    "status": "FAILED",
                    "scope": scope,
                    "reason": f"Failed to create pre-reset safety snapshot: {transient_report.get('reason') if transient_report else 'unknown error'}",
                }
            rollback_dir = transient_report["backup_dir"]
            is_transient = True

        result: Dict[str, Any] = {
            "status": "SUCCESS",
            "scope": scope,
            "backup": backup_report if not is_transient else None,
            "pre_reset_backup": backup_report.get("backup_name") if backup_report and not is_transient else None,
            "details": {},
        }

        try:
            if scope == "profile":
                count, fact_ids = self.db.reset_profile_facts_records()
                if fact_ids and hasattr(self.vector_store, "delete"):
                    vector_ids = []
                    for fid in fact_ids:
                        vector_ids.extend([fid, f"fact:{fid}"])
                    self.vector_store.delete(ids=vector_ids)
                # Synchronize legacy JSON if present
                if self.config.legacy_file_path.is_file():
                    try:
                        with open(self.config.legacy_file_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        if isinstance(data, dict):
                            data.pop("user_name", None)
                            data.pop("preferred_address", None)
                            data.pop("creator_relationship", None)
                            if "facts" in data and isinstance(data["facts"], dict):
                                facts_dict = data["facts"]
                                for k in ["user_name", "preferred_address", "relationship", "creator_relationship"]:
                                    facts_dict.pop(k, None)
                                pref_keys = [k for k in facts_dict if k.startswith("user_preference:") or k.startswith("preference:") or k == "preference"]
                                for pk in pref_keys:
                                    facts_dict.pop(pk, None)
                            if "history" in data and isinstance(data["history"], dict):
                                data["history"].pop("user_name", None)
                                data["history"].pop("preferred_address", None)
                        with open(self.config.legacy_file_path, "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2)
                    except Exception as e:
                        raise RuntimeError(f"Failed to synchronize legacy JSON file: {e}") from e

                result["details"]["facts_superseded"] = count
                result["details"]["superseded_ids"] = fact_ids

            elif scope == "rules":
                count, fact_ids = self.db.reset_interaction_rules_records()
                if fact_ids and hasattr(self.vector_store, "delete"):
                    vector_ids = []
                    for fid in fact_ids:
                        vector_ids.extend([fid, f"fact:{fid}"])
                    self.vector_store.delete(ids=vector_ids)
                # Synchronize legacy JSON if present
                if self.config.legacy_file_path.is_file():
                    try:
                        with open(self.config.legacy_file_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        if isinstance(data, dict):
                            rule_keys = [k for k in data if k.startswith("interaction_rule:")]
                            for rk in rule_keys:
                                data.pop(rk, None)
                            if "facts" in data and isinstance(data["facts"], dict):
                                facts_dict = data["facts"]
                                f_rules = [k for k in facts_dict if k.startswith("interaction_rule:")]
                                for fr in f_rules:
                                    facts_dict.pop(fr, None)
                        with open(self.config.legacy_file_path, "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2)
                    except Exception as e:
                        raise RuntimeError(f"Failed to synchronize legacy JSON file for rules: {e}") from e
                result["details"]["rules_superseded"] = count
                result["details"]["superseded_ids"] = fact_ids

            elif scope == "history":
                hist_res = self.db.reset_history_records()
                if hasattr(self.vector_store, "delete"):
                    self.vector_store.delete(where={"type": "episodic"})
                    self.vector_store.delete(where={"type": "task"})
                    self.vector_store.delete(where={"type": "summary"})
                result["details"] = hist_res

            elif scope == "all":
                self.db.clear_all_data()
                if hasattr(self.vector_store, "reset"):
                    self.vector_store.reset()
                if self.config.legacy_file_path.is_file():
                    try:
                        with open(self.config.legacy_file_path, "w", encoding="utf-8") as f:
                            json.dump({}, f, indent=2)
                    except Exception as e:
                        raise RuntimeError(f"Failed to clear legacy JSON file for scope 'all': {e}") from e
                result["details"]["all_cleared"] = True

            # Clean up transient snapshot if reset succeeded
            if is_transient and Path(rollback_dir).is_dir():
                shutil.rmtree(rollback_dir, ignore_errors=True)

        except Exception as e:
            logger.error(
                "Reset operation failed for scope '%s': %s. Initiating automatic rollback...",
                scope, e,
            )
            rb_result = self.restore_backup(rollback_dir)
            rolled_back = (rb_result.get("status") == "SUCCESS")
            if is_transient and Path(rollback_dir).is_dir():
                shutil.rmtree(rollback_dir, ignore_errors=True)

            return {
                "status": "FAILED",
                "scope": scope,
                "reason": f"Reset failed during execution: {e}. Pre-reset state was {'successfully recovered' if rolled_back else 'UNABLE to be recovered'}.",
                "rolled_back": rolled_back,
                "rollback_details": rb_result,
                "backup": backup_report if not is_transient else None,
                "pre_reset_backup": backup_report.get("backup_name") if backup_report and not is_transient else None,
            }

        return result

    def check_health(self) -> Dict[str, Any]:
        """Expose actual health state of database, vector store, Ollama endpoint, and embedding model."""
        # 1. Database health
        db_ok = False
        try:
            if hasattr(self.db, "is_healthy"):
                db_ok = self.db.is_healthy()
            else:
                db_ok = bool(self.db.get_meta("schema_version"))
        except Exception:
            db_ok = False

        # 2. Vector store health
        vec_ok = False
        try:
            if hasattr(self.vector_store, "is_healthy"):
                vec_ok = self.vector_store.is_healthy()
            elif hasattr(self.vector_store, "count"):
                self.vector_store.count()
                vec_ok = True
            else:
                vec_ok = True
        except Exception:
            vec_ok = False

        # 3. Ollama & embedding model health
        ollama_health: Dict[str, Any] = {}
        try:
            ollama_health = self.embedder.check_health(timeout=2.0)
        except Exception as e:
            ollama_health = {
                "available": False,
                "model": getattr(self.embedder, "model", "unknown"),
                "model_found": False,
                "endpoint": getattr(self.embedder, "host", "unknown"),
                "error": str(e),
            }

        endpoint_connected = bool(ollama_health.get("available", False))
        model_available = bool(ollama_health.get("model_found", False))

        semantic_operational = db_ok and vec_ok and endpoint_connected and model_available

        return {
            "database": "Available" if db_ok else "Unavailable",
            "vector_store": "Available" if vec_ok else "Unavailable",
            "ollama_endpoint": "Connected" if endpoint_connected else "Unavailable",
            "embedding_model": "Available" if model_available else ("Missing" if endpoint_connected else "Unavailable"),
            "semantic_retrieval": "Operational" if semantic_operational else "Degraded",
            "details": {
                "database_ok": db_ok,
                "vector_store_ok": vec_ok,
                "ollama_health": ollama_health,
                "in_outage": self.ingest_worker.is_outage() if hasattr(self.ingest_worker, "is_outage") else False,
            },
        }

    def close(self) -> None:
        """Cleanly shutdown workers and database connections."""
        try:
            worker_stopped = self.ingest_worker.stop()
        except Exception as e:
            logger.warning("Error stopping memory ingest worker: %s", e)
            return
        if worker_stopped is False:
            logger.warning("Memory stores remain open because the ingestion worker is still running")
            return
        try:
            self.db.close()
        except Exception as e:
            logger.warning("Error closing memory db: %s", e)
        if hasattr(self.vector_store, "close"):
            try:
                self.vector_store.close()
            except Exception as e:
                logger.warning("Error closing vector store: %s", e)
