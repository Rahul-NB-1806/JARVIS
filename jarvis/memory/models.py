"""Data models for the Jarvis Memory System."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class MemoryType(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    TASK = "task"
    SEMANTIC = "semantic"
    SUMMARY = "summary"


def generate_id(prefix: str = "") -> str:
    """Generate a time-sortable or unique identifier."""
    # Prefix + timestamp + hex uuid slice
    ts = int(time.time() * 1000)
    uid = uuid.uuid4().hex[:8]
    if prefix:
        return f"{prefix}_{ts}_{uid}"
    return f"{ts}_{uid}"


@dataclass
class MigrationRecord:
    version: int
    description: str
    applied_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConversationRecord:
    session_id: str
    title: Optional[str] = None
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    ended_at: Optional[str] = None
    summary_id: Optional[str] = None
    metadata_json: str = "{}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Alias for backwards compatibility
SessionRecord = ConversationRecord


@dataclass
class ConversationMessage:
    message_id: str = field(default_factory=lambda: generate_id("msg"))
    session_id: str = "default_session"
    ts: str = field(default_factory=lambda: datetime.now().isoformat())
    role: str = "user"  # "user" | "assistant" | "system" | "agent"
    agent: str = "brain"  # "brain" | "research" | "folder" | "mobile"
    content: str = ""
    task_id: Optional[str] = None
    embedded: int = 0

    @property
    def event_id(self) -> str:
        return self.message_id

    @event_id.setter
    def event_id(self, val: str) -> None:
        self.message_id = val

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["event_id"] = self.message_id
        return d


@dataclass
class EventRecord(ConversationMessage):
    """Backwards-compatible subclass of ConversationMessage."""

    def __init__(
        self,
        event_id: Optional[str] = None,
        session_id: str = "default_session",
        ts: Optional[str] = None,
        role: str = "user",
        agent: str = "brain",
        content: str = "",
        task_id: Optional[str] = None,
        embedded: int = 0,
        message_id: Optional[str] = None,
    ) -> None:
        mid = message_id or event_id or generate_id("evt")
        t = ts or datetime.now().isoformat()
        super().__init__(
            message_id=mid,
            session_id=session_id,
            ts=t,
            role=role,
            agent=agent,
            content=content,
            task_id=task_id,
            embedded=embedded,
        )


@dataclass
class InteractionRuleRecord:
    rule_id: str = field(default_factory=lambda: generate_id("rule"))
    trigger: str = ""
    trigger_lower: str = ""
    response: str = ""
    is_active: int = 1
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_matched_at: Optional[str] = None
    metadata_json: str = "{}"

    def __post_init__(self) -> None:
        if self.trigger and not self.trigger_lower:
            self.trigger_lower = self.trigger.strip().lower()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskResultRecord:
    result_id: str = field(default_factory=lambda: generate_id("res"))
    task_id: str = ""
    outcome: Optional[str] = None
    error_message: Optional[str] = None
    details_json: str = "{}"
    finished_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentEventRecord:
    event_id: str = field(default_factory=lambda: generate_id("agtevt"))
    agent: str = "brain"
    event_type: str = "lifecycle"  # "lifecycle" | "dispatch" | "error" | "checkpoint"
    task_id: Optional[str] = None
    session_id: Optional[str] = None
    details_json: str = "{}"
    ts: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def details(self) -> Dict[str, Any]:
        try:
            return json.loads(self.details_json) if self.details_json else {}
        except Exception:
            return {}

    @details.setter
    def details(self, val: Dict[str, Any]) -> None:
        self.details_json = json.dumps(val, ensure_ascii=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskRecord:
    task_id: str
    session_id: str = "default_session"
    agent: str = "research"
    kind: str = "research"  # "research" | "file_op" | "phone_call" | "general"
    request: str = ""
    status: str = "completed"  # "completed" | "partial" | "failed" | "cancelled" | "timeout"
    outcome: Optional[str] = None
    error_message: Optional[str] = None
    details_json: str = "{}"
    started_at: Optional[str] = None
    finished_at: Optional[str] = field(default_factory=lambda: datetime.now().isoformat())
    embedded: int = 0

    @property
    def details(self) -> Dict[str, Any]:
        try:
            return json.loads(self.details_json) if self.details_json else {}
        except Exception:
            return {}

    @details.setter
    def details(self, val: Dict[str, Any]) -> None:
        self.details_json = json.dumps(val, ensure_ascii=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Fact:
    fact_id: str = field(default_factory=lambda: generate_id("fact"))
    subject: str = "user"  # "user" | "project:jarvis" | "preference"
    statement: str = ""
    confidence: float = 0.7
    source_event: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    superseded_by: Optional[str] = None
    embedded: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SummaryRecord:
    summary_id: str = field(default_factory=lambda: generate_id("sum"))
    scope: str = "session"  # "session" | "day" | "week"
    covers_from: Optional[str] = None
    covers_to: Optional[str] = None
    text: str = ""
    embedded: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VectorRecord:
    id: str
    text: str
    vector: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryHit:
    id: str
    text: str
    type: str  # "episodic" | "task" | "semantic" | "summary"
    score: float = 0.0
    similarity: float = 0.0
    recency_score: float = 0.0
    importance_score: float = 0.0
    agent: str = "brain"
    ts: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    agent: str  # "research" | "folder" | "mobile"
    kind: str  # "research" | "file_op" | "phone_call"
    request: str  # original user request
    status: str  # "completed" | "failed" | "cancelled"
    outcome: str  # human-readable summary
    details: Dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
