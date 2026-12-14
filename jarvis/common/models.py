"""Common models and base schemas across Jarvis."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentType(str, Enum):
    NONE = "NONE"
    BRAIN = "BRAIN"
    RESEARCH = "RESEARCH"
    FILE = "FILE"
    FILES = "FILE"  # Compatibility alias
    CODING = "CODING"
    COMPUTER = "COMPUTER"
    PHONE = "PHONE"
    CONVERSATIONAL = "CONVERSATIONAL"


class AgentStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    NO_ACTION_REQUIRED = "NO_ACTION_REQUIRED"


class BaseAgentResult(BaseModel):
    agent_type: AgentType
    status: AgentStatus
    output: str = ""
    error: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
