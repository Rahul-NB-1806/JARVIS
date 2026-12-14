"""
Brain Data Models and Enums for the Jarvis BRAIN layer.

Structured models for Brain decisions, task management, and resource tracking.
All models use Pydantic for validation and serialization.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional, Dict, Any, Literal, List
from pydantic import BaseModel, Field
from datetime import datetime


# ============================================================
# Agent Identifiers
# ============================================================

class AgentType(str, Enum):
    """Possible specialized agent types."""
    NONE = "NONE"
    RESEARCH = "RESEARCH"
    CODING = "CODING"
    COMPUTER = "COMPUTER"
    PHONE = "PHONE"
    FILE = "FILE"
    CONVERSATIONAL = "CONVERSATIONAL"
    BRAIN = "BRAIN"


class AgentStatus(str, Enum):
    """Agent status."""
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    NO_ACTION_REQUIRED = "NO_ACTION_REQUIRED"

class ConversationMessage(BaseModel):
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)



# ============================================================
# Brain Actions
# ============================================================

class BrainAction(str, Enum):
    """Possible actions the Brain can take."""
    RESPOND = "RESPOND"
    DELEGATE = "DELEGATE"
    WAIT = "WAIT"
    FOLLOW_UP = "FOLLOW_UP"
    COMPLETE = "COMPLETE"


# ============================================================
# Response Modes
# ============================================================

class ResponseMode(str, Enum):
    """How the Brain should formulate its response."""
    DIRECT = "DIRECT"
    SUMMARY = "SUMMARY"
    DETAILED = "DETAILED"
    CONCISE = "CONCISE"


# ============================================================
# Intent Category
# ============================================================

class IntentCategory(str, Enum):
    CONVERSATION = "CONVERSATION"
    INFORMATION = "INFORMATION"
    CAPABILITY_QUESTION = "CAPABILITY_QUESTION"
    EXPLANATION_QUESTION = "EXPLANATION_QUESTION"
    RESEARCH_REQUEST = "RESEARCH_REQUEST"
    CODING_REQUEST = "CODING_REQUEST"
    COMPUTER_REQUEST = "COMPUTER_REQUEST"
    PHONE_REQUEST = "PHONE_REQUEST"
    FILE_REQUEST = "FILE_REQUEST"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"

# Compatibility aliases for existing callers.
BrainIntent = IntentCategory





# ============================================================
# Complexity
# ============================================================

class Complexity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


# ============================================================
# Execution Strategy
# ============================================================

class ExecutionStrategy(str, Enum):
    DIRECT = "DIRECT"
    DELEGATE = "DELEGATE"
    ASK_CLARIFICATION = "ASK_CLARIFICATION"
    MULTI_STEP = "MULTI_STEP"


# ============================================================
# Decision Route (JEV or Qwen output)
# ============================================================

class DecisionRoute(BaseModel):
    """Validated semantic interpretation returned by JEV or Qwen."""

    intent: IntentCategory
    route: ExecutionStrategy
    agent: AgentType = AgentType.NONE
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = Field(default="jev", description="jev, qwen, or safe fallback")
    status: Literal["READY", "NOT_IMPLEMENTED", "NEEDS_CLARIFICATION"] = "READY"
    reasoning_summary: str = ""
    complexity: Complexity = Complexity.LOW
    requires_reasoning: bool = False
    requires_agent: bool = False
    needs_clarification: bool = False
    response_text: str = ""
    task_text: str = ""

    model_config = {"use_enum_values": True}


# ============================================================
# Intent Interpretation (strict Qwen output)
# ============================================================

class IntentInterpretation(BaseModel):
    """Strict Qwen semantic fallback/validator output; never executed directly."""

    intent: IntentCategory
    action: ExecutionStrategy
    complexity: Complexity = Complexity.LOW
    requires_reasoning: bool = False
    requires_agent: bool = False
    agent: AgentType = AgentType.NONE
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    needs_clarification: bool = False
    task: str = ""
    response_text: str = ""

    model_config = {"use_enum_values": True}


# ============================================================
# Plan Step
# ============================================================

class PlanStep(BaseModel):
    step_id: int
    agent: AgentType
    instruction: str
    depends_on: List[int] = Field(default_factory=list)
    status: AgentStatus = AgentStatus.IDLE
    result: Optional[str] = None


# ============================================================
# Brain Plan
# ============================================================

class BrainPlan(BaseModel):
    goal: str
    steps: List[PlanStep] = Field(default_factory=list)


# ============================================================
# Brain Request
# ============================================================
class BrainRequest(BaseModel):
    user_input: str
    session_id: str = "default_session"
    context: Dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Brain Result
# ============================================================

class BrainResult(BaseModel):
    user_input: str
    intent: IntentCategory
    primary_agent: AgentType
    response: str
    steps_executed: int = Field(default=1, description="Number of steps executed")
    execution_time_sec: float = Field(default=0.0, description="Execution time in seconds")
    agent_results: Dict[str, Any] = Field(default_factory=dict, description="Results from specialized agents")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="Performance metrics")

    model_config = {"use_enum_values": True}


# ============================================================
# Brain Decision
# ============================================================


class AgentTaskRecord(BaseModel):
    """Simple record of a task."""
    task_id: str = Field(default="", description="Unique identifier for the task")
    agent_type: AgentType = Field(default=AgentType.RESEARCH, description="Agent type")
    user_request: str = Field(default="", description="Original user request")
    task_description: str = Field(default="", description="Description of work for the agent")
    status: str = Field(default="QUEUED", description="Task status")
    result: Optional[str] = Field(default=None, description="Task result")
    error: Optional[str] = Field(default=None, description="Error message")
    started_at: Optional[float] = Field(default=None, description="Task start time")
    completed_at: Optional[float] = Field(default=None, description="Task completion time")

    model_config = {"use_enum_values": True}

class BrainDecision(BaseModel):
    """
    Structured decision output from the Brain when processing a user request.

    This model replaces free-form LLM text parsing with validated,
    predictable fields that the rest of the system can act upon.
    """

    intent: str = Field(description="The user's core intent/purpose")
    requires_agent: bool = Field(
        description="Whether a specialized agent is needed"
    )
    agent: AgentType = Field(
        description="Which agent to delegate to, if any"
    )
    action: BrainAction = Field(
        description="The action Brain should take (RESPOND, DELEGATE, WAIT, etc.)"
    )
    task: str = Field(
        description="The task description to send to the agent"
    )
    priority: int = Field(
        default=1,
        ge=1,
        le=5,
        description="Priority level (1=low, 5=high)"
    )
    response_mode: ResponseMode = Field(
        default=ResponseMode.DIRECT,
        description="How to format the final response"
    )
    reasoning_summary: str = Field(
        default="",
        description="Brief summary of the reasoning behind this decision"
    )
    response_text: str = Field(
        default="",
        description="Generated response text for direct responses"
    )
    task_id: Optional[str] = Field(default=None, description="Background task ID, when delegated")

    model_config = {"use_enum_values": True}

    # Helper properties for quick checks
    @property
    def is_conversational(self) -> bool:
        return self.agent == AgentType.NONE and self.action == BrainAction.RESPOND

    @property
    def is_research(self) -> bool:
        return self.agent == AgentType.RESEARCH

    @property
    def is_coding(self) -> bool:
        return self.agent == AgentType.CODING

    @property
    def is_file(self) -> bool:
        return self.agent == AgentType.FILE


# ============================================================
# Task Request Model
# ============================================================

class TaskRequest(BaseModel):
    """
    Structured request sent to the Task Manager.

    Contains all information needed to create and queue a task
    for a specialized agent.
    """

    task_id: Optional[str] = Field(default=None, description="Unique identifier for the task")
    user_input: str = Field(description="Original user input")
    agent: AgentType = Field(description="Target agent type")
    action: BrainAction = Field(description="Action to perform")
    task_description: str = Field(description="Description of work for the agent")
    priority: int = Field(default=1, ge=1, le=5)
    timeout_seconds: Optional[int] = Field(
        default=None,
        description="Maximum seconds before task times out"
    )
    context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional context for the agent"
    )
    idempotency_key: Optional[str] = Field(
        default=None,
        description="Optional idempotency key to prevent duplicate task submissions"
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        description="Maximum retry attempts allowed for transient failures"
    )

    model_config = {"use_enum_values": True}


# ============================================================
# Task Result Model
# ============================================================

class TaskResult(BaseModel):
    """
    Structured result returned from the Task Manager.

    Contains the status, output, and metadata of a completed task.
    """

    task_id: str = Field(description="Task identifier")
    status: Literal[
        "QUEUED", "RUNNING", "COMPLETED", "PARTIAL_RESULT", "FAILED", "CANCELLED", "TIMEOUT"
    ] = Field(description="Current task status")
    agent: AgentType = Field(description="Agent that handled the task")
    result: Optional[str] = Field(
        default=None,
        description="Agent result/output (if completed)"
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message (if failed)"
    )
    completed_at: Optional[float] = Field(
        default=None,
        description="Unix timestamp when task completed"
    )
    execution_time_seconds: Optional[float] = Field(
        default=None,
        description="How long the task ran (seconds)"
    )
    attempts: int = Field(
        default=1,
        ge=1,
        description="Execution attempts executed for this task"
    )
    retryable: Optional[bool] = Field(
        default=None,
        description="Whether a failure is classified as retryable"
    )
    failure_reason: Optional[str] = Field(
        default=None,
        description="Classified failure category or reason"
    )

    model_config = {"use_enum_values": True}


# ============================================================
# Resource Status Enums
# ============================================================

class ResourceStatus(str, Enum):
    """Resource availability status."""
    AVAILABLE = "AVAILABLE"
    BUSY = "BUSY"
    EXHAUSTED = "EXHAUSTED"
    LIMITED = "LIMITED"


# ============================================================
# Resource Limits Configuration
# ============================================================

class ResourceLimits(BaseModel):
    """
    Configurable resource limits for concurrent execution.

    Designed for the Jarvis machine:
    - 16 GB RAM
    - NVIDIA RTX 3050 with 6 GB VRAM
    """

    max_concurrent_llm_jobs: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Max simultaneous LLM/inference jobs",
    )
    max_concurrent_research: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Max simultaneous Research Agent jobs"
    )
    max_concurrent_coding: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Max simultaneous Coding Agent jobs"
    )
    max_concurrent_file: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Max simultaneous File Agent jobs"
    )
    default_timeout_seconds: int = Field(
        default=300,
        ge=30,
        le=600,
        description="Default task timeout in seconds (5 min)"
    )
    brain_priority_boost: bool = Field(
        default=True,
        description="Whether Brain gets priority over background workers"
    )
    ram_gb: float = Field(
        default=16.0,
        ge=1.0,
        description="Total system RAM in GB"
    )
    vram_gb: float = Field(
        default=6.0,
        ge=1.0,
        description="Total GPU VRAM in GB"
    )

    def available_concurrency(self, agent_type: AgentType) -> int:
        """Get max concurrent tasks for a given agent type."""
        limits = {
            AgentType.RESEARCH: self.max_concurrent_research,
            AgentType.CODING: self.max_concurrent_coding,
            AgentType.FILE: self.max_concurrent_file,
            AgentType.NONE: self.max_concurrent_llm_jobs,
            AgentType.COMPUTER: self.max_concurrent_coding,
            AgentType.PHONE: self.max_concurrent_coding,
        }
        return limits.get(agent_type, 1)

    def is_resource_available(self, agent_type: AgentType) -> bool:
        """Check if we can start a new task of this type."""
        agent_name = agent_type.value.lower() if hasattr(agent_type, "value") else str(agent_type).lower()
        current = getattr(self, f"active_{agent_name}", 0)
        max_conc = self.available_concurrency(agent_type)
        return current < max_conc


# ============================================================
# Resource Snapshot (runtime tracking)
# ============================================================

class ResourceSnapshot(BaseModel):
    """Runtime snapshot of current resource usage."""

    cpu_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    ram_used_gb: float = Field(default=0.0, ge=0.0)
    ram_total_gb: float = Field(default=16.0, ge=1.0)
    vram_used_gb: float = Field(default=0.0, ge=0.0)
    vram_total_gb: float = Field(default=6.0, ge=1.0)
    active_llm_jobs: int = Field(default=0, ge=0)
    active_research: int = Field(default=0, ge=0)
    active_coding: int = Field(default=0, ge=0)

    @property
    def free_ram_gb(self) -> float:
        return max(0.0, self.ram_total_gb - self.ram_used_gb)

    @property
    def free_vram_gb(self) -> float:
        return max(0.0, self.vram_total_gb - self.vram_used_gb)

    @property
    def utilization_ratio(self) -> float:
        """Overall resource utilization (0.0 = empty, 1.0 = full)."""
        total_capacity = self.ram_total_gb + self.vram_total_gb
        total_used = self.ram_used_gb + self.vram_used_gb
        if total_capacity == 0:
            return 0.0
        return min(1.0, total_used / total_capacity)
