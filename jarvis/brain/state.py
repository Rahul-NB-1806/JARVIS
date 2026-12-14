"""Global Brain task and session state."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from jarvis.brain.models import BrainPlan, ConversationMessage, BrainResult


class BrainState(BaseModel):
    session_id: str = "default_session"
    active_goal: Optional[str] = None
    current_plan: Optional[BrainPlan] = None
    history: List[BrainResult] = Field(default_factory=list)
    variables: Dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=datetime.now)
