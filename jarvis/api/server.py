"""HTTP API server for Jarvis Assistant and Control Center."""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from jarvis.brain.brain import JarvisBrain
from jarvis.brain.models import BrainDecision

logger = logging.getLogger(__name__)

# Security headers & schemes
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def _is_local_request(request: Request) -> bool:
    """Determine whether request originates from loopback or test client."""
    client_host = getattr(getattr(request, "client", None), "host", "")
    return client_host in {"127.0.0.1", "::1", "localhost", "testclient"}


def verify_api_key(
    request: Request,
    api_key_header: Optional[str] = Security(_api_key_header),
    bearer_creds: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
) -> bool:
    """Verify API authentication.

    - If JARVIS_API_KEY is configured: enforces matching key via X-API-Key or Bearer token.
    - If JARVIS_API_KEY is not configured:
        - Secure by default: rejects unauthenticated requests with HTTP 401.
        - Development without authentication is supported ONLY as an explicit opt-in
          restricted to localhost via JARVIS_ALLOW_UNAUTHENTICATED_LOCAL=1.
        - Remote non-loopback requests without authentication are always rejected with HTTP 403.
    """
    configured_key = os.environ.get("JARVIS_API_KEY", "").strip()
    provided_key = api_key_header or (bearer_creds.credentials if bearer_creds else None)

    if configured_key:
        if not provided_key or provided_key != configured_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return True

    # If key is NOT configured:
    # Explicit opt-in required for unauthenticated development
    allow_unauth_local = os.environ.get("JARVIS_ALLOW_UNAUTHENTICATED_LOCAL", "0").lower() in {"1", "true", "yes"}

    if not _is_local_request(request):
        # Remote request without API key is always forbidden
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Remote API access requires JARVIS_API_KEY to be configured",
        )

    if not allow_unauth_local:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required: JARVIS_API_KEY is not configured. For local development without authentication, set JARVIS_ALLOW_UNAUTHENTICATED_LOCAL=1.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return True


# ============================================================
# API Request & Response Schemas
# ============================================================

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8192, description="The user prompt or command to process.")
    session_id: Optional[str] = Field(None, max_length=128, description="Optional session or conversation ID.")


class ChatResponse(BaseModel):
    response_text: str
    action: str
    intent: str
    confidence: Optional[float] = None
    task_id: Optional[str] = None
    agent: Optional[str] = None
    execution_time_sec: float
    decision: Dict[str, Any]


class TaskItem(BaseModel):
    task_id: str
    status: str
    agent_type: str
    user_request: str
    created_at: float
    completed_at: Optional[float] = None
    error: Optional[str] = None
    duration_sec: Optional[float] = None


class TaskDetailResponse(BaseModel):
    task_id: str
    status: str
    agent_type: str
    user_request: str
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: float
    completed_at: Optional[float] = None
    duration_sec: Optional[float] = None


class FactStoreRequest(BaseModel):
    key: str = Field(..., min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_:\.-]+$", description="The fact key.")
    value: str = Field(..., min_length=1, max_length=4096, description="The fact value to store.")


class MemoryStatusResponse(BaseModel):
    facts: Dict[str, str]
    fact_history: Dict[str, List[str]]
    recent_messages_count: int
    task_records_count: int


class HealthResponse(BaseModel):
    status: str
    brain_model: str
    ollama_endpoint: str
    system_time: str
    registered_agents: List[str]


# ============================================================
# FastAPI Application Factory
# ============================================================

def create_app(brain: Optional[JarvisBrain] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_brain = brain or JarvisBrain()

    app = FastAPI(
        title="Jarvis Autonomous AI Assistant API",
        description="RESTful API for Jarvis Brain orchestration, tasks, and memory management.",
        version="1.0.0",
    )

    # Restrict CORS to explicitly configured trusted origins
    custom_origins = os.environ.get("JARVIS_ALLOWED_ORIGINS", "")
    if custom_origins.strip():
        allowed_origins = [o.strip() for o in custom_origins.split(",") if o.strip()]
    else:
        allowed_origins = DEFAULT_ALLOWED_ORIGINS

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def get_health():
        """Get health, model identity, and runtime status."""
        return HealthResponse(
            status="healthy",
            brain_model=active_brain.ollama_model,
            ollama_endpoint=active_brain.ollama_endpoint,
            system_time=time.strftime("%Y-%m-%d %H:%M:%S"),
            registered_agents=["research", "file"],
        )

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, _: bool = Depends(verify_api_key)):
        """Process user query through JarvisBrain."""
        cleaned_query = req.query.strip()
        if not cleaned_query:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty",
            )
        start_time = time.time()
        try:
            decision: BrainDecision = active_brain.process(cleaned_query)
            elapsed = time.time() - start_time
            action_val = decision.action.value if hasattr(decision.action, "value") else str(decision.action)
            intent_val = decision.intent if isinstance(decision.intent, str) else getattr(decision.intent, "value", str(decision.intent))
            agent_val = getattr(decision.agent, "value", str(decision.agent)) if decision.agent else None
            return ChatResponse(
                response_text=decision.response_text,
                action=action_val,
                intent=intent_val,
                confidence=getattr(decision, "confidence", None),
                task_id=decision.task_id,
                agent=agent_val,
                execution_time_sec=round(elapsed, 3),
                decision=decision.model_dump(),
            )
        except Exception as e:
            # User prompts may contain credentials or personal information.
            logger.exception("Error processing chat query")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An internal error occurred while processing the request",
            )

    @app.get("/api/tasks", response_model=List[TaskItem])
    def list_tasks(status_filter: Optional[str] = Query(None, alias="status"), _: bool = Depends(verify_api_key)):
        """List background tasks, optionally filtered by status."""
        tasks = active_brain.task_manager.list_tasks(status=status_filter)
        return [
            TaskItem(
                task_id=t["task_id"],
                status=t["status"],
                agent_type=t.get("agent", t.get("agent_type", "")),
                user_request=t.get("user_request", ""),
                created_at=t.get("created_at", 0.0),
                completed_at=t.get("completed_at"),
                error=t.get("error"),
                duration_sec=t.get("duration_sec"),
            )
            for t in tasks
        ]

    @app.get("/api/tasks/{task_id}", response_model=TaskDetailResponse)
    def get_task(task_id: str, _: bool = Depends(verify_api_key)):
        """Retrieve the status and result for a specific task."""
        task_status = active_brain.task_manager.get_task_status(task_id)
        if not task_status:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task {task_id} not found",
            )

        task_result = active_brain.task_manager.get_task_result(task_id)
        result_text = None
        error_text = task_status.get("error")
        if task_result:
            result_text = task_result.result
            if task_result.error:
                error_text = task_result.error

        return TaskDetailResponse(
            task_id=task_id,
            status=task_status.get("status", "UNKNOWN"),
            agent_type=task_status.get("agent_type", task_status.get("agent", "")),
            user_request=task_status.get("user_request", ""),
            result=result_text,
            error=error_text,
            created_at=task_status.get("created_at", 0.0),
            completed_at=task_status.get("completed_at"),
            duration_sec=task_status.get("duration_sec"),
        )

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task(task_id: str, _: bool = Depends(verify_api_key)):
        """Cancel a running or queued background task (sensitive operation)."""
        success = active_brain.task_manager.cancel_task(task_id)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Task {task_id} could not be cancelled (already completed or not found)",
            )
        return {"task_id": task_id, "status": "CANCELLED"}

    @app.post("/api/tasks/{task_id}/retry")
    def retry_task(task_id: str, _: bool = Depends(verify_api_key)):
        """Retry a failed or timed out background task (sensitive operation)."""
        if not hasattr(active_brain.task_manager, "retry_task"):
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Task retry is not supported by current task manager",
            )
        retried = active_brain.task_manager.retry_task(task_id)
        if retried is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Task {task_id} cannot be retried (must be in FAILED or TIMEOUT state)",
            )
        return {"task_id": task_id, "status": retried.status}

    @app.get("/api/memory", response_model=MemoryStatusResponse)
    def get_memory(_: bool = Depends(verify_api_key)):
        """Retrieve current session and persisted facts."""
        facts = active_brain.memory.get_facts()
        history = getattr(active_brain.memory, "_fact_history", {})
        messages = active_brain.memory.get_messages()
        task_records = active_brain.memory.get_task_records()
        return MemoryStatusResponse(
            facts=facts,
            fact_history=history,
            recent_messages_count=len(messages),
            task_records_count=len(task_records),
        )

    @app.post("/api/memory/facts")
    def store_fact(fact_req: FactStoreRequest, _: bool = Depends(verify_api_key)):
        """Store or update a user fact in memory (sensitive operation)."""
        active_brain.memory.store_fact(fact_req.key, fact_req.value)
        return {"key": fact_req.key, "value": fact_req.value, "stored": True}

    @app.post("/api/memory/reset")
    def reset_memory(clear_persisted: bool = Query(False), _: bool = Depends(verify_api_key)):
        """Reset short-term conversation memory and optionally clear persisted facts (sensitive operation)."""
        active_brain.memory.reset(clear_persisted=clear_persisted)
        return {"reset": True, "cleared_persisted": clear_persisted}

    # Store reference on app state for easy access
    app.state.brain = active_brain
    return app


# ============================================================
# API Server Class
# ============================================================

class JarvisApiServer:
    """Wrapper class providing backward compatibility and runtime controls."""

    def __init__(
        self,
        brain: Optional[JarvisBrain] = None,
        host: Optional[str] = None,
        port: int = 8000,
    ):
        self.brain = brain or JarvisBrain()
        # Bind to localhost by default unless remote access is explicitly configured
        configured_host = host or os.environ.get("JARVIS_API_HOST", "127.0.0.1")
        allow_remote = os.environ.get("ALLOW_REMOTE_API", "0").lower() in {"1", "true", "yes"}

        if configured_host not in {"127.0.0.1", "localhost", "::1"} and not allow_remote:
            logger.warning(
                "Remote host binding (%s) requested without ALLOW_REMOTE_API=1. Reverting to 127.0.0.1 for security.",
                configured_host,
            )
            configured_host = "127.0.0.1"

        self.host = configured_host
        self.port = port
        self.app = create_app(self.brain)

    def handle_query(self, query: str) -> Dict[str, Any]:
        """Process an API request synchronously (backward-compatible method)."""
        res = self.brain.process(query)
        return res.model_dump()

    def run(self, host: Optional[str] = None, port: Optional[int] = None) -> None:
        """Run the API server with Uvicorn."""
        import uvicorn
        target_host = host or self.host
        allow_remote = os.environ.get("ALLOW_REMOTE_API", "0").lower() in {"1", "true", "yes"}
        if target_host not in {"127.0.0.1", "localhost", "::1"} and not allow_remote:
            logger.warning(
                "Refusing to bind to remote interface '%s' without ALLOW_REMOTE_API=1. Falling back to 127.0.0.1.",
                target_host,
            )
            target_host = "127.0.0.1"

        uvicorn.run(
            self.app,
            host=target_host,
            port=port or self.port,
            log_level="info",
        )


if __name__ == "__main__":
    server = JarvisApiServer()
    server.run()

