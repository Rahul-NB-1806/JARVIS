"""Brain Result Evaluator: Evaluates agent results and synthesizes final responses.

Receives structured or raw outputs from specialized agents (Research, File, etc.),
validates information sufficiency, and uses Qwen 2.5 3B to produce clear,
grounded final responses for the user.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from jarvis.brain.models import AgentStatus, AgentType, BrainDecision, BrainAction, ResponseMode

logger = logging.getLogger(__name__)


class ResultEvaluator:
    """Evaluates agent outcomes and synthesizes final answers using Qwen 2.5 3B."""

    def __init__(self, llm: Optional[Any] = None) -> None:
        self.llm = llm

    def evaluate(
        self,
        task_id: str,
        agent_type: AgentType,
        raw_result: Any,
        status: str,
        user_goal: str = "",
        conversation_context: str = "",
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate agent result and produce a validated response string.

        Returns:
            Dict containing:
            - is_sufficient: bool
            - response_text: str
            - evaluation_summary: str
        """
        norm_status = str(status).upper()

        # Handle failure cases directly
        if norm_status in {"FAILED", "ERROR"}:
            err_msg = error or str(raw_result) or "Task failed without specific error message."
            agent_name = getattr(agent_type, "value", str(agent_type)).title()
            return {
                "is_sufficient": False,
                "response_text": f"The {agent_name} Agent encountered an error: {err_msg}",
                "evaluation_summary": f"{agent_name} task failed: {err_msg}",
            }

        if norm_status == "TIMEOUT":
            agent_name = getattr(agent_type, "value", str(agent_type)).title()
            return {
                "is_sufficient": False,
                "response_text": f"The {agent_name} Agent timed out before completing. Any partial findings have been preserved.",
                "evaluation_summary": f"{agent_name} task timed out.",
            }

        # Check for empty output
        text_result = str(raw_result or "").strip()
        if not text_result:
            return {
                "is_sufficient": False,
                "response_text": "The task completed but produced no output.",
                "evaluation_summary": "Task produced empty output.",
            }

        # If LLM is available, use Qwen 2.5 3B to synthesize a clean final response
        if self.llm is not None and hasattr(self.llm, "generate_text"):
            try:
                system_prompt = (
                    "You are Jarvis, an autonomous multi-agent AI assistant.\n"
                    "Your role is to explain the agent's completed findings to the user clearly, "
                    "faithfully, and concisely based strictly on the provided evidence. "
                    "Do not extrapolate or fabricate unsupported facts."
                )
                prompt_parts = []
                if conversation_context:
                    prompt_parts.append(f"Conversation Context:\n{conversation_context[:600]}")
                if user_goal:
                    prompt_parts.append(f"User Goal: {user_goal}")
                prompt_parts.append(f"Agent Output:\n{text_result}")
                prompt_parts.append("Explain the result to the user clearly and concisely:")

                synthesized = self.llm.generate_text(
                    prompt="\n\n".join(prompt_parts),
                    system_prompt=system_prompt,
                    temperature=0.3,
                ).strip()

                if synthesized:
                    return {
                        "is_sufficient": True,
                        "response_text": synthesized,
                        "evaluation_summary": f"Result evaluated and synthesized by Qwen 2.5 3B for {agent_type.value}.",
                    }
            except Exception as exc:
                logger.warning("[EVALUATOR] Qwen synthesis fallback: %s", exc)

        # Fallback: return raw output directly if LLM is unavailable or synthesis fails
        return {
            "is_sufficient": True,
            "response_text": text_result,
            "evaluation_summary": f"Direct result passed from {agent_type.value} agent.",
        }

