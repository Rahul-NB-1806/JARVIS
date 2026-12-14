"""Semantic request interpretation using JEV first and Qwen as fallback/validator."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from jarvis.brain.models import (
    AgentType, Complexity, DecisionRoute, ExecutionStrategy,
    IntentCategory, IntentInterpretation,
)

logger = logging.getLogger(__name__)

_INTENTS = {
    "conversation": "Social conversation and greetings, without an external task.",
    "information": "A factual question answerable directly.",
    "capability_question": "Asks what Jarvis can do; does not request doing it now.",
    "explanation_question": "Asks how a system, idea, or process works; no external task requested.",
    "research_request": "Requests actual research on an identifiable topic. A capability question is not a task.",
    "coding_request": "Requests creation, modification, debugging, or execution of code.",
    "computer_request": "Requests an action in a computer application or browser.",
    "phone_request": "Requests a phone call, text, or phone operation.",
    "file_request": "Requests finding, reading, or managing a user file.",
    "ambiguous": "The desired action or its subject cannot be determined, even with provided context.",
    "unknown": "The intent cannot be confidently determined.",
}
_ACTIONS = {
    "respond": "Answer the user without creating a task.",
    "delegate": "Create a specialist task because the user requested an actual action.",
    "ask_clarification": "Ask for the missing subject or required detail.",
    "multi_step": "Qwen should plan or reason through a multi-step request.",
}
_AGENT_FOR_INTENT = {
    IntentCategory.RESEARCH_REQUEST: AgentType.RESEARCH,
    IntentCategory.CODING_REQUEST: AgentType.CODING,
    IntentCategory.COMPUTER_REQUEST: AgentType.COMPUTER,
    IntentCategory.PHONE_REQUEST: AgentType.PHONE,
    IntentCategory.FILE_REQUEST: AgentType.FILE,
}
_TASK_INTENTS = frozenset(_AGENT_FOR_INTENT)
_NOT_IMPLEMENTED = {AgentType.CODING, AgentType.COMPUTER, AgentType.PHONE}


class DecisionRouter:
    """Ask JEV for fast semantics; use Qwen for uncertain/high-risk validation."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "jev-latest",
        endpoint: str = "https://api.typesafe.ai/v1/systemone",
        timeout_seconds: float = 1.5,
        minimum_confidence: float = 0.72,
        semantic_classifier: Callable[..., Any] | None = None,
        validate_delegation: bool = True,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.minimum_confidence = minimum_confidence
        self.semantic_classifier = semantic_classifier
        self.validate_delegation = validate_delegation

    def classify(
        self,
        user_input: str,
        conversation_context: str = "",
        system_context: str = "",
    ) -> DecisionRoute:
        text = (user_input or "").strip()
        if not text:
            return self._safe_ambiguous("Empty user message.")

        jev_route = None
        if self.api_key:
            started = time.perf_counter()
            try:
                jev_route = self._classify_jev(text, conversation_context, system_context)
                logger.info(
                    "[JEV] intent=%s confidence=%.2f complexity=%s action=%s elapsed_ms=%.1f",
                    jev_route.intent, jev_route.confidence, jev_route.complexity,
                    jev_route.route, (time.perf_counter() - started) * 1000,
                )
            except Exception as exc:
                logger.warning("[JEV] Semantic routing unavailable: %s", exc)

        validate = jev_route is None or jev_route.confidence < self.minimum_confidence
        if jev_route is not None and self.validate_delegation:
            validate = validate or jev_route.intent in _TASK_INTENTS
            validate = validate or jev_route.intent in {IntentCategory.AMBIGUOUS}

        if validate and self.semantic_classifier:
            try:
                qwen_route = self._classify_qwen(text, conversation_context, system_context)
                logger.info(
                    "[QWEN] Interpretation intent=%s confidence=%.2f action=%s",
                    qwen_route.intent, qwen_route.confidence, qwen_route.route,
                )
                # For categories where a false delegation is especially costly,
                # the independent semantic interpretation wins disagreements.
                if jev_route is None or qwen_route.confidence >= jev_route.confidence or (
                    jev_route.intent != qwen_route.intent
                    and jev_route.intent in _TASK_INTENTS | {
                        IntentCategory.CAPABILITY_QUESTION,
                        IntentCategory.EXPLANATION_QUESTION,
                    }
                ):
                    return qwen_route
                if qwen_route.response_text:
                    jev_route.response_text = qwen_route.response_text
                return jev_route
            except Exception as exc:
                logger.warning("[QWEN] Semantic interpretation failed: %s", exc)
                if jev_route is not None and jev_route.confidence >= self.minimum_confidence:
                    return jev_route
                raise

        if jev_route is not None and jev_route.confidence >= self.minimum_confidence:
            return jev_route
        if jev_route is not None:
            return self._safe_ambiguous(
                f"Low-confidence semantic interpretation ({jev_route.confidence:.2f}); Qwen unavailable."
            )
        if not self.api_key and not self.semantic_classifier:
            return self._safe_ambiguous("No semantic decision model is available.")
        raise RuntimeError("No semantic decision model is available or responding.")

    @staticmethod
    def is_research_followup(user_input: str, memory: Any) -> bool:
        """Deprecated: follow-up resolution now happens semantically with context."""
        return False

    def _classify_qwen(self, text: str, conversation_context: str, system_context: str) -> DecisionRoute:
        raw = self.semantic_classifier(
            user_input=text,
            conversation_context=conversation_context,
            system_context=system_context,
        )
        if isinstance(raw, DecisionRoute):
            if not raw.source or raw.source == "jev":
                raw = raw.model_copy(update={"source": "qwen"})
            return self._validate_route(raw)
        if isinstance(raw, dict):
            raw = IntentInterpretation.model_validate(raw)
        if not isinstance(raw, IntentInterpretation):
            raise TypeError("Qwen semantic classifier must return IntentInterpretation")
        route = self._from_interpretation(raw, "qwen")
        if route.confidence < self.minimum_confidence and route.route != ExecutionStrategy.ASK_CLARIFICATION:
            return self._safe_ambiguous(
                f"Qwen confidence {route.confidence:.2f} is below the configured threshold."
            ).model_copy(update={"source": "qwen"})
        return route

    def _classify_jev(self, text: str, conversation_context: str, system_context: str) -> DecisionRoute:
        yes_no = {"yes": "The property applies.", "no": "The property does not apply."}
        criteria = {
            "intent": _INTENTS,
            "action": _ACTIONS,
            "complexity": {"low": "Simple direct turn.", "medium": "Some context or reasoning.", "high": "Complex, multi-step reasoning or specialist work."},
            "requires_reasoning": yes_no,
            "requires_agent": yes_no,
            "agent": {"none": "No specialist.", "research": "Research Agent.", "coding": "Coding Agent.", "computer": "Computer Agent.", "phone": "Phone Agent.", "file": "File Agent."},
            "needs_clarification": yes_no,
        }
        state = {
            "user_message": text,
            "conversation_context": conversation_context[-6000:],
            "system_capabilities": system_context[:3000],
        }
        instructions = {
            "intent": (
                "Classify the intended meaning and requested action, using the full conversation context. "
                "Distinguish asking whether a capability exists from asking you to perform a task. "
                "'Can you do research?' is CAPABILITY_QUESTION; 'Research the latest AI models' is "
                "RESEARCH_REQUEST. 'How do you perform research?' is EXPLANATION_QUESTION. "
                "'Can you research this?' is a RESEARCH_REQUEST only when context identifies 'this'; "
                "otherwise choose AMBIGUOUS. Do not infer a task from a capability or explanation question."
            ),
            "action": "Choose the action consistent with intent and whether a concrete task subject exists.",
            "complexity": "Estimate the reasoning/execution complexity, not the wording length.",
            "requires_reasoning": "Whether Qwen needs to reason/plan beyond a short direct answer.",
            "requires_agent": "True only for a concrete external task assigned to a specialist.",
            "agent": "Choose the agent only for an actionable specialist request; otherwise NONE.",
            "needs_clarification": "True when the request lacks an essential subject or detail.",
        }
        questions = {
            name: {"type": "choice", "instructions": instructions[name], "criteria": choices}
            for name, choices in criteria.items()
        }
        questions["reason"] = {
            "type": "text", "instructions": "One short reason for your semantic classification."
        }
        questions["task"] = {
            "type": "text", "instructions": "For delegated tasks, provide a context-resolved task description; otherwise repeat the user request."
        }
        payload = {"model": self.model, "state": state, "questions": questions}
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"JEV request failed: {exc}") from exc

        answers = result.get("answers", {})
        intent = IntentCategory(self._choice(answers, "intent").upper())
        action_name = self._choice(answers, "action").upper()
        action = {
            "DIRECT": ExecutionStrategy.DIRECT,
            "RESPOND": ExecutionStrategy.DIRECT,
            "DELEGATE": ExecutionStrategy.DELEGATE,
            "ASK_CLARIFICATION": ExecutionStrategy.ASK_CLARIFICATION,
            "MULTI_STEP": ExecutionStrategy.MULTI_STEP,
        }.get(action_name)
        if action is None:
            raise ValueError(f"Unknown JEV action: {action_name}")
        complexity = Complexity(self._choice(answers, "complexity").upper())
        agent_name = self._choice(answers, "agent").upper()
        agent = AgentType(agent_name)
        confidence = min(self._confidence(answers, name) for name in ("intent", "action"))
        interpretation = IntentInterpretation(
            intent=intent,
            action=action,
            complexity=complexity,
            requires_reasoning=self._choice(answers, "requires_reasoning").lower() == "yes",
            requires_agent=self._choice(answers, "requires_agent").lower() == "yes",
            agent=agent,
            confidence=confidence,
            reason=self._text(answers, "reason"),
            needs_clarification=self._choice(answers, "needs_clarification").lower() == "yes",
            task=self._text(answers, "task") or text,
            response_text="",
        )
        return self._from_interpretation(interpretation, "jev")

    @staticmethod
    def _choice(answers: dict, name: str) -> str:
        value = answers.get(name)
        if not isinstance(value, dict) or value.get("type") != "choice":
            raise ValueError(f"JEV returned no typed choice for {name}")
        return str(value.get("choice", "")).strip()

    @staticmethod
    def _confidence(answers: dict, name: str) -> float:
        confidence = answers[name].get("confidence")
        if not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1:
            raise ValueError(f"JEV returned invalid confidence for {name}")
        return float(confidence)

    @staticmethod
    def _text(answers: dict, name: str) -> str:
        value = answers.get(name)
        if not isinstance(value, dict) or value.get("type") != "text":
            return ""
        return str(value.get("text", "") or "").strip()

    @staticmethod
    def _from_interpretation(value: IntentInterpretation, source: str) -> DecisionRoute:
        intent = IntentCategory(value.intent)
        action = ExecutionStrategy(value.action)
        agent = AgentType(value.agent)
        requires_agent = value.requires_agent
        is_non_actionable_intent = intent in {
            IntentCategory.CONVERSATION,
            IntentCategory.INFORMATION,
            IntentCategory.CAPABILITY_QUESTION,
            IntentCategory.EXPLANATION_QUESTION,
        }
        if is_non_actionable_intent:
            # These intents do not represent specialist work. Treat any
            # contradictory model action/agent fields as a contract violation
            # to normalize at the semantic boundary, not as a user ambiguity.
            action = ExecutionStrategy.DIRECT
            agent = AgentType.NONE
            requires_agent = False
        if not is_non_actionable_intent and (
            value.needs_clarification or intent in {IntentCategory.AMBIGUOUS, IntentCategory.UNKNOWN}
        ):
            action = ExecutionStrategy.ASK_CLARIFICATION
            agent = AgentType.NONE
            requires_agent = False
        if action == ExecutionStrategy.DELEGATE:
            expected_agent = _AGENT_FOR_INTENT.get(intent)
            if not requires_agent or expected_agent is None or agent != expected_agent:
                raise ValueError("Semantic route requested delegation with an inconsistent intent/agent")
        elif action == ExecutionStrategy.MULTI_STEP and agent != AgentType.NONE:
            expected_agent = _AGENT_FOR_INTENT.get(intent)
            if not requires_agent or expected_agent is None or agent != expected_agent:
                raise ValueError("Semantic multi-step route has an inconsistent agent")
        elif agent != AgentType.NONE or requires_agent:
            raise ValueError("Semantic route selected an agent without a delegated action")
        task_text = value.task.strip()
        response_text = value.response_text
        if action in {ExecutionStrategy.DELEGATE, ExecutionStrategy.MULTI_STEP} and not task_text:
            task_text = response_text
            response_text = ""
        status = "NEEDS_CLARIFICATION" if action == ExecutionStrategy.ASK_CLARIFICATION else "READY"
        if agent in _NOT_IMPLEMENTED and action in {
            ExecutionStrategy.DELEGATE,
            ExecutionStrategy.MULTI_STEP,
        }:
            status = "NOT_IMPLEMENTED"
        return DecisionRoute(
            intent=intent,
            route=action,
            agent=agent,
            confidence=value.confidence,
            source=source,
            status=status,
            reasoning_summary=value.reason,
            complexity=value.complexity,
            requires_reasoning=value.requires_reasoning,
            requires_agent=requires_agent,
            needs_clarification=(value.needs_clarification or action == ExecutionStrategy.ASK_CLARIFICATION),
            response_text=response_text,
            task_text=task_text,
        )

    def _validate_route(self, route: DecisionRoute) -> DecisionRoute:
        intent = IntentCategory(route.intent)
        action = ExecutionStrategy(route.route)
        agent = AgentType(route.agent)

        # A classifier can return a DecisionRoute directly, bypassing
        # _from_interpretation. Keep the same normalization and contract checks
        # for that path so direct answers cannot accidentally become tasks.
        if intent in {
            IntentCategory.CONVERSATION,
            IntentCategory.INFORMATION,
            IntentCategory.CAPABILITY_QUESTION,
            IntentCategory.EXPLANATION_QUESTION,
        }:
            return route.model_copy(update={
                "route": ExecutionStrategy.DIRECT,
                "agent": AgentType.NONE,
                "requires_agent": False,
                "needs_clarification": False,
                "status": "READY",
            })

        if route.needs_clarification or intent in {IntentCategory.AMBIGUOUS, IntentCategory.UNKNOWN}:
            return route.model_copy(update={
                "route": ExecutionStrategy.ASK_CLARIFICATION,
                "agent": AgentType.NONE,
                "requires_agent": False,
                "needs_clarification": True,
                "status": "NEEDS_CLARIFICATION",
            })

        if action == ExecutionStrategy.DELEGATE:
            if _AGENT_FOR_INTENT.get(intent) != agent:
                raise ValueError("Semantic route has inconsistent delegated agent")
            if not route.requires_agent:
                raise ValueError("Semantic route delegated without requires_agent")
        elif action == ExecutionStrategy.MULTI_STEP:
            if agent != AgentType.NONE and (
                _AGENT_FOR_INTENT.get(intent) != agent or not route.requires_agent
            ):
                raise ValueError("Semantic multi-step route has an inconsistent agent")
            if agent == AgentType.NONE and route.requires_agent:
                raise ValueError("Semantic multi-step route requires an agent but selected none")
        elif agent != AgentType.NONE or route.requires_agent:
            raise ValueError("Semantic route selected an agent without a delegated action")
        if route.confidence < 0 or route.confidence > 1:
            raise ValueError("Semantic confidence must be in [0, 1]")
        if action in {ExecutionStrategy.DELEGATE, ExecutionStrategy.MULTI_STEP} and agent in _NOT_IMPLEMENTED:
            return route.model_copy(update={"status": "NOT_IMPLEMENTED"})
        return route

    @staticmethod
    def _safe_ambiguous(reason: str) -> DecisionRoute:
        return DecisionRoute(
            intent=IntentCategory.AMBIGUOUS,
            route=ExecutionStrategy.ASK_CLARIFICATION,
            confidence=0.0,
            source="safe_fallback",
            status="NEEDS_CLARIFICATION",
            reasoning_summary=reason,
            needs_clarification=True,
        )
