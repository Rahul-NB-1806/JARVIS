"""
BRAIN - The Central Reasoning/Supervisor Component for Jarvis AI.

The Brain is the central reasoning and supervisor component that:
- Receives user natural-language requests
- Understands user intent
- Decides whether an agent is required
- Selects which agent should handle the task
- Creates structured tasks for the Task Manager
- Evaluates agent results
- Decides whether the task is complete
- Produces the final response

The Brain does NOT directly execute research or coding work.
It delegates to specialized agents through the Task Manager.

Architecture flow:
User input → DecisionRouter → BrainDecision → TaskManager → background Agent
             → status/result request → Brain → final response
"""

import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List, Union

from .models import (
    BrainDecision,
    BrainAction,
    AgentType,
    ResponseMode,
    TaskRequest,
    TaskResult,
    ResourceLimits,
    ResourceSnapshot,
)
from .brain_llm import OllamaBrainLLM, OllamaConnectionError, ModelNotFoundError
from .decision_router import DecisionRouter
from .task_manager import TaskManager
from .memory import ConversationMemory, AgentTaskRecord
from .memory import SystemMemory
from .memory_intent import MemoryIntentInterpreter, MemoryIntent, MemoryOperation, MemoryCategory
from .planner import BrainPlanner
from .evaluator import ResultEvaluator
from jarvis.common.config import DEFAULT_BRAIN_MODEL

logger = logging.getLogger(__name__)


class JarvisBrain:
    """
    The BRAIN layer - central reasoning and supervisor component.

    Responsibilities:
    - Receive and understand user intent
    - Decide whether an agent is required
    - Select which agent should handle the task
    - Create structured tasks for the Task Manager
    - Evaluate agent results
    - Decide next actions (complete, follow-up, etc.)
    - Formulate final response

    The Brain does NOT directly execute specialized agent work.
    It delegates to agents through the Task Manager.

    Priority: Brain has higher priority than background workers,
    but should NOT automatically terminate running tasks.
    """

    def __init__(
        self,
        ollama_endpoint: str = "http://localhost:11434",
        ollama_model: str = DEFAULT_BRAIN_MODEL,
        ollama_timeout: Optional[float] = None,
        task_manager: Optional[TaskManager] = None,
        resource_limits: Optional[ResourceLimits] = None,
        decision_router: Optional[DecisionRouter] = None,
        decision_api_key: str = "",
        memory: Optional[ConversationMemory] = None,
        memory_service: Optional[Any] = None,
    ):
        self.ollama_endpoint = ollama_endpoint
        self.ollama_model = ollama_model
        if ollama_timeout is None:
            try:
                from jarvis.common.config import QWEN_TIMEOUT_SECONDS
                ollama_timeout = float(QWEN_TIMEOUT_SECONDS)
            except Exception:
                ollama_timeout = 90.0
        self.ollama_timeout = float(ollama_timeout)
        self.resource_limits = resource_limits or ResourceLimits()

        # Initialize LLM abstraction
        self.llm = OllamaBrainLLM(
            endpoint=ollama_endpoint,
            model=ollama_model,
            timeout=ollama_timeout,
        )

        logger.info(
            "[BRAIN] Initialized with model: %s at %s (timeout: %.1fs)",
            self.ollama_model, self.ollama_endpoint, self.ollama_timeout,
        )

        # Initialize Task Planner and Result Evaluator
        self.planner = BrainPlanner(llm=self.llm)
        self.evaluator = ResultEvaluator(llm=self.llm)

        # Initialize long-term MemoryService
        if memory_service is not None:
            self.memory_service = memory_service
        elif os.environ.get("JARVIS_ENABLE_MEMORY") == "1":
            try:
                from jarvis.memory.service import MemoryService
                self.memory_service = MemoryService()
            except Exception as e:
                logger.warning("MemoryService failed to initialize: %s", e)
                self.memory_service = None
        else:
            self.memory_service = None

        # Initialize router for intent classification
        self.router = decision_router or DecisionRouter(api_key=decision_api_key)
        if self.router.semantic_classifier is None:
            self.router.semantic_classifier = self.llm.interpret_intent
        self.system_memory = SystemMemory(
            brain_model=ollama_model,
            decision_model=(
                "JEV fast semantic router with Qwen validation"
                if getattr(self.router, "api_key", "")
                else "Qwen semantic interpretation fallback (JEV key not configured)"
            ),
        )

        # Initialize Task Manager
        self.task_manager = task_manager or TaskManager(
            resource_limits=self.resource_limits,
            memory_service=self.memory_service,
        )
        if getattr(self.task_manager, "memory_service", None) is None and self.memory_service:
            self.task_manager.memory_service = self.memory_service

        # Initialize short-term conversation memory with persistence support
        self.memory = memory or ConversationMemory(
            max_recent_messages=10,
            max_task_records=5,
            memory_service=self.memory_service,
        )
        if getattr(self.memory, "memory_service", None) is None and self.memory_service:
            self.memory.memory_service = self.memory_service

        # Session tracking
        if self.memory_service:
            try:
                self.session_id = self.memory_service.start_session()
            except Exception:
                self.session_id = "default_session"
        else:
            self.session_id = "default_session"

        # Natural language memory intent interpreter
        self.memory_intent_interpreter = MemoryIntentInterpreter(
            llm=self.llm,
            timeout=self.ollama_timeout,
        )

        self._current_recalled_context: str = ""

        # Track running tasks for async status monitoring
        self._running_tasks: Dict[str, Dict[str, Any]] = {}

        # Multi-turn pending task state
        self.pending_file_request: Optional[Dict[str, Any]] = None

        # Event logging callback
        self._log_callback = self._default_log_callback

    @property
    def llm(self) -> OllamaBrainLLM:
        return self._llm

    @llm.setter
    def llm(self, value: Any) -> None:
        self._llm = value
        if getattr(self, "memory_intent_interpreter", None) is not None:
            self.memory_intent_interpreter.llm = value
        if getattr(self, "router", None) is not None and hasattr(value, "interpret_intent"):
            self.router.semantic_classifier = value.interpret_intent
        if getattr(self, "planner", None) is not None:
            self.planner.llm = value
        if getattr(self, "evaluator", None) is not None:
            self.evaluator.llm = value

    def _default_log_callback(self, message: str) -> None:
        """Default logging callback for brain events."""
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] [BRAIN] {message}")

    def process(self, user_input: str) -> Optional[BrainDecision]:
        """Main entry point: process a user natural language request.
         
        Args:
            user_input: The user natural language request
         
        Returns:
            BrainDecision if a decision was made, None if input is invalid
        """
        logger.debug("[PROCESS START] Received user input (%d characters)", len(user_input or ""))
        # Check for empty or whitespace-only input
        if not user_input or not user_input.strip():
            self._log_callback("Empty user input received")
            return BrainDecision(
                intent="empty_input",
                requires_agent=False,
                agent=None,
                action=BrainAction.FOLLOW_UP,
                task="Please provide a valid request",
                priority=1,
                response_mode=ResponseMode.DIRECT,
                reasoning_summary="Empty or invalid user input",
                response_text="Please provide a valid request",
            )
        
        start_time = time.time()
        # Strip the input for further processing
        stripped_input = user_input.strip()

        # Check active interaction rules deterministically before any other logic
        matched_rule = None
        if self.memory_service and hasattr(self.memory_service, "match_interaction_rule"):
            try:
                matched_rule = self.memory_service.match_interaction_rule(stripped_input)
            except Exception:
                matched_rule = None

        if not matched_rule:
            active_rules = []
            if self.memory_service:
                try:
                    active_rules = self.memory_service.get_interaction_rules()
                except Exception:
                    active_rules = []
            if not active_rules and hasattr(self.memory, "get_interaction_rules"):
                active_rules = self.memory.get_interaction_rules()

            for rule in active_rules:
                trig = rule.get("trigger", "").strip()
                if trig and stripped_input.lower() == trig.lower():
                    matched_rule = rule
                    break

        if matched_rule:
            trig = matched_rule.get("trigger", "").strip()
            resp = matched_rule.get("response", "").strip()
            self.memory.add_user_message(stripped_input, intent="interaction_rule")
            if self.memory_service:
                try:
                    self.memory_service.log_turn(self.session_id, "user", "interaction_rule", stripped_input)
                except Exception as exc:
                    logger.warning("Could not persist user turn to SQLite: %s", exc)
            decision = BrainDecision(
                intent="interaction_rule",
                requires_agent=False,
                agent=AgentType.NONE,
                action=BrainAction.RESPOND,
                task=f"Interaction rule matched: {trig} -> {resp}",
                response_text=resp,
                priority=3,
                response_mode=ResponseMode.DIRECT,
                reasoning_summary=f"Exact match for interaction rule: '{trig}'",
            )
            self.memory.add_assistant_message(resp, intent="interaction_rule")
            if self.memory_service:
                try:
                    self.memory_service.log_turn(self.session_id, "assistant", "interaction_rule", resp)
                except Exception as exc:
                    logger.warning("Could not persist assistant turn to SQLite: %s", exc)
            return decision
        
        # Check for obvious greetings
        greeting_phrases = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
        if stripped_input.lower() in greeting_phrases:
            self.memory.add_user_message(stripped_input)
            if self.memory_service:
                try:
                    self.memory_service.log_turn(self.session_id, "user", "brain", stripped_input)
                except Exception as exc:
                    logger.warning("Could not persist user turn to SQLite: %s", exc)
            decision = BrainDecision(
                intent="conversation", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task="Hello! How can I help you today?",
                response_text="Hello! How can I help you today?",
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Instant greeting response",
            )
            self.memory.add_assistant_message(
                decision.response_text,
                intent=decision.intent,
                agent_type=getattr(decision.agent, "value", None),
            )
            if self.memory_service:
                try:
                    self.memory_service.log_turn(self.session_id, "assistant", "brain", decision.response_text)
                except Exception as exc:
                    logger.warning("Could not persist assistant turn to SQLite: %s", exc)
            return decision
        
        # From here on, we use the stripped input
        user_input = stripped_input
        
        t_perf_start = time.perf_counter()
        self._log_callback(f"User request received ({len(user_input)} characters).")
        self._log_callback("[PERF] Request received: 0 ms")
        
        # Add user message to memory
        self.memory.add_user_message(user_input)
        source_event_id = None
        if self.memory_service:
            try:
                source_event_id = self.memory_service.log_turn(
                    self.session_id, "user", "brain", user_input
                )
            except Exception:
                logger.exception("Could not persist user turn to SQLite")
                pass

        # Check for explicit memory control and query instructions before routing
        mem_decision = self._handle_memory_command(
            user_input, source_event_id=source_event_id
        )
        if mem_decision is not None:
            if mem_decision.response_text:
                self.memory.add_assistant_message(mem_decision.response_text, intent=mem_decision.intent)
                if self.memory_service:
                    try:
                        self.memory_service.log_turn(self.session_id, "assistant", "brain", mem_decision.response_text)
                    except Exception as exc:
                        logger.warning("Could not persist assistant turn to SQLite: %s", exc)
            total_duration_ms = (time.perf_counter() - t_perf_start) * 1000
            self._log_callback(f"[PERF] Memory command execution: {total_duration_ms:.1f} ms")
            self._log_callback(f"[PERF] Total processing: {total_duration_ms:.1f} ms")
            return mem_decision

        followup_decision = self._handle_conversation_followup(
            user_input, source_event_id=source_event_id
        )
        if followup_decision is not None:
            self.memory.add_assistant_message(
                followup_decision.response_text, intent=followup_decision.intent
            )
            if self.memory_service:
                try:
                    self.memory_service.log_turn(
                        self.session_id, "assistant", "brain", followup_decision.response_text
                    )
                except Exception as exc:
                    logger.warning("Could not persist assistant turn to SQLite: %s", exc)
            return followup_decision
        
        task_command = re.match(r"^(?:status|result|task-status)\s+([\w-]+)\s*$", user_input, re.IGNORECASE)
        if task_command:
            return self._respond_to_task_status(task_command.group(1), include_result=user_input.lower().startswith("result"))

        # Check capability questions directly to ensure truthful, non-delegated response
        if re.search(r"\b(?:what\s+(?:can\s+you\s+do|are\s+your\s+capabilities)|what\s+capabilities\s+do\s+you\s+have|tell\s+me\s+what\s+you\s+can\s+do)\b", user_input, re.IGNORECASE):
            cap_answer = self.system_memory.capability_answer()
            cap_decision = BrainDecision(
                intent="capability_question", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=cap_answer, response_text=cap_answer,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Answered direct capability inquiry",
            )
            self.memory.add_assistant_message(cap_answer, intent="capability_question")
            if self.memory_service:
                try:
                    self.memory_service.log_turn(self.session_id, "assistant", "brain", cap_answer)
                except Exception as exc:
                    logger.warning("Could not persist assistant turn to SQLite: %s", exc)
            total_duration_ms = (time.perf_counter() - t_perf_start) * 1000
            self._log_callback(f"[PERF] Capability question execution: {total_duration_ms:.1f} ms")
            self._log_callback(f"[PERF] Total processing: {total_duration_ms:.1f} ms")
            return cap_decision

        # Handle multi-turn file creation and pending-task state
        file_decision = self._handle_multi_turn_file_request(user_input)
        if file_decision is not None:
            if file_decision.response_text:
                self.memory.add_assistant_message(file_decision.response_text, intent=file_decision.intent)
                if self.memory_service:
                    try:
                        self.memory_service.log_turn(self.session_id, "assistant", "brain", file_decision.response_text)
                    except Exception as exc:
                        logger.warning("Could not persist assistant turn to SQLite: %s", exc)
            total_duration_ms = (time.perf_counter() - t_perf_start) * 1000
            self._log_callback(f"[PERF] File request handling: {total_duration_ms:.1f} ms")
            self._log_callback(f"[PERF] Total processing: {total_duration_ms:.1f} ms")
            return file_decision

        self._refresh_task_memory()

        # Step 0: Long-term memory retrieval
        t_mem_start = time.perf_counter()
        self._current_recalled_context = ""
        if self.memory_service:
            try:
                retriever = getattr(self.memory_service, "retriever", None)
                should_retrieve = getattr(retriever, "should_retrieve", None)
                if not callable(should_retrieve) or should_retrieve(user_input):
                    conv_context = self.memory.get_conversation_context()
                    self._current_recalled_context = self.memory_service.recall_prompt_context(
                        user_input,
                        recent_context=conv_context,
                        include_facts=True,
                    )
            except Exception as mem_err:
                logger.warning("Memory recall failed gracefully: %s", mem_err)
        mem_duration_ms = (time.perf_counter() - t_mem_start) * 1000
        logger.info("[PERF] Memory retrieval: %.1f ms", mem_duration_ms)
        self._log_callback(f"[PERF] Memory retrieval: {mem_duration_ms:.1f} ms")
        
        # Step 1: Route user input - determine intent and decision
        t_route_start = time.perf_counter()
        try:
            conversation_context = self.memory.get_conversation_context()
            task_context = self.memory.get_relevant_task_context(user_input)
            if task_context:
                conversation_context += "\nRecent task memory: " + str(task_context)
            if self._current_recalled_context:
                conversation_context += "\n" + self._current_recalled_context
            route = self.router.classify(
                user_input,
                conversation_context=conversation_context,
                system_context=self.system_memory.to_prompt(),
            )
            route_duration_ms = (time.perf_counter() - t_route_start) * 1000
            logger.info("[PERF] Intent interpretation: %.1f ms", route_duration_ms)
            self._log_callback(f"[PERF] Intent interpretation: {route_duration_ms:.1f} ms")
            logger.info(
                "[ROUTER] source=%s intent=%s confidence=%.2f complexity=%s action=%s reason=%s",
                route.source, route.intent, route.confidence, route.complexity,
                route.route, route.reasoning_summary,
            )
            t_dec_start = time.perf_counter()
            decision = self._route_to_brain_decision(route, user_input)
            dec_duration_ms = (time.perf_counter() - t_dec_start) * 1000
            logger.info("[PERF] Brain decision: %.1f ms", dec_duration_ms)
            self._log_callback(f"[PERF] Brain decision: {dec_duration_ms:.1f} ms")
        except Exception as e:
            logger.error(f"Error during routing: {e}")
            decision = self._create_error_decision(str(e))
        
        # Step 2: Process the decision - handle agent delegation, etc.
        t_exec_start = time.perf_counter()
        result_decision = self._execute_decision(decision, user_input)
        exec_duration_ms = (time.perf_counter() - t_exec_start) * 1000
        
        if decision.requires_agent and getattr(decision.agent, "value", decision.agent) not in {None, "NONE", "none"}:
            logger.info("[PERF] Agent execution: %.1f ms", exec_duration_ms)
            self._log_callback(f"[PERF] Agent execution: {exec_duration_ms:.1f} ms")
            self._log_callback("[PERF] Final response: 0 ms")
        else:
            self._log_callback("[PERF] Agent execution: 0 ms")
            logger.info("[PERF] Final response: %.1f ms", exec_duration_ms)
            self._log_callback(f"[PERF] Final response: {exec_duration_ms:.1f} ms")
        
        total_duration_ms = (time.perf_counter() - t_perf_start) * 1000
        self._log_callback(f"[PERF] Total processing: {total_duration_ms:.1f} ms")
        
        # Step 3: Log the decision
        elapsed = time.time() - start_time
        intent = decision.intent if decision else "unknown"
        agent = getattr(decision.agent, "value", decision.agent)
        action = getattr(decision.action, "value", decision.action)
        self._log_callback(
            f"Decision: {intent} -> "
            f"agent={agent or 'NONE'}, "
            f"action={action or 'NONE'}, "
            f"priority={decision.priority}"
        )
        logger.info("[BRAIN] Turn completed in %.1f ms", elapsed * 1000)
        
        # Store assistant response in memory
        if result_decision.response_text:
            self.memory.add_assistant_message(
                result_decision.response_text,
                intent=result_decision.intent,
                agent_type=getattr(result_decision.agent, "value", None),
            )
            if self.memory_service:
                try:
                    self.memory_service.log_turn(
                        self.session_id,
                        "assistant",
                        "brain",
                        result_decision.response_text,
                    )
                except Exception as exc:
                    logger.warning("Could not persist assistant turn to SQLite: %s", exc)
        
        return result_decision

    def _handle_conversation_followup(
        self, user_input: str, source_event_id: Optional[str] = None
    ) -> Optional[BrainDecision]:
        """Handle acknowledgements and explicit history questions without task routing."""
        cleaned = " ".join(user_input.lower().strip().split())

        if re.fullmatch(r"(?:what\s+is|what's|define)\s+codex\??", cleaned):
            response = (
                "In the software context, Codex is OpenAI’s coding agent. It helps write, "
                "review, debug, and ship code. The word ‘codex’ can also mean an old manuscript."
            )
            return BrainDecision(
                intent="direct_question", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=response, response_text=response,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Answered the software-context Codex question accurately",
            )

        if re.fullmatch(r"(?:ok(?:ay)?\s+good|good\s+answer|thanks|thank\s+you|great)\W*", cleaned):
            response = "Glad that helped, Sir. What else can I help with?"
            return BrainDecision(
                intent="conversation", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=response, response_text=response,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Handled short conversational acknowledgement",
            )

        why_research = bool(re.search(
            r"\bwhy\b.*\b(?:did\s+you|did\s+u|have\s+you)\b.*\bresearch\b", cleaned
        ))
        history_question = bool(
            re.search(r"\b(?:previous|prior|earlier|last)\b.*\b(?:conv\w*|discuss\w*|dicuss\w*|decuss\w*|chat|talk\w*)\b", cleaned)
            or re.search(r"\bwhat\s+did\s+we\s+(?:discuss\w*|talk\s+about)\b", cleaned)
            or re.search(r"\bwhat\s+we\s+(?:discuss\w*|dicuss\w*|decuss\w*)\b", cleaned)
        )
        task_followup = bool(re.search(r"\bwhat\s+happened\b|\bwhat\s+did\s+you\s+find\b", cleaned))
        task_records = self.memory.get_task_records()
        if not (why_research or history_question or (task_followup and task_records)):
            return None

        if why_research:
            records = task_records
            research_records = [
                record for record in records
                if str(getattr(record.agent_type, "value", record.agent_type)).lower() == "research"
            ]
            if research_records:
                last = research_records[-1]
                request = last.user_request or last.task_description or "your previous message"
                response = (
                    f"The recorded research task was ‘{request}’. That message may have been misread "
                    "as a request for web research, but I don’t have a saved decision rationale to confirm why."
                )
            else:
                response = "I don’t have a recent research task in this conversation to explain."
            return BrainDecision(
                intent="task_explanation", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=response, response_text=response,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Explained recent task behavior from task history",
            )

        if task_followup and task_records:
            latest = task_records[-1]
            result = latest.result or latest.error
            if result:
                response = f"The latest task was: {latest.user_request or latest.task_description}. Its result was: {result}"
            else:
                response = (
                    f"The latest task was: {latest.user_request or latest.task_description} "
                    f"and its status is {latest.status}."
                )
            return BrainDecision(
                intent="task_explanation", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=response, response_text=response,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Reported latest task state from task history",
            )

        prior_messages = [
            message for message in self.memory.get_messages()
            if message.role in {"user", "assistant"}
            and message.content.strip() != user_input.strip()
        ]
        if self.memory_service and (
            hasattr(self.memory_service, "get_session_messages")
            or hasattr(self.memory_service, "get_recent_messages")
        ):
            try:
                get_session = getattr(self.memory_service, "get_session_messages", None)
                if callable(get_session):
                    persisted = get_session(session_id=self.session_id, limit=300)
                else:
                    # Compatibility with older injected memory-service implementations.
                    persisted = self.memory_service.get_recent_messages(limit=300)
                prior_messages.extend(
                    type("HistoryMessage", (), {"role": event.role, "content": event.content, "event_id": event.event_id})()
                    for event in persisted
                    if event.event_id != source_event_id and event.role in {"user", "assistant"}
                )
            except Exception as exc:
                logger.debug("Persistent conversation lookup unavailable: %s", exc)

        # Deduplicate while preserving the most recent occurrence of each turn.
        seen = set()
        unique_messages = []
        for message in reversed(prior_messages):
            key = (message.role, message.content.strip())
            if key not in seen:
                seen.add(key)
                unique_messages.append(message)
        prior_messages = list(reversed(unique_messages))

        topic_matches = list(re.finditer(r"\b(?:about|abt|on|regarding)\s+([\w-]+)", cleaned))
        topic = topic_matches[-1].group(1).lower() if topic_matches else ""
        if topic in {"our", "ou", "the", "a", "an", "my", "we", "you"} and len(topic_matches) > 1:
            topic = topic_matches[-2].group(1).lower()
        matched = [message for message in prior_messages if topic and topic in message.content.lower()]
        if not topic:
            matched = prior_messages[-6:]
        if matched:
            lines = [f"{message.role.capitalize()}: {message.content.strip()}" for message in matched[-8:]]
            response = "Here are the matching turns I found in our conversation:\n" + "\n".join(lines)
        else:
            label = f" about {topic.title()}" if topic else ""
            response = f"I couldn’t find a prior conversation{label} in the available chat history."
        return BrainDecision(
            intent="conversation_recall", requires_agent=False, agent=AgentType.NONE,
            action=BrainAction.RESPOND, task=response, response_text=response,
            priority=3, response_mode=ResponseMode.DIRECT,
            reasoning_summary="Answered explicit conversation-history request from stored turns",
        )

    def _handle_memory_command(
        self, user_input: str, source_event_id: Optional[str] = None
    ) -> Optional[BrainDecision]:
        """Interpret and execute natural-language memory, rule, address, and identity operations."""
        cleaned_input = user_input.strip()

        if re.fullmatch(
            r"(?:do\s+(?:you|u)\s+have\s+(?:a\s+)?memory|can\s+(?:you|u)\s+remember\s+things|do\s+you\s+remember\s+things)[\?!\.]*",
            cleaned_input,
            re.IGNORECASE,
        ):
            text = (
                "Yes. I can remember explicit facts such as your name and preferred form of address, "
                "saved preferences, and interaction rules across restarts. You can ask me to remember, "
                "update, retrieve, or forget supported information."
            )
            return BrainDecision(
                intent="memory_capability", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Answered memory capability question directly",
            )

        # Retrieve recent conversation context for contextual interpretation
        conv_context = ""
        try:
            conv_context = self.memory.get_conversation_context()
        except Exception:
            conv_context = ""

        # Interpret intent using semantic interpreter (with deterministic fallback)
        intent = self.memory_intent_interpreter.interpret(cleaned_input, conversation_context=conv_context)

        # Handle ambiguous commands that require user clarification
        if intent.needs_clarification:
            prompt = intent.clarification_prompt or "Which specific memory or preference would you like to update?"
            return BrainDecision(
                intent="clarification_needed",
                requires_agent=False,
                agent=AgentType.NONE,
                action=BrainAction.FOLLOW_UP,
                task=prompt,
                response_text=prompt,
                priority=3,
                response_mode=ResponseMode.DIRECT,
                reasoning_summary="Ambiguous memory operation requires clarification",
            )

        op = intent.operation
        if op == MemoryOperation.UNKNOWN_OR_AMBIGUOUS:
            return None

        # 1. SET_PREFERRED_ADDRESS
        if op == MemoryOperation.SET_PREFERRED_ADDRESS:
            cand = (intent.new_value or "").strip().capitalize()
            if not cand or cand.lower() in {"ahh", "ahhh", "the", "a", "an", "not"}:
                text = "Please specify a valid preferred form of address."
                return BrainDecision(
                    intent="set_address", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Rejected invalid preferred address",
                )
            try:
                self.memory.set_authoritative_preferred_address(cand, source_event_id=source_event_id)
            except Exception as e:
                return BrainDecision(
                    intent="set_address", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=f"Memory update failed: {e}",
                    response_text=f"Memory update failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                )
            text = f"Got it. I'll address you as {cand}."
            return BrainDecision(
                intent="set_address", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary=f"Set authoritative preferred address to {cand}",
            )

        # 2. SET_USER_NAME
        if op == MemoryOperation.SET_USER_NAME:
            name = (intent.new_value or "").strip().capitalize()
            if not name or name.lower() in {"ahh", "ahhh", "sir", "user", "creator"}:
                text = "Please specify a valid name."
                return BrainDecision(
                    intent="set_name", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                )
            try:
                result = self.memory.set_authoritative_name(
                    name, remove_conflicting=True, source_event_id=source_event_id
                )
                superseded = result.get("superseded_statements", [])
            except Exception as e:
                return BrainDecision(
                    intent="set_name", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=f"Memory update failed: {e}",
                    response_text=f"Memory update failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                )
            if superseded:
                text = f"Got it. I'll remember that your name is {name}."
            else:
                text = f"Got it. I'll remember that your name is {name}."

            return BrainDecision(
                intent="set_name", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Updated authoritative user name",
            )

        if op == MemoryOperation.SET_IDENTITY_PROFILE:
            name = (intent.new_name or "").strip().capitalize()
            address = (intent.new_preferred_address or "").strip().capitalize()
            if not name or not address:
                return None
            try:
                self.memory.set_authoritative_identity_profile(
                    name,
                    address,
                    source_event_id=source_event_id,
                )
            except Exception as e:
                return BrainDecision(
                    intent="update_identity_profile", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=f"Memory update failed: {e}",
                    response_text=f"Memory update failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                )
            text = f"Got it. I'll remember that your name is {name} and address you as {address}."
            return BrainDecision(
                intent="update_identity_profile", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Updated name and preferred form of address",
            )

        # 3. CREATE_RULE or UPDATE_RULE
        if op in (MemoryOperation.CREATE_RULE, MemoryOperation.UPDATE_RULE):
            trig = (intent.target_key or "").strip()
            resp = (intent.new_value or "").strip()
            if not trig or not resp:
                text = "Could not identify rule trigger and response. Please clarify the trigger phrase and the desired response."
                return BrainDecision(
                    intent="clarification_needed", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.FOLLOW_UP, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Missing trigger or response for interaction rule",
                )
            stmt = f"When user sends '{trig}', respond with '{resp}' first."
            if hasattr(self.memory, "store_fact"):
                self.memory.store_fact(f"interaction_rule:{trig.lower()}", stmt)
            if self.memory_service:
                try:
                    if hasattr(self.memory_service, "add_interaction_rule"):
                        self.memory_service.add_interaction_rule(trig, resp)
                    elif hasattr(self.memory_service, "add_fact"):
                        self.memory_service.add_fact(stmt, subject=f"interaction_rule:{trig.lower()}")
                except Exception as e:
                    return BrainDecision(
                        intent="interaction_rule_created", requires_agent=False, agent=AgentType.NONE,
                        action=BrainAction.RESPOND, task=f"Database write failed: {e}",
                        response_text=f"Database write failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                        reasoning_summary=f"Failed to persist interaction rule: {e}",
                    )
            text = f"Rule saved: When you send '{trig}', I will reply with '{resp}'."
            return BrainDecision(
                intent="interaction_rule_created", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary=f"Stored active interaction rule: '{trig}' -> '{resp}'",
            )

        # 4. DELETE_RULE
        if op == MemoryOperation.DELETE_RULE:
            trig = (intent.target_key or "").strip()
            if not trig:
                prompt = "Which interaction rule would you like me to remove?"
                return BrainDecision(
                    intent="clarification_needed", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.FOLLOW_UP, task=prompt, response_text=prompt,
                    priority=3, response_mode=ResponseMode.DIRECT,
                )
            removed_mem = self.memory.delete_rule(trig) if hasattr(self.memory, "delete_rule") else False
            removed_svc = False
            if self.memory_service and hasattr(self.memory_service, "delete_rule"):
                try:
                    removed_svc = self.memory_service.delete_rule(trig)
                except Exception as e:
                    return BrainDecision(
                        intent="delete_rule", requires_agent=False, agent=AgentType.NONE,
                        action=BrainAction.RESPOND, task=f"Database write failed: {e}",
                        response_text=f"Database write failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                        reasoning_summary=f"Failed to delete interaction rule: {e}",
                    )
            if removed_mem or removed_svc:
                text = f"Rule removed: '{trig}'."
            else:
                text = f"No active rule found matching trigger '{trig}'."
            return BrainDecision(
                intent="delete_rule", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary=f"Processed deletion of rule '{trig}'",
            )

        # 5. LIST_RULES
        if op == MemoryOperation.LIST_RULES:
            text = self._format_active_rules()
            return BrainDecision(
                intent="list_rules", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Listed active interaction rules from persistent memory",
            )

        # 6. RETRIEVE_MEMORY
        if op == MemoryOperation.RETRIEVE_MEMORY:
            category = (intent.category or "").lower()
            key = (intent.target_key or "").lower()

            if category == "preferred_address" or key == "preferred_address":
                profile = self.memory_service.get_identity_profile() if self.memory_service else {}
                pref = profile.get("preferred_address")
                if not pref and hasattr(self.memory, "get_facts"):
                    pref = self.memory.get_facts().get("preferred_address")
                if pref and pref.lower() not in {"ahh", "ahhh"}:
                    text = f"You prefer to be addressed as {pref}."
                else:
                    text = "I don't have a preferred form of address recorded for you yet."
                return BrainDecision(
                    intent="retrieve_memory", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Retrieved preferred form of address",
                )

            if category == "identity" or key in {"user_name", "name"}:
                if re.fullmatch(r"do\s+(?:you|u)\s+know\s+my\s+name[\?!\.]*", cleaned_input, re.IGNORECASE):
                    profile = self.memory_service.get_identity_profile() if self.memory_service else {}
                    name = profile.get("name")
                    if not name and hasattr(self.memory, "get_facts"):
                        name = self.memory.get_facts().get("user_name")
                    if name and name.lower() not in {"ahh", "ahhh"}:
                        text = f"Yes, your name is {name}."
                    elif profile.get("preferred_address"):
                        text = (
                            "I don't have your name recorded, but I know you prefer "
                            f"to be addressed as {profile['preferred_address']}."
                        )
                    else:
                        text = "I don't have your name stored in persistent memory yet."
                else:
                    text = self._format_identity_query()
                return BrainDecision(
                    intent="retrieve_memory", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Retrieved user identity",
                )

            if category == "project" or "project" in key:
                facts = []
                if self.memory_service:
                    try:
                        facts = self.memory_service.get_facts(subject="project")
                    except Exception:
                        facts = []
                if facts:
                    lines = ["Project memories:"] + [f"- {f.statement}" for f in facts]
                    text = "\n".join(lines)
                else:
                    hits = []
                    if self.memory_service:
                        try:
                            hits = self.memory_service.recall("projects", k=3)
                        except Exception:
                            hits = []
                    if hits:
                        text = "Memories regarding your projects:\n" + "\n".join(f"- {h.text}" for h in hits)
                    else:
                        text = "I don't have any specific project details saved in memory yet."
                return BrainDecision(
                    intent="retrieve_memory", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Retrieved project memories",
                )

        # 7. LIST_MEMORIES
        if op == MemoryOperation.LIST_MEMORIES:
            category = (intent.category or "").lower()
            key = (intent.target_key or "").lower()

            if category == "preference":
                profile = self.memory_service.get_identity_profile() if self.memory_service else {}
                prefs = profile.get("preferences", [])
                if not prefs and hasattr(self.memory, "get_facts"):
                    facts = self.memory.get_facts()
                    prefs = [v for k, v in facts.items() if "preference" in k.lower()]
                if prefs:
                    text = "Saved preferences:\n" + "\n".join(f"- {p}" for p in prefs)
                else:
                    text = "You have no saved preferences."
                return BrainDecision(
                    intent="list_memories", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Listed saved preferences",
                )

            if key == "name_records":
                records = {}
                if self.memory_service and hasattr(self.memory_service, "get_name_records"):
                    try:
                        records = self.memory_service.get_name_records()
                    except Exception as e:
                        return BrainDecision(
                            intent="list_name_records", requires_agent=False, agent=AgentType.NONE,
                            action=BrainAction.RESPOND, task=f"Database retrieval failed: {e}",
                            response_text=f"Database retrieval failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                        )
                elif hasattr(self.memory, "get_name_records"):
                    records = self.memory.get_name_records()
                active = records.get("active", [])
                historical = records.get("historical", [])
                lines = ["Name records:"]
                lines.append("Active: " + (", ".join(active) if active else "None"))
                lines.append("Historical/Superseded: " + (", ".join(historical) if historical else "None"))
                text = "\n".join(lines)
                return BrainDecision(
                    intent="list_name_records", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Listed active and historical name records",
                )

            # Default: list all active facts
            text = self._format_active_facts()
            return BrainDecision(
                intent="list_facts", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=text, response_text=text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Listed active facts from persistent memory",
            )

        # 8. DELETE_MEMORY
        if op == MemoryOperation.DELETE_MEMORY:
            category = (intent.category or "").lower()
            key = (intent.target_key or "").lower()

            if key == "all_names":
                self.memory.delete_all_names()
                if self.memory_service and hasattr(self.memory_service, "delete_all_names"):
                    try:
                        self.memory_service.delete_all_names()
                    except Exception as e:
                        return BrainDecision(
                            intent="delete_name", requires_agent=False, agent=AgentType.NONE,
                            action=BrainAction.RESPOND, task=f"Database retrieval failed: {e}",
                            response_text=f"Database retrieval failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                        )
                text = "All name records have been removed."
                return BrainDecision(
                    intent="delete_name", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Deleted all name records while preserving unrelated facts",
                )

            if category == "preferred_address" or key in {"preferred_address", "address"}:
                self.memory.delete_preferred_address()
                if self.memory_service and hasattr(self.memory_service, "delete_preferred_address"):
                    try:
                        self.memory_service.delete_preferred_address()
                    except Exception as e:
                        return BrainDecision(
                            intent="delete_address", requires_agent=False, agent=AgentType.NONE,
                            action=BrainAction.RESPOND, task=f"Database retrieval failed: {e}",
                            response_text=f"Database retrieval failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                        )
                text = "Preferred address record removed."
                return BrainDecision(
                    intent="delete_address", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.RESPOND, task=text, response_text=text,
                    priority=3, response_mode=ResponseMode.DIRECT,
                    reasoning_summary="Removed preferred address record",
                )

            raw_target = intent.target_key or ""
            if not raw_target:
                prompt = "Which specific memory or preference would you like me to delete?"
                return BrainDecision(
                    intent="clarification_needed", requires_agent=False, agent=AgentType.NONE,
                    action=BrainAction.FOLLOW_UP, task=prompt, response_text=prompt,
                    priority=3, response_mode=ResponseMode.DIRECT,
                )

            forgotten = self.memory.forget_fact(raw_target) if hasattr(self.memory, "forget_fact") else False
            if self.memory_service and hasattr(self.memory_service, "forget_fact"):
                try:
                    svc_f = self.memory_service.forget_fact(raw_target)
                    forgotten = forgotten or svc_f
                except Exception as e:
                    return BrainDecision(
                        intent="forget_memory", requires_agent=False, agent=AgentType.NONE,
                        action=BrainAction.RESPOND, task=f"Database retrieval failed: {e}",
                        response_text=f"Database retrieval failed: {e}", priority=3, response_mode=ResponseMode.DIRECT,
                    )
            ack_text = f"I have forgotten: {raw_target}." if forgotten else f"I couldn't find a memory matching '{raw_target}' to forget."
            return BrainDecision(
                intent="forget_memory", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=ack_text, response_text=ack_text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Processed forget instruction",
            )

        # 9. CREATE_MEMORY or UPDATE_MEMORY
        if op in (MemoryOperation.CREATE_MEMORY, MemoryOperation.UPDATE_MEMORY):
            statement = (intent.new_value or "").strip()
            if not statement:
                return None
            self.memory._extract_session_facts(statement)
            if not any(k.startswith("interaction_rule:") or k in ("user_name", "preferred_address", "relationship") for k in self.memory._session_facts):
                self.memory.store_fact("explicit_fact", statement)
            ack_text = f"I'll remember that: {statement}"
            return BrainDecision(
                intent="remember_fact", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=ack_text, response_text=ack_text,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Stored explicit user fact in memory",
            )

        return None

    def _format_identity_query(self) -> str:
        profile = {}
        if self.memory_service:
            try:
                profile = self.memory_service.get_identity_profile()
            except Exception as e:
                return f"Database retrieval failed: {e}"
        name = profile.get("name")
        pref_addr = profile.get("preferred_address")
        if not name and hasattr(self.memory, "get_facts"):
            facts = self.memory.get_facts()
            name = facts.get("user_name")
            if not pref_addr:
                pref_addr = facts.get("preferred_address")

        if name and name.lower() in {"ahh", "ahhh"}:
            name = None
        if pref_addr and pref_addr.lower() in {"ahh", "ahhh"}:
            pref_addr = None

        if not name:
            if pref_addr:
                return f"I do not have your name recorded, but you asked me to address you as {pref_addr}."
            return "I don't have your name stored in persistent memory yet. You can tell me by saying 'My name is [name]'."

        if pref_addr and pref_addr.lower() != name.lower():
            return f"Your name is {name}, and you prefer to be addressed as {pref_addr}."
        return f"Your name is {name}."

    def _format_active_rules(self) -> str:
        rules = []
        if self.memory_service:
            try:
                rules = self.memory_service.get_interaction_rules()
            except Exception as e:
                return f"Database retrieval failed: {e}"
        if not rules and hasattr(self.memory, "get_interaction_rules"):
            rules = self.memory.get_interaction_rules()

        if not rules:
            return "You have no active interaction rules."

        lines = ["Active interaction rules:"]
        for r in rules:
            t = r.get("trigger", "")
            res = r.get("response", "")
            lines.append(f"- When you send '{t}', I reply with '{res}'.")
        return "\n".join(lines)

    def _format_active_facts(self) -> str:
        facts = []
        if self.memory_service:
            try:
                facts = self.memory_service.get_facts()
            except Exception as e:
                return f"Database retrieval failed: {e}"

        lines = []
        if facts:
            seen = set()
            for f in facts:
                stmt = f.statement.strip()
                if stmt.lower().startswith("when user sends"):
                    continue
                if f.subject.lower() in {"preferred_address", "user_name"} and any(w in stmt.lower() for w in ("ahh", "ahhh")):
                    continue
                if stmt in seen:
                    continue
                seen.add(stmt)
                lines.append(f"- {stmt}")
        elif hasattr(self.memory, "get_facts"):
            mem_facts = self.memory.get_facts()
            for k, v in mem_facts.items():
                if k.startswith("interaction_rule:"):
                    continue
                if k in ("user_name", "preferred_address") and str(v).lower() in {"ahh", "ahhh"}:
                    continue
                if k == "user_name":
                    lines.append(f"- User Name: {v}")
                elif k == "preferred_address":
                    lines.append(f"- Preferred Address: {v}")
                elif k.startswith("user_preference:"):
                    lines.append(f"- User Preference: {v}")
                else:
                    lines.append(f"- {k.replace('_', ' ').title()}: {v}")

        if not lines:
            return "I don't have any saved facts about you."
        return "Saved facts:\n" + "\n".join(lines)

    def _refresh_task_memory(self) -> None:
        """Keep session task memory aligned with the deterministic Task Manager."""
        for record in self.memory.get_task_records():
            status = self.task_manager.get_task_status(record.task_id)
            if not status:
                continue
            record.status = status.get("status", record.status)
            record.result = status.get("result") or record.result
            record.error = status.get("error")
            record.completed_at = status.get("completed_at") or record.completed_at
            if record.result and record.agent_type in {AgentType.RESEARCH.value, AgentType.FILE.value}:
                self.memory.store_agent_result(record.task_id, record.result, record.status, record.error)

    def _route_to_brain_decision(self, route, user_input: str) -> BrainDecision:
        """Translate the fast decision contract to the existing execution model."""
        intent = getattr(route.intent, "value", route.intent)
        strategy = getattr(route.route, "value", route.route)
        agent = getattr(route.agent, "value", route.agent)
        category = str(intent).lower()
        if strategy == "ASK_CLARIFICATION":
            prompt = route.response_text or "What subject or detail should I use to continue?"
            return BrainDecision(
                intent="ambiguous_request", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.FOLLOW_UP, task=prompt, priority=3,
                response_mode=ResponseMode.DIRECT,
                reasoning_summary=route.reasoning_summary,
            )
        if strategy == "MULTI_STEP" and agent == AgentType.NONE:
            return BrainDecision(
                intent="direct_question", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=route.task_text or user_input, priority=3,
                response_mode=ResponseMode.DETAILED,
                reasoning_summary="Fast router selected multi-step reasoning; Qwen will handle the reasoning directly.",
            )
        if getattr(route, "status", "READY") == "NOT_IMPLEMENTED":
            agent_label = str(agent).title()
            msg = f"The {agent_label} Agent is not implemented yet, so I can't execute that task."
            return BrainDecision(
                intent=category, requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND,
                task=msg,
                response_text=msg,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary=route.reasoning_summary,
            )
        if strategy in {"DELEGATE", "MULTI_STEP"}:
            return BrainDecision(
                intent=category, requires_agent=True,
                agent=AgentType(agent), action=BrainAction.DELEGATE,
                task=route.task_text or user_input, priority=4, response_mode=ResponseMode.DIRECT,
                reasoning_summary=route.reasoning_summary,
            )
        mapped_intent = {
            "information": "direct_question",
            "capability_question": "capability_question",
            "explanation_question": "explanation_question",
            "unknown": "direct_question",
        }.get(category, category)
        direct_response = route.response_text
        if category == "capability_question" and not route.requires_reasoning:
            direct_response = self.system_memory.capability_answer()
        elif getattr(route, "source", "") == "jev" and strategy == "DIRECT":
            if category == "conversation" and not route.requires_reasoning:
                direct_response = "Hello! I'm here and ready to help. What would you like to talk about?"
        return BrainDecision(
            intent=mapped_intent,
            requires_agent=False, agent=AgentType.NONE,
            action=BrainAction.RESPOND, task=route.task_text or user_input, priority=3,
            response_mode=ResponseMode.DIRECT,
            reasoning_summary=route.reasoning_summary,
            response_text=direct_response,
        )

    def _extract_file_details(self, text: str) -> Dict[str, Any]:
        """Extract filename, destination, content, extension, and empty flag from user message."""
        cleaned = text.strip()
        details: Dict[str, Any] = {}

        # 1. Empty file detection
        if re.search(
            r"\b(?:empty\s+file|should\s+be\s+empty|make\s+it\s+empty|leave\s+it\s+empty|keep\s+it\s+empty|be\s+empty|^empty$)\b",
            cleaned,
            re.IGNORECASE,
        ):
            details["is_empty"] = True
            details["content"] = ""

        # 2. Content detection (if not explicitly empty)
        if not details.get("is_empty"):
            content_match = re.search(
                r"(?:content(?:\s+is|\s*:\s*|\s+of)?|with\s+content)\s+['\"]([^'\"]+)['\"]",
                cleaned,
                re.IGNORECASE,
            )
            if content_match:
                details["content"] = content_match.group(1)

        # 3. Filename detection
        name_match = re.search(
            r"(?:name(?:\s+the\s+file|\s+is|\s*:\s*|\s+it)?|named|call\s+it|filename(?:\s*:\s*|\s+is)?)\s+['\"]?([A-Za-z0-9_.-]+)['\"]?",
            cleaned,
            re.IGNORECASE,
        )
        if name_match:
            cand = name_match.group(1).strip()
            cand = re.sub(r"[\.,;:!\?]+$", "", cand).strip()
            if cand.lower() not in {"the", "a", "an", "empty", "and", "is", "file", "location", "it"}:
                details["name"] = cand

        # 4. Destination detection
        dest_match = re.search(
            r"(?:keep\s+it\s+(?:in|at|on)\s+(?:the\s+)?|save\s+it\s+(?:in|at|on)\s+(?:the\s+)?|location\s+is\s+(?:the\s+)?|destination\s+is\s+(?:the\s+)?|on\s+the\s+|in\s+the\s+|directory\s+is\s+(?:the\s+)?)\s*['\"]?([A-Za-z0-9_.~/\\:-]+)['\"]?",
            cleaned,
            re.IGNORECASE,
        )
        if dest_match:
            cand = dest_match.group(1).strip()
            cand = re.sub(r"[\.,;:!\?]+$", "", cand).strip()
            if cand.lower() not in {"the", "a", "an", "empty", "file", "and", "is"}:
                details["destination"] = cand
        elif re.search(r"\bdesktop\b", cleaned, re.IGNORECASE):
            details["destination"] = "Desktop"

        # 5. Extension detection
        ext_match = re.search(
            r"(?:with\s+extension|extension(?:\s*:\s*|\s+is)?)\s+['\"]?\.?([A-Za-z0-9]+)['\"]?",
            cleaned,
            re.IGNORECASE,
        )
        if ext_match:
            details["extension"] = f".{ext_match.group(1).strip()}"

        return details

    def _get_windows_desktop_from_registry(self) -> Optional[Path]:
        """Query the Windows Registry for the authoritative User Shell Folders Desktop path."""
        if sys.platform != "win32":
            return None
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
            ) as key:
                val, _ = winreg.QueryValueEx(key, "Desktop")
                if val:
                    expanded = os.path.expandvars(str(val))
                    p = Path(expanded).resolve()
                    if p.is_dir():
                        return p
        except Exception as e:
            logger.debug("Windows registry Desktop lookup error: %s", e)
        return None

    def _resolve_desktop_path(self, dest: str) -> Optional[Path]:
        """Resolve desktop path in a platform-aware, authoritative manner.

        Prioritizes authoritative platform configuration (Windows Registry User Shell Folders),
        accounts for OneDrive Desktop redirection, and falls back to standard profile paths.
        Returns None if an active Desktop directory cannot be determined.
        """
        d_clean = re.sub(r"[\.,;:!\?]+$", "", dest).strip().lower()
        if d_clean in {"desktop", "the desktop", "~/desktop"}:
            # 1. Authoritative Windows Registry lookup
            reg_desktop = self._get_windows_desktop_from_registry()
            if reg_desktop and reg_desktop.is_dir():
                return reg_desktop

            # 2. Check OneDrive redirection paths (prioritized on Windows)
            for env_key in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
                od_env = os.environ.get(env_key)
                if od_env:
                    candidate = (Path(od_env) / "Desktop").resolve()
                    if candidate.is_dir():
                        return candidate

            user_profile = os.environ.get("USERPROFILE")
            if user_profile:
                od_profile = (Path(user_profile) / "OneDrive" / "Desktop").resolve()
                if od_profile.is_dir():
                    return od_profile

            od_home = (Path.home() / "OneDrive" / "Desktop").resolve()
            if od_home.is_dir():
                return od_home

            # 3. Standard profile Desktop paths
            if user_profile:
                win_d = (Path(user_profile) / "Desktop").resolve()
                if win_d.is_dir():
                    return win_d

            # 4. Standard POSIX / macOS / cross-platform Desktop
            xdg_desktop = os.environ.get("XDG_DESKTOP_DIR")
            if xdg_desktop:
                p_xdg = Path(xdg_desktop).resolve()
                if p_xdg.is_dir():
                    return p_xdg

            home_desktop = (Path.home() / "Desktop").resolve()
            if home_desktop.is_dir():
                return home_desktop

            # Cannot locate an existing Desktop directory
            return None

        try:
            p = Path(dest).expanduser().resolve()
            return p
        except Exception:
            return None

    def _is_file_creation_intent(self, text: str) -> bool:
        """Check if message expresses intent to create a file."""
        t = text.lower().strip()
        if re.search(r"\b(?:create|make|write|generate)\s+(?:a\s+)?(?:new\s+)?(?:empty\s+)?file\b", t):
            if re.search(r"\b(?:code|python\s+script|program|class|function|html|css|javascript|app)\b", t):
                return False
            return True
        return False

    def _handle_multi_turn_file_request(self, user_input: str) -> Optional[BrainDecision]:
        """Manage multi-turn file creation dialog, merging context and retaining state."""
        cleaned = user_input.strip()

        # Cancellation check
        lowered = cleaned.lower()
        if self.pending_file_request is not None and (
            lowered in {
                "cancel", "stop", "never mind", "nevermind", "abort", "forget it", "cancel request", "cancel file"
            }
            or re.search(r"\b(?:cancel|abort|stop|never\s*mind)\b", lowered)
        ):
            self.pending_file_request = None
            msg = "Cancelled the pending file request."
            return BrainDecision(
                intent="cancel_task", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=msg, response_text=msg,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="User explicitly cancelled pending file request",
            )

        # Check if user switched intent explicitly
        if self.pending_file_request is not None:
            if re.search(r"\b(?:research|search|look up|investigate|do research)\b", cleaned, re.IGNORECASE):
                self.pending_file_request = None
                return None

        # Case 1: Pending request exists - merge follow-up details
        if self.pending_file_request is not None:
            details = self._extract_file_details(cleaned)
            if not details and not re.search(r"\b(?:file|name|desktop|empty|content|save|keep|location)\b", cleaned, re.IGNORECASE):
                return None

            if details.get("name"):
                self.pending_file_request["name"] = details["name"]
            if details.get("destination"):
                self.pending_file_request["destination"] = details["destination"]
            if details.get("is_empty"):
                self.pending_file_request["is_empty"] = True
                self.pending_file_request["content"] = ""
            elif details.get("content") is not None:
                self.pending_file_request["content"] = details["content"]
            if details.get("extension"):
                self.pending_file_request["extension"] = details["extension"]

            return self._evaluate_and_progress_file_request(user_input)

        # Case 2: No pending request, but user asks to create a file
        if self._is_file_creation_intent(cleaned):
            details = self._extract_file_details(cleaned)
            self.pending_file_request = {
                "operation": "WRITE",
                "name": details.get("name"),
                "destination": details.get("destination"),
                "content": details.get("content"),
                "is_empty": details.get("is_empty", False),
                "extension": details.get("extension"),
            }
            return self._evaluate_and_progress_file_request(user_input)

        return None

    def _evaluate_and_progress_file_request(self, user_input: str) -> BrainDecision:
        """Evaluate missing file parameters and advance the task or ask for clarification."""
        req = self.pending_file_request
        name = req.get("name")
        destination = req.get("destination")
        is_empty = req.get("is_empty", False)
        content = req.get("content")
        extension = req.get("extension")

        # 1. Ask for name and destination if missing
        if not name and not destination:
            prompt = "Of course. What would you like to name it, and where should I save it?"
            return BrainDecision(
                intent="file_request_clarification", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.FOLLOW_UP, task=prompt, response_text=prompt,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Missing filename and destination for file creation",
            )
        if not name:
            prompt = f"What would you like to name the file in {destination}?"
            return BrainDecision(
                intent="file_request_clarification", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.FOLLOW_UP, task=prompt, response_text=prompt,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Missing filename for file creation",
            )
        if not destination:
            prompt = f"Where should I save '{name}'?"
            return BrainDecision(
                intent="file_request_clarification", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.FOLLOW_UP, task=prompt, response_text=prompt,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Missing destination for file creation",
            )

        # 2. Ask for content preference if unspecified
        if content is None and not is_empty:
            prompt = "Should it be empty, or would you like me to add content?"
            return BrainDecision(
                intent="file_request_clarification", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.FOLLOW_UP, task=prompt, response_text=prompt,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Missing content preference (empty vs with content)",
            )

        # 3. All required fields are present! Finalize and execute
        self.pending_file_request = None  # Clear pending state

        # Apply extension if specified
        final_filename = name
        if extension and not final_filename.endswith(extension):
            final_filename = f"{final_filename}{extension}"

        final_content = content if content is not None else ""

        from jarvis.agents.file.security import FileSecurityPolicy
        sec_policy = FileSecurityPolicy()
        resolved_dir = self._resolve_desktop_path(destination)
        if resolved_dir is None or not resolved_dir.is_dir():
            err_msg = (
                f"Could not locate an active directory for destination '{destination}'. "
                f"Please specify an explicit, existing folder path within the authorized workspace."
            )
            return BrainDecision(
                intent="file_request_unresolved_destination", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=err_msg, response_text=err_msg,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Destination could not be resolved to an active directory",
            )
        target_file = resolved_dir / final_filename

        if not sec_policy.is_path_allowed(target_file):
            allowed_str = ", ".join(str(r) for r in sec_policy.allowed_roots)
            err_msg = (
                f"Access denied: The destination '{destination}' ({resolved_dir}) is outside the configured "
                f"authorized workspace roots [{allowed_str}]. For security, filesystem operations cannot access "
                f"unauthorized paths. Please configure JARVIS_ALLOWED_FILE_ROOTS to authorize this directory "
                f"or specify a location within the authorized workspace."
            )
            return BrainDecision(
                intent="file_request_unauthorized", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=err_msg, response_text=err_msg,
                priority=3, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Target file is outside authorized filesystem roots",
            )

        # Authorized! Dispatch structured TaskRequest through TaskManager to FileAgent
        task_id = f"file_{uuid.uuid4().hex[:12]}"
        task_req = TaskRequest(
            task_id=task_id,
            user_input=user_input,
            agent=AgentType.FILE,
            action=BrainAction.DELEGATE,
            task_description=f"Create file {final_filename} at {destination}",
            context={
                "operation": "WRITE",
                "path": str(target_file),
                "content": final_content,
                "overwrite": False,
            },
        )
        self.task_manager.submit_task(task_req)
        decision = BrainDecision(
            intent="file_request", requires_agent=True, agent=AgentType.FILE,
            action=BrainAction.DELEGATE, task=f"Create file {final_filename} at {destination}",
            priority=4, response_mode=ResponseMode.DIRECT,
            task_id=task_id,
        )
        completed_decision = self._await_task_completion(task_id, decision, AgentType.FILE, max_wait_seconds=5)
        if completed_decision.action == BrainAction.RESPOND:
            if "failed" in (completed_decision.task or "").lower() or "failed" in (completed_decision.reasoning_summary or "").lower():
                pass
            else:
                desc = "empty file" if is_empty or final_content == "" else "file"
                completed_decision.response_text = f"Created {desc} '{final_filename}' at {destination} successfully."
                completed_decision.task = completed_decision.response_text
        return completed_decision

    def _respond_to_task_status(self, task_id: str, include_result: bool = False) -> BrainDecision:
        status = self.task_manager.get_task_status(task_id)
        if status is None:
            answer = f"I couldn't find task {task_id}."
            return BrainDecision(
                intent="task_status", requires_agent=False, agent=AgentType.NONE,
                action=BrainAction.RESPOND, task=answer, response_text=answer,
                priority=2, response_mode=ResponseMode.DIRECT,
                reasoning_summary="Unknown background task ID.", task_id=task_id,
            )
        state = status.get("status", "UNKNOWN")
        existing_record = self.memory.get_task_record(task_id)
        if existing_record:
            existing_record.status = state
            existing_record.result = status.get("result") or existing_record.result
            existing_record.error = status.get("error")
            existing_record.completed_at = status.get("completed_at") or existing_record.completed_at
        if state in {"QUEUED", "RUNNING"}:
            answer = f"Task {task_id} is {state.lower()}. You can keep chatting; check again with `status {task_id}`."
        elif state in {"COMPLETED", "PARTIAL_RESULT"}:
            result = status.get("result") or "The task completed without a result."
            if result:
                record = AgentTaskRecord(
                    task_id=task_id,
                    agent_type=status.get("agent", "RESEARCH"),
                    user_request=status.get("user_input", ""),
                    task_description=status.get("task_description", ""),
                    status=state,
                    result=result,
                    completed_at=status.get("completed_at"),
                )
                self.memory.store_task(record)
                self.memory.store_agent_result(task_id, result, state)
            answer = result
            if include_result and state == "COMPLETED":
                answer = self._generate_task_result_response(result)
        else:
            answer = f"Task {task_id} {state.lower()}: {status.get('error') or 'no additional details'}"
        return BrainDecision(
            intent="task_status", requires_agent=False, agent=AgentType.NONE,
            action=BrainAction.RESPOND, task=answer, response_text=answer,
            priority=2, response_mode=ResponseMode.DIRECT,
            reasoning_summary=f"Task Manager reports {state}.", task_id=task_id,
        )

    def _generate_task_result_response(self, result: str) -> str:
        """Ask Qwen to communicate a completed agent result, with a bounded fallback."""
        started = time.perf_counter()
        context = self.memory.get_recent_context(max_messages=6)
        context_text = "\n".join(f"{m['role']}: {m['content']}" for m in context)
        try:
            answer = self.llm.generate_text(
                prompt=f"Conversation context:\n{context_text}\n\nResearch result:\n{result}\n\nExplain the result clearly to the user without adding unsupported facts.",
                system_prompt="You are Jarvis. Communicate the completed research result faithfully and concisely.",
            ).strip()
            if answer:
                logger.info("[QWEN] Research response generated in %.2f seconds", time.perf_counter() - started)
                return answer
        except Exception as exc:
            logger.warning("[QWEN] timestamp=%.3f task_result component=Brain error=%s duration=%.2fs", time.time(), exc, time.perf_counter() - started)
        return result

    def _execute_decision(
        self, decision: BrainDecision, original_input: str
    ) -> BrainDecision:
        """
        Execute the Brain's decision and return promptly for background work.

        This is where the Brain coordinates with the Task Manager.
        """
        # Ensure decision has a valid agent
        if decision.agent is None:
            decision = decision.model_copy(update={"agent": AgentType.NONE})

        # Case 1: No agent required - respond directly
        if decision.agent == AgentType.NONE and decision.action == BrainAction.RESPOND:
            return self._handle_direct_response(decision)

        # Case 2: Agent required - delegate to Task Manager
        if decision.requires_agent and decision.agent != AgentType.NONE:
            return self._delegate_to_agent(decision, original_input)

        # Case 3: Follow-up action needed
        if decision.action == BrainAction.FOLLOW_UP:
            return self._handle_follow_up(decision)

        # Case 4: Wait action
        if decision.action == BrainAction.WAIT:
            return self._handle_wait(decision)

        # Case 5: Complete action
        if decision.action == BrainAction.COMPLETE:
            return self._handle_complete(decision)

        # Default: respond with the decision's task as the answer
        return self._handle_direct_response(decision)

    def _handle_direct_response(self, decision: BrainDecision) -> BrainDecision:
        """
        Handle the case where the Brain responds directly without
        delegating to an agent.

        This is used for conversational greetings, simple answers,
        or when the Brain has sufficient information to respond.
        """
        if decision.response_text.strip():
            return decision

        question = decision.task
        if question.startswith("Answer: "):
            question = question[len("Answer: "):]
        started = time.perf_counter()
        try:
            memory_ctx = self.memory.get_memory_context_prompt(max_messages=8)
            task_ctx = self.memory.get_relevant_task_context(question)

            prompt_parts = []
            if memory_ctx:
                prompt_parts.append(memory_ctx)
            if getattr(self, "_current_recalled_context", None):
                prompt_parts.append(self._current_recalled_context)
            if task_ctx:
                prompt_parts.append(f"Recent Task Memory:\n{task_ctx}")
            prompt_parts.append(f"User Message: {question}")

            system_prompt = (
                f"You are Jarvis, an autonomous multi-agent AI assistant.\n"
                f"Current Date and Time: {time.strftime('%A, %B %d, %Y %H:%M')}\n"
                f"Answer the user's message directly, concisely, and accurately based on the provided conversation history and context.\n"
                f"When the user asks about their name or identity, state their actual name accurately based on known context.\n"
                f"When the user has specified a preferred form of address (such as 'Sir'), address them respectfully using that form of address, while keeping their actual name distinct.\n"
                f"When the user asks who created or built Jarvis or what our relationship is, accurately reflect what the user stated (e.g. acknowledging the user as creator/developer of the Jarvis application and friend as stated; while distinguishing Jarvis as an autonomous AI assistant whose underlying LLM was trained by an AI lab).\n"
                f"If a requested personal detail was not mentioned, state that you don't know rather than inventing details."
            )

            profile_lines = []
            if self.memory_service:
                try:
                    profile = self.memory_service.get_identity_profile()
                    if profile.get("name"):
                        profile_lines.append(f"User's Actual Name: {profile['name']}")
                    if profile.get("preferred_address"):
                        profile_lines.append(f"Preferred Form of Address: {profile['preferred_address']} (Always address the user as {profile['preferred_address']})")
                    if profile.get("relationship"):
                        profile_lines.append(f"Stated Relationship: {profile['relationship']}")
                except Exception:
                    pass
            if not profile_lines and hasattr(self.memory, "get_facts"):
                facts = self.memory.get_facts()
                if "user_name" in facts:
                    profile_lines.append(f"User's Actual Name: {facts['user_name']}")
                if "preferred_address" in facts:
                    profile_lines.append(f"Preferred Form of Address: {facts['preferred_address']} (Always address the user as {facts['preferred_address']})")
                if "relationship" in facts:
                    profile_lines.append(f"Stated Relationship: {facts['relationship']}")

            if profile_lines:
                system_prompt += "\nAuthoritative User Profile Context:\n" + "\n".join(profile_lines)

            answer = self.llm.generate_text(
                prompt="\n\n".join(prompt_parts),
                system_prompt=system_prompt,
            ).strip()
            logger.info("[QWEN] Response generated in %.2f seconds", time.perf_counter() - started)
            if answer:
                decision.response_text = answer
                return decision
            else:
                decision.intent = "error_occurred"
                decision.response_text = "I couldn't reach the local language model to formulate a response."
                return decision
        except Exception as exc:
            logger.warning(
                "[QWEN] timestamp=%.3f component=Brain error=%s duration=%.2fs",
                time.time(), exc, time.perf_counter() - started,
            )
            decision.intent = "error_occurred"
            decision.response_text = f"I couldn't reach the local language model to answer your question: {exc}"
            return decision



    def _generate_direct_response(self, decision: BrainDecision) -> str:
        """Generate a direct response based on the decision intent."""
        intent = decision.intent

        # Handle follow-up intents - use memory for context
        if intent.startswith("followup_"):
            return self._handle_followup_response(decision, intent)

        # Handle specific intent types
        if intent == "empty_input":
            return "Please provide a valid request."
        elif intent in ("greeting", "conversational", "conversation"):
            # For greetings, use the task which contains the actual response
            return decision.task or "Hello! How can I help you today?"
        elif intent == "gratitude":
            return "You're welcome! Let me know if you need anything."
        elif intent == "coding_request":
            return decision.task or (
                "I can help with coding tasks, but the Coding Agent is not yet "
                "implemented in this version."
            )
        elif intent in {"computer_request", "phone_request"}:
            return decision.task or f"The {intent.removesuffix('_request').title()} Agent is not implemented yet."
        elif intent == "error_occurred":
            return f"An error occurred: {decision.reasoning_summary}. Please try again."
        else:
            return "I understand. Let me help you with that."

    def _handle_followup_response(self, decision: BrainDecision, intent: str) -> str:
        """Handle follow-up questions using stored research results from memory."""
        last_result = self.memory.get_last_research_result()
        last_request = self.memory.get_last_research_request()
        
        if not last_result:
            return "I don't have a recent research result to reference. Could you please clarify what you'd like me to explain or summarize?"
        
        # Build a response using the stored research result
        if intent == "followup_explanation":
            return f"Based on the research about '{last_request}', here's an explanation:\n\n{last_result}"
        elif intent == "followup_summary":
            return f"Summary of the research on '{last_request}':\n\n{last_result[:1500]}..."
        elif intent == "followup_findings":
            return f"Here's what the research on '{last_request}' found:\n\n{last_result}"
        elif intent == "followup_interpretation":
            return f"Interpreting the research on '{last_request}':\n\n{last_result}\n\nIn essence, this research covers the key aspects of the topic."
        elif intent == "followup_key_points":
            return f"Key points from the research on '{last_request}':\n\n{last_result}"
        else:
            return f"Regarding the previous research on '{last_request}':\n\n{last_result}"

    def _generate_summary_response(self, decision: BrainDecision) -> str:
        """Generate a summary-mode response."""
        return f"Summary: {decision.task or 'No specific task provided.'}"

    def _generate_detailed_response(self, decision: BrainDecision) -> str:
        """Generate a detailed-mode response."""
        parts = []
        if decision.reasoning_summary:
            parts.append(f"Reasoning: {decision.reasoning_summary}")
        if decision.task:
            parts.append(f"Task: {decision.task}")
        if decision.intent:
            parts.append(f"Intent: {decision.intent}")
        return " | ".join(parts) if parts else "No additional details available."

    def _generate_concise_response(self, decision: BrainDecision) -> str:
        """Generate a concise-mode response."""
        return decision.task or "Understood."

    def _delegate_to_agent(
        self, decision: BrainDecision, original_input: str
    ) -> BrainDecision:
        """
        Delegate work through the Task Manager and return its task ID promptly.

        This is the implemented Research Agent path. Other specialist agents
        are reported as unavailable by the DecisionRouter and are not submitted.
        """
        agent_type = AgentType(getattr(decision.agent, "value", decision.agent) or AgentType.NONE)

        # Check resource availability before starting
        if not self.resource_limits.is_resource_available(agent_type):
            self._log_callback(
                f"Resource limit reached, rejecting {agent_type.value} task"
            )
            return self._create_resource_exhausted_decision(agent_type, decision)

        # Create task request for the Task Manager
        task_request = TaskRequest(
            task_id=f"{agent_type.value.lower()}_{uuid.uuid4().hex[:12]}",
            user_input=original_input,
            agent=agent_type,
            action=decision.action,
            task_description=decision.task,
            priority=decision.priority,
            context={
                "brain_decision": decision.model_dump(),
                "original_input": original_input,
            },
            timeout_seconds=self.resource_limits.default_timeout_seconds,
        )

        # Submit task to Task Manager
        self._log_callback(
            f"Submitting {agent_type.value} task to Task Manager: "
            f"'{decision.task[:60]}...'"
        )

        try:
            task_result = self.task_manager.submit_task(task_request)
            task_id = task_result.task_id
            status = task_result.status
            self.memory.store_task(AgentTaskRecord(
                task_id=task_id,
                agent_type=agent_type.value,
                user_request=original_input,
                task_description=decision.task,
                status=str(getattr(status, "value", status)),
                started_at=time.time() if str(getattr(status, "value", status)).upper() == "RUNNING" else None,
            ))
            logger.info("[TASK] Submitted %s", task_id)
            if status in {"QUEUED", "RUNNING"}:
                agent_title = "Research" if agent_type == AgentType.RESEARCH else f"{agent_type.value.title()} task"
                response = f"{agent_title} started in the background (task {task_id}). You can keep chatting; check progress with `status {task_id}` and get the result with `result {task_id}`."
                return BrainDecision(
                    intent=decision.intent, requires_agent=True,
                    agent=decision.agent, action=BrainAction.DELEGATE,
                    task=response, response_text=response, priority=decision.priority,
                    response_mode=ResponseMode.DIRECT,
                    reasoning_summary=f"Task submitted; Brain returned immediately while the {agent_type.value.title()} Agent runs in the background.",
                    task_id=task_id,
                )
            decision = self._task_result_to_decision(task_result, decision, agent_type)

        except Exception as e:
            logger.error(f"Error submitting task to Task Manager: {e}")
            decision = self._create_error_decision(
                f"Task Manager error: {e}",
                requires_agent=True,
            )

        return decision

    def _create_resource_exhausted_decision(
        self, agent_type: AgentType, original_decision: BrainDecision
    ) -> BrainDecision:
        """Create a decision when resources are exhausted."""
        return BrainDecision(
            intent=original_decision.intent,
            requires_agent=True,
            agent=agent_type,
            action=BrainAction.WAIT,
            task=f"Resource limit exhausted - cannot start {agent_type.value} agent",
            priority=original_decision.priority,
            response_mode=ResponseMode.DIRECT,
            reasoning_summary=f"Resource manager: {agent_type.value} agent at capacity. "
            "Waiting for existing tasks to complete.",
        )

    def _task_result_to_decision(
        self, task_result, original_decision: BrainDecision,
        agent_type: AgentType,
    ) -> BrainDecision:
        """Convert a TaskManager result back into a BrainDecision.
        
        Accepts either TaskResult object or dict from get_task_status().
        """
        # Handle both TaskResult object and dict from get_task_status()
        if isinstance(task_result, dict):
            status = task_result.get("status", "UNKNOWN")
            result = task_result.get("result", "")
            error = task_result.get("error", "")
            execution_time = task_result.get("execution_time_seconds", 0)
        else:
            status = task_result.status
            result = task_result.result or ""
            error = task_result.error or ""
            execution_time = task_result.execution_time_seconds or 0

        task_id = (
            task_result.get("task_id") if isinstance(task_result, dict)
            else getattr(task_result, "task_id", None)
        )
        if task_id:
            record = self.memory.get_task_record(task_id)
            if record:
                self.memory.store_agent_result(task_id, result, status, error)
            else:
                self.memory.store_task(AgentTaskRecord(
                    task_id=task_id,
                    agent_type=agent_type.value,
                    user_request=original_decision.task or "",
                    task_description=original_decision.task or "",
                    status=status,
                    result=result or None,
                    error=error or None,
                    completed_at=time.time() if status not in {"QUEUED", "RUNNING"} else None,
                ))

        # Update decision based on task result status
        if status in {"COMPLETED", "PARTIAL_RESULT"}:
            # Store research result in memory for follow-up questions
            if agent_type == AgentType.RESEARCH and result and not task_id:
                # Create a task record for memory
                task_record = AgentTaskRecord(
                    task_id=getattr(task_result, 'task_id', f"{agent_type.value}_{int(time.time())}"),
                    agent_type=agent_type.value,
                    user_request=original_decision.task or "",
                    task_description=original_decision.task or "",
                    status=status,
                    result=result,
                    completed_at=time.time(),
                )
                self.memory.store_task(task_record)
                self.memory.store_agent_result(task_record.task_id, result, status)
            
            return BrainDecision(
                intent=original_decision.intent,
                requires_agent=False,
                agent=AgentType.NONE,
                action=BrainAction.RESPOND,
                task=(
                    f"Research partially complete. Result: {result[:200] if result else 'no output'}"
                    if status == "PARTIAL_RESULT"
                    else f"Research complete. Result: {result[:200] if result else 'no output'}"
                ),
                priority=original_decision.priority,
                response_mode=ResponseMode.DIRECT,
                response_text=result,
                reasoning_summary=(
                    f"{agent_type.value} agent returned partial evidence; synthesis did not fully complete."
                    if status == "PARTIAL_RESULT"
                    else f"{agent_type.value} agent completed successfully. Result ready for Brain evaluation."
                ),
            )
        elif status == "FAILED":
            return BrainDecision(
                intent=original_decision.intent,
                requires_agent=False,
                agent=AgentType.NONE,
                action=BrainAction.RESPOND,
                task=f"Research failed: {error or 'unknown error'}",
                priority=original_decision.priority,
                response_mode=ResponseMode.DIRECT,
                response_text=f"Research failed: {error or 'unknown error'}",
                reasoning_summary=f"{agent_type.value} agent failed: {error}",
            )
        elif status == "TIMEOUT":
            return BrainDecision(
                intent=original_decision.intent,
                requires_agent=False,
                agent=AgentType.NONE,
                action=BrainAction.RESPOND,
                task=f"Research timed out. Result may be partial.",
                priority=original_decision.priority,
                response_mode=ResponseMode.DIRECT,
                response_text=f"Research timed out. Result may be partial.",
                reasoning_summary=f"{agent_type.value} agent timed out after "
                f"{execution_time}s",
            )
        elif status == "CANCELLED":
            return BrainDecision(
                intent=original_decision.intent,
                requires_agent=False,
                agent=AgentType.NONE,
                action=BrainAction.RESPOND,
                task=f"Research was cancelled",
                priority=original_decision.priority,
                response_mode=ResponseMode.DIRECT,
                response_text="Research was cancelled",
                reasoning_summary=f"{agent_type.value} agent was cancelled",
            )
        else:
            # QUEUED or RUNNING - keep delegating
            return BrainDecision(
                intent=original_decision.intent,
                requires_agent=True,
                agent=agent_type,
                action=BrainAction.WAIT,
                task=f"{agent_type.value} agent is working...",
                priority=original_decision.priority,
                response_mode=ResponseMode.DIRECT,
                reasoning_summary=f"{agent_type.value} agent still working "
                f"(status: {task_result.status})",
            )

    def _await_task_completion(
        self, task_id: str, decision: BrainDecision, agent_type: AgentType,
        max_wait_seconds: Optional[int] = None,
    ) -> BrainDecision:
        """
        Wait asynchronously for a task to complete.

        The Brain periodically checks the Task Manager for task status
        until the task completes or times out.

        This allows the Brain to remain responsive while background
        agents work.
        """
        timeout = max_wait_seconds or self.resource_limits.default_timeout_seconds
        start_wait = time.time()

        self._log_callback(
            f"Waiting for task {task_id} ({agent_type.value}) to complete..."
        )

        # Poll the Task Manager for status
        while time.time() - start_wait < timeout:
            try:
                task_status = self.task_manager.get_task_status(task_id)

                # Log progress
                if task_status["status"] == "RUNNING":
                    self._log_callback(
                        f"Task {task_id} still RUNNING..."
                    )
                elif task_status["status"] == "QUEUED":
                    self._log_callback(
                        f"Task {task_id} is QUEUED (waiting to start)"
                    )
                elif task_status["status"] in {"COMPLETED", "PARTIAL_RESULT"}:
                    self._log_callback(
                        f"Task {task_id} COMPLETED - retrieving result"
                    )
                    return self._task_result_to_decision(
                        task_status, decision, agent_type
                    )
                elif task_status["status"] == "FAILED":
                    self._log_callback(
                        f"Task {task_id} FAILED"
                    )
                    return self._task_result_to_decision(
                        task_status, decision, agent_type
                    )
                elif task_status["status"] == "TIMEOUT":
                    self._log_callback(
                        f"Task {task_id} TIMED OUT"
                    )
                    return self._task_result_to_decision(
                        task_status, decision, agent_type
                    )

                # Brief wait before next poll
                time.sleep(0.5)

            except Exception as e:
                logger.error(f"Error checking task status: {e}")
                break

        # Timeout reached
        self._log_callback(
            f"Wait timed out for task {task_id} after {timeout}s"
        )
        return BrainDecision(
            intent=decision.intent,
            requires_agent=False,
            agent=AgentType.NONE,
            action=BrainAction.RESPOND,
            task="Research timed out. Returning partial or no result.",
            priority=decision.priority,
            response_mode=ResponseMode.DIRECT,
            reasoning_summary=f"Task {task_id} did not complete within "
            f"{timeout}s waiting period",
        )

    def _handle_follow_up(self, decision: BrainDecision) -> BrainDecision:
        """Handle FOLLOW_UP action - ask user for clarification."""
        self._log_callback(
            f"Follow-up required: {decision.task or 'Need more information'}"
        )
        # Generate response text from the task
        decision.response_text = decision.task or "Need more information."
        return decision

    def _handle_wait(self, decision: BrainDecision) -> BrainDecision:
        """Handle WAIT action - wait for conditions/resources."""
        self._log_callback(f"Waiting for conditions: {decision.task}")
        return decision

    def _handle_complete(self, decision: BrainDecision) -> BrainDecision:
        """Handle COMPLETE action - task is finished."""
        self._log_callback("Task marked as complete")
        return decision

    def _create_error_decision(self, error_msg: str, requires_agent: bool = False) -> BrainDecision:
        """Create an error decision."""
        user_msg = f"I couldn't reach the local language model (Qwen) to process your request. ({error_msg})"
        return BrainDecision(
            intent="error_occurred",
            requires_agent=requires_agent,
            agent=AgentType.NONE,
            action=BrainAction.RESPOND,
            task=user_msg,
            priority=1,
            response_mode=ResponseMode.DIRECT,
            reasoning_summary=f"Brain error: {error_msg}",
            response_text=user_msg,
        )

    def create_memory_backup(self, note: str = "") -> Dict[str, Any]:
        """Create a safe snapshot of persistent memory (SQLite, Chroma, JSON)."""
        if self.memory_service and hasattr(self.memory_service, "create_backup"):
            return self.memory_service.create_backup(note=note)
        raise RuntimeError("MemoryService is not active or does not support backups.")

    def restore_memory_backup(self, backup_id_or_name: str) -> Dict[str, Any]:
        """Restore memory from a previously created snapshot."""
        if self.memory_service and hasattr(self.memory_service, "restore_backup"):
            result = self.memory_service.restore_backup(backup_id_or_name)
            if hasattr(self.memory, "load_persisted_facts"):
                self.memory.load_persisted_facts()
            return result
        raise RuntimeError("MemoryService is not active or does not support restore.")

    def list_memory_backups(self) -> List[Dict[str, Any]]:
        """List available memory backups."""
        if self.memory_service and hasattr(self.memory_service, "list_backups"):
            return self.memory_service.list_backups()
        return []

    def reset_memory(self, scope: str = "all", create_backup: bool = True) -> Dict[str, Any]:
        """Safely reset long-term memory under a specific scope."""
        if self.memory_service and hasattr(self.memory_service, "reset_memory"):
            result = self.memory_service.reset_memory(scope=scope, create_backup=create_backup)
            if hasattr(self.memory, "load_persisted_facts"):
                self.memory.load_persisted_facts()
            return result
        raise RuntimeError("MemoryService is not active or does not support scoped reset.")

    def close(self) -> None:
        """Clean shutdown of brain resources and memory service."""
        task_manager = getattr(self, "task_manager", None)
        if task_manager is not None and hasattr(task_manager, "shutdown"):
            try:
                task_manager.shutdown(wait=True)
            except Exception as e:
                logger.warning("Error shutting down task manager: %s", e)
        if getattr(self, "memory_service", None) is not None:
            try:
                if hasattr(self.memory_service, "end_session"):
                    try:
                        self.memory_service.end_session(self.session_id)
                    except TypeError:
                        self.memory_service.end_session()
            except Exception as e:
                logger.warning("Error ending memory session: %s", e)
            try:
                self.memory_service.close()
            except Exception as e:
                logger.warning("Error closing memory service: %s", e)


# Convenience function
def process_user_input(
    user_input: str,
    ollama_endpoint: str = "http://localhost:11434",
    ollama_model: str = DEFAULT_BRAIN_MODEL,
    ollama_timeout: float = 30.0,
    task_manager: Optional[TaskManager] = None,
) -> BrainDecision:
    """
    Process user input through the Brain.

    Convenience function for quick integration.

    Args:
        user_input: The user's natural-language request
        ollama_endpoint: Ollama server endpoint
        ollama_model: Ollama model name (qwen2.5:3b)
        ollama_timeout: Timeout in seconds for Ollama requests
        task_manager: Optional TaskManager instance

    Returns:
        BrainDecision with the routing and action decision
    """
    brain = JarvisBrain(
        ollama_endpoint=ollama_endpoint,
        ollama_model=ollama_model,
        ollama_timeout=ollama_timeout,
        task_manager=task_manager,
    )
    return brain.process(user_input)

