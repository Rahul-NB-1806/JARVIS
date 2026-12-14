"""Brain Planner: Decomposes complex multi-agent goals into validated execution plans.

Supervises agent delegation by generating structured, DAG-validated plan steps
executed by the Task Manager and evaluated by Qwen 2.5 3B.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from jarvis.brain.models import AgentStatus, AgentType, BrainPlan, PlanStep
from jarvis.common.config import DEFAULT_BRAIN_MODEL

logger = logging.getLogger(__name__)


class BrainPlanner:
    """Creates and validates structured orchestration plans for agent tasks."""

    def __init__(self, llm: Optional[Any] = None) -> None:
        self.llm = llm

    def create_plan(
        self,
        goal: str,
        context: str = "",
        primary_agent: Optional[AgentType] = None,
    ) -> BrainPlan:
        """Create a structured, validated plan for executing a user goal."""
        clean_goal = (goal or "").strip()
        if not clean_goal:
            return BrainPlan(goal="Empty goal", steps=[])

        # 1. Fast deterministic check for multi-agent compound requests
        # Pattern: Research something AND save / write to a file
        compound_research_file = re.search(
            r"(?:research|investigate|find out)\s+(.+?)\s+and\s+(?:save|write|export|put|dump)\s+(?:it\s+)?(?:to|in|into)\s+['\"]?([\w\.\-\\/]+)['\"]?",
            clean_goal,
            re.IGNORECASE,
        )
        if compound_research_file:
            research_topic = compound_research_file.group(1).strip()
            dest_file = compound_research_file.group(2).strip()
            steps = [
                PlanStep(
                    step_id=1,
                    agent=AgentType.RESEARCH,
                    instruction=f"Research {research_topic}",
                    depends_on=[],
                    status=AgentStatus.IDLE,
                ),
                PlanStep(
                    step_id=2,
                    agent=AgentType.FILE,
                    instruction=f"Write research report to {dest_file}",
                    depends_on=[1],
                    status=AgentStatus.IDLE,
                ),
            ]
            plan = BrainPlan(goal=clean_goal, steps=steps)
            is_valid, _ = self.validate_plan(plan)
            if is_valid:
                return plan

        # 2. If LLM is available and task suggests multiple steps, attempt structured LLM decomposition
        if self.llm is not None and self._is_complex_request(clean_goal):
            try:
                llm_plan = self._plan_with_llm(clean_goal, context)
                if llm_plan:
                    is_valid, reason = self.validate_plan(llm_plan)
                    if is_valid:
                        return llm_plan
                    logger.warning("[PLANNER] LLM plan failed validation (%s); falling back to deterministic plan", reason)
            except Exception as exc:
                logger.debug("[PLANNER] LLM planning fallback: %s", exc)

        # 3. Default single-step plan directed to primary agent (or inferred agent)
        agent = primary_agent or self._infer_single_agent(clean_goal)
        steps = [
            PlanStep(
                step_id=1,
                agent=agent,
                instruction=clean_goal,
                depends_on=[],
                status=AgentStatus.IDLE,
            )
        ]
        return BrainPlan(goal=clean_goal, steps=steps)

    def _is_complex_request(self, text: str) -> bool:
        """Check if request contains indicators of multi-step execution."""
        t = text.lower()
        indicators = [" and then ", " after that ", " then save ", " then write ", " and save ", " and create "]
        return any(ind in t for ind in indicators)

    def _infer_single_agent(self, text: str) -> AgentType:
        """Infer target agent for a single-step task."""
        t = text.lower()
        if any(w in t for w in ["research", "search", "investigate", "look up", "find information", "browse"]):
            return AgentType.RESEARCH
        if any(w in t for w in ["file", "directory", "folder", "read ", "write ", "list files", "pdf", "save to"]):
            return AgentType.FILE
        if any(w in t for w in ["code", "script", "program", "python", "debug", "refactor"]):
            return AgentType.CODING
        if any(w in t for w in ["computer", "app", "application", "window", "click"]):
            return AgentType.COMPUTER
        if any(w in t for w in ["phone", "sms", "call", "text message"]):
            return AgentType.PHONE
        return AgentType.RESEARCH

    def _plan_with_llm(self, goal: str, context: str) -> Optional[BrainPlan]:
        """Ask Qwen 2.5 3B to generate a structured execution plan."""
        system_prompt = (
            "You are Jarvis' Task Planner. Decompose the user request into 1 to 3 sequential steps.\n"
            "Available agents:\n"
            "- RESEARCH: Web research using Tavily search and report generation\n"
            "- FILE: Reading, writing, searching, and managing files/directories\n"
            "- CODING: Code development (unimplemented stub)\n"
            "- COMPUTER: Desktop control (unimplemented stub)\n"
            "- PHONE: Telephony (unimplemented stub)\n"
            "Return ONLY valid JSON matching this schema:\n"
            "{\n"
            '  "goal": "...",\n'
            '  "steps": [\n'
            '    {"step_id": 1, "agent": "RESEARCH", "instruction": "...", "depends_on": []},\n'
            '    {"step_id": 2, "agent": "FILE", "instruction": "...", "depends_on": [1]}\n'
            "  ]\n"
            "}"
        )
        prompt = f"Goal: {goal}"
        if context:
            prompt = f"Context: {context[:500]}\n\n{prompt}"

        raw = ""
        if hasattr(self.llm, "generate_text"):
            raw = self.llm.generate_text(prompt=prompt, system_prompt=system_prompt)
        elif callable(self.llm):
            raw = self.llm(prompt=prompt, system_prompt=system_prompt)

        if not raw:
            return None

        # Extract JSON
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start < 0 or end <= start:
            return None
        data = json.loads(raw[start:end])

        # Normalize step agent enums
        steps_raw = data.get("steps", [])
        steps: List[PlanStep] = []
        for s in steps_raw:
            agent_str = str(s.get("agent", "RESEARCH")).upper()
            if agent_str == "FILES":
                agent_str = "FILE"
            try:
                agent_enum = AgentType(agent_str)
            except ValueError:
                agent_enum = AgentType.RESEARCH

            steps.append(PlanStep(
                step_id=int(s.get("step_id", len(steps) + 1)),
                agent=agent_enum,
                instruction=str(s.get("instruction", "")),
                depends_on=[int(d) for d in s.get("depends_on", [])],
                status=AgentStatus.IDLE,
            ))

        return BrainPlan(goal=str(data.get("goal", goal)), steps=steps)

    def validate_plan(self, plan: BrainPlan) -> Tuple[bool, str]:
        """Validate plan structure, dependencies, and agent feasibility."""
        if not plan or not plan.steps:
            return False, "Plan has no steps"

        if len(plan.steps) > 4:
            return False, f"Plan exceeds maximum allowed steps (got {len(plan.steps)}, max 4)"

        seen_ids = set()
        for idx, step in enumerate(plan.steps, start=1):
            if step.step_id <= 0:
                return False, f"Step ID must be positive integer, got {step.step_id}"
            if step.step_id in seen_ids:
                return False, f"Duplicate step ID {step.step_id}"
            seen_ids.add(step.step_id)

            if not (step.instruction or "").strip():
                return False, f"Step {step.step_id} has empty instruction"

            # Check dependencies: depends_on must refer only to prior step IDs (DAG property)
            for dep in step.depends_on:
                if dep not in seen_ids or dep == step.step_id:
                    return False, f"Step {step.step_id} depends on non-prior step ID {dep}"

        return True, "Plan is valid"
