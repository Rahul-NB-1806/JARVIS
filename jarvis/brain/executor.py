"""Brain Executor: Dispatches sub-tasks to specialized agents and collects results."""

from typing import Any, Dict, Optional
from jarvis.common.models import AgentType, AgentStatus
from jarvis.agents.research.agent import ResearchAgent
from jarvis.agents.file.agent import FileAgent
from jarvis.brain.models import PlanStep, TaskRequest


class BrainExecutor:
    """Dispatches tasks to the appropriate specialized agents."""

    def __init__(
        self,
        research_agent: Optional[ResearchAgent] = None,
        file_agent: Optional[FileAgent] = None,
        coding_agent: Optional[Any] = None,
        computer_agent: Optional[Any] = None,
        phone_agent: Optional[Any] = None,
    ):
        self.research_agent = research_agent or ResearchAgent()
        self.file_agent = file_agent or FileAgent()
        self.coding_agent = coding_agent
        self.computer_agent = computer_agent
        self.phone_agent = phone_agent

    def execute_step(self, step: PlanStep, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute a single plan step via the corresponding agent."""
        step.status = AgentStatus.RUNNING
        ctx = context or {}

        if step.agent == AgentType.RESEARCH:
            result = self.research_agent.research(step.instruction)
            step.status = AgentStatus.SUCCESS if result.status != "FAILED" else AgentStatus.FAILED
            step.result = result.report or result.status
            return {
                "status": step.status.value,
                "output": result.report,
                "research_result": result.model_dump(),
            }
        elif step.agent in {AgentType.FILE, AgentType.FILES}:
            task_req = TaskRequest(
                task_id=f"step_{step.step_id}",
                user_input=step.instruction,
                agent=AgentType.FILE,
                action="DELEGATE",
                task_description=step.instruction,
                context=ctx,
            )
            file_result = self.file_agent.handle_task(task_req)
            step.status = AgentStatus.SUCCESS if file_result.success else AgentStatus.FAILED
            step.result = file_result.to_summary_text()
            return {
                "status": step.status.value,
                "output": step.result,
                "file_result": file_result.model_dump(),
            }
        else:
            # Stubs for unimplemented agents
            step.status = AgentStatus.FAILED
            msg = f"{getattr(step.agent, 'value', step.agent).title()} Agent is not implemented yet in this version of Jarvis."
            step.result = msg
            return {"status": "FAILED", "output": msg, "error": "NotImplemented"}
