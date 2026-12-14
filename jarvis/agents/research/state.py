"""Request-scoped research state management and isolation."""

from typing import Optional
from jarvis.agents.research.models import (
    ResearchState,
    ResearchMode,
    ResearchConstraints,
    OutputConstraints,
    COMPLEXITY_LIMITS,
)


class StateManager:
    """Manages fresh request-scoped state lifecycle to ensure zero state contamination."""

    @staticmethod
    def create_fresh_state(
        task: str,
        mode: ResearchMode = ResearchMode.NORMAL_RESEARCH,
        constraints: Optional[OutputConstraints] = None,
        requested_output_length: Optional[int] = None,
    ) -> ResearchState:
        """Create an isolated, empty research state for a new task."""
        # Get execution limits from COMPLEXITY_LIMITS based on mode
        limits = COMPLEXITY_LIMITS.get(mode, COMPLEXITY_LIMITS[ResearchMode.NORMAL_RESEARCH])
        effective_constraints = constraints or OutputConstraints()
        return ResearchState(
            task=task,
            mode=mode,
            subject="",
            research_required=(mode != ResearchMode.CONVERSATIONAL),
            requested_output_length=requested_output_length,
            requested_characters=effective_constraints.max_characters,
            constraints=effective_constraints,
            current_round=0,
            max_rounds=limits.get("max_rounds", 3),
            search_queries=[],
            sources={},
            findings=[],
            claims=[],
            verified_claims=[],
            research_gaps=[],
            rounds=[],
            final_report=None,
            metrics={},
        )
