"""Research Complexity & Intent Router."""

from typing import Tuple
from jarvis.agents.research.models import (
    ResearchMode,
    ResearchConstraints,
    OutputConstraints,
    classify_complexity,
    is_conversational,
    extract_requested_length,
    extract_requested_characters,
    extract_output_constraints,
    COMPLEXITY_LIMITS,
)


class ResearchRouter:
    """Routes incoming research requests to the optimal research pipeline."""

    @staticmethod
    def route(task: str) -> Tuple[ResearchMode, OutputConstraints, int | None]:
        """
        Analyze task and return (mode, output_constraints, requested_length).
        Deterministic, fast, zero LLM calls needed for routing.
        """
        mode = classify_complexity(task)
        req_len = extract_requested_length(task)
        req_chars = extract_requested_characters(task)

        # Output length overrides (only for explicit word count >= 2000, not character limits)
        if req_len and req_len >= 2000 and mode != ResearchMode.CONVERSATIONAL:
            mode = ResearchMode.DEEP_RESEARCH

        # Extract output formatting constraints from task
        output_constraints, _ = extract_output_constraints(task)
        if req_chars is not None:
            output_constraints.max_characters = req_chars
        limits = COMPLEXITY_LIMITS.get(mode, COMPLEXITY_LIMITS[ResearchMode.NORMAL_RESEARCH])
        output_constraints.max_rounds = limits.get("max_rounds", 2)
        output_constraints.max_model_calls = limits.get("max_model_calls", 5)
        return mode, output_constraints, req_len
