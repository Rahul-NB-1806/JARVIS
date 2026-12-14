"""Brain Router: Backward compatibility alias delegating to DecisionRouter."""

from jarvis.brain.decision_router import DecisionRouter, DecisionRouter as BrainRouter

__all__ = ["BrainRouter", "DecisionRouter"]
