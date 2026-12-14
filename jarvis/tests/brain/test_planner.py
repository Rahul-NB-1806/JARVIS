"""Tests for Brain Planner."""

import unittest
from jarvis.brain.planner import BrainPlanner
from jarvis.common.models import AgentType


class TestBrainPlanner(unittest.TestCase):

    def test_brain_plan_creation(self):
        planner = BrainPlanner()
        plan = planner.create_plan("Research quantum computing architectures")
        self.assertEqual(plan.goal, "Research quantum computing architectures")
        self.assertGreaterEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].agent, AgentType.RESEARCH)


if __name__ == "__main__":
    unittest.main()
