"""Run the existing public ResearchAgent interface independently."""

import sys
from jarvis.agents.research.agent import ResearchAgent


def main() -> int:
    result = ResearchAgent().research("What is recursion in programming?")
    print(f"status={result.status}")
    print(f"sources={len(result.sources)}")
    print(f"report_words={len((result.report or '').split())}")
    print(result.report or "Research Agent returned an empty report.")
    return 0 if result.report and result.status != "FAILED" else 1


if __name__ == "__main__":
    sys.exit(main())
