"""Live TypeSafe Jev routing smoke test; requires JEV_API_KEY."""

import os
import sys
import time

from jarvis.brain.decision_router import DecisionRouter
from jarvis.common.config import get_config


def main() -> int:
    config = get_config()
    api_key = os.environ.get("JEV_API_KEY", "")
    if not api_key:
        print("JEV_API_KEY is missing. Set it to a TypeSafe API key before running this smoke test.")
        return 2
    router = DecisionRouter(
        api_key=api_key,
        model=config.jev_model,
        endpoint=config.jev_endpoint,
        timeout_seconds=config.jev_timeout_seconds,
        minimum_confidence=config.jev_min_confidence,
    )
    started = time.perf_counter()
    decision = router.classify("research the latest AI models")
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"source={decision.source}")
    print(f"intent={getattr(decision.intent, 'value', decision.intent)}")
    print(f"route={getattr(decision.route, 'value', decision.route)}")
    print(f"agent={getattr(decision.agent, 'value', decision.agent)}")
    print(f"confidence={decision.confidence:.3f}")
    print(f"elapsed_ms={elapsed_ms:.1f}")
    return 0 if decision.source.startswith("jev") else 1


if __name__ == "__main__":
    sys.exit(main())
