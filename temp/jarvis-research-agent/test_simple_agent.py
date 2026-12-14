print("STEP 1: test started", flush=True)

from research_models import ResearchConfig
print("STEP 2: imports completed", flush=True)

from research_agent_v2 import AutonomousResearchAgent
print("STEP 3: creating research agent", flush=True)

# Use config with limited rounds
config = ResearchConfig(
    max_research_rounds=1,
    max_model_calls=5,
)
print("STEP 4: config created", flush=True)

agent = AutonomousResearchAgent(config=config, event_emitter=None)
print("STEP 5: research agent created", flush=True)

task = "What is AWS?"
print(f"STEP 6: testing task: {task}", flush=True)
import time
start = time.time()
print("STEP 7: starting research task", flush=True)
result = agent.run(task)
print("STEP 8: research task returned", flush=True)
elapsed = time.time() - start
print(f"STEP 9: Done in {elapsed:.2f}s", flush=True)
print(f"Status: {result.status}", flush=True)
print(f"Task Type: {result.metrics['task_type']}", flush=True)
print(f"Rounds: {result.metrics['research_rounds']}", flush=True)
print(f"Sources: {result.metrics['sources_collected']}", flush=True)
print(f"Model Calls: {result.metrics['model_calls_count']}", flush=True)
print("=" * 60, flush=True)
print("FULL REPORT", flush=True)
print("=" * 60, flush=True)
print(result.report, flush=True)
print("=" * 60, flush=True)
print(f"REPORT LENGTH: {len(result.report)}", flush=True)
print("=" * 60, flush=True)
print("REPORT END (last 500 chars):", flush=True)
print("-" * 60, flush=True)
print(result.report[-500:] if len(result.report) > 500 else result.report, flush=True)
print("=" * 60, flush=True)
print("STEP 10: test completed", flush=True)