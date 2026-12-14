print("STEP 1: test started", flush=True)

from jarvis.agents.research.models import ResearchConfig
print("STEP 2: imports completed", flush=True)

from jarvis.agents.research.agent import ResearchAgent
print("STEP 3: creating research agent", flush=True)

# Use config with limited rounds
config = ResearchConfig(
    max_research_rounds=1,
    max_model_calls=5,
)
print("STEP 4: config created", flush=True)

agent = ResearchAgent(config=config, event_emitter=None)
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

m = result.metrics
print("=" * 60, flush=True)
print("TEST RESULTS", flush=True)
print("=" * 60, flush=True)
print(f"Total execution time: {m['total_execution_time']:.2f}s", flush=True)
print(f"LLM calls: {m['model_calls_count']}", flush=True)
print(f"Tavily calls: {m.get('tavily_calls', 'N/A')}", flush=True)
print(f"Sources: {m['sources_collected']}", flush=True)
print(f"Research rounds: {m['research_rounds']}", flush=True)
print(f"Research complexity: {m.get('research_complexity', 'N/A')}", flush=True)
print(f"Requested output length: {m.get('requested_output_words', 'default')} words", flush=True)
print(f"Actual output length: {m.get('actual_output_words', len(result.report.split()))} words", flush=True)
print(f"Status: {result.status}", flush=True)
print(f"Task Type: {m['task_type']}", flush=True)
print(f"Status reason: {m.get('status_reason', 'N/A')}", flush=True)
print(f"Tavily quota rotations: {m.get('tavily_rotations', 0)}", flush=True)
print(f"Tavily keys in cooldown: {m.get('tavily_keys_in_cooldown', 0)}", flush=True)

print("-" * 60, flush=True)
print("INDIVIDUAL LLM CALL TIMINGS:", flush=True)
for call in m.get('llm_calls_detail', []):
    print(f"  {call['operation']}: {call['latency_sec']}s "
          f"(prompt={call['prompt_chars']} chars, "
          f"response={call['response_chars']} chars, "
          f"parsed={'OK' if call['parse_success'] else 'FAILED'})", flush=True)

if m.get('llm_timings'):
    print("-" * 60, flush=True)
    print("LLM OPERATION TOTALS:", flush=True)
    for op, sec in m['llm_timings'].items():
        print(f"  {op}: {sec}s", flush=True)

print("=" * 60, flush=True)
print("FULL REPORT", flush=True)
print("=" * 60, flush=True)
print(result.report, flush=True)
print("=" * 60, flush=True)
print(f"REPORT LENGTH: {len(result.report)} chars", flush=True)
print("=" * 60, flush=True)
print("STEP 10: test completed", flush=True)