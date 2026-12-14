print("=== TEST 1: What is AWS? ===", flush=True)

from jarvis.agents.research.models import ResearchConfig
from jarvis.agents.research.agent import ResearchAgent

config = ResearchConfig(
    max_research_rounds=1,
    max_model_calls=5,
)

agent = ResearchAgent(config=config, event_emitter=None)

task = "What is AWS?"
print(f"Testing: {task}", flush=True)
import time
start = time.time()
result = agent.run(task)
elapsed = time.time() - start
print(f"Done in {elapsed:.2f}s", flush=True)
print(f"Status: {result.status}", flush=True)
print(f"Task Type: {result.metrics['task_type']}", flush=True)
print(f"Rounds: {result.metrics['research_rounds']}", flush=True)
print(f"Sources: {result.metrics['sources_collected']}", flush=True)
print(f"Model Calls: {result.metrics['model_calls_count']}", flush=True)
print(f"Report: {result.report[:300]}", flush=True)

print("\n=== TEST 2: What is the difference between RAG and AI agents? ===", flush=True)
task = "What is the difference between RAG and AI agents?"
print(f"Testing: {task}", flush=True)
start = time.time()
result = agent.run(task)
elapsed = time.time() - start
print(f"Done in {elapsed:.2f}s", flush=True)
print(f"Status: {result.status}", flush=True)
print(f"Task Type: {result.metrics['task_type']}", flush=True)
print(f"Rounds: {result.metrics['research_rounds']}", flush=True)
print(f"Sources: {result.metrics['sources_collected']}", flush=True)
print(f"Model Calls: {result.metrics['model_calls_count']}", flush=True)
print(f"Report: {result.report[:300]}", flush=True)

print("\n=== TEST 3: How are AI coding agents being used in software development in 2026? ===", flush=True)
task = "How are AI coding agents being used in software development in 2026?"
print(f"Testing: {task}", flush=True)
start = time.time()
result = agent.run(task)
elapsed = time.time() - start
print(f"Done in {elapsed:.2f}s", flush=True)
print(f"Status: {result.status}", flush=True)
print(f"Task Type: {result.metrics['task_type']}", flush=True)
print(f"Rounds: {result.metrics['research_rounds']}", flush=True)
print(f"Sources: {result.metrics['sources_collected']}", flush=True)
print(f"Model Calls: {result.metrics['model_calls_count']}", flush=True)
print(f"Report: {result.report[:300]}", flush=True)

print("\n=== TEST 4: Explain RAG in 3 simple points. ===", flush=True)
task = "Explain RAG in 3 simple points."
print(f"Testing: {task}", flush=True)
start = time.time()
result = agent.run(task)
elapsed = time.time() - start
print(f"Done in {elapsed:.2f}s", flush=True)
print(f"Status: {result.status}", flush=True)
print(f"Task Type: {result.metrics['task_type']}", flush=True)
print(f"Rounds: {result.metrics['research_rounds']}", flush=True)
print(f"Sources: {result.metrics['sources_collected']}", flush=True)
print(f"Model Calls: {result.metrics['model_calls_count']}", flush=True)
print(f"Report: {result.report[:300]}", flush=True)

print("\n=== TEST 5: In 2027 will I get my first job? ===", flush=True)
task = "In 2027 will I get my first job?"
print(f"Testing: {task}", flush=True)
start = time.time()
result = agent.run(task)
elapsed = time.time() - start
print(f"Done in {elapsed:.2f}s", flush=True)
print(f"Status: {result.status}", flush=True)
print(f"Task Type: {result.metrics['task_type']}", flush=True)
print(f"Rounds: {result.metrics['research_rounds']}", flush=True)
print(f"Sources: {result.metrics['sources_collected']}", flush=True)
print(f"Model Calls: {result.metrics['model_calls_count']}", flush=True)
print(f"Report: {result.report[:300]}", flush=True)

print("\n=== ALL TESTS COMPLETED ===", flush=True)