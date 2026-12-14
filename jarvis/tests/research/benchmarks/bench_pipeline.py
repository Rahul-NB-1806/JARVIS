import os
os.environ['OLLAMA_KEEP_ALIVE'] = '10m'

from jarvis.agents.research.models import ResearchConfig, ResearchState, ResearchPlanModel
from jarvis.agents.research.llm.ollama import OllamaResearchLLM
from jarvis.agents.research.planner import ResearchPlanner
from jarvis.agents.research.executor import ResearchExecutor
from jarvis.agents.research.evaluator import ResearchEvaluator
from jarvis.agents.research.synthesizer import ReportSynthesizer
from jarvis.agents.research.search.tavily import TavilySearchTool

config = ResearchConfig(
    max_research_rounds=1,
    max_model_calls=5,
)

llm = OllamaResearchLLM(
    model=config.ollama_model,
    host=config.ollama_host,
)
search_tool = TavilySearchTool(api_key=config.tavily_api_key)
planner = ResearchPlanner(llm)
executor = ResearchExecutor(llm, search_tool)
evaluator = ResearchEvaluator(llm)
synthesizer = ReportSynthesizer(llm)

executor.evaluator = evaluator

task = "What is AWS?"

print("Creating plan...")
plan = planner.create_plan(task)
print(f"Plan: {plan.task_type}, research_required: {plan.research_required}")
print(f"Questions: {plan.research_questions}")

state = ResearchState(task=task)
state.plan = plan
state.requires_search = True
state.core_subject = plan.subject

print("Running executor...")
import time
start = time.time()
state = executor.execute_research(state, max_rounds=1)
print(f"Executor done in {time.time() - start:.2f}s")
print(f"Status: {state.status}")
print(f"Sources: {len(state.sources)}")
print(f"Findings: {len(state.findings)}")
print(f"Model calls: {state.model_calls}")

print("Running evaluator...")
start = time.time()
evaluation = evaluator.evaluate(state, plan)
print(f"Evaluator done in {time.time() - start:.2f}s")
print(f"Evaluation: {evaluation.status}")

print("Running synthesizer...")
start = time.time()
report = synthesizer.synthesize(state, plan)
print(f"Synthesizer done in {time.time() - start:.2f}s")
print(f"Report length: {len(report)}")
print(f"Report preview: {report[:200]}...")
print(f"Report end: {report[-200:]}")