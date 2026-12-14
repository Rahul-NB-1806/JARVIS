import os
os.environ['OLLAMA_KEEP_ALIVE'] = '10m'
from jarvis.agents.research.llm.ollama import OllamaResearchLLM
from jarvis.agents.research.models import ResearchPlanModel

llm = OllamaResearchLLM()
prompt = """Analyze this research task and create a ResearchPlan.

TASK: "What is AWS?"
CLEANED TASK: "What is AWS?"

DETECTED OUTPUT CONSTRAINTS (from deterministic extraction):

Return a ResearchPlan with your analysis.

IMPORTANT: Use EXACT enum values:
- task_type: FACTUAL, DEFINITION, TECHNICAL_EXPLANATION, COMPARISON, CURRENT_RESEARCH, PERSONAL_PREDICTION, OPINION_ADVICE, CREATIVE, SUMMARIZATION, INVALID_OR_UNCLEAR
- expected_depth: SHALLOW, MODERATE, DEEP
- research_required: true/false
- estimated_rounds: integer

Return JSON only."""

import time
start = time.time()
response = llm.generate_structured(prompt, ResearchPlanModel, temperature=0.1)
elapsed = time.time() - start
print(f"Time: {elapsed:.2f}s, Parsed: {response.parsed is not None}")
if response.parsed:
    print(f"Task Type: {response.parsed.task_type}")
    print(f"Research Required: {response.parsed.research_required}")