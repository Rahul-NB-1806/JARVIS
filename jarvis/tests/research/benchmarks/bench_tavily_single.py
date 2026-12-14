import os
os.environ['OLLAMA_KEEP_ALIVE'] = '10m'
from jarvis.agents.research.search.tavily import TavilySearchTool

search_tool = TavilySearchTool()

print(f"Loaded {len(search_tool.api_keys)} API keys")

query = "What is AWS?"
print(f"Searching: {query}")
import time
start = time.time()
try:
    response = search_tool.search(query)
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.2f}s, Results: {len(response.results)}")
    for r in response.results[:3]:
        print(f"    - {r.title[:80]} ({r.url[:60]})")
except Exception as e:
    print(f"  Error: {e}")
print(f"Final key index: {search_tool.current_key_index}")