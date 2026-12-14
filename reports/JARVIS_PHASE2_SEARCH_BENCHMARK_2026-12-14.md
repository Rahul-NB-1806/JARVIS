# JARVIS Live Search Provider Benchmark — 2026-12-14

Each configured provider received the same 20 queries, sequentially, with a 10 second request timeout and up to five results per request. Credentials and endpoint values are not recorded. Unconfigured providers were not called.

| Provider | Success | Avg (s) | Median (s) | P95 (s) | Results | Avg query-term overlap | Unique domains | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Tavily | 20/20 (100%) | 1.65 | 1.52 | 2.42 | 100 | 0.81 | 92 | {} |
| Brave | 0/0 (0%) | 0.00 | 0.00 | 0.00 | 0 | 0.00 | 0 | {'status': 'Not configured; not called'} |
| Exa | 0/0 (0%) | 0.00 | 0.00 | 0.00 | 0 | 0.00 | 0 | {'status': 'Not configured; not called'} |
| SearXNG | 0/0 (0%) | 0.00 | 0.00 | 0.00 | 0 | 0.00 | 0 | {'status': 'Not configured; not called'} |

## Interpretation

Fastest in this sample: **Tavily** by mean latency.

Query-term overlap is a simple lexical relevance proxy; it does not establish source credibility or answer factuality. Domain count measures diversity, not quality. Twenty calls per provider are exploratory and affected by network conditions, provider rate limits, personalization, and query ordering. The fastest metric is not by itself a recommendation to switch providers; consider relevance, source quality, cost, and reliability too.
