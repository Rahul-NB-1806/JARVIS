"""Compare configured search providers on the same 20 live queries."""

from __future__ import annotations

import logging
import os
import statistics
import time
from pathlib import Path
from urllib.parse import urlparse

from jarvis.agents.research.search.providers import BraveSearchTool, ExaSearchTool, SearXNGSearchTool
from jarvis.agents.research.search.tavily import TavilySearchTool
from jarvis.common.config import get_config


QUERIES = [
    "NASA Artemis program latest mission schedule",
    "India artificial intelligence policy latest updates",
    "Python programming language latest stable release",
    "World Health Organization dengue symptoms prevention",
    "International Energy Agency renewable electricity report",
    "NASA James Webb telescope exoplanet discoveries",
    "India income tax filing official deadline guidance",
    "European Union AI Act implementation timeline",
    "NIST post quantum cryptography standards finalized",
    "electric vehicle battery recycling recent research",
    "sleep duration memory consolidation peer reviewed research",
    "global ocean surface temperature climate data",
    "OpenAI API developer documentation structured outputs",
    "World Bank India GDP growth latest forecast",
    "FDA official food safety recall latest notices",
    "Google Chrome stable release notes latest",
    "sodium ion battery commercial deployment recent developments",
    "microplastics drinking water scientific review findings",
    "Indian Space Research Organisation upcoming mission updates",
    "cybersecurity phishing prevention CISA guidance",
]


def p95(values: list[float]) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    position = (len(values) - 1) * 0.95
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def relevance(query: str, title: str, content: str) -> float:
    stop = {"latest", "official", "recent", "about", "with", "from", "find", "research", "report"}
    terms = {t.strip(".,?!:").lower() for t in query.split()} - stop
    if not terms:
        return 0.0
    text = f"{title} {content}".lower()
    return len([term for term in terms if term in text]) / len(terms)


def configured() -> dict:
    get_config()  # Loads the project's .env while keeping credential values private.
    result = {}
    if os.getenv("TAVILY_API_KEY") or any(os.getenv(f"TAVILY_API_KEY_{i}") for i in range(1, 10)):
        result["Tavily"] = TavilySearchTool(timeout=10)
    if os.getenv("BRAVE_SEARCH_API_KEY"):
        result["Brave"] = BraveSearchTool(timeout=10)
    if os.getenv("EXA_API_KEY"):
        result["Exa"] = ExaSearchTool(timeout=10)
    if os.getenv("SEARXNG_BASE_URL"):
        result["SearXNG"] = SearXNGSearchTool(timeout=10)
    return result


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    providers = configured()
    rows = []
    for name, provider in providers.items():
        latencies: list[float] = []
        successes = 0
        result_count = 0
        relevance_scores: list[float] = []
        domains: set[str] = set()
        failures: dict[str, int] = {}
        for i, query in enumerate(QUERIES, 1):
            started = time.perf_counter()
            try:
                response = provider.search(query, max_results=5)
                elapsed = time.perf_counter() - started
                latencies.append(elapsed)
                successes += 1
                result_count += len(response.results)
                for item in response.results:
                    relevance_scores.append(relevance(query, item.title, item.content))
                    host = urlparse(item.url).hostname
                    if host:
                        domains.add(host.lower().removeprefix("www."))
            except Exception as exc:
                latencies.append(time.perf_counter() - started)
                kind = type(exc).__name__
                failures[kind] = failures.get(kind, 0) + 1
            print(f"{name} {i:02d}/{len(QUERIES)}", flush=True)
        rows.append({
            "name": name, "attempts": len(QUERIES), "successes": successes,
            "success_rate": successes / len(QUERIES),
            "mean_s": statistics.mean(latencies) if latencies else 0.0,
            "median_s": statistics.median(latencies) if latencies else 0.0,
            "p95_s": p95(latencies), "results": result_count,
            "avg_query_term_overlap": statistics.mean(relevance_scores) if relevance_scores else 0.0,
            "unique_domains": len(domains), "failures": failures,
        })

    configured_names = {row["name"] for row in rows}
    for name in ("Tavily", "Brave", "Exa", "SearXNG"):
        if name not in configured_names:
            rows.append({"name": name, "attempts": 0, "successes": 0, "success_rate": 0.0,
                         "mean_s": 0.0, "median_s": 0.0, "p95_s": 0.0, "results": 0,
                         "avg_query_term_overlap": 0.0, "unique_domains": 0,
                         "failures": {"status": "Not configured; not called"}})

    report = Path("reports/JARVIS_PHASE2_SEARCH_BENCHMARK_2026-12-14.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# JARVIS Live Search Provider Benchmark — 2026-12-14", "",
        "Each configured provider received the same 20 queries, sequentially, with a 10 second request timeout and up to five results per request. Credentials and endpoint values are not recorded. Unconfigured providers were not called.", "",
        "| Provider | Success | Avg (s) | Median (s) | P95 (s) | Results | Avg query-term overlap | Unique domains | Failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(f"| {row['name']} | {row['successes']}/{row['attempts']} ({row['success_rate']*100:.0f}%) | {row['mean_s']:.2f} | {row['median_s']:.2f} | {row['p95_s']:.2f} | {row['results']} | {row['avg_query_term_overlap']:.2f} | {row['unique_domains']} | {row['failures']} |")
    fastest = [row for row in rows if row["attempts"] == 20 and row["successes"] == 20]
    recommendation = (f"Fastest in this sample: **{min(fastest, key=lambda row: row['mean_s'])['name']}** by mean latency." if fastest
                      else "No provider achieved 20/20 successes; there is not enough evidence to recommend a fastest provider.")
    lines += ["", "## Interpretation", "", recommendation, "", "Query-term overlap is a simple lexical relevance proxy; it does not establish source credibility or answer factuality. Domain count measures diversity, not quality. Twenty calls per provider are exploratory and affected by network conditions, provider rate limits, personalization, and query ordering. The fastest metric is not by itself a recommendation to switch providers; consider relevance, source quality, cost, and reliability too.", ""]
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT={report}", flush=True)


if __name__ == "__main__":
    main()
