"""Check whether targeted current-date queries find primary NASA sources."""

from pathlib import Path

from jarvis.agents.research.search.tavily import TavilySearchTool
from jarvis.common.config import get_config


QUERIES = [
    "NASA Artemis II latest news December 2026 official NASA mission updates",
    "NASA Artemis II post mission current status heat shield analysis NASA 2026",
    "NASA Artemis II mission completed splashdown April 10 2026 official NASA",
]


def main() -> None:
    config = get_config()
    search = TavilySearchTool(timeout=12)
    lines = [
        "# Targeted Live Source Probe — 2026-12-14", "",
        "Three live Tavily advanced queries checked whether explicit date and post-mission wording retrieve primary NASA sources. This is a small diagnostic probe, not a provider-quality benchmark.", "",
    ]
    for index, query in enumerate(QUERIES, 1):
        lines += [f"## Query {index}", "", f"`{query}`", ""]
        try:
            response = search.search(query, search_depth="advanced", max_results=5)
            lines.append(f"Returned {len(response.results)} results in {response.response_time:.2f}s.")
            for item in response.results:
                lines.append(f"- {item.title} — {item.url}")
                if item.content:
                    lines.append(f"  - {item.content[:600].replace(chr(10), ' ')}")
        except Exception as exc:
            lines.append(f"Failed: {type(exc).__name__} (details omitted)")
        lines.append("")
    report = Path("reports/JARVIS_PHASE2_SOURCE_PROBE_2026-12-14.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT={report}")


if __name__ == "__main__":
    main()
