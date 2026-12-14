"""Utility functions for URL normalization, deduplication, and text processing."""

import re
from urllib.parse import urlparse


def normalize_url(url: str) -> str:
    """Normalize URL for deduplication."""
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
        scheme = parsed.scheme.lower() or "https"
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = parsed.path.rstrip("/")
        # Filter tracking query parameters
        query_params = []
        if parsed.query:
            for q in parsed.query.split("&"):
                if not q.lower().startswith(("utm_", "fbclid=", "gclid=", "ref=", "source=")):
                    query_params.append(q)
        query = "&".join(query_params)
        normalized = f"{scheme}://{netloc}{path}"
        if query:
            normalized += f"?{query}"
        return normalized
    except Exception:
        return url.strip().lower().rstrip("/")


def normalize_title(title: str) -> str:
    """Normalize title for near-duplicate detection."""
    if not title:
        return ""
    t = title.lower().strip()
    # Remove common site suffix markers: " - Wikipedia", " | Reuters", " - BBC"
    t = re.sub(r"\s*[-|–—:]\s*[A-Za-z0-9\.\s]+$", "", t)
    # Remove non-alphanumeric chars
    t = re.sub(r"[^a-z0-9\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_requested_length(task: str) -> int | None:
    """Extract explicit requested word count from task prompt."""
    if not task:
        return None
    patterns = [
        r"(\d[\d,]*)\s*[- ]*(?:word|words|w)\b",
        r"in\s+(\d[\d,]*)\s+words\b",
        r"length\s*(?:of|:)?\s*(\d[\d,]*)\s*words?\b",
    ]
    for pattern in patterns:
        m = re.search(pattern, task, re.IGNORECASE)
        if m:
            raw = m.group(1).replace(",", "")
            try:
                val = int(raw)
                if 20 <= val <= 100000:
                    return val
            except ValueError:
                pass
    return None
