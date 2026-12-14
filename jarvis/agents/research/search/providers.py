"""Provider-independent web search adapters and configurable failover."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from jarvis.common.exceptions import TavilySearchError
from .tavily import TavilySearchResponse, TavilySearchResult, TavilySearchTool


class SearchProvider(Protocol):
    """Common search contract consumed by ResearchAgent."""

    def search(self, query: str, **kwargs: Any) -> TavilySearchResponse: ...


class BraveSearchTool:
    """Brave Web Search API adapter, normalized to Jarvis search models."""

    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: Optional[str] = None, timeout: Optional[float] = None):
        self.api_key = api_key or os.getenv("BRAVE_SEARCH_API_KEY", "")
        self.timeout = float(timeout or os.getenv("SEARCH_TIMEOUT_SECONDS", "15"))
        self.call_count = 0
        self.call_durations = []

    def search(
        self,
        query: str,
        search_depth: str = "basic",
        max_results: int = 5,
        include_answer: bool = False,
        include_raw_content: bool = False,
        include_images: bool = False,
    ) -> TavilySearchResponse:
        if not self.api_key:
            raise TavilySearchError("Brave Search API key is not configured.")
        params = urlencode({"q": query, "count": max(1, min(max_results, 20))})
        request = Request(
            f"{self.endpoint}?{params}",
            headers={"Accept": "application/json", "X-Subscription-Token": self.api_key},
        )
        started = time.perf_counter()
        self.call_count += 1
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            results = [
                TavilySearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("description", ""),
                    score=1.0,
                )
                for item in payload.get("web", {}).get("results", [])
                if item.get("url")
            ]
            return TavilySearchResponse(
                query=query, results=results, response_time=time.perf_counter() - started
            )
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            raise TavilySearchError(f"Brave search failed: {exc}", original_exception=exc) from exc
        finally:
            self.call_durations.append(time.perf_counter() - started)

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "total_calls": self.call_count,
            "total_search_time_sec": sum(self.call_durations),
        }


class ExaSearchTool:
    """Exa search API adapter normalized to Jarvis search models."""

    endpoint = "https://api.exa.ai/search"

    def __init__(self, api_key: Optional[str] = None, timeout: Optional[float] = None):
        self.api_key = api_key or os.getenv("EXA_API_KEY", "")
        self.timeout = float(timeout or os.getenv("SEARCH_TIMEOUT_SECONDS", "15"))
        self.call_count = 0
        self.call_durations = []

    def search(self, query: str, max_results: int = 5, **_kwargs: Any) -> TavilySearchResponse:
        if not self.api_key:
            raise TavilySearchError("Exa API key is not configured.")
        body = json.dumps({
            "query": query, "type": "auto", "numResults": max(1, min(max_results, 100)),
            "contents": {"highlights": True},
        }).encode("utf-8")
        request = Request(
            self.endpoint, data=body,
            headers={"Accept": "application/json", "Content-Type": "application/json", "x-api-key": self.api_key},
            method="POST",
        )
        started = time.perf_counter()
        self.call_count += 1
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            results = []
            for item in payload.get("results", []):
                highlights = item.get("highlights") or []
                content = item.get("text") or " ".join(highlights)
                if item.get("url"):
                    results.append(TavilySearchResult(
                        title=item.get("title", ""), url=item["url"], content=content,
                        raw_content=item.get("text"), score=float(item.get("score", 1.0)),
                    ))
            return TavilySearchResponse(query=query, results=results, response_time=time.perf_counter() - started)
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            raise TavilySearchError(f"Exa search failed: {exc}", original_exception=exc) from exc
        finally:
            self.call_durations.append(time.perf_counter() - started)

    def get_metrics(self) -> Dict[str, Any]:
        return {"total_calls": self.call_count, "total_search_time_sec": sum(self.call_durations)}


class SearXNGSearchTool:
    """SearXNG JSON API adapter; requires an instance with JSON output enabled."""

    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None):
        self.base_url = (base_url or os.getenv("SEARXNG_BASE_URL", "")).rstrip("/")
        self.timeout = float(timeout or os.getenv("SEARCH_TIMEOUT_SECONDS", "15"))
        self.call_count = 0
        self.call_durations = []

    def search(self, query: str, max_results: int = 5, **_kwargs: Any) -> TavilySearchResponse:
        if not self.base_url:
            raise TavilySearchError("SearXNG base URL is not configured.")
        endpoint = self.base_url if self.base_url.endswith("/search") else self.base_url + "/search"
        request = Request(
            f"{endpoint}?{urlencode({'q': query, 'format': 'json'})}",
            headers={"Accept": "application/json"},
        )
        started = time.perf_counter()
        self.call_count += 1
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            results = [
                TavilySearchResult(
                    title=item.get("title", ""), url=item["url"], content=item.get("content", ""),
                    score=float(item.get("score", 1.0)),
                )
                for item in payload.get("results", [])[:max_results]
                if item.get("url")
            ]
            return TavilySearchResponse(query=query, results=results, response_time=time.perf_counter() - started)
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            raise TavilySearchError(f"SearXNG search failed: {exc}", original_exception=exc) from exc
        finally:
            self.call_durations.append(time.perf_counter() - started)

    def get_metrics(self) -> Dict[str, Any]:
        return {"total_calls": self.call_count, "total_search_time_sec": sum(self.call_durations)}


class ConfiguredSearchTool:
    """Use one configured provider and optionally fail over after bounded retries."""

    def __init__(
        self,
        primary: Optional[SearchProvider] = None,
        fallback: Optional[SearchProvider] = None,
        retries: Optional[int] = None,
        retry_backoff_seconds: Optional[float] = None,
    ):
        self.primary = primary or self._provider(os.getenv("SEARCH_PROVIDER", "tavily"))
        fallback_name = os.getenv("SEARCH_FALLBACK_PROVIDER", "").strip().lower()
        self.fallback = fallback or (self._provider(fallback_name) if fallback_name else None)
        self.retries = max(0, int(os.getenv("SEARCH_MAX_RETRIES", "1") if retries is None else retries))
        self.retry_backoff_seconds = max(
            0.0,
            float(os.getenv("SEARCH_RETRY_BACKOFF_SECONDS", "0.25")
                  if retry_backoff_seconds is None else retry_backoff_seconds),
        )
        self.provider_attempts = 0
        self.cache_ttl_seconds = max(0.0, float(os.getenv("SEARCH_CACHE_TTL_SECONDS", "120")))
        self.cache_max_entries = 128
        self._cache: Dict[tuple, tuple[float, TavilySearchResponse]] = {}
        self.cache_hits = 0

    @staticmethod
    def _provider(name: str) -> SearchProvider:
        normalized = name.strip().lower()
        if normalized == "tavily":
            return TavilySearchTool()
        if normalized == "brave":
            return BraveSearchTool()
        if normalized == "exa":
            return ExaSearchTool()
        if normalized in {"searxng", "searx"}:
            return SearXNGSearchTool()
        raise ValueError(f"Unsupported search provider {name!r}; use tavily, brave, exa, or searxng.")

    @staticmethod
    def _transient(exc: Exception) -> bool:
        detail = str(exc).lower()
        original = getattr(exc, "original_exception", None)
        if original:
            detail += " " + str(original).lower()
        return any(term in detail for term in (
            "timeout", "timed out", "connection", "temporarily", "429", "500", "502", "503", "504",
        ))

    def search(self, query: str, **kwargs: Any) -> TavilySearchResponse:
        cache_key = (
            " ".join(query.casefold().split()),
            tuple(sorted((key, json.dumps(value, sort_keys=True)) for key, value in kwargs.items())),
        )
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached and cached[0] > now:
            self.cache_hits += 1
            return cached[1].model_copy(deep=True)
        if cached:
            self._cache.pop(cache_key, None)

        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                self.provider_attempts += 1
                response = self.primary.search(query, **kwargs)
                if response.results and self.cache_ttl_seconds > 0:
                    if len(self._cache) >= self.cache_max_entries:
                        oldest = min(self._cache, key=lambda key: self._cache[key][0])
                        self._cache.pop(oldest, None)
                    self._cache[cache_key] = (
                        now + self.cache_ttl_seconds, response.model_copy(deep=True)
                    )
                return response
            except Exception as exc:
                last_error = exc
                if attempt >= self.retries or not self._transient(exc):
                    break
                time.sleep(self.retry_backoff_seconds * (2 ** attempt))
        if self.fallback is not None:
            try:
                self.provider_attempts += 1
                response = self.fallback.search(query, **kwargs)
                if response.results and self.cache_ttl_seconds > 0:
                    if len(self._cache) >= self.cache_max_entries:
                        oldest = min(self._cache, key=lambda key: self._cache[key][0])
                        self._cache.pop(oldest, None)
                    self._cache[cache_key] = (
                        time.monotonic() + self.cache_ttl_seconds,
                        response.model_copy(deep=True),
                    )
                return response
            except Exception as fallback_error:
                raise TavilySearchError(
                    f"Primary and fallback search providers failed: {last_error}; {fallback_error}",
                    original_exception=fallback_error,
                ) from fallback_error
        if isinstance(last_error, TavilySearchError):
            raise last_error
        raise TavilySearchError(f"Search provider failed: {last_error}", original_exception=last_error)

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "primary": self.primary.get_metrics() if hasattr(self.primary, "get_metrics") else {},
            "fallback": self.fallback.get_metrics() if self.fallback and hasattr(self.fallback, "get_metrics") else {},
            "retry_limit": self.retries,
            "fallback_configured": self.fallback is not None,
            "provider_attempts": self.provider_attempts,
            "cache_hits": self.cache_hits,
            "cache_entries": len(self._cache),
        }

    @property
    def call_durations(self):
        durations = list(getattr(self.primary, "call_durations", []))
        if self.fallback is not None:
            durations.extend(getattr(self.fallback, "call_durations", []))
        return durations


def create_search_tool() -> ConfiguredSearchTool:
    """Build search providers from SEARCH_PROVIDER and SEARCH_FALLBACK_PROVIDER."""
    return ConfiguredSearchTool()
