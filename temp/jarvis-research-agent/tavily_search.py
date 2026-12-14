"""
Tavily Search Tool Abstraction.

Clean interface for web searching via Tavily API.
This allows replacing Tavily later without redesigning the Research Agent.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class TavilySearchResult:
    """Single search result from Tavily."""
    title: str
    url: str
    content: str
    score: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TavilySearchResponse:
    """Complete search response from Tavily."""
    query: str
    results: List[TavilySearchResult]
    answer: Optional[str] = None
    images: List[str] = field(default_factory=list)
    follow_up_questions: List[str] = field(default_factory=list)
    response_time: float = 0.0
    raw_response: Dict[str, Any] = field(default_factory=dict)


class TavilySearchError(Exception):
    """Raised when Tavily search fails."""
    pass


class TavilyTimeoutError(TavilySearchError):
    """Raised when Tavily request times out."""
    pass


class SearchTool:
    """Abstract base class for search tools."""
    
    def search(self, query: str, **kwargs) -> TavilySearchResponse:
        raise NotImplementedError
    
    def search_multiple(self, queries: List[str], **kwargs) -> List[TavilySearchResponse]:
        raise NotImplementedError


class TavilySearchTool(SearchTool):
    """Tavily implementation of the SearchTool interface with API key fallback."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        max_results: int = 10,
        search_depth: str = "advanced",
        include_answer: bool = True,
        include_images: bool = False,
        include_follow_up: bool = True,
        timeout: int = 30,
    ):
        # Load all available API keys from environment
        self.api_keys = self._load_api_keys(api_key)
        if not self.api_keys:
            raise ValueError(
                "No TAVILY_API_KEY found. Set TAVILY_API_KEY or TAVILY_API_KEY_2 in .env or pass to constructor."
            )
        self.current_key_index = 0
        self.max_results = max_results
        self.search_depth = search_depth  # "basic" or "advanced"
        self.include_answer = include_answer
        self.include_images = include_images
        self.include_follow_up = include_follow_up
        self.timeout = timeout
        self._client = None

    def _load_api_keys(self, explicit_key: Optional[str]) -> List[str]:
        """Load API keys from environment, supporting multiple fallback keys."""
        keys = []
        
        # 1. Explicit key passed to constructor (highest priority)
        if explicit_key:
            keys.append(explicit_key)
        
        # 2. Primary key from env
        primary = os.getenv("TAVILY_API_KEY")
        if primary:
            keys.append(primary)
        
        # 3. Fallback keys from env (TAVILY_API_KEY_2, TAVILY_API_KEY_3, etc.)
        i = 2
        while True:
            fallback_key = os.getenv(f"TAVILY_API_KEY_{i}")
            if fallback_key:
                keys.append(fallback_key)
                i += 1
            else:
                break
        
        # Deduplicate while preserving order
        seen = set()
        unique_keys = []
        for k in keys:
            if k not in seen:
                seen.add(k)
                unique_keys.append(k)
        
        return unique_keys

    def _get_client(self):
        """Lazy initialize Tavily client with current API key."""
        if self._client is None:
            from tavily import TavilyClient
            self._client = TavilyClient(api_key=self.api_keys[self.current_key_index])
        return self._client

    def _rotate_key(self) -> bool:
        """Rotate to next API key. Returns True if rotated, False if no more keys."""
        if self.current_key_index + 1 < len(self.api_keys):
            self.current_key_index += 1
            self._client = None  # Force re-initialization with new key
            print(f"[TavilySearchTool] Rotated to API key index {self.current_key_index}")
            return True
        return False

    def _is_quota_error(self, error: Exception) -> bool:
        """Check if error indicates quota/limit exceeded."""
        error_str = str(error).lower()
        quota_indicators = [
            "usage limit", "quota", "limit exceeded", "rate limit",
            "exceeds your plan", "upgrade your plan", "429", "too many requests"
        ]
        return any(indicator in error_str for indicator in quota_indicators)

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        search_depth: Optional[str] = None,
        include_answer: Optional[bool] = None,
        include_images: Optional[bool] = None,
        include_follow_up: Optional[bool] = None,
    ) -> TavilySearchResponse:
        """
        Execute a single search query via Tavily with automatic key fallback.
        """
        params = {
            "query": query,
            "max_results": max_results or self.max_results,
            "search_depth": search_depth or self.search_depth,
            "include_answer": include_answer if include_answer is not None else self.include_answer,
            "include_images": include_images if include_images is not None else self.include_images,
            "include_follow_up_questions": include_follow_up if include_follow_up is not None else self.include_follow_up,
        }
        
        last_error = None
        for attempt in range(len(self.api_keys)):
            client = self._get_client()
            
            start = time.time()
            try:
                raw = client.search(**params)
                response_time = time.time() - start
                
                results = []
                for r in raw.get("results", []):
                    results.append(TavilySearchResult(
                        title=r.get("title", ""),
                        url=r.get("url", ""),
                        content=r.get("content", ""),
                        score=r.get("score", 0.0),
                        raw=r,
                    ))
                
                return TavilySearchResponse(
                    query=query,
                    results=results,
                    answer=raw.get("answer"),
                    images=raw.get("images", []),
                    follow_up_questions=raw.get("follow_up_questions", []),
                    response_time=response_time,
                    raw_response=raw,
                )
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                if "timeout" in error_str or "timed out" in error_str:
                    raise TavilyTimeoutError(f"Tavily search timed out: {e}")
                
                # Check if it's a quota/limit error - rotate key and retry
                if self._is_quota_error(e):
                    print(f"[TavilySearchTool] Quota error on key {self.current_key_index}: {e}")
                    if self._rotate_key():
                        continue  # Retry with next key
                    else:
                        break  # No more keys to try
                else:
                    # Non-quota error, don't retry with other keys
                    raise TavilySearchError(f"Tavily search failed: {e}")
        
        # All keys exhausted
        raise TavilySearchError(f"Tavily search failed after trying all {len(self.api_keys)} API keys. Last error: {last_error}")

    def search_multiple(
        self,
        queries: List[str],
        max_results: Optional[int] = None,
        search_depth: Optional[str] = None,
    ) -> List[TavilySearchResponse]:
        """
        Execute multiple search queries sequentially.
        
        Returns list of TavilySearchResponse in same order as queries.
        """
        responses = []
        for query in queries:
            try:
                response = self.search(
                    query=query,
                    max_results=max_results,
                    search_depth=search_depth,
                )
                responses.append(response)
            except TavilySearchError as e:
                # Add empty response with error info
                responses.append(TavilySearchResponse(
                    query=query,
                    results=[],
                    response_time=0.0,
                    raw_response={"error": str(e)},
                ))
        return responses


def create_tavily_tool(
    api_key: Optional[str] = None,
    max_results: int = 10,
    search_depth: str = "advanced",
) -> TavilySearchTool:
    """Factory function to create TavilySearchTool with defaults."""
    return TavilySearchTool(
        api_key=api_key,
        max_results=max_results,
        search_depth=search_depth,
    )