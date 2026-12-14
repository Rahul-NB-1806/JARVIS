"""Tavily Search Tool with multi-key rotation and active cooldown tracking."""

import os
import time
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from jarvis.common.exceptions import TavilySearchError

logger = logging.getLogger(__name__)


class TavilySearchResult(BaseModel):
    title: str
    url: str
    content: str
    raw_content: Optional[str] = None
    score: float = 1.0


class TavilySearchResponse(BaseModel):
    query: str
    results: List[TavilySearchResult] = Field(default_factory=list)
    answer: Optional[str] = None
    response_time: float = 0.0


class TavilySearchTool:
    """Tavily search client with multi-key rotation and quota cooldown."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        quota_cooldown_sec: float = 600.0,
        timeout: Optional[float] = None,
    ):
        self.quota_cooldown_sec = quota_cooldown_sec
        self._api_keys: List[str] = []
        self._key_cooldown_until: Dict[int, float] = {}

        # Collect keys
        if api_key:
            self._api_keys.append(api_key)
        else:
            main_key = os.environ.get("TAVILY_API_KEY", "")
            if main_key:
                self._api_keys.append(main_key)
            for i in range(1, 10):
                k = os.environ.get(f"TAVILY_API_KEY_{i}", "")
                if k and k not in self._api_keys:
                    self._api_keys.append(k)

        self.current_key_index = 0
        self.call_count = 0
        self.provider_attempts = 0
        self.quota_rotations = 0
        self.call_durations: List[float] = []
        self.max_results = 5
        self.search_depth = "basic"
        self.include_answer = False
        self.include_images = False
        self.include_raw_content = False
        self.include_follow_up = False
        self.timeout = float(timeout or os.getenv("SEARCH_TIMEOUT_SECONDS", "15"))

    @property
    def api_keys(self) -> List[str]:
        """Return configured API keys list."""
        return self._api_keys

    @api_keys.setter
    def api_keys(self, value: List[str]) -> None:
        """Set configured API keys list."""
        self._api_keys = list(value)

    @property
    def key_cooldown_until(self) -> Dict[int, float]:
        """Cooldown tracking dictionary."""
        if not hasattr(self, "_key_cooldown_until"):
            self._key_cooldown_until = {}
        return self._key_cooldown_until

    @key_cooldown_until.setter
    def key_cooldown_until(self, val: Dict[int, float]) -> None:
        self._key_cooldown_until = val

    def _is_key_available(self, key_idx: int) -> bool:
        cooldown_until = self.key_cooldown_until.get(key_idx, 0.0)
        return time.time() >= cooldown_until

    def _get_next_available_key_index(self) -> Optional[int]:
        total = len(self._api_keys)
        for offset in range(total):
            idx = (self.current_key_index + offset) % total
            if self._is_key_available(idx):
                return idx
        return None

    def _next_available_key(self, current_idx: int = 0) -> Optional[int]:
        """Return next available key index (alias for backward compatibility)."""
        return self._get_next_available_key_index()

    def _mark_key_in_cooldown(self, key_idx: int, cooldown_sec: Optional[float] = None) -> None:
        sec = self.quota_cooldown_sec if cooldown_sec is None else cooldown_sec
        if sec == float("inf"):
            self._key_cooldown_until[key_idx] = float("inf")
            logger.warning("Tavily credential slot %s disabled for this session after quota exhaustion", key_idx)
        else:
            until = time.time() + sec
            self._key_cooldown_until[key_idx] = until
            logger.info("Tavily credential slot %s is in cooldown for %.0f seconds", key_idx, sec)

    def _mark_key_quota_exhausted(self, key_idx: int) -> None:
        """Mark key quota exhausted and put into cooldown."""
        self._mark_key_in_cooldown(key_idx)

    def rotate_key(self) -> bool:
        """Rotate to next available key."""
        next_idx = self._get_next_available_key_index()
        if next_idx is not None and next_idx != self.current_key_index:
            self.current_key_index = next_idx
            self.quota_rotations += 1
            logger.info("Tavily credential slot rotated")
            return True
        elif len(self._api_keys) > 1:
            self.current_key_index = (self.current_key_index + 1) % len(self._api_keys)
            self.quota_rotations += 1
            logger.info("Tavily credential slot rotated")
            return True
        return False

    def _rotate_key(self) -> bool:
        """Alias for rotate_key."""
        return self.rotate_key()

    def _is_quota_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(phrase in msg for phrase in [
            "usage limit", "rate limit", "quota", "exceed", "429", "unauthorized", "invalid api key"
        ])

    def _get_client(self, api_key: str = ""):
        from tavily import TavilyClient
        key = api_key or (self._api_keys[self.current_key_index] if self._api_keys else "")
        return TavilyClient(api_key=key)

    def search(
        self,
        query: str,
        search_depth: str = "basic",
        max_results: int = 5,
        include_answer: bool = False,
        include_raw_content: bool = False,
        include_images: bool = False,
    ) -> TavilySearchResponse:
        """Execute Tavily search with multi-key fallback."""
        start = time.perf_counter()
        self.call_count = getattr(self, "call_count", 0) + 1
        if not hasattr(self, "call_durations"):
            self.call_durations = []

        if not self._api_keys:
            self.call_durations.append(time.perf_counter() - start)
            raise TavilySearchError("Tavily API key is not configured.")

        attempts = 0
        max_attempts = max(1, len(self._api_keys))

        last_error: Optional[Exception] = None
        while attempts < max_attempts:
            attempts += 1
            self.provider_attempts = getattr(self, "provider_attempts", 0) + 1
            active_idx = self._get_next_available_key_index()
            if active_idx is None:
                self.call_durations.append(time.perf_counter() - start)
                raise TavilySearchError("All Tavily API keys are in cooldown or exhausted.")
            self.current_key_index = active_idx
            api_key = self._api_keys[self.current_key_index]

            try:
                client = self._get_client(api_key=api_key)
                response = client.search(
                    query=query,
                    search_depth=search_depth,
                    max_results=max_results,
                    include_answer=include_answer,
                    include_raw_content=include_raw_content,
                    include_images=include_images,
                    timeout=self.timeout,
                )
                dur = time.perf_counter() - start

                results = []
                for item in response.get("results", []):
                    results.append(TavilySearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        content=item.get("content", ""),
                        raw_content=item.get("raw_content"),
                        score=float(item.get("score", 1.0))
                    ))
                result = TavilySearchResponse(
                    query=query,
                    results=results,
                    answer=response.get("answer"),
                    response_time=dur
                )
                self.call_durations.append(time.perf_counter() - start)
                return result
            except Exception as e:
                last_error = e
                if self._is_quota_error(e):
                    logger.warning("Tavily quota exhausted for credential slot %s", self.current_key_index)
                    self._mark_key_in_cooldown(self.current_key_index)
                    if self.rotate_key():
                        continue
                if attempts >= max_attempts or not self._is_quota_error(e):
                    self.call_durations.append(time.perf_counter() - start)
                    raise TavilySearchError(f"Tavily search failed: {e}", original_exception=e)

        raise TavilySearchError(
            f"Tavily search failed across all available keys: {last_error or 'no available key'}",
            original_exception=last_error,
        )

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "total_calls": self.call_count,
            "provider_attempts": getattr(self, "provider_attempts", self.call_count),
            "quota_rotations": self.quota_rotations,
            "keys_in_cooldown": sum(1 for idx in range(len(self._api_keys)) if not self._is_key_available(idx)),
            "active_key_index": self.current_key_index,
            "total_search_time_sec": sum(self.call_durations),
        }

    def reset_metrics(self) -> None:
        self.call_count = 0
        self.provider_attempts = 0
        self.quota_rotations = 0
        self.call_durations.clear()
