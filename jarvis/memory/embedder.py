"""Ollama Embedding Integration for Jarvis Memory."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import requests

from jarvis.memory.config import EmbedderConfig
from jarvis.common.model_scheduler import ModelPriority, get_model_scheduler

logger = logging.getLogger(__name__)


class EmbedderError(Exception):
    """Raised when an embedding operation fails."""
    pass


class OllamaEmbedder:
    """Computes local vector embeddings via Ollama with circuit breaker and bounded retries."""

    def __init__(self, config: Optional[EmbedderConfig] = None) -> None:
        self.config = config or EmbedderConfig()
        self.model = self.config.model
        self.host = self.config.host.rstrip("/")
        self.dim = self.config.embedding_dim
        self.timeout = self.config.timeout_seconds
        self.cooldown_seconds = getattr(self.config, "cooldown_seconds", 30.0)

        self._query_cache: Dict[str, List[float]] = {}
        self._max_cache_size = 512
        self._lock = threading.Lock()
        self._cooldown_until: float = 0.0
        self._last_logged_failure_time: float = 0.0

    def is_in_cooldown(self) -> bool:
        """Check if embedder is currently in cooldown due to endpoint outage."""
        with self._lock:
            return time.time() < self._cooldown_until

    def reset_cooldown(self) -> None:
        """Reset cooldown state, re-enabling embedding attempts."""
        with self._lock:
            self._cooldown_until = 0.0

    def embed_text(self, text: str) -> Optional[List[float]]:
        """Embed a single text string with circuit breaker, bounded retry, and caching."""
        if not text or not text.strip():
            return None

        # Check cache (case-insensitive normalized)
        cache_key = f"{self.model}:{text.strip().lower()}"
        with self._lock:
            if cache_key in self._query_cache:
                return list(self._query_cache[cache_key])

        # If in cooldown, fast-fail without network call or warning spam
        if self.is_in_cooldown():
            return None

        url = f"{self.host}/api/embeddings"
        payload = {
            "model": self.model,
            "prompt": text,
        }

        # Bounded retry for transient timeouts
        max_attempts = 2
        scheduler = get_model_scheduler()
        for attempt in range(1, max_attempts + 1):
            try:
                with scheduler.acquire(
                    self.model,
                    priority=ModelPriority.BACKGROUND_EMBEDDING,
                    timeout_seconds=self.timeout,
                ):
                    response = requests.post(url, json=payload, timeout=self.timeout)
                if response.status_code != 200:
                    with self._lock:
                        now = time.time()
                        should_log = (now - self._last_logged_failure_time) > self.cooldown_seconds
                        if should_log:
                            self._last_logged_failure_time = now
                    if should_log:
                        logger.warning(
                            "[EMBEDDER] Ollama embedding request failed with status %d: %s",
                            response.status_code,
                            response.text,
                        )
                    return None

                data = response.json()
                embedding = data.get("embedding")
                if embedding and isinstance(embedding, list) and len(embedding) > 0:
                    if len(embedding) != self.dim:
                        self.dim = len(embedding)
                    with self._lock:
                        self._cooldown_until = 0.0  # Reset cooldown on success
                        if len(self._query_cache) >= self._max_cache_size:
                            first_key = next(iter(self._query_cache))
                            del self._query_cache[first_key]
                        self._query_cache[cache_key] = list(embedding)
                    return list(embedding)

                return None

            except requests.exceptions.ConnectionError as e:
                # Connection refused / unreachable: trip cooldown and do not retry
                with self._lock:
                    now = time.time()
                    was_in_cooldown = now < self._cooldown_until
                    self._cooldown_until = now + self.cooldown_seconds
                    should_log = not was_in_cooldown or ((now - self._last_logged_failure_time) > self.cooldown_seconds)
                    if should_log:
                        self._last_logged_failure_time = now
                if should_log:
                    logger.warning(
                        "[EMBEDDER] Ollama connection refused at %s for model '%s': %s. Pausing embedding attempts for %.1fs.",
                        self.host, self.model, e, self.cooldown_seconds,
                    )
                return None

            except requests.exceptions.Timeout as e:
                with self._lock:
                    now = time.time()
                    should_log = (now - self._last_logged_failure_time) > self.cooldown_seconds
                    if should_log:
                        self._last_logged_failure_time = now
                if should_log:
                    logger.warning(
                        "[EMBEDDER] Ollama embedding request timed out after %.1fs for model '%s' at %s (attempt %d/%d).",
                        self.timeout, self.model, self.host, attempt, max_attempts,
                    )
                if attempt == max_attempts:
                    with self._lock:
                        self._cooldown_until = time.time() + min(self.cooldown_seconds, 10.0)
                    return None

            except Exception as e:
                with self._lock:
                    now = time.time()
                    should_log = (now - self._last_logged_failure_time) > self.cooldown_seconds
                    if should_log:
                        self._last_logged_failure_time = now
                if should_log:
                    logger.warning(
                        "[EMBEDDER] Failed to get embedding from Ollama for model '%s' at %s (attempt %d/%d): %s",
                        self.model, self.host, attempt, max_attempts, e,
                    )
                if attempt == max_attempts:
                    return None

        return None

    def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Embed a batch of text strings."""
        if self.is_in_cooldown():
            return [None] * len(texts)
        results: List[Optional[List[float]]] = []
        for text in texts:
            results.append(self.embed_text(text))
        return results

    def is_available(self) -> bool:
        """Check whether the Ollama server and configured model are available."""
        health = self.check_health()
        return bool(health.get("available") and health.get("model_found"))

    def check_health(self, timeout: float = 2.0) -> Dict[str, Any]:
        """Verify availability of Ollama endpoint and configured embedding model with diagnostics."""
        try:
            url = f"{self.host}/api/tags"
            resp = requests.get(url, timeout=timeout)
            if resp.status_code != 200:
                return {
                    "available": False,
                    "model": self.model,
                    "model_found": False,
                    "endpoint": self.host,
                    "error": f"Ollama HTTP {resp.status_code}",
                    "timeout_seconds": timeout,
                }
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            found = any(
                self.model == m
                or (self.model.endswith(":latest") and m == self.model[:-7])
                or (not self.model.endswith(":latest") and m == f"{self.model}:latest")
                or self.model in m
                for m in models
            )
            if found:
                self.reset_cooldown()
            return {
                "available": True,
                "model": self.model,
                "model_found": found,
                "endpoint": self.host,
                "available_models": models,
                "timeout_seconds": timeout,
            }
        except requests.exceptions.ConnectionError as e:
            with self._lock:
                self._cooldown_until = time.time() + self.cooldown_seconds
            return {
                "available": False,
                "model": self.model,
                "model_found": False,
                "endpoint": self.host,
                "error": f"Connection refused: {e}",
                "timeout_seconds": timeout,
            }
        except Exception as e:
            return {
                "available": False,
                "model": self.model,
                "model_found": False,
                "endpoint": self.host,
                "error": str(e),
                "timeout_seconds": timeout,
            }
