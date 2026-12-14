from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel


T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResponse:
    """Standardized LLM response wrapper."""
    content: str
    parsed: Optional[BaseModel] = None
    raw_response: Any = None
    model: str = ""
    usage: Optional[Dict[str, int]] = None
    latency_ms: float = 0.0
    operation: str = ""
    parse_success: bool = False
    prompt_chars: int = 0
    response_chars: int = 0


class QuotaExhaustedError(RuntimeError):
    """Raised when API quota is exhausted (429)."""
    pass


class ResearchLLM(ABC):
    """Abstract base class for Research Agent LLM implementations."""

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> LLMResponse:
        """Generate structured output conforming to response_model."""
        pass

    @abstractmethod
    def generate_with_grounding(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> LLMResponse:
        """Generate response with web search grounding."""
        pass

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate free-form text response."""
        pass
