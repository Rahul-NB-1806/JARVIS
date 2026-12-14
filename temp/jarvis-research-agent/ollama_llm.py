"""
Ollama Research LLM Implementation for DeepResearcher-7B.

Provides a clean interface for the DeepResearcher model via Ollama.
All research reasoning (planning, execution, evaluation, synthesis) goes through this.
"""

import json
import time
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError
from ollama import Client

T = TypeVar("T", bound=BaseModel)


def _normalize_research_plan_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize DeepResearcher JSON output for ResearchPlanModel before Pydantic validation."""
    if not isinstance(data, dict):
        return data
    
    normalized = data.copy()
    
    # Normalize task_type to uppercase string
    if "task_type" in normalized:
        tt = normalized["task_type"]
        if isinstance(tt, str):
            normalized["task_type"] = tt.upper()
        elif hasattr(tt, 'value'):
            normalized["task_type"] = str(tt.value).upper()
    
    # Normalize research_required to bool
    if "research_required" in normalized:
        rr = normalized["research_required"]
        if isinstance(rr, bool):
            pass  # already bool
        elif isinstance(rr, str):
            rr_lower = rr.strip().lower()
            true_vals = {"true", "yes", "needs_research", "research_required", "required"}
            false_vals = {"false", "no", "no_research", "not_required", "unnecessary"}
            if rr_lower in true_vals:
                normalized["research_required"] = True
            elif rr_lower in false_vals:
                normalized["research_required"] = False
            else:
                normalized["research_required"] = True  # default to True for unknown
        else:
            normalized["research_required"] = bool(rr)
    
    # Normalize expected_depth
    if "expected_depth" in normalized:
        ed = normalized["expected_depth"]
        if isinstance(ed, int):
            if ed <= 2:
                normalized["expected_depth"] = "SHALLOW"
            elif ed == 3:
                normalized["expected_depth"] = "MODERATE"
            else:
                normalized["expected_depth"] = "DEEP"
        elif isinstance(ed, str):
            ed_upper = ed.strip().upper()
            if ed_upper in ("SHALLOW", "MODERATE", "DEEP"):
                normalized["expected_depth"] = ed_upper
            else:
                normalized["expected_depth"] = "MODERATE"
        else:
            normalized["expected_depth"] = "MODERATE"
    
    # Normalize estimated_rounds - ensure it's an int >= 0
    if "estimated_rounds" in normalized:
        er = normalized["estimated_rounds"]
        try:
            normalized["estimated_rounds"] = max(0, int(er))
        except (ValueError, TypeError):
            normalized["estimated_rounds"] = 2
    
    return normalized


def _normalize_research_evaluation_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize DeepResearcher JSON output for ResearchEvaluationModel before Pydantic validation."""
    if not isinstance(data, dict):
        return data
    
    normalized = data.copy()
    
    # Normalize confidence from 0-100 to 0.0-1.0
    if "confidence" in normalized:
        conf = normalized["confidence"]
        try:
            conf_float = float(conf)
            if conf_float > 1.0:
                normalized["confidence"] = conf_float / 100.0
            else:
                normalized["confidence"] = conf_float
            # Clamp to valid range
            normalized["confidence"] = max(0.0, min(1.0, normalized["confidence"]))
        except (ValueError, TypeError):
            normalized["confidence"] = 0.8
    
    # Normalize additional_research_needed to bool
    if "additional_research_needed" in normalized:
        arn = normalized["additional_research_needed"]
        if isinstance(arn, bool):
            pass
        elif isinstance(arn, str):
            arn_lower = arn.strip().lower()
            true_vals = {"true", "yes", "needed", "required"}
            false_vals = {"false", "no", "not_needed", "unnecessary"}
            if arn_lower in true_vals:
                normalized["additional_research_needed"] = True
            elif arn_lower in false_vals:
                normalized["additional_research_needed"] = False
            else:
                normalized["additional_research_needed"] = True
        else:
            normalized["additional_research_needed"] = bool(arn)
    
    # Normalize status to string
    if "status" in normalized and hasattr(normalized["status"], 'value'):
        normalized["status"] = str(normalized["status"].value)
    
    # Ensure missing_information is a list
    if "missing_information" in normalized:
        mi = normalized["missing_information"]
        if not isinstance(mi, list):
            if isinstance(mi, str) and mi.strip():
                normalized["missing_information"] = [mi]
            else:
                normalized["missing_information"] = []
    else:
        normalized["missing_information"] = []
    
    # Ensure suggested_follow_up_questions is a list
    if "suggested_follow_up_questions" in normalized:
        sfq = normalized["suggested_follow_up_questions"]
        if not isinstance(sfq, list):
            if isinstance(sfq, str) and sfq.strip():
                normalized["suggested_follow_up_questions"] = [sfq]
            else:
                normalized["suggested_follow_up_questions"] = []
    else:
        normalized["suggested_follow_up_questions"] = []
    
    return normalized


def _normalize_structured_data(data: Dict[str, Any], response_model: Type[T]) -> Dict[str, Any]:
    """Dispatch to model-specific normalizer based on response_model."""
    model_name = getattr(response_model, '__name__', '')
    if model_name == 'ResearchPlanModel':
        return _normalize_research_plan_data(data)
    elif model_name == 'ResearchEvaluationModel':
        return _normalize_research_evaluation_data(data)
    return data


@dataclass
class LLMResponse:
    """Standardized LLM response wrapper."""
    content: str
    parsed: Optional[BaseModel] = None
    raw_response: Any = None
    model: str = ""
    usage: Optional[Dict[str, int]] = None
    latency_ms: float = 0.0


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


@dataclass
class OllamaResearchLLM(ResearchLLM):
    """Ollama implementation using DeepResearcher model for all research reasoning."""

    def __init__(
        self,
        model: str = "deepresearcher",
        host: str = "http://localhost:11434",
        default_temperature: float = 0.2,
    ):
        self.model = model
        self.host = host
        self.default_temperature = default_temperature
        self._client = None

    def _get_client(self) -> Client:
        """Lazy initialize Ollama client."""
        if self._client is None:
            self._client = Client(host=self.host)
        return self._client

    def _build_schema_prompt(self, response_model: Type[T]) -> str:
        """Build simple JSON format instruction for structured output."""
        schema = response_model.model_json_schema()
        # Get field names from schema
        fields = schema.get("properties", {})
        field_descriptions = []
        for name, info in fields.items():
            desc = info.get("description", "")
            if desc:
                field_descriptions.append(f"- {name}: {desc}")
            else:
                field_descriptions.append(f"- {name}")
        
        return (
            f"\n\nRespond ONLY with valid JSON containing these fields:\n"
            f"{chr(10).join(field_descriptions)}"
        )

    def _parse_structured_response(
        self, response_text: str, response_model: Type[T]
    ) -> Optional[T]:
        """Parse and validate structured response from model output."""
        try:
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = response_text[start:end]
                data = json.loads(json_str)
                # Normalize before Pydantic validation
                data = _normalize_structured_data(data, response_model)
                return response_model.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as e:
            print(f"[OllamaResearchLLM] Structured parse failed: {e}")
        return None

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> LLMResponse:
        """Generate structured JSON output using DeepResearcher via Ollama."""
        client = self._get_client()
        
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{full_prompt}"
        full_prompt += self._build_schema_prompt(response_model)

        last_error = None
        for attempt in range(max_retries):
            try:
                start = time.time()
                response = client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": full_prompt}],
                    options={
                        "temperature": temperature,
                        "format": "json",
                        "keep_alive": "10m",
                    },
                )
                latency = (time.time() - start) * 1000

                content = response.get("message", {}).get("content", "")
                parsed = self._parse_structured_response(content, response_model)

                return LLMResponse(
                    content=content,
                    parsed=parsed,
                    raw_response=response,
                    model=self.model,
                    latency_ms=latency,
                )
            except Exception as e:
                last_error = e
                if "connection" in str(e).lower() or "refused" in str(e).lower():
                    raise RuntimeError(f"Ollama connection failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                continue

        raise RuntimeError(f"Ollama structured generation failed after {max_retries} attempts: {last_error}")

    def generate_with_grounding(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> LLMResponse:
        """
        Generate response with web search grounding.
        
        Note: DeepResearcher doesn't have built-in grounding. This method is kept
        for interface compatibility but will raise an error. The new architecture
        uses TavilySearchTool separately, called by the Python orchestration layer.
        """
        raise NotImplementedError(
            "DeepResearcher does not have built-in grounding. "
            "Use TavilySearchTool via the Python orchestration layer instead."
        )

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate free-form text response using DeepResearcher."""
        client = self._get_client()
        
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{full_prompt}"

        try:
            response = client.chat(
                model=self.model,
                messages=[{"role": "user", "content": full_prompt}],
                options={"temperature": temperature, "keep_alive": "10m"},
            )
            return response.get("message", {}).get("content", "")
        except Exception as e:
            if "connection" in str(e).lower() or "refused" in str(e).lower():
                raise RuntimeError(f"Ollama connection failed: {e}")
            raise RuntimeError(f"Ollama text generation failed: {e}")


def create_ollama_llm(
    model: str = "deepresearcher",
    host: str = "http://localhost:11434",
    default_temperature: float = 0.2,
) -> OllamaResearchLLM:
    """Factory function to create OllamaResearchLLM with default settings."""
    return OllamaResearchLLM(model=model, host=host, default_temperature=default_temperature)