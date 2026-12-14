"""Ollama Research LLM Implementation for DeepResearcher-7B.

Provides a clean interface for the DeepResearcher model via Ollama.
All research reasoning (planning, execution, evaluation, synthesis) goes through this.
"""

import json
import logging
import re
import time
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, TypeVar
from pydantic import BaseModel, ValidationError
import httpx
from ollama import Client, ResponseError
from .base import ResearchLLM


T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


class OllamaConnectionError(RuntimeError):
    """Research model could not complete a request."""


class OllamaTimeoutError(OllamaConnectionError):
    """Ollama connect, read, or total generation deadline was exceeded."""


class ModelNotFoundError(OllamaConnectionError):
    """Configured Ollama model is missing."""


class StructuredOutputError(OllamaConnectionError):
    """Ollama returned structured output that could not be validated."""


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
    operation: str = ""
    parse_success: bool = False
    prompt_chars: int = 0
    response_chars: int = 0


class QuotaExhaustedError(RuntimeError):
    """Raised when API quota is exhausted (429)."""
    pass


@dataclass
class OllamaResearchLLM(ResearchLLM):
    """Ollama implementation using DeepResearcher model for all research reasoning."""

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        default_temperature: float = 0.2,
        timeout_seconds: float = 90.0,
        connect_timeout_seconds: Optional[float] = None,
        read_timeout_seconds: Optional[float] = None,
        total_timeout_seconds: Optional[float] = None,
    ):
        from jarvis.common.config import DEFAULT_RESEARCH_MODEL
        self.model = model or os.getenv("RESEARCH_MODEL") or os.getenv("OLLAMA_MODEL") or DEFAULT_RESEARCH_MODEL
        self.host = host or os.getenv("OLLAMA_HOST") or "http://localhost:11434"
        self.default_temperature = default_temperature
        self.connect_timeout_seconds = connect_timeout_seconds or float(os.getenv("OLLAMA_CONNECT_TIMEOUT_SECONDS", "5"))
        self.read_timeout_seconds = read_timeout_seconds or float(os.getenv("OLLAMA_READ_TIMEOUT_SECONDS", str(timeout_seconds)))
        self.total_timeout_seconds = total_timeout_seconds or float(os.getenv("OLLAMA_TOTAL_TIMEOUT_SECONDS", str(timeout_seconds)))
        self.timeout_seconds = self.total_timeout_seconds  # backwards-compatible attribute
        self._client = None
        logger.info("[RESEARCH LLM] Resolved model: %s at host: %s", self.model, self.host)
        # Timing / call metrics
        self.call_count: int = 0
        self.timing_metrics: List[Dict[str, Any]] = []
        self.operation_totals: Dict[str, float] = {}

    def reset_metrics(self) -> None:
        """Reset call counter and timing metrics."""
        self.call_count = 0
        self.timing_metrics = []
        self.operation_totals = {}

    def get_metrics(self) -> Dict[str, Any]:
        """Return accumulated LLM call metrics."""
        return {
            "total_calls": self.call_count,
            "operation_totals_sec": {k: round(v, 2) for k, v in self.operation_totals.items()},
            "calls": list(self.timing_metrics),
        }

    def _record_timing(
        self,
        operation: str,
        latency_s: float,
        prompt_chars: int,
        response_chars: int,
        parse_success: bool,
        raw_response: Any = None,
    ) -> None:
        """Record timing for one LLM call."""
        self.call_count += 1
        entry = {
            "operation": operation,
            "latency_sec": round(latency_s, 2),
            "prompt_chars": prompt_chars,
            "response_chars": response_chars,
            "model": self.model,
            "parse_success": parse_success,
            "model_load_sec": round(self._duration_seconds(raw_response, "load_duration"), 3),
            "prompt_eval_sec": round(self._duration_seconds(raw_response, "prompt_eval_duration"), 3),
            "generation_sec": round(self._duration_seconds(raw_response, "eval_duration"), 3),
        }
        self.timing_metrics.append(entry)
        self.operation_totals[operation] = self.operation_totals.get(operation, 0.0) + latency_s

    def _get_client(self) -> Client:
        """Lazy initialize Ollama client."""
        if self._client is None:
            phase_read = min(self.read_timeout_seconds, self.total_timeout_seconds)
            timeout = httpx.Timeout(
                self.total_timeout_seconds,
                connect=self.connect_timeout_seconds,
                read=phase_read,
                write=phase_read,
                pool=self.connect_timeout_seconds,
            )
            self._client = Client(host=self.host, timeout=timeout)
        return self._client

    def _chat_text(self, **kwargs):
        """Stream Ollama output and enforce an overall generation deadline."""
        from jarvis.common.model_scheduler import get_model_scheduler, ModelPriority
        started = time.monotonic()
        keep_alive = get_model_scheduler().get_keep_alive(self.model)
        with get_model_scheduler().acquire(self.model, priority=ModelPriority.STANDARD_AGENT, timeout_seconds=self.total_timeout_seconds):
            stream = self._get_client().chat(stream=True, keep_alive=keep_alive, **kwargs)
            if isinstance(stream, dict):
                message = stream.get("message") or {}
                return str(message.get("content", "") or ""), stream
            pieces = []
            last_chunk = None
            try:
                for chunk in stream:
                    if time.monotonic() - started >= self.total_timeout_seconds:
                        close = getattr(stream, "close", None)
                        if close:
                            close()
                        raise OllamaTimeoutError(
                            f"Ollama generation exceeded total timeout of {self.total_timeout_seconds:.1f}s"
                        )
                    message = getattr(chunk, "message", None)
                    if isinstance(chunk, dict):
                        message = chunk.get("message") or {}
                        content = message.get("content", "") if isinstance(message, dict) else ""
                    else:
                        content = getattr(message, "content", "") or ""
                    if content:
                        pieces.append(content)
                    last_chunk = chunk
            except httpx.TimeoutException as exc:
                raise OllamaTimeoutError(
                    f"Ollama connect/read timeout (connect={self.connect_timeout_seconds}s, "
                    f"read={self.read_timeout_seconds}s, total={self.total_timeout_seconds}s): {exc}"
                ) from exc
            if time.monotonic() - started >= self.total_timeout_seconds:
                raise OllamaTimeoutError(
                    f"Ollama generation exceeded total timeout of {self.total_timeout_seconds:.1f}s"
                )
            return "".join(pieces), last_chunk or {"message": {"content": "".join(pieces)}}

    @staticmethod
    def _duration_seconds(response: Any, field: str) -> float:
        """Ollama returns these duration metrics in nanoseconds."""
        if isinstance(response, dict):
            value = response.get(field, 0)
        else:
            value = getattr(response, field, 0)
        try:
            return float(value or 0) / 1_000_000_000
        except (TypeError, ValueError):
            return 0.0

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

    def _extract_json_object(self, text: str) -> Optional[dict]:
        """Extract a JSON object from text, attempting light repair on failure."""
        # Direct extraction
        start = text.find("{")
        end = text.rfind("}") + 1
        if start < 0 or end <= start:
            return None
        json_str = text[start:end]

        # Try direct parse
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Light repair: fix common local-LLM JSON issues (single retry level)
        repaired = json_str
        # Remove trailing commas before } or ]
        repaired = re.sub(r",\s*([\]\}])", r"\1", repaired)
        # Replace single quotes with double quotes (common issue)
        if "'" in repaired and '"' not in repaired:
            repaired = repaired.replace("'", '"')
        # Try parse again
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

        # Last resort: find innermost balanced object via incremental scan
        depth = 0
        in_str = False
        escape = False
        obj_start = None
        for i, ch in enumerate(json_str):
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    obj_start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and obj_start is not None:
                    candidate = json_str[obj_start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        obj_start = None
        return None

    def _parse_structured_response(
        self, response_text: str, response_model: Type[T]
    ) -> Optional[T]:
        """Parse and validate structured response from model output."""
        data = self._extract_json_object(response_text)
        if data is None:
            print(f"[OllamaResearchLLM] Structured parse failed: no valid JSON object found")
            return None
        try:
            # Normalize before Pydantic validation
            data = _normalize_structured_data(data, response_model)
            return response_model.model_validate(data)
        except ValidationError as e:
            print(f"[OllamaResearchLLM] Structured validation failed: {e}")
            return None

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> LLMResponse:
        """Generate structured output conforming to response_model."""
        from ollama import ResponseError

        temp = temperature if temperature is not None else self.default_temperature
        retries = 0

        while retries <= max_retries:
            start_time = time.time()
            try:
                full_prompt = prompt
                if system_prompt:
                    full_prompt = f"{system_prompt}\n\n{full_prompt}"

                # Build schema instruction for the model
                schema_prompt = self._build_schema_prompt(response_model)

                full_prompt_with_schema = f"{full_prompt}{schema_prompt}"

                content, raw_response = self._chat_text(
                    model=self.model,
                    messages=[{"role": "user", "content": full_prompt_with_schema}],
                    format="json",
                    options={
                        "temperature": temp,
                    },
                )

                latency = time.time() - start_time

                # Parse the JSON response
                decision = self._parse_structured_response(content, response_model)

                # Record timing/logging
                self._record_timing(
                    "structured", latency, len(prompt), len(content),
                    decision is not None, raw_response,
                )

                # Return LLMResponse object as per ResearchLLM interface
                return LLMResponse(
                    content=content,
                    parsed=decision,
                    raw_response=raw_response,
                    model=self.model,
                    latency_ms=latency * 1000,  # Convert to milliseconds
                    operation="structured",
                    parse_success=decision is not None,
                    prompt_chars=len(prompt),
                    response_chars=len(content)
                )

            except OllamaTimeoutError:
                # Preserve the original timeout category; retries only amplify a slow model.
                self._record_timing("structured", time.time() - start_time, len(prompt), 0, False)
                raise
            except ResponseError as e:
                self._record_timing("structured", time.time() - start_time, len(prompt), 0, False)
                if e.status_code == 404 or "model" in str(e).lower():
                    raise ModelNotFoundError(
                        f"Model '{self.model}' not found in Ollama. "
                        "Ensure 'deepresearcher:latest' is pulled."
                    )
                logger.error(f"Ollama API error: {e}")
                if retries < max_retries:
                    retries += 1
                    continue
                raise

            except Exception as e:
                self._record_timing("structured", time.time() - start_time, len(prompt), 0, False)
                logger.error(f"Unexpected error during structured generation: {e}")
                if retries < max_retries:
                    retries += 1
                    continue
                raise StructuredOutputError(
                    f"Failed to generate structured output after {max_retries + 1} attempts: {e}"
                )

        # Should not reach here, but just in case
        raise StructuredOutputError(
            f"Failed to generate structured output after {max_retries + 1} attempts"
        )

    def generate_with_grounding(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> LLMResponse:
        """Generate response with web search grounding."""
        # For now, we'll treat this the same as structured generation
        # In a full implementation, this would incorporate web search results
        return self.generate_structured(prompt, response_model, system_prompt, temperature, max_retries)

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate free-form text response."""
        from ollama import ResponseError

        temp = temperature if temperature is not None else self.default_temperature

        start_time = time.time()
        try:
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{full_prompt}"

            content, _raw_response = self._chat_text(
                model=self.model,
                messages=[{"role": "user", "content": full_prompt}],
                options={
                    "temperature": temp,
                    # Remove JSON format for text generation
                },
            )

            # Measure actual latency
            latency = time.time() - start_time
            
            self._record_timing(
                "text", latency, len(prompt), len(content), True, _raw_response
            )

            return content if content else ""

        except OllamaTimeoutError:
            self._record_timing("text", time.time() - start_time, len(prompt), 0, False)
            raise
        except ResponseError as e:
            self._record_timing("text", time.time() - start_time, len(prompt), 0, False)
            if e.status_code == 404 or "model" in str(e).lower():
                raise ModelNotFoundError(
                    f"Model '{self.model}' not found in Ollama. "
                    "Ensure 'deepresearcher:latest' is pulled."
                )
            logger.error(f"Ollama API error during text generation: {e}")
            raise OllamaConnectionError(f"Ollama error: {e}") from e
        except Exception:
            self._record_timing("text", time.time() - start_time, len(prompt), 0, False)
            raise
        except Exception as e:
            logger.error(f"Unexpected error during text generation: {e}")
            raise OllamaConnectionError(f"Ollama error: {e}") from e
