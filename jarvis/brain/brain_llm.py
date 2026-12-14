"""
Brain LLM Abstraction - Ollama Qwen 2.5 3B response generation.

Provides a clean Python abstraction for communicating with Ollama's
Qwen 2.5 3B model through the local Ollama API.

The active Brain uses this for direct natural-language responses and for
communicating completed research results. Intent routing is handled by the
DecisionRouter; structured-output helpers remain for compatible callers.

Key design points:
- Uses Ollama's chat endpoint via the `ollama` Python client
- Supports structured output via JSON schema instructions
- Handles errors gracefully (Ollama unavailable, model not found, etc.)
- Does NOT train or fine-tune the model
- Model: qwen2.5:3b (permanent Brain / Supervisor)
- Endpoint: http://localhost:11434 (default)
"""

import json
import time
import logging
from typing import Optional, Dict, Any, Type, TypeVar

import ollama

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ValidationError

from jarvis.common.config import DEFAULT_BRAIN_MODEL
from jarvis.common.model_scheduler import get_model_scheduler, ModelPriority

T = TypeVar("T", bound=PydanticBaseModel)

logger = logging.getLogger(__name__)


class OllamaConnectionError(RuntimeError):
    """Raised when Ollama connection is unavailable."""
    pass


class ModelNotFoundError(RuntimeError):
    """Raised when the specified model is not found in Ollama."""
    pass


class StructuredOutputError(RuntimeError):
    """Raised when structured output parsing fails."""
    pass


import os

try:
    import httpx
except ImportError:
    httpx = None


class OllamaBrainLLM:
    """
    Ollama-based LLM interface for the Jarvis BRAIN layer.

    Communicates with Ollama locally to get decisions from Qwen 3.5.
    Designed specifically for structured BrainDecision output and
    free-form conversational responses.
    """

    DEFAULT_ENDPOINT = "http://localhost:11434"
    DEFAULT_MODEL = DEFAULT_BRAIN_MODEL
    DEFAULT_TEMPERATURE = 0.3
    DEFAULT_MAX_RETRIES = 2
    DEFAULT_TIMEOUT = float(os.environ.get("QWEN_TIMEOUT_SECONDS", "90.0"))

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        timeout: Optional[float] = None,
    ):
        self.endpoint = endpoint
        self.model = model
        self.temperature = temperature
        self.timeout = float(timeout) if timeout is not None else float(os.environ.get("QWEN_TIMEOUT_SECONDS", self.DEFAULT_TIMEOUT))
        self._client = None

        # Availability is verified by the actual model call; do not add a
        # separate list-model round trip to the latency-sensitive path.
        self._model_verified = False

    @property
    def client(self):
        """Lazy-initialize the Ollama client."""
        if self._client is None:
            try:
                self._client = ollama.Client(host=self.endpoint, timeout=self.timeout)
            except Exception as e:
                logger.warning(f"Could not connect to Ollama at {self.endpoint}: {e}")
                raise OllamaConnectionError(
                    f"Ollama unavailable at {self.endpoint}. "
                    "Ensure Ollama is running and accessible."
                )
        return self._client

    def _verify_model_availability(self) -> None:
        """Verify that the configured model is available in Ollama."""
        if self._model_verified:
            return

        try:
            # Ollama's list() method returns an object with a 'models' attribute
            response = self.client.list()
            if hasattr(response, 'models'):
                models_data = response.models
            elif isinstance(response, dict) and 'models' in response:
                # Fallback for dict response
                models_data = response['models']
            else:
                # Fallback: treat response as list of models
                models_data = response
            
            model_names = []
            for m in models_data:
                if hasattr(m, 'model'):
                    # If it's a Model object from ollama client, get the 'model' attribute
                    model_names.append(str(m.model))
                elif isinstance(m, dict):
                    # If it's a dictionary, get the 'name' or 'model' field
                    model_names.append(m.get('name', m.get('model', '')))
                elif isinstance(m, (list, tuple)) and len(m) > 0:
                    # If it's a list/tuple, take the first element as the name
                    model_names.append(str(m[0]))
                else:
                    # If it's a string or other type, use it directly
                    model_names.append(str(m))
            
            # Ollama reports tagged names (for example qwen3.5:latest).
            # Accept an omitted default tag only when the configured tag is
            # "latest"; another tag is a different model/version.
            configured_name = self.model.strip()
            model_found = any(
                name.strip() == configured_name
                or (configured_name.endswith(":latest") and name.strip() == configured_name[:-7])
                for name in model_names
            )

            if not model_found:
                logger.warning(
                    f"Model '{self.model}' not found in Ollama. "
                    f"Available models: {model_names}"
                )
                # Don't raise - allow fallback behavior
                return

            self._model_verified = True
            logger.info(f"Model '{self.model}' confirmed available in Ollama.")

        except Exception as e:
            logger.error(f"Error verifying model availability: {e}")
            # Don't fail initialization - let first call handle it
            self._model_verified = True

    def generate_structured(
        self,
        prompt: str,
        response_model: type[PydanticBaseModel],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        """
        Generate structured output conforming to a Pydantic model.

        Args:
            prompt: The user's request/prompt
            response_model: Pydantic model class (e.g., BrainDecision)
            system_prompt: Optional system/instruction prompt
            temperature: Sampling temperature (0-1)
            max_retries: Number of retry attempts on parse failure

        Returns:
            BrainDecision instance with the model's structured output

        Raises:
            OllamaConnectionError: If Ollama is unavailable
            StructuredOutputError: If parsing fails after max retries
        """
        from .models import BrainDecision as BD
        import time

        temp = temperature if temperature is not None else self.temperature
        retries = 0

        while retries <= max_retries:
            try:
                start_time = time.time()

                full_prompt = prompt
                if system_prompt:
                    full_prompt = f"{system_prompt}\n\n{full_prompt}"

                # Build schema instruction for the model
                schema_prompt = self._build_schema_prompt(response_model)

                full_prompt_with_schema = f"{full_prompt}{schema_prompt}"

                llm_start = time.time()
                keep_alive = get_model_scheduler().get_keep_alive(self.model)
                with get_model_scheduler().acquire(self.model, priority=ModelPriority.HIGH_SUPERVISOR, timeout_seconds=self.timeout):
                    response = self.client.chat(
                        model=self.model,
                        messages=[{"role": "user", "content": full_prompt_with_schema}],
                        think=False,
                        keep_alive=keep_alive,
                        options={
                            "temperature": temp,
                            "num_predict": 256,
                        },
                    )
                llm_elapsed = time.time() - llm_start

                content = self._response_content(response)

                # Parse the JSON response
                parse_start = time.time()
                decision = self._parse_brain_decision(content, BD)
                parse_elapsed = time.time() - parse_start

                # Record timing/logging
                total_elapsed = time.time() - start_time
                logger.debug(
                    f"[BRAIN LLM] Structured generation - Model: {self.model} "
                    f"LLM latency: {llm_elapsed:.2f}s "
                    f"Parsing: {parse_elapsed:.2f}s "
                    f"Total: {total_elapsed:.2f}s"
                )

                return decision

            except ollama.ResponseError as e:
                elapsed = time.time() - start_time
                if e.status_code == 404 or "model" in str(e).lower() or "not found" in str(e).lower():
                    raise ModelNotFoundError(
                        f"Model '{self.model}' not found in Ollama (status code: {e.status_code}). "
                        f"Ensure '{self.model}' is installed via 'ollama pull {self.model}'."
                    ) from e
                logger.error(f"[BRAIN LLM] Ollama API error after {elapsed:.2f}s: {e}")
                if retries < max_retries:
                    retries += 1
                    continue
                raise

            except StructuredOutputError:
                # Parsing/validation failure - retry with same prompt
                elapsed = time.time() - start_time
                if retries < max_retries:
                    retries += 1
                    logger.warning(f"[BRAIN LLM] Structured output parsing failed, retrying ({retries}/{max_retries}) after {elapsed:.2f}s")
                    continue
                raise

            except Exception as e:
                elapsed = time.time() - start_time
                logger.error(f"[BRAIN LLM] LLM request failed after {elapsed:.2f}s: {e}")
                raise OllamaConnectionError(f"LLM request failed: {e}") from e

        # Should not reach here, but just in case
        raise StructuredOutputError(
            f"Failed to generate structured output after {max_retries + 1} attempts"
        )

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Generate free-form text response from Qwen 3.5.

        Args:
            prompt: The user's request/prompt
            system_prompt: Optional system/instruction prompt
            temperature: Sampling temperature (0-1)

        Returns:
            Free-form text response string

        Raises:
            OllamaConnectionError: If Ollama is unavailable
        """
        import time
        start_time = time.time()
        
        temp = temperature if temperature is not None else self.temperature

        try:
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{full_prompt}"

            keep_alive = get_model_scheduler().get_keep_alive(self.model)
            with get_model_scheduler().acquire(self.model, priority=ModelPriority.CRITICAL_SUPERVISOR, timeout_seconds=self.timeout):
                response = self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": full_prompt}],
                    think=False,
                    keep_alive=keep_alive,
                    options={
                        "temperature": temp,
                        "num_predict": 512,
                    },
                )

            content = self._response_content(response)
            result = content if content else ""
            
            elapsed = time.time() - start_time
            logger.info(
                f"[BRAIN LLM] Direct response generated - Model: {self.model} "
                f"Latency: {elapsed:.2f}s "
                f"Response length: {len(result)} chars"
            )
            
            return result

        except ollama.ResponseError as e:
            elapsed = time.time() - start_time
            if e.status_code == 404 or "model" in str(e).lower() or "not found" in str(e).lower():
                raise ModelNotFoundError(
                    f"Model '{self.model}' not found in Ollama (status code: {e.status_code}). "
                    f"Ensure '{self.model}' is installed via 'ollama pull {self.model}'."
                ) from e
            logger.error(f"[BRAIN LLM] Ollama API error during text generation after {elapsed:.2f}s: {e}")
            raise OllamaConnectionError(f"Ollama error: {e}") from e
        except Exception as e:
            elapsed = time.time() - start_time
            err_str = str(e).lower()
            is_timeout = (
                (httpx and isinstance(e, getattr(httpx, "TimeoutException", ())))
                or isinstance(e, TimeoutError)
                or "timeout" in err_str
                or "timed out" in err_str
            )
            if is_timeout:
                diag = (
                    f"Ollama request timed out after {self.timeout:.1f}s connecting to {self.endpoint} for model '{self.model}'. "
                    "The model may still be loading or running in CPU/GPU hybrid mode. Increase QWEN_TIMEOUT_SECONDS if cold-start loading takes longer."
                )
                logger.error(f"[BRAIN LLM] {diag} (elapsed {elapsed:.2f}s)")
                raise OllamaConnectionError(diag) from e
            logger.error(f"[BRAIN LLM] Unexpected error during text generation after {elapsed:.2f}s: {e}")
            raise OllamaConnectionError(f"Ollama error: {e}") from e

    def check_health(self) -> Dict[str, Any]:
        """Verify availability of Ollama endpoint and configured model with diagnostics."""
        try:
            response = self.client.list()
            models_data = getattr(response, "models", response.get("models", []) if isinstance(response, dict) else response)
            model_names = []
            for m in models_data:
                if hasattr(m, "model"):
                    model_names.append(str(m.model))
                elif isinstance(m, dict):
                    model_names.append(m.get("name", m.get("model", "")))
                else:
                    model_names.append(str(m))
            configured_name = self.model.strip()
            found = any(
                name.strip() == configured_name
                or (configured_name.endswith(":latest") and name.strip() == configured_name[:-7])
                for name in model_names
            )
            return {
                "available": True,
                "model": self.model,
                "model_found": found,
                "endpoint": self.endpoint,
                "available_models": model_names,
                "timeout_seconds": self.timeout,
            }
        except Exception as e:
            return {
                "available": False,
                "model": self.model,
                "model_found": False,
                "endpoint": self.endpoint,
                "error": str(e),
                "timeout_seconds": self.timeout,
            }

    def interpret_intent(
        self,
        user_input: str,
        conversation_context: str = "",
        system_context: str = "",
    ):
        """Semantically classify a turn using Qwen."""
        from .models import DecisionRoute, IntentCategory, ExecutionStrategy, AgentType, Complexity
        import time
        import json

        # Semantic system prompt with clear category definitions
        system_prompt = (
            "You are Jarvis' semantic intent router. Analyze the user's message in context and classify it.\n"
            "Intent categories:\n"
            "- CONVERSATION: Greetings, social chat, casual remarks, jokes, and ordinary rapport.\n"
            "- INFORMATION: Stable factual questions and requests answered from supplied conversation or memory context.\n"
            "- CAPABILITY_QUESTION: Asking whether Jarvis or an agent has a capability, without requesting that action now.\n"
            "- EXPLANATION_QUESTION: Asking how something works or for a conceptual explanation (e.g. 'explain recursion').\n"
            "- RESEARCH_REQUEST: Explicit requests to conduct external web research on an identifiable topic.\n"
            "- CODING_REQUEST: Software programming or code tasks.\n"
            "- COMPUTER_REQUEST, PHONE_REQUEST, FILE_REQUEST: Specific tool actions.\n"
            "- AMBIGUOUS: Truly missing necessary subjects or details even with context.\n"
            "Routing distinctions are important:\n"
            "1. A current, latest, recent, today's, or most recent fact that can change over time needs RESEARCH_REQUEST/DELEGATE/RESEARCH, including exchange rates, releases, events, weather, policy, and market status. Stable general facts stay INFORMATION/DIRECT.\n"
            "2. A capability question asks whether Jarvis can perform something; it is not a request to do it now. Do not execute a task merely because the question mentions a tool or agent.\n"
            "3. Questions about earlier conversation, prior answers, user facts, or projects are INFORMATION/DIRECT using conversation or memory context, never web research. If a requested past detail is not present, answer generation can say it was not found.\n"
            "4. A specialist task must have a concrete subject in the user message or a referent clearly resolved by supplied context. Resolve deictic references only from context. Without a clear referent, ask for clarification; never guess a topic or choose an agent.\n"
            "5. FILE_REQUEST is for reading/finding/managing workspace files; COMPUTER_REQUEST is operating a browser or application; PHONE_REQUEST is a phone call, text, or phone action. Keep these distinct.\n"
            "6. Follow-up phrases such as 'tell me more' need their prior subject from context; without it, ask for clarification.\n"
            "Execution strategies: DIRECT for direct answers, DELEGATE only for concrete requested specialist work, ASK_CLARIFICATION for missing essential information.\n"
            "Return ONLY JSON matching the DecisionRoute schema."
        )
        
        context_parts = []
        if system_context:
            context_parts.append(f"System: {system_context}")
        if conversation_context:
            context_parts.append(f"Conversation History:\n{conversation_context}")
        context_text = "\n\n".join(context_parts) if context_parts else ""
        
        prompt = f"{user_input}"
        if context_text:
            prompt = f"{context_text}\n\nUser Message: {prompt}"

        start_time = time.time()
        
        try:
            ollama_start = time.time()
            keep_alive = get_model_scheduler().get_keep_alive(self.model)
            with get_model_scheduler().acquire(self.model, priority=ModelPriority.CRITICAL_SUPERVISOR, timeout_seconds=self.timeout):
                response = self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    format=DecisionRoute.model_json_schema(),
                    think=False,
                    keep_alive=keep_alive,
                    options={"temperature": 0, "num_predict": 160},
                )
            content = self._response_content(response)
            
            ollama_elapsed = time.time() - ollama_start
            parse_start = time.time()
            
            # Parse the JSON response
            parsed = json.loads(content)
            
            parse_elapsed = time.time() - parse_start
            
            # Convert string values to uppercase for enum validation (in case model returns lowercase)
            if 'intent' in parsed and isinstance(parsed['intent'], str):
                parsed['intent'] = parsed['intent'].upper()
            if 'route' in parsed and isinstance(parsed['route'], str):
                parsed['route'] = parsed['route'].upper()
            if 'agent' in parsed and isinstance(parsed['agent'], str):
                parsed['agent'] = parsed['agent'].upper()
            
            intent_val = parsed.get('intent', '')
            task_intents = {
                'RESEARCH_REQUEST': 'RESEARCH',
                'CODING_REQUEST': 'CODING',
                'COMPUTER_REQUEST': 'COMPUTER',
                'PHONE_REQUEST': 'PHONE',
                'FILE_REQUEST': 'FILE',
            }
            if intent_val in task_intents:
                if parsed.get('route') != 'ASK_CLARIFICATION':
                    parsed['route'] = 'DELEGATE'
                    parsed['agent'] = task_intents[intent_val]
                    parsed['requires_agent'] = True
            elif intent_val in {'CONVERSATION', 'INFORMATION', 'CAPABILITY_QUESTION', 'EXPLANATION_QUESTION'}:
                parsed['route'] = 'DIRECT'
                parsed['agent'] = 'NONE'
                parsed['requires_agent'] = False

            # Add required fields that might be missing
            if 'source' not in parsed:
                parsed['source'] = 'qwen'
            if 'status' not in parsed:
                status_val = "READY"
                # FILE and RESEARCH are implemented; CODING, COMPUTER, PHONE are stubs
                if parsed.get('agent') in {'CODING', 'COMPUTER', 'PHONE'}:
                    status_val = "NOT_IMPLEMENTED"
                parsed['status'] = status_val
            if 'complexity' not in parsed:
                parsed['complexity'] = 'LOW'
            if 'requires_reasoning' not in parsed:
                parsed['requires_reasoning'] = False
            if 'requires_agent' not in parsed:
                parsed['requires_agent'] = parsed.get('route') == 'DELEGATE'
            result = DecisionRoute.model_validate(parsed)
            
            elapsed = time.time() - start_time
            logger.info(
                f"[BRAIN LLM] Semantic interpretation succeeded in {elapsed:.2f}s "
                f"(Ollama: {ollama_elapsed:.2f}s, Parse: {parse_elapsed:.3f}s) -> "
                f"intent={getattr(result.intent, 'value', result.intent)}, "
                f"route={getattr(result.route, 'value', result.route)}, "
                f"agent={getattr(result.agent, 'value', result.agent)}"
            )
            
            return result
        except json.JSONDecodeError as je:
            elapsed = time.time() - start_time
            logger.error(
                f"[BRAIN LLM] JSON parse failed after {elapsed:.2f}s: {je}. Raw output: {content[:200] if 'content' in locals() else ''}"
            )
            raise OllamaConnectionError(f"Qwen returned invalid JSON: {je}") from je
        except ValidationError as ve:
            elapsed = time.time() - start_time
            logger.error(
                f"[BRAIN LLM] Qwen semantic validation failed after {elapsed:.2f}s: {ve}"
            )
            raise OllamaConnectionError(f"Qwen output validation failed: {ve}") from ve
        except ollama.ResponseError as re:
            elapsed = time.time() - start_time
            if re.status_code == 404 or "model" in str(re).lower() or "not found" in str(re).lower():
                raise ModelNotFoundError(
                    f"Model '{self.model}' not found in Ollama (status code: {re.status_code}). "
                    f"Ensure '{self.model}' is installed via 'ollama pull {self.model}'."
                ) from re
            raise OllamaConnectionError(f"Ollama API error ({re.status_code}): {re}") from re
        except Exception as exc:
            elapsed = time.time() - start_time
            err_str = str(exc).lower()
            is_timeout = (
                (httpx and isinstance(exc, getattr(httpx, "TimeoutException", ())))
                or isinstance(exc, TimeoutError)
                or "timeout" in err_str
                or "timed out" in err_str
            )
            if is_timeout:
                diag = (
                    f"Ollama request timed out after {self.timeout:.1f}s connecting to {self.endpoint} for model '{self.model}'. "
                    "The model may still be loading or running in CPU/GPU hybrid mode. Increase QWEN_TIMEOUT_SECONDS if cold-start loading takes longer."
                )
                logger.error(f"[BRAIN LLM] {diag} (elapsed {elapsed:.2f}s)")
                raise OllamaConnectionError(diag) from exc
            if isinstance(exc, (ModelNotFoundError, OllamaConnectionError)):
                raise exc
            logger.error(
                f"[BRAIN LLM] Qwen semantic interpretation failed after {elapsed:.2f}s: {exc}"
            )
            raise OllamaConnectionError(f"Qwen semantic interpretation failed ({type(exc).__name__}): {exc}") from exc

    @staticmethod
    def _response_content(response: Any) -> str:
        """Read chat content from both dict and current Ollama model responses."""
        if isinstance(response, dict):
            message = response.get("message", {})
            if isinstance(message, dict):
                return str(message.get("content", "") or "")
            return str(getattr(message, "content", "") or "")
        message = getattr(response, "message", None)
        return str(getattr(message, "content", "") or "")

    def _build_schema_prompt(
        self, response_model: type[PydanticBaseModel]
    ) -> str:
        """
        Build a JSON schema instruction prompt for the model.

        Instructs the model to respond with valid JSON matching the
        specified Pydantic model's fields.
        """
        schema = response_model.model_json_schema()
        properties = schema.get("properties", {})

        if not properties:
            return "\n\nRespond with valid JSON only."

        field_instructions = []
        for name, info in properties.items():
            field_type = info.get("type", "any")
            description = info.get("description", "")
            # Add human-readable description
            if description:
                field_instructions.append(f"  - {name} ({field_type}): {description}")
            else:
                field_instructions.append(f"  - {name} ({field_type})")

        instruction = (
            "\n\n"
            "IMPORTANT: Respond with ONLY a valid JSON object containing "
            "the following fields, nothing else:\n"
        )
        instruction += "\n".join(field_instructions)
        instruction += "\n\nExample:\n"
        instruction += '{ "intent": "...", "requires_agent": true, "agent": "RESEARCH", '
        instruction += '"action": "DELEGATE", "task": "...", "priority": 3, '
        instruction += '"response_mode": "DIRECT", "reasoning_summary": "..." }'

        return instruction

    def _parse_brain_decision(
        self, content: str, BrainDecisionClass: type
    ) -> T:
        """
        Parse the model's JSON output into a BrainDecision instance.

        Handles JSON extraction from text, validation, and default filling.
        """
        # Try direct JSON parse
        decision_data = self._extract_json_object(content)
        if decision_data is None:
            raise StructuredOutputError(
                f"Could not extract JSON from model response: {content[:200]}..."
            )

        # Validate/coerce into the expected model
        try:
            # Merge with defaults for any missing fields
            validated = BrainDecisionClass.model_validate(decision_data)
            return validated
        except Exception as e:
            # Try to repair common issues
            logger.warning(f"First validation attempt failed: {e}")
            try:
                # Try with cleaned data
                cleaned = self._clean_json_data(decision_data, BrainDecisionClass)
                validated = BrainDecisionClass.model_validate(cleaned)
                return validated
            except Exception as e2:
                raise StructuredOutputError(
                    f"Failed to validate BrainDecision: {e2}. "
                    f"Raw data: {decision_data}"
                )

    def _extract_json_object(self, text: str) -> Optional[dict]:
        """
        Extract a JSON object from model response text.

        Handles various formats the model might produce:
        - Pure JSON object
        - JSON wrapped in markdown code blocks
        - JSON with surrounding text
        """
        if not text:
            return None

        # Remove markdown code block markers if present
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # Find the opening ```
            lines = cleaned.split("\n")
            # Skip the first ``` line
            lines = lines[1:] if lines else []
            # Remove closing ```
            lines = [l for l in lines if l.strip() != "```"]
            # Join remaining lines
            cleaned = "\n".join(lines).strip()

        # Try to find JSON object start
        start = cleaned.find("{")
        if start < 0:
            return None

        # Find the matching closing brace
        depth = 0
        in_string = False
        escape = False
        obj_end = -1

        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and not in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    obj_end = i + 1
                    break

        if obj_end < 0:
            return None

        json_str = cleaned[start:obj_end]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            # Try light repair: remove trailing commas
            repaired = json_str
            repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                return None

        return None

    def _clean_json_data(
        self, data: dict, BrainDecisionClass: type
    ) -> dict:
        """
        Clean and normalize JSON data before Pydantic validation.

        Handles common issues like type mismatches, missing enum values, etc.
        """
        cleaned = data.copy()

        # Ensure enum fields have proper values
        # Map string values to enum instances where possible
        from .models import AgentType, BrainAction, ResponseMode

        field_mapping = {}
        for field_name in BrainDecisionClass.model_fields:
            field_info = BrainDecisionClass.model_fields[field_name]
            if field_info.annotation in (
                AgentType,
                BrainAction,
                ResponseMode,
            ):
                # Store for later mapping
                field_mapping[field_name] = field_info.annotation

        # Convert string enum values and handle None values
        for field_name, enum_type in field_mapping.items():
            if field_name in cleaned:
                value = cleaned[field_name]
                if isinstance(value, str):
                    try:
                        cleaned[field_name] = enum_type(value)
                    except (ValueError, TypeError):
                        # Keep original if can't convert
                        pass
                elif value is None:
                    # Handle None values for enum fields with sensible defaults
                    if enum_type == AgentType:
                        cleaned[field_name] = AgentType.NONE
                    elif enum_type == BrainAction:
                        cleaned[field_name] = BrainAction.FOLLOW_UP
                    elif enum_type == ResponseMode:
                        cleaned[field_name] = ResponseMode.DIRECT
                    # For other enum types, keep as None (will likely cause validation error, which is appropriate)
            else:
                # Field missing from JSON - provide sensible defaults for required enums
                if enum_type == AgentType:
                    cleaned[field_name] = AgentType.NONE
                elif enum_type == BrainAction:
                    cleaned[field_name] = BrainAction.FOLLOW_UP
                elif enum_type == ResponseMode:
                    cleaned[field_name] = ResponseMode.DIRECT

        return cleaned


# Factory function
def create_ollama_brain_llm(
    endpoint: str = "http://localhost:11434",
    model: str = DEFAULT_BRAIN_MODEL,
    temperature: float = 0.3,
    timeout: float = 30.0,
) -> OllamaBrainLLM:
    """Factory function to create an OllamaBrainLLM instance with default settings."""
    return OllamaBrainLLM(
        endpoint=endpoint,
        model=model,
        temperature=temperature,
        timeout=timeout,
    )










