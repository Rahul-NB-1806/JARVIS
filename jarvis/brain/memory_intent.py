"""
Structured Memory-Intent Interpretation Layer for Jarvis.

Interprets natural-language memory instructions, preferences, interaction rules,
and retrieval requests using Qwen 3.5 structured output with deterministic fallback.
"""

from __future__ import annotations

import json
import logging
import re
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class MemoryOperation(str, Enum):
    CREATE_MEMORY = "CREATE_MEMORY"
    UPDATE_MEMORY = "UPDATE_MEMORY"
    DELETE_MEMORY = "DELETE_MEMORY"
    RETRIEVE_MEMORY = "RETRIEVE_MEMORY"
    LIST_MEMORIES = "LIST_MEMORIES"
    CREATE_RULE = "CREATE_RULE"
    UPDATE_RULE = "UPDATE_RULE"
    DELETE_RULE = "DELETE_RULE"
    LIST_RULES = "LIST_RULES"
    SET_PREFERRED_ADDRESS = "SET_PREFERRED_ADDRESS"
    SET_USER_NAME = "SET_USER_NAME"
    SET_IDENTITY_PROFILE = "SET_IDENTITY_PROFILE"
    UNKNOWN_OR_AMBIGUOUS = "UNKNOWN_OR_AMBIGUOUS"


class MemoryCategory(str, Enum):
    IDENTITY = "identity"
    PREFERRED_ADDRESS = "preferred_address"
    RULE = "rule"
    PREFERENCE = "preference"
    FACT = "fact"
    PROJECT = "project"
    RELATIONSHIP = "relationship"
    GENERAL = "general"


class MemoryIntent(BaseModel):
    """Structured representation of a user's memory or rule operation."""

    operation: MemoryOperation = MemoryOperation.UNKNOWN_OR_AMBIGUOUS
    category: Optional[str] = None
    target_key: Optional[str] = None
    new_value: Optional[str] = None
    new_name: Optional[str] = None
    new_preferred_address: Optional[str] = None
    existing_value: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_prompt: Optional[str] = None
    context: Optional[str] = None
    raw_input: Optional[str] = None

    model_config = {"use_enum_values": True}


class MemoryIntentInterpreter:
    """Interprets natural language memory instructions into validated structured operations."""

    def __init__(self, llm: Optional[Any] = None, timeout: float = 10.0) -> None:
        self.llm = llm
        self.timeout = timeout

    def has_memory_cues(self, text: str) -> bool:
        """Fast gate check: returns True if text contains cues of memory operations or facts."""
        t = text.lower().strip()
        cues = (
            "memor", "rememb", "forget", "prefer", "recall", "record",
            "note", "save", "store", "commit", "keep track", "track of",
            "erase", "discard", "delete", "remove", "clear", "purge",
            "drop", "wipe", "retain", "cease", "hold", "stop remembering",
            "don't remember", "do not remember", "change my name", "switch my name",
            "rule", "rules", "trigger", "when i", "if i", "whenever i",
            "call me", "address me", "refer to me", "my name", "name has changed",
            "who am i", "what do you know", "what facts", "what preferences",
            "what should you call me", "how should you address me", "stop calling me",
            "replace my old", "interaction rule", "reply exactly", "what are my rules",
            "i like", "i love", "i hate", "i live in", "i reside", "i work",
            "my favorite", "my preference", "my project", "my address", "built jarvis",
            "creator of jarvis", "my creator", "my location", "my city", "my diet", "my stack",
        )
        return any(c in t for c in cues)

    def interpret(self, user_input: str, conversation_context: str = "") -> MemoryIntent:
        """Interpret natural-language memory instructions using deterministic parser or LLM."""
        if not user_input or not user_input.strip():
            return MemoryIntent(operation=MemoryOperation.UNKNOWN_OR_AMBIGUOUS, confidence=0.0)

        cleaned = user_input.strip()

        # 1. Fast deterministic check: if it cleanly matches a known pattern with high confidence, use it immediately
        det_intent = self.parse_deterministic(cleaned)
        if det_intent.operation != MemoryOperation.UNKNOWN_OR_AMBIGUOUS and det_intent.confidence >= 0.90:
            det_intent.raw_input = cleaned
            return det_intent

        # 2. If it has memory cues and LLM is available, use Qwen structured reasoning
        if self.has_memory_cues(cleaned) and self.llm is not None:
            try:
                llm_intent = self.interpret_with_llm(cleaned, conversation_context)
                if (
                    llm_intent.operation != MemoryOperation.UNKNOWN_OR_AMBIGUOUS
                    and llm_intent.confidence >= 0.70
                ):
                    llm_intent.raw_input = cleaned
                    return llm_intent
            except Exception as e:
                logger.debug("Memory LLM interpretation fallback: %s", e)

        # 3. Fallback to deterministic interpretation
        if det_intent.operation != MemoryOperation.UNKNOWN_OR_AMBIGUOUS or det_intent.needs_clarification:
            det_intent.raw_input = cleaned
            return det_intent

        return MemoryIntent(
            operation=MemoryOperation.UNKNOWN_OR_AMBIGUOUS,
            confidence=0.0,
            raw_input=cleaned,
        )

    def parse_deterministic(self, text: str) -> MemoryIntent:
        """Deterministic rule-based parser as high-speed path and offline fallback."""
        cleaned = text.strip()
        lower = cleaned.lower()

        # --- Guard 1: Hypotheticals, counterfactuals, and conditionals ---
        # e.g., "What if my name is Bob?", "Suppose I prefer dark mode", "Assuming my name is Charlie", "Let's pretend I live in London"
        if re.search(
            r"\b(?:what\s+if|suppose|supposing|assuming|hypothetically|imagine\s+if|let's\s+say|let's\s+pretend|pretend\s+that)\b",
            cleaned,
            re.IGNORECASE,
        ):
            return MemoryIntent(operation=MemoryOperation.UNKNOWN_OR_AMBIGUOUS, confidence=0.0)

        # --- Guard 2: Reported speech and quotations ---
        # e.g., 'He said "my name is Alex"', 'She told me I prefer dark mode', 'My boss said "call me Bob"'
        is_rule_start = lower.startswith(("when i ", "whenever i ", "if i ", "when user "))
        if re.search(
            r"\b(?:he|she|they|someone|who|friend|colleague|brother|sister|coworker|boss)\s+(?:said|told|says|tells|mentioned|claimed|asked|stated)\b",
            cleaned,
            re.IGNORECASE,
        ):
            return MemoryIntent(operation=MemoryOperation.UNKNOWN_OR_AMBIGUOUS, confidence=0.0)

        if ('"' in cleaned or "'" in cleaned) and not is_rule_start:
            quoted_sub = re.search(r"(\w+.*?)\s*[\"']([^\"']+)[\"']", cleaned)
            if quoted_sub and not re.search(r"\b(?:remember|save|note|retain|store)\b", quoted_sub.group(1), re.IGNORECASE):
                if re.search(r"\b(?:said|told|says|tells|claimed|asked)\b", quoted_sub.group(1), re.IGNORECASE):
                    return MemoryIntent(operation=MemoryOperation.UNKNOWN_OR_AMBIGUOUS, confidence=0.0)

        # --- Guard 3: Third-party mentions ---
        # e.g. "My friend's name is Charlie", "His name is David", "Her favorite color is red"
        if re.search(
            r"\b(?:my\s+(?:friend|colleague|coworker|brother|sister|boss|mother|father|partner|roommate|cousin|wife|husband|dog|cat)(?:'s)?|his|her|their)\s+(?:name|preference|favorite)\b",
            cleaned,
            re.IGNORECASE,
        ):
            return MemoryIntent(operation=MemoryOperation.UNKNOWN_OR_AMBIGUOUS, confidence=0.0)

        # Combined identity updates must be parsed as one deterministic command
        # so the name and the preferred form of address remain distinct fields.
        name_match = re.search(
            r"\b(?:my\s+name(?:\s+has\s+changed)?\s+is|set\s+my\s+name\s+to|change\s+my\s+name\s+to|overwrite\s+(?:this\s+)?my\s+name(?:\s+(?:is|to|with))?|overwrite\s+(?:this\s+)?my\s+name\s*[,.]\s*it\s+is)\s+([A-Za-z][A-Za-z'-]*)\b",
            cleaned,
            re.IGNORECASE,
        )
        address_match = re.search(
            r"\b(?P<negation>(?:don't|do\s+not|never|not|stop)\s+)?(?:(?:you|u)\s+can\s+)?(?:address\s+me\s+as|call\s+me|refer\s+to\s+me\s+as)\s+([A-Za-z][A-Za-z'-]*)\b",
            cleaned,
            re.IGNORECASE,
        )
        negated_address_instruction = re.search(
            r"\b(?:don't|do\s+not|never|shouldn't|should\s+not)\s+"
            r"(?:(?:want|wish|need|expect)\s+(?:you|u|people|anyone|anybody|someone)\s+to\s+)?"
            r"(?:call\s+me|address\s+me\s+as|refer\s+to\s+me\s+as)\b",
            cleaned,
            re.IGNORECASE,
        )
        if (
            name_match
            and address_match
            and not address_match.group("negation")
            and not negated_address_instruction
        ):
            name = name_match.group(1).strip().capitalize()
            address = address_match.group(2).strip().capitalize()
            invalid_names = {"ahh", "ahhh", "sir", "user", "creator"}
            invalid_addresses = {"ahh", "ahhh", "the", "a", "an", "not"}
            if name.lower() not in invalid_names and address.lower() not in invalid_addresses:
                return MemoryIntent(
                    operation=MemoryOperation.SET_IDENTITY_PROFILE,
                    category=MemoryCategory.IDENTITY.value,
                    new_name=name,
                    new_preferred_address=address,
                    confidence=1.0,
                )

        if name_match:
            name = name_match.group(1).strip().capitalize()
            if name.lower() not in {"ahh", "ahhh", "sir", "user", "creator"}:
                return MemoryIntent(
                    operation=MemoryOperation.SET_USER_NAME,
                    category=MemoryCategory.IDENTITY.value,
                    new_value=name,
                    confidence=0.98,
                )

        if re.fullmatch(
            r"(?:please\s+)?(?:change|update|overwrite)\s+(?:this\s+)?my\s+name[.!?]*",
            lower,
        ):
            return MemoryIntent(
                operation=MemoryOperation.SET_USER_NAME,
                category=MemoryCategory.IDENTITY.value,
                needs_clarification=True,
                clarification_prompt="What name would you like me to remember?",
                confidence=0.98,
            )

        # --- A. Preferred Address Operations ---

        # Conversational form: "You can address me as Sir."
        conversational_address_match = re.search(
            r"\b(?:you|u)\s+can\s+address\s+me\s+as\s+([A-Za-z][A-Za-z'-]*)\b",
            cleaned,
            re.IGNORECASE,
        )
        if conversational_address_match:
            candidate = conversational_address_match.group(1).strip().capitalize()
            if candidate.lower() not in {"ahh", "ahhh", "the", "a", "an", "not"}:
                return MemoryIntent(
                    operation=MemoryOperation.SET_PREFERRED_ADDRESS,
                    category=MemoryCategory.PREFERRED_ADDRESS.value,
                    new_value=candidate,
                    confidence=0.98,
                )

        # "What should you call me?", "How should you address me?"
        if re.search(r"\b(?:what\s+should\s+you\s+call\s+me|how\s+should\s+you\s+address\s+me|what\s+do\s+you\s+call\s+me)\b", lower):
            return MemoryIntent(
                operation=MemoryOperation.RETRIEVE_MEMORY,
                category=MemoryCategory.PREFERRED_ADDRESS.value,
                target_key="preferred_address",
                confidence=1.0,
            )

        # "Stop calling me Ahh", "Don't call me Ahh anymore"
        stop_call_match = re.search(r"\b(?:stop\s+calling\s+me|don'?t\s+call\s+me(?:\s+anymore)?)\s+([A-Za-z]+)\b", cleaned, re.IGNORECASE)
        if stop_call_match:
            bad_addr = stop_call_match.group(1).strip()
            return MemoryIntent(
                operation=MemoryOperation.DELETE_MEMORY,
                category=MemoryCategory.PREFERRED_ADDRESS.value,
                existing_value=bad_addr,
                target_key="preferred_address",
                confidence=0.95,
            )

        # "Replace my old preferred address with Sir"
        replace_addr_match = re.search(
            r"\breplace\s+(?:my\s+)?(?:old\s+)?(?:preferred\s+)?address(?:\s+with)?\s+([A-Za-z]+)\b",
            cleaned,
            re.IGNORECASE,
        )
        if replace_addr_match:
            new_addr = replace_addr_match.group(1).strip().capitalize()
            return MemoryIntent(
                operation=MemoryOperation.SET_PREFERRED_ADDRESS,
                category=MemoryCategory.PREFERRED_ADDRESS.value,
                new_value=new_addr,
                existing_value="old_preferred_address",
                confidence=0.98,
            )

        # "Always address me as Sir", "From now on, call me Sir", "Call me Sir", "Set my preferred address to Sir"
        set_addr_match = re.search(
            r"^(?:please\s+)?(?:(?:from\s+now\s+on,?\s+)?(?:always\s+)?(?:address\s+me\s+as|call\s+me|refer\s+to\s+me\s+as)|set\s+(?:my\s+)?preferred\s+address\s+to)\s+([A-Za-z]+)[\.!\?]?$",
            cleaned,
            re.IGNORECASE,
        )
        if set_addr_match:
            cand = set_addr_match.group(1).strip().capitalize()
            if cand.lower() not in {"ahh", "ahhh", "the", "a", "an", "not"}:
                return MemoryIntent(
                    operation=MemoryOperation.SET_PREFERRED_ADDRESS,
                    category=MemoryCategory.PREFERRED_ADDRESS.value,
                    new_value=cand,
                    confidence=0.98,
                )

        # "Forget my old preferred address", "Remove the preferred address record", "Delete preferred address", "Remove the address record"
        if re.search(r"\b(?:forget|delete|remove)\s+(?:the\s+)?(?:my\s+)?(?:old\s+)?(?:obsolete\s+)?(?:preferred\s+)?address(?:\s+record)?\b", lower):
            return MemoryIntent(
                operation=MemoryOperation.DELETE_MEMORY,
                category=MemoryCategory.PREFERRED_ADDRESS.value,
                target_key="preferred_address",
                confidence=0.98,
            )

        # --- B. User Identity (Name) Operations ---

        # "What is my name?", "Who am I?"
        if re.search(r"^(?:what\s+is\s+my\s+name|who\s+am\s+i|do\s+(?:you|u)\s+know\s+my\s+name)[\?!\.]*$", lower):
            return MemoryIntent(
                operation=MemoryOperation.RETRIEVE_MEMORY,
                category=MemoryCategory.IDENTITY.value,
                target_key="user_name",
                confidence=1.0,
            )

        # "My name is Rahul; remove conflicting names", "Set my name to Rahul and delete other names"
        name_conflict_match = re.search(
            r"\b(?:my name is|set my name to)\s+([A-Za-z]+)[;,]?\s*(?:and\s+)?(?:remove|delete)\s+(?:all\s+)?(?:the\s+)?(?:conflicting|other|alternative)\s+names?\b",
            cleaned,
            re.IGNORECASE,
        )
        if name_conflict_match:
            name = name_conflict_match.group(1).strip().capitalize()
            return MemoryIntent(
                operation=MemoryOperation.SET_USER_NAME,
                category=MemoryCategory.IDENTITY.value,
                new_value=name,
                existing_value="conflicting_names",
                confidence=1.0,
            )

        # "My name has changed to Rahul", "My name is Rahul", "Set my name to Rahul"
        set_name_match = re.search(
            r"^(?:please\s+)?(?:my\s+name\s+has\s+changed\s+to|my\s+name\s+is|the\s+name\s+is|set\s+my\s+name\s+to)\s+([A-Za-z]+)[\.!\?]?$",
            cleaned,
            re.IGNORECASE,
        )
        if set_name_match:
            name = set_name_match.group(1).strip().capitalize()
            if name.lower() not in {"ahh", "ahhh", "sir", "user", "creator"}:
                return MemoryIntent(
                    operation=MemoryOperation.SET_USER_NAME,
                    category=MemoryCategory.IDENTITY.value,
                    new_value=name,
                    confidence=0.98,
                )

        # "Remove all the names", "Delete all names"
        if re.search(r"^(?:please\s+)?(?:remove|delete)\s+(?:all\s+(?:the\s+)?names|everything\s+about\s+names)\b", lower):
            return MemoryIntent(
                operation=MemoryOperation.DELETE_MEMORY,
                category=MemoryCategory.IDENTITY.value,
                target_key="all_names",
                confidence=1.0,
            )

        # "List name records", "What names do you have"
        if re.search(r"\b(?:list\s+(?:active\s+and\s+historical\s+)?name\s+records|list\s+my\s+name\s+records|what\s+names\s+do\s+you\s+(?:have|remember))\b", lower):
            return MemoryIntent(
                operation=MemoryOperation.LIST_MEMORIES,
                category=MemoryCategory.IDENTITY.value,
                target_key="name_records",
                confidence=1.0,
            )

        # --- C. Interaction Rules Operations ---

        # "List my active rules", "What rules are currently active?", "What rules do you know"
        if re.search(r"^(?:what\s+rules\s+(?:are\s+currently\s+active|do\s+you\s+(?:have|know))|list\s+(?:my\s+)?(?:active\s+)?rules|show\s+(?:my\s+)?(?:active\s+)?rules|what\s+are\s+my\s+rules)[\?!\.]*$", lower):
            return MemoryIntent(
                operation=MemoryOperation.LIST_RULES,
                category=MemoryCategory.RULE.value,
                confidence=1.0,
            )

        # "Remove the rule associated with ahhh", "Remove the rule triggered by ahhh", "Delete the rule for ahhh"
        rule_del_match = re.search(
            r"\b(?:remove|delete|disable)\s+(?:the\s+)?(?:interaction\s+)?rule(?:\s+(?:associated\s+with|triggered\s+by|for|matching|about)|\s*:\s*|\s+)?\s*['\"]?([A-Za-z0-9_]+)['\"]?",
            cleaned,
            re.IGNORECASE,
        )
        if rule_del_match:
            trig = rule_del_match.group(1).strip()
            return MemoryIntent(
                operation=MemoryOperation.DELETE_RULE,
                category=MemoryCategory.RULE.value,
                target_key=trig,
                confidence=0.98,
            )

        # Rule creation using comprehensive pattern extractor
        rule_extracted = self._extract_interaction_rule(cleaned)
        if rule_extracted:
            trig, resp = rule_extracted
            return MemoryIntent(
                operation=MemoryOperation.CREATE_RULE,
                category=MemoryCategory.RULE.value,
                target_key=trig,
                new_value=resp,
                confidence=0.98,
            )

        # Incomplete / ambiguous rule creation check: e.g. "create a rule", "add a rule", "can you add a rule"
        # or rule creation attempt where trigger/response cannot be determined
        rule_intent_pattern = (
            r"\b(?:create|add|set|register|make)\s+(?:(?:a|an)\s+)?(?:new\s+)?(?:interaction\s+)?rule\b"
        )
        if re.search(rule_intent_pattern, cleaned, re.IGNORECASE):
            return MemoryIntent(
                operation=MemoryOperation.CREATE_RULE,
                category=MemoryCategory.RULE.value,
                needs_clarification=True,
                clarification_prompt="Could not identify rule trigger and response. Please clarify the trigger phrase and the desired response.",
                confidence=0.95,
            )

        # --- D. Memory Retrieval Operations ---

        # "What do you remember about me?", "What facts do you remember about me?", "List my saved facts"
        if re.search(r"^(?:what\s+(?:facts\s+)?do\s+you\s+remember(?:\s+about\s+me)?|list\s+(?:my\s+)?(?:saved\s+)?facts)[\?!\.]*$", lower):
            return MemoryIntent(
                operation=MemoryOperation.LIST_MEMORIES,
                category=MemoryCategory.FACT.value,
                confidence=1.0,
            )

        # "What preferences have I saved?", "What are my preferences?"
        if re.search(r"^(?:what\s+preferences\s+(?:have\s+i\s+saved|do\s+i\s+have|are\s+saved)|what\s+are\s+my\s+preferences)[\?!\.]*$", lower):
            return MemoryIntent(
                operation=MemoryOperation.LIST_MEMORIES,
                category=MemoryCategory.PREFERENCE.value,
                confidence=1.0,
            )

        # "Tell me what you remember about my projects", "What do you remember about my projects?"
        if re.search(r"\b(?:what\s+do\s+you\s+remember\s+about\s+(?:my\s+)?projects?|tell\s+me\s+what\s+you\s+remember\s+about\s+(?:my\s+)?projects?)\b", lower):
            return MemoryIntent(
                operation=MemoryOperation.RETRIEVE_MEMORY,
                category=MemoryCategory.PROJECT.value,
                target_key="projects",
                confidence=0.98,
            )

        # --- E. Memory Deletion Operations ---

        # "Delete the preference about dark mode", "Drop the preference regarding dark mode", "Forget that I like dark mode"
        del_pref_match = re.search(
            r"\b(?:delete|remove|forget|drop|wipe|erase|discard)\s+(?:the\s+)?(?:preference|fact)(?:\s+(?:about|regarding|for|on))?\s+([^.!?]+)",
            cleaned,
            re.IGNORECASE,
        )
        if del_pref_match:
            target = del_pref_match.group(1).strip()
            return MemoryIntent(
                operation=MemoryOperation.DELETE_MEMORY,
                category=MemoryCategory.PREFERENCE.value,
                target_key=target,
                confidence=0.95,
            )

        # Ambiguous deletion check: "Forget that", "Delete that", "Drop it", "Wipe everything", "Delete something"
        if re.search(r"^(?:please\s+)?(?:forget|delete|remove|drop|wipe|erase|discard|clear)(?:\s+(?:that|it|this|something|everything|a\s+memory|my\s+memory|fact|a\s+fact|memory|facts))?[\.!\?]?$", lower):
            return MemoryIntent(
                operation=MemoryOperation.DELETE_MEMORY,
                needs_clarification=True,
                clarification_prompt="Which specific memory or preference would you like me to delete?",
                confidence=0.95,
            )

        # Explicit forget instruction: "Forget that I prefer python", "Drop python", "Wipe my dark mode preference"
        forget_match = re.search(r"\b(?:forget|remove|drop|wipe|erase|discard)\s+(?:that\s+)?(.+)$", cleaned, re.IGNORECASE)
        if forget_match:
            raw_target = forget_match.group(1).strip()
            raw_target = re.sub(r"[\.!?]+$", "", raw_target).strip()
            # If target is ambiguous e.g. "something", "my memory", "a fact"
            if raw_target.lower() in {"something", "everything", "memory", "a memory", "my memory", "fact", "a fact", "that", "it", "this"}:
                return MemoryIntent(
                    operation=MemoryOperation.DELETE_MEMORY,
                    needs_clarification=True,
                    clarification_prompt="Which specific memory or preference would you like me to delete?",
                    confidence=0.90,
                )
            cleaned_target = re.sub(r"^(?:that\s+)?(?:i\s+(?:like|prefer|love)\s+)?", "", raw_target, flags=re.IGNORECASE).strip()
            if not cleaned_target:
                return MemoryIntent(
                    operation=MemoryOperation.DELETE_MEMORY,
                    needs_clarification=True,
                    clarification_prompt="Which specific memory or preference would you like me to delete?",
                    confidence=0.90,
                )
            return MemoryIntent(
                operation=MemoryOperation.DELETE_MEMORY,
                category=MemoryCategory.GENERAL.value,
                target_key=cleaned_target,
                confidence=0.95,
            )

        # Explicit remember instruction: "Remember that I like dark mode", "Retain that I prefer dark mode"
        remember_match = re.search(r"\b(?:remember|retain|store|record|save|note)(?:\s+that)?\s+(.+)$", cleaned, re.IGNORECASE)
        if remember_match:
            val = remember_match.group(1).strip()
            return MemoryIntent(
                operation=MemoryOperation.CREATE_MEMORY,
                category=MemoryCategory.FACT.value,
                new_value=val,
                confidence=0.95,
            )

        # Creator / Relationship declarations: "I built Jarvis myself", "I am your creator"
        creator_patterns = [
            r"\b(?:i\s+built\s+jarvis(?:\s+myself)?)\b",
            r"\b(?:i\s+(?:am\s+your|am\s+the|was\s+your)\s+creator)\b",
            r"\b(?:i\s+created\s+(?:you|u|jarvis))\b",
            r"\b(?:i\s+made\s+(?:you|u|jarvis))\b",
            r"\b(?:i\s+developed\s+(?:you|u|jarvis))\b",
        ]
        if any(re.search(pat, lower) for pat in creator_patterns):
            return MemoryIntent(
                operation=MemoryOperation.CREATE_MEMORY,
                category=MemoryCategory.IDENTITY.value,
                new_value=cleaned,
                confidence=0.98,
            )

        return MemoryIntent(operation=MemoryOperation.UNKNOWN_OR_AMBIGUOUS, confidence=0.0)

    def _extract_interaction_rule(self, text: str) -> Optional[tuple[str, str]]:
        """Extract (trigger, response) from natural language rule instructions deterministically."""
        cleaned = text.strip()

        # 1. Strip leading command prefixes
        prefix_pattern = (
            r"^(?:"
            r"(?:can|could|would)\s+(?:you|u)\s+(?:please\s+)?"
            r"|i\s+want\s+to\s+(?:please\s+)?"
            r"|let\'s\s+(?:please\s+)?"
            r"|please\s+"
            r")?"
            r"(?:create|add|set|register|make|have|put)\s+"
            r"(?:(?:a|an)\s+)?(?:new\s+)?(?:interaction\s+)?rule"
            r"(?:\s*:\s*|\s+that\s+|\s+where\s+|\s+like\s+|\s+such\s+that\s+|\s+so\s+that\s+|\s+)?"
        )
        working = re.sub(prefix_pattern, "", cleaned, flags=re.IGNORECASE).strip()

        # 2. Check for inverted rule creation (response first, condition second):
        # e.g., "create a rule that starts with Welcome aboard when I say join"
        # e.g., "start with hell yeah when I say ahh"
        # e.g., "makes you greet me with Good morning when I say morning"
        inv_match = re.search(
            r"^(?:(?:that\s+)?makes\s+you\s+|to\s+|(?:you|u)\s+(?:should|must)\s+)?"
            r"(?:"
            r"start\s+(?:a|the)\s+(?:convo|conversation)\s+with|"
            r"start\s+(?:convo|conversation)\s+with|"
            r"start\s+with|"
            r"starts\s+with|"
            r"begin\s+with|"
            r"begins\s+with|"
            r"reply\s+exactly\s+with|"
            r"reply\s+with|"
            r"reply\s+exactly|"
            r"reply|"
            r"respond\s+exactly\s+with|"
            r"respond\s+with|"
            r"respond\s+exactly|"
            r"respond|"
            r"say|"
            r"greet(?:\s+me)?\s+with|"
            r"greet(?:\s+me)?|"
            r"answer\s+with|"
            r"answer|"
            r"tell(?:\s+me)?"
            r")\s+"
            r"(?:['\"]([^'\"]+?)['\"]|(.+?))\s+"
            r"(?:when|if|whenever)\s+(?:i|user)\s+(?:say|send|type|text|write|enter)\s+"
            r"['\"]?([^\"'\.\?!]+?)['\"]?[\.!\?]?$",
            working,
            re.IGNORECASE,
        )
        if inv_match:
            resp = (inv_match.group(1) or inv_match.group(2) or "").strip()
            trig = (inv_match.group(3) or "").strip()
            if not inv_match.group(1):
                resp = re.sub(r"[\.!?]+$", "", resp).strip()
                resp = resp.strip("'\"")
            if trig and resp:
                return trig, resp

        # 3. Standard rule creation: condition first, response second:
        # e.g., "can u add a rule like if i say ti then u should start with hell yeah"
        # e.g., "If I say ahh then u should start a convo with hell yeah"
        # e.g., "When I say ahh, start a conversation with hell yeah."
        # e.g., "Whenever I type ahh, respond exactly with hell yeah."
        # e.g., "if I say launch, then u should start with \"All systems go!\""
        connector = (
            r"(?:,\s*(?:then\s+)?|\s+then\s+|\s*,\s*|\s+)"
            r"(?:(?:first\s+)?(?:you|u)\s+(?:should|must)\s+|please\s+)?"
            r"(?:"
            r"start\s+(?:a|the)\s+(?:convo|conversation)\s+with\s+|"
            r"start\s+(?:convo|conversation)\s+with\s+|"
            r"start\s+with\s+|"
            r"begin\s+with\s+|"
            r"reply\s+exactly\s+with\s+|"
            r"reply\s+with\s+|"
            r"reply\s+exactly\s+|"
            r"reply\s+|"
            r"respond\s+exactly\s+with\s+|"
            r"respond\s+with\s+|"
            r"respond\s+exactly\s+|"
            r"respond\s+|"
            r"say\s+|"
            r"greet(?:\s+me)?\s+with\s+|"
            r"greet(?:\s+me)?\s+|"
            r"answer\s+with\s+|"
            r"answer\s+|"
            r"tell(?:\s+me)?\s+"
            r")"
        )
        cond_match = re.search(
            r"^(?:if|when|whenever)\s+(?:i|user)\s+(?:say|send|type|text|write|enter)(?:\s+(?:you|u))?\s+"
            r"(.+?)" + connector + r"(.+)$",
            working,
            re.IGNORECASE,
        )
        if cond_match:
            raw_trig = cond_match.group(1).strip()
            raw_resp = cond_match.group(2).strip()

            # Clean trigger if it captured quotes or trailing "then"
            trig = re.sub(r"\s+then$", "", raw_trig, flags=re.IGNORECASE).strip()
            trig = trig.strip("'\"").strip()

            # Extract response, preserving quotes/casing/punctuation if quoted
            quoted_match = re.search(r"^['\"]([^'\"]+)['\"][\.!]?$", raw_resp)
            if quoted_match:
                resp = quoted_match.group(1)
            else:
                resp = raw_resp
                # Strip instruction prefixes that might have leaked into the response
                instruction_prefixes = [
                    r"^(?:then\s+)?(?:(?:you|u)\s+(?:should|must)\s+|please\s+)?(?:start\s+(?:a|the)\s+(?:convo|conversation)\s+with|start\s+(?:convo|conversation)\s+with|start\s+with|begin\s+with|reply\s+(?:with|exactly\s+with|exactly)?|respond\s+(?:with|exactly\s+with|exactly)?|say|tell(?:\s+me)?|answer(?:\s+with)?|greet(?:\s+me)?(?:\s+with)?)\s+",
                ]
                for ip in instruction_prefixes:
                    resp = re.sub(ip, "", resp, flags=re.IGNORECASE).strip()
                # Remove trailing sentence period or punctuation if unquoted
                resp = re.sub(r"[\.!?]+$", "", resp).strip()
                # Remove trailing "first" e.g., "hell yeah first" -> "hell yeah"
                resp = re.sub(r"\s+first$", "", resp, flags=re.IGNORECASE).strip()
                # Strip outer quotes if any remained
                resp = resp.strip("'\"")

            if trig and resp:
                return trig, resp

        return None

    def interpret_with_llm(self, user_input: str, conversation_context: str = "") -> MemoryIntent:
        """Call Qwen 3.5 structured output via Ollama to semantically classify memory intent."""
        if not hasattr(self.llm, "client") or not hasattr(self.llm.client, "chat"):
            raise AttributeError("Configured LLM client does not support structured Ollama chat calls")

        system_prompt = (
            "You are Jarvis' structured memory intent interpreter.\n"
            "Analyze the user's message and determine if it instructs an operation on persistent memory, identity, rules, or preferences.\n"
            "Operations:\n"
            "- SET_PREFERRED_ADDRESS: Change or set the form of address (e.g. 'Always address me as Sir', 'Call me Sir', 'From now on call me Sir').\n"
            "- SET_USER_NAME: Set user's actual name (e.g. 'My name is Rahul', 'My name has changed to Rahul').\n"
            "- SET_IDENTITY_PROFILE: Set both the user's actual name and preferred form of address when both are explicitly supplied in one message. Extract name into new_name and address into new_preferred_address.\n"
            "- CREATE_RULE: Create an interaction rule (e.g. 'When I say ahhh, reply exactly Hell yeah!!', 'Create a rule that greets me with Good morning when I say morning').\n"
            "- DELETE_RULE: Delete an interaction rule (e.g. 'Remove the rule associated with ahhh').\n"
            "- LIST_RULES: Show active rules (e.g. 'List my active rules', 'What rules are active?').\n"
            "- RETRIEVE_MEMORY: Look up a specific fact, identity detail, address, or project detail (e.g. 'What is my name?', 'What should you call me?', 'Tell me what you remember about my projects').\n"
            "- LIST_MEMORIES: List saved facts or preferences (e.g. 'What do you remember about me?', 'What preferences have I saved?').\n"
            "- DELETE_MEMORY: Delete/forget a saved fact, preference, or old address (e.g. 'Forget my old preferred address', 'Delete the preference about dark mode', 'Forget that I like dark mode' -> target_key='dark mode').\n"
            "- CREATE_MEMORY: Remember a fact (e.g. 'Remember that I like dark mode').\n"
            "- UNKNOWN_OR_AMBIGUOUS: Normal conversation or non-memory requests.\n"
            "IMPORTANT: Only set needs_clarification=true when the deletion or mutation target is completely missing/unspecified (e.g. 'Forget that' or 'Delete something' without saying what). If the user states what to forget (e.g. 'Forget that I like dark mode'), extract target_key='dark mode', set operation=DELETE_MEMORY, and set needs_clarification=false.\n"
            "Respond ONLY with valid JSON matching the schema."
        )

        prompt = f"User Request: {user_input}"
        if conversation_context:
            prompt = f"Recent Context:\n{conversation_context}\n\n{prompt}"

        # Request structured output via Ollama client
        response = self.llm.client.chat(
            model=self.llm.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            format=MemoryIntent.model_json_schema(),
            think=False,
            keep_alive="10m",
            options={"temperature": 0.0, "num_predict": 128},
        )

        content = self.llm._response_content(response)
        parsed = json.loads(content)
        return MemoryIntent.model_validate(parsed)


def has_memory_cues(text: str) -> bool:
    """Convenience module function to check memory cues."""
    return MemoryIntentInterpreter().has_memory_cues(text)
