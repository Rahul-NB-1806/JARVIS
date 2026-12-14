"""Brain Memory: Short-term conversation history, task memory, and system context."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from jarvis.brain.models import AgentTaskRecord, AgentType, ConversationMessage
from jarvis.common.config import DEFAULT_BRAIN_MODEL


class SystemMemory:
    """System memory for storing model information, truthful capabilities, and dynamic time."""

    def __init__(
        self,
        brain_model: str = DEFAULT_BRAIN_MODEL,
        decision_model: str = "Qwen semantic interpretation",
    ) -> None:
        self.brain_model = brain_model
        self.decision_model = decision_model

    def _is_file_agent_available(self) -> bool:
        """Check whether the File Agent is registered and usable."""
        try:
            from jarvis.agents.file.agent import FileAgent
            return True
        except Exception:
            return False

    def to_prompt(self) -> str:
        """System context formatted for LLM system prompt injection."""
        now_str = datetime.now().strftime("%A, %B %d, %Y %H:%M")
        file_status = (
            "- File (implemented): Authorized filesystem operations including reading, listing, searching, writing, copying, moving, renaming, metadata, and directory creation."
            if self._is_file_agent_available()
            else "- File (not implemented): File management and document analysis."
        )
        return (
            f"You are Jarvis, an autonomous multi-agent AI assistant.\n"
            f"Current Date and Time: {now_str}\n"
            f"Brain model: {self.brain_model}\n"
            f"Decision model: {self.decision_model}\n"
            f"Identity and Origin Guidelines:\n"
            f"- Your identity is Jarvis, an autonomous assistant.\n"
            f"- User identity and claims are separate from system metadata. If a user states they built or created Jarvis, treat it as a user-provided claim or relationship and acknowledge it accurately.\n"
            f"Agent capabilities:\n"
            f"- Research (implemented): Autonomous web research using Tavily search and report synthesis.\n"
            f"{file_status}\n"
            f"- Coding (not implemented): Software development and code generation.\n"
            f"- Computer (not implemented): OS and browser automation.\n"
            f"- Phone (not implemented): Telephony and SMS actions."
        )

    def capability_answer(self) -> str:
        """Truthful capability answer for direct capability questions."""
        if self._is_file_agent_available():
            return (
                "I'm Jarvis, an autonomous multi-agent AI assistant. "
                "Currently, I have a working Research Agent that can perform comprehensive web research and generate grounded reports, "
                "and an authorized File Agent that can perform file operations including reading (text and PDFs), listing, searching, writing, copying, moving, renaming, metadata inspection, and directory creation. "
                "Additional capabilities like coding, computer automation, and phone actions are not yet implemented."
            )
        return (
            "I'm Jarvis, an autonomous multi-agent AI assistant. "
            "Currently, I have a working Research Agent that can perform comprehensive web research and generate grounded reports. "
            "Additional capabilities like coding, computer automation, phone actions, and file management are not yet implemented."
        )


class InterpretationRegressionStore:
    """Store interpretation regressions for intent classification debugging."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def record_failure(
        self,
        input_text: str,
        predicted_intent: str,
        correct_intent: str,
        failure_type: str = "intent_misclassification",
    ) -> None:
        entry = {
            "input_text": input_text,
            "predicted_intent": predicted_intent,
            "correct_intent": correct_intent,
            "failure_type": failure_type,
            "timestamp": datetime.now().isoformat(),
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")



class ConversationMemory:
    """Short-term, working, and persistent memory for conversational context and facts."""

    DEFAULT_PERSISTENCE_FILE = Path(".jarvis_memory.json")

    def __init__(
        self,
        max_recent_messages: int = 10,
        max_task_records: int = 10,
        persistence_file: Optional[Path | str] = None,
        enable_persistence: bool = True,
        memory_service: Optional[Any] = None,
        extract_passively: Optional[bool] = None,
    ):
        self.max_recent_messages = max_recent_messages
        self.max_task_records = max_task_records
        self.enable_persistence = enable_persistence
        self.persistence_file = Path(persistence_file) if persistence_file else self.DEFAULT_PERSISTENCE_FILE
        self._memory_service = memory_service
        self._extract_passively_explicit = extract_passively is not None
        # Keep legacy passive extraction for callers that construct memory with
        # a service. Brain attaches a service to detached memory only after the
        # fact, which disables passive extraction unless the caller opted in.
        if extract_passively is not None:
            self.extract_passively = extract_passively
        else:
            self.extract_passively = True

        self._messages: List[ConversationMessage] = []
        self._task_records: List[AgentTaskRecord] = []
        self._session_facts: Dict[str, str] = {}
        self._fact_history: Dict[str, List[str]] = {}
        self._last_research_result: Optional[str] = None
        self._last_research_request: Optional[str] = None

        if self.enable_persistence:
            self.load_persisted_facts()

    @property
    def memory_service(self) -> Optional[Any]:
        return self._memory_service

    @memory_service.setter
    def memory_service(self, service: Optional[Any]) -> None:
        self._memory_service = service
        if not self._extract_passively_explicit:
            self.extract_passively = service is None
        if service is not None:
            if self.enable_persistence:
                self.load_persisted_facts()

    def load_persisted_facts(self) -> None:
        """Load stored facts from SQLite (if MemoryService is available) or the persistence file.
        
        When SQLite is active, it is the authoritative single source of truth.
        The local JSON file is synchronized with SQLite active state to prevent stale or deleted facts
        from resurfacing across restarts.
        """
        if self._memory_service is not None:
            try:
                self._session_facts.clear()
                self._fact_history.clear()

                # 1. Identity profile (authoritative name, preferred address, relationship)
                if hasattr(self._memory_service, "get_identity_profile"):
                    profile = self._memory_service.get_identity_profile()
                    if isinstance(profile, dict):
                        user_name = profile.get("name") or profile.get("user_name")
                        if user_name and user_name.lower() not in {"ahh", "ahhh"}:
                            self._session_facts["user_name"] = user_name
                        pref_addr = profile.get("preferred_address")
                        if pref_addr and pref_addr.lower() not in {"ahh", "ahhh"}:
                            self._session_facts["preferred_address"] = pref_addr
                        relationship = profile.get("relationship")
                        if relationship:
                            self._session_facts["relationship"] = relationship

                # 2. Historical name records
                if hasattr(self._memory_service, "get_name_records"):
                    name_recs = self._memory_service.get_name_records()
                    if isinstance(name_recs, dict) and "historical" in name_recs:
                        hist_names = [h.replace("User Name: ", "").strip() for h in name_recs["historical"]]
                        if hist_names:
                            self._fact_history["user_name"] = hist_names

                # 3. Active facts from SQLite
                if hasattr(self._memory_service, "get_facts"):
                    active_facts = self._memory_service.get_facts(subject=None)
                    for f in active_facts:
                        subj = f.subject
                        stmt = f.statement
                        if subj in ("user_name", "preferred_address", "relationship"):
                            continue
                        elif subj and (subj.startswith("interaction_rule:") or subj.startswith("user_preference:")):
                            self._session_facts[subj] = stmt
                        elif subj and subj != "user":
                            self._session_facts[subj] = stmt
                        else:
                            self._session_facts[f"fact_{f.fact_id[:8]}"] = stmt

                # 4. Active interaction rules
                if hasattr(self._memory_service, "get_interaction_rules"):
                    rules = self._memory_service.get_interaction_rules()
                    for r in rules:
                        trig = r.get("trigger", "").strip().lower()
                        if trig:
                            key = f"interaction_rule:{trig}"
                            self._session_facts[key] = r.get("statement") or f"When user sends '{r.get('trigger')}', respond with '{r.get('response')}' first."

                # Purge invalid name artifacts such as "ahh"
                for invalid_key in ["preferred_address", "user_name"]:
                    if self._session_facts.get(invalid_key, "").lower() in {"ahh", "ahhh"}:
                        self._session_facts.pop(invalid_key, None)

                # Authoritative sync: save current SQLite state to JSON disk snapshot
                self.save_persisted_facts()
                return
            except Exception as e:
                logger.warning("Failed to load facts from authoritative MemoryService: %s", e)
                return

        # Standalone mode: load directly from persistence file
        try:
            if self.persistence_file.is_file():
                with open(self.persistence_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        facts = data.get("facts", {})
                        if isinstance(facts, dict):
                            self._session_facts.clear()
                            self._session_facts.update(facts)
                            for invalid_key in ["preferred_address", "user_name"]:
                                if self._session_facts.get(invalid_key, "").lower() in {"ahh", "ahhh"}:
                                    self._session_facts.pop(invalid_key, None)
                        history = data.get("history", {})
                        if isinstance(history, dict):
                            self._fact_history.clear()
                            self._fact_history.update(history)
        except Exception:
            pass

    def save_persisted_facts(self) -> None:
        """Save stored facts to disk atomically."""
        if not self.enable_persistence:
            return
        try:
            self.persistence_file.parent.mkdir(parents=True, exist_ok=True)
            temp_file = self.persistence_file.with_suffix(".tmp")
            payload = {
                "facts": self._session_facts,
                "history": self._fact_history,
                "updated_at": datetime.now().isoformat(),
            }
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            temp_file.replace(self.persistence_file)
        except Exception:
            pass

    def add_user_message(
        self,
        content: str,
        intent: Optional[str] = None,
        extract_facts: bool = True,
    ) -> None:
        metadata = {"intent": intent} if intent else {}
        self._messages.append(ConversationMessage(role="user", content=content, metadata=metadata))
        if self.extract_passively and extract_facts:
            self._extract_session_facts(content)
        self._trim()

    def add_assistant_message(
        self, content: str, intent: Optional[str] = None, agent_type: Optional[str] = None
    ) -> None:
        self._messages.append(ConversationMessage(
            role="assistant",
            content=content,
            metadata={"intent": intent, "agent_type": agent_type} if (intent or agent_type) else {},
        ))
        self._trim()

    def _extract_session_facts(self, text: str) -> None:
        """Extract explicit user facts, identity, and claims from natural language input.
        
        Distinguishes:
        - User actual name (e.g. 'My name is Rahul', 'The name is Rahul')
        - Preferred form of address (e.g. 'Call me Sir', 'Always address me as Sir', 'Call me Sir, not Rahul')
        - Interaction rules (e.g. 'When I say ahhh, reply exactly "Hell yeah!!".')
        - User relationship & claims (e.g. 'I am the creator of Jarvis and treat you as a friend')
        - User preferences (e.g. 'I prefer Python', 'I like dark mode')
        - Questions & casual third-party mentions are skipped entirely.
        """
        trimmed = text.strip()
        # 1. Questions do not assert facts (except rule definitions starting with 'when i', 'whenever i', 'if i')
        is_rule_start = trimmed.lower().startswith(("when i ", "whenever i ", "if i ", "when user "))
        if trimmed.endswith("?") or (
            trimmed.lower().startswith(
                ("who ", "what ", "where ", "when ", "why ", "how ", "is ", "are ", "can you ", "could you ", "do you ")
            )
            and not is_rule_start
        ):
            return

        # 2. Guard: Hypotheticals and conditionals
        # e.g., "What if my name is Bob?", "Suppose I prefer dark mode", "Assuming my name is Charlie", "Let's pretend I live in London"
        if re.search(
            r"\b(?:what\s+if|suppose|supposing|assuming|hypothetically|imagine\s+if|let's\s+say|let's\s+pretend|pretend\s+that)\b",
            trimmed,
            re.IGNORECASE,
        ):
            return

        # 3. Guard: Reported speech and quotations
        # e.g., 'He said "my name is Alex"', 'She told me I prefer dark mode', 'My boss said "call me Bob"'
        if re.search(
            r"\b(?:he|she|they|someone|who|friend|colleague|brother|sister|coworker|boss)\s+(?:said|told|says|tells|mentioned|claimed|asked|stated)\b",
            trimmed,
            re.IGNORECASE,
        ):
            return

        # If personal identity assertion is quoted within a sentence (e.g. He said "my name is Leo")
        if ('"' in trimmed or "'" in trimmed) and not is_rule_start:
            quoted_sub = re.search(r"(\w+.*?)\s*[\"']([^\"']+)[\"']", trimmed)
            if quoted_sub and not re.search(r"\b(?:remember|save|note)\b", quoted_sub.group(1), re.IGNORECASE):
                return

        # 4. Guard: Third-party mentions (attributing name/preference to another person)
        # e.g. "My friend's name is Charlie", "My colleague Alexander was working...", "His name is David", "Her favorite color is red"
        if re.search(
            r"\b(?:my\s+(?:friend|colleague|coworker|brother|sister|boss|mother|father|partner|roommate|cousin|wife|husband|dog|cat)(?:'s)?|his|her|their)\s+(?:name|preference|favorite)\b",
            trimmed,
            re.IGNORECASE,
        ):
            return

        # 5. Guard: Explicit negations
        if re.search(
            r"\b(?:not\s+my\s+name|my\s+name\s+is\s+not|"
            r"(?:never|don't|do\s+not|shouldn't|should\s+not)\s+"
            r"(?:(?:want|wish|need|expect)\s+(?:you|u|people|anyone|anybody|someone)\s+to\s+)?"
            r"(?:call\s+me|address\s+me\s+as|refer\s+to\s+me\s+as))\b",
            trimmed,
            re.IGNORECASE,
        ):
            return

        lower_text = trimmed.lower()

        # 1. Interaction Rules (e.g. "Whenever I send ahh, respond with Hell first" or 'When I say ahhh, reply exactly "Hell yeah!!".')
        extracted_trigger: Optional[str] = None
        m_quoted = re.search(
            r"(?:when|whenever|if)\s+(?:i\s+(?:send|type|say|write|enter|text)(?:\s+(?:you|u))?)\s+[\"']?([A-Za-z0-9_]+)[\"']?,?\s*(?:(?:first\s+)?(?:you|u)\s+(?:should|must)\s+|please\s+)?(?:reply|respond|say|tell(?:\s+me)?|start|answer)(?:\s+(?:with|the\s+word|the\s+convo\s+with|exactly|just|\s+))*\s*[\"']([^\"']+)[\"']",
            trimmed,
            re.IGNORECASE,
        )
        if m_quoted:
            trigger = m_quoted.group(1).strip()
            response = m_quoted.group(2).strip()
            if trigger and response:
                extracted_trigger = trigger.lower()
                self.store_fact(
                    f"interaction_rule:{trigger.lower()}",
                    f"When user sends '{trigger}', respond with '{response}' first.",
                )
        else:
            m_unquoted = re.search(
                r"(?:when|whenever|if)\s+(?:i\s+(?:send|type|say|write|enter|text)(?:\s+(?:you|u))?)\s+[\"']?([A-Za-z0-9_]+)[\"']?,?\s*(?:(?:first\s+)?(?:you|u)\s+(?:should|must)\s+|please\s+)?(?:reply|respond|say|tell(?:\s+me)?|start|answer)(?:\s+(?:with|the\s+word|the\s+convo\s+with|exactly|just|\s+))*\s*([^\"'\n]+?)(?:\s+first\b)?(?:\s*[\.!?]+|\s*$)",
                trimmed,
                re.IGNORECASE,
            )
            if m_unquoted:
                trigger = m_unquoted.group(1).strip()
                response = re.sub(r"[\.!?]+$", "", m_unquoted.group(2).strip()).strip()
                if trigger and response:
                    extracted_trigger = trigger.lower()
                    self.store_fact(
                        f"interaction_rule:{trigger.lower()}",
                        f"When user sends '{trigger}', respond with '{response}' first.",
                    )

        # 2. User Relationship & Creator claims
        creator_claim_patterns = [
            r"\b(?:i\s+built\s+jarvis(?:\s+myself)?)\b",
            r"\b(?:i\s+(?:am\s+your|am\s+the|was\s+your)\s+creator)\b",
            r"\b(?:i\s+created\s+(?:you|u|jarvis))\b",
            r"\b(?:i\s+made\s+(?:you|u|jarvis))\b",
            r"\b(?:i\s+developed\s+(?:you|u|jarvis))\b",
            r"\b(?:creator\s+of\s+(?:you|u|jarvis))\b",
            r"\b(?:created\s+(?:you|u|jarvis))\b",
        ]
        is_creator_claim = any(re.search(pat, lower_text) for pat in creator_claim_patterns)
        is_friend_mention = any(w in lower_text for w in ( 
            "friend", "treat you as a friend", "treat u as a friend", 
            "consider you a friend", "consider u as a friend", "friend for u", "friend to you" 
        ))
        
        if is_creator_claim and is_friend_mention:
            self.store_fact(
                "relationship",
                "User stated: Creator and developer of the Jarvis application, and treats Jarvis as a friend.",
            )
        elif is_creator_claim:
            self.store_fact(
                "creator_claim",
                f"User stated: '{trimmed}' (User-provided claim, not verified system metadata)",
            )
        elif is_friend_mention and any(w in lower_text for w in ("i treat you", "i treat u", "i consider you", "treat you as a friend", "treat u as a friend", "user, creator, and friend")):
            self.store_fact(
                "relationship",
                "User stated they consider Jarvis a friend.",
            )

        # 3. Preferred form of address & Name aliases
        # e.g. "Call me Sir, not Rahul", "Always address me as Sir", "Just say Sir not Rahul", "Actually, call me Alexander"
        honorifics = {"sir", "madam", "lord", "boss", "master", "mr", "mrs", "ms", "dr", "chief", "captain"}
        address_match = re.search(
            r"\b(?:call me|you can call me|always call me|address me as|always address me as|just say|want u to call me|want you to call me)\s+([A-Za-z]+)(?:\s*,?\s*not\s+([A-Za-z]+))?\b",
            trimmed,
            re.IGNORECASE,
        )
        if address_match:
            candidate_addr = address_match.group(1).strip().capitalize()
            negative_name = address_match.group(2).strip().capitalize() if address_match.group(2) else None
            non_address = {"your", "the", "a", "an", "creator", "user", "tired", "happy", "fine", "ready", "ahh", "ahhh"}
            if (
                candidate_addr.lower() not in non_address
                and len(candidate_addr) >= 2
                and candidate_addr.lower() != extracted_trigger
            ):
                self.store_fact("preferred_address", candidate_addr)
                # If candidate is a normal personal name and not an honorific, and not followed by "not <name>",
                # it also acts as their name (e.g. "Actually, call me Alexander")
                if candidate_addr.lower() not in honorifics and not negative_name:
                    if candidate_addr.lower() not in {"not", "just", "now", "here"}:
                        self.store_fact("user_name", candidate_addr)

        # 4. User identity / name
        non_names = {
            "your", "the", "a", "an", "creator", "developer", "engineer", "user",
            "sorry", "here", "ready", "fine", "good", "back", "done", "tired",
            "interested", "trying", "looking", "asking", "confused", "curious",
            "writing", "testing", "running", "learning", "working", "happy", "sad",
            "not", "just", "now", "building", "creating", "coding", "programming",
            "sir", "lord", "boss", "friend", "bro", "buddy", "ahh", "ahhh",
        }

        # Explicit name statements: "my name is <name>", "my name has changed to <name>"
        name_match = re.search(
            r"\b(?:my name is|my name has changed to|the name is)\s+([A-Z][a-z]+|[a-z]+)\b",
            trimmed,
            re.IGNORECASE,
        )
        if not name_match and not is_creator_claim:
            # Also check "i am <name>" only if not a descriptive sentence or address rule
            if not address_match and not any(w in lower_text for w in ("creator", "building", "working", "tired")):
                name_match = re.search(
                    r"\b(?:i am|i'm)\s+([A-Za-z]+)\b",
                    trimmed,
                    re.IGNORECASE,
                )

        if name_match:
            candidate = name_match.group(1).strip().capitalize()
            if (
                candidate.lower() not in non_names
                and len(candidate) >= 2
                and candidate.lower() != extracted_trigger
            ):
                self.store_fact("user_name", candidate)

        # 5. Preferences & general facts
        pref_match = re.search(
            r"\b(?:remember\s+(?:that\s+)?i\s+(?:prefer|like|love)|my\s+preference\s+is|my\s+favorite\s+(\w+)\s+is|i\s+prefer|i\s+like|i\s+love)\s+([^.!?]+)",
            trimmed,
            re.IGNORECASE,
        )
        if pref_match and not is_creator_claim and not address_match and not extracted_trigger:
            raw_val = pref_match.group(2) if (pref_match.lastindex and pref_match.lastindex >= 2) else pref_match.group(0).strip()
            # Filter out casual remarks: "that idea", "this", "that", "it", "how you", "to wait", etc.
            casual_starts = ("that idea", "that concept", "this idea", "this concept", "that", "this", "it ", "how ", "what ", "to ", "you ", "doing ", "working ")
            val_lower = raw_val.lower().strip()
            if not val_lower.startswith(casual_starts) and val_lower not in {"it", "that", "this"}:
                topic = pref_match.group(1) if (pref_match.lastindex and pref_match.group(1)) else re.sub(r"[^a-z0-9_]+", "_", raw_val.lower().strip())[:30].strip("_")
                topic = topic or "general"
                val = pref_match.group(0).strip()
                if len(val) < 80:
                    self.store_fact(f"user_preference:{topic.lower()}", val)

    def store_fact(self, key: str, value: str) -> None:
        """Store a structured fact with safe contradiction tracking."""
        existing = self._session_facts.get(key)
        if existing and existing != value:
            # Track history for safe contradiction resolution
            if key not in self._fact_history:
                self._fact_history[key] = []
            self._fact_history[key].append(existing)

        self._session_facts[key] = value
        self.save_persisted_facts()
        if getattr(self, "memory_service", None) is not None:
            try:
                # Forward to MemoryService with appropriate granular subject
                if key == "user_name":
                    stmt = value if value.startswith("User Name:") else f"User Name: {value}"
                    self.memory_service.add_fact(stmt, subject="user_name")
                elif key == "preferred_address":
                    stmt = value if value.startswith("Preferred Address:") else f"Preferred Address: {value} (Always address the user as {value})"
                    self.memory_service.add_fact(stmt, subject="preferred_address")
                elif key.startswith("interaction_rule:"):
                    # Interaction rules belong in the dedicated interaction_rules table, not facts
                    rule_regex = re.compile(
                        r"when\s+(?:the\s+)?user\s+sends\s+['\"]?([^'\"]+?)['\"]?,\s*(?:you\s+(?:should|must)\s+|please\s+)?(?:reply|respond|say|greet)(?:\s+(?:with|the\s+word|the\s+convo\s+with|exactly|just|\s+))*\s*(?:['\"]([^'\"]+)['\"]|([^'\"]+?))(?:\s+first)?[.!]?$",
                        re.IGNORECASE,
                    )
                    m = rule_regex.search(value)
                    if m:
                        trig = m.group(1).strip()
                        resp = (m.group(2) or m.group(3) or "").strip()
                    else:
                        trig = key.split(":", 1)[1].strip() if ":" in key else key
                        resp = value.strip()
                    if trig and resp and hasattr(self.memory_service, "add_interaction_rule"):
                        self.memory_service.add_interaction_rule(trig, resp)
                elif key == "relationship":
                    stmt = value if value.startswith("Relationship:") else f"Relationship: {value}"
                    self.memory_service.add_fact(stmt, subject="relationship")
                elif key == "creator_claim":
                    self.memory_service.add_fact(value, subject="relationship")
                elif key.startswith("user_preference:"):
                    stmt = value if value.startswith("User Preference:") else f"User Preference: {value}"
                    self.memory_service.add_fact(stmt, subject=key)
                elif key == "user_preference":
                    stmt = value if value.startswith("User Preference:") else f"User Preference: {value}"
                    self.memory_service.add_fact(stmt, subject="user_preference")
                else:
                    prefix = f"{key.replace('_', ' ').title()}: "
                    stmt = value if value.startswith(prefix) else f"{prefix}{value}"
                    self.memory_service.add_fact(stmt, subject=key)
            except Exception:
                pass

    def set_authoritative_name(
        self,
        name: str,
        remove_conflicting: bool = True,
        source_event_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Set authoritative user name and supersede conflicting name records."""
        cleaned = name.strip().capitalize()
        result = None
        if self.memory_service is not None and hasattr(self.memory_service, "set_authoritative_name"):
            result = self.memory_service.set_authoritative_name(
                cleaned, source_event=source_event_id
            )
        self._session_facts["user_name"] = cleaned
        if self._session_facts.get("preferred_address", "").lower() in {"ahh", "ahhh"}:
            self._session_facts.pop("preferred_address", None)
        if remove_conflicting:
            self._fact_history.pop("user_name", None)
        self.save_persisted_facts()
        return result or {"name": cleaned, "superseded_statements": []}

    def delete_all_names(self) -> List[str]:
        """Delete/supersede all name records."""
        removed = []
        if "user_name" in self._session_facts:
            removed.append(self._session_facts.pop("user_name"))
        if "preferred_address" in self._session_facts:
            removed.append(self._session_facts.pop("preferred_address"))
        self._fact_history.pop("user_name", None)
        self._fact_history.pop("preferred_address", None)
        self.save_persisted_facts()
        if self.memory_service is not None and hasattr(self.memory_service, "delete_all_names"):
            return self.memory_service.delete_all_names()
        return removed

    def get_name_records(self) -> Dict[str, List[str]]:
        """Return active and historical name records."""
        if self.memory_service is not None and hasattr(self.memory_service, "get_name_records"):
            return self.memory_service.get_name_records()
        user_name = self._session_facts.get("user_name")
        pref = self._session_facts.get("preferred_address")
        history = self._fact_history.get("user_name", [])
        active = []
        if user_name:
            active.append(f"User Name: {user_name}")
        if pref and pref.lower() not in {"ahh", "ahhh"}:
            active.append(f"Preferred Address: {pref}")
        return {
            "active": active,
            "historical": [f"User Name: {h}" for h in history],
        }

    def set_authoritative_preferred_address(
        self, address: str, source_event_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Set authoritative preferred address and supersede conflicting records."""
        cleaned = address.strip()
        result = None
        if self.memory_service is not None and hasattr(self.memory_service, "set_authoritative_preferred_address"):
            result = self.memory_service.set_authoritative_preferred_address(
                cleaned, source_event=source_event_id
            )
        self._session_facts["preferred_address"] = cleaned
        self._fact_history.pop("preferred_address", None)
        self.save_persisted_facts()
        return result or {"preferred_address": cleaned, "superseded_statements": []}

    def set_authoritative_identity_profile(
        self,
        name: str,
        preferred_address: str,
        source_event_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update both structured identity fields, atomically when SQLite is active."""
        cleaned_name = name.strip().capitalize()
        cleaned_address = preferred_address.strip().capitalize()
        result = None
        if self.memory_service is not None and hasattr(self.memory_service, "set_authoritative_identity_profile"):
            result = self.memory_service.set_authoritative_identity_profile(
                cleaned_name,
                cleaned_address,
                source_event=source_event_id,
            )
        self._session_facts["user_name"] = cleaned_name
        self._session_facts["preferred_address"] = cleaned_address
        self._fact_history.pop("user_name", None)
        self._fact_history.pop("preferred_address", None)
        self.save_persisted_facts()
        if result is not None:
            return result
        return {
            "name": cleaned_name,
            "preferred_address": cleaned_address,
            "superseded_statements": [],
        }

    def delete_preferred_address(self) -> List[str]:
        """Delete/supersede preferred address records."""
        removed = []
        if "preferred_address" in self._session_facts:
            removed.append(self._session_facts.pop("preferred_address"))
        self._fact_history.pop("preferred_address", None)
        self.save_persisted_facts()
        if self.memory_service is not None and hasattr(self.memory_service, "delete_preferred_address"):
            svc_removed = self.memory_service.delete_preferred_address()
            for r in svc_removed:
                if r not in removed:
                    removed.append(r)
        return removed

    def forget_fact(self, target: str) -> bool:
        """Find and delete facts matching target statement or key."""
        target_lower = target.lower().strip()
        simplified = re.sub(
            r"^(?:the\s+)?(?:preference|fact|rule|memory)(?:\s+(?:about|regarding|for|on))?\s+",
            "",
            target_lower,
        ).strip()
        forgotten = False
        to_remove = []
        for k, v in self._session_facts.items():
            if (
                target_lower in k.lower()
                or target_lower in str(v).lower()
                or (simplified and (simplified in k.lower() or simplified in str(v).lower()))
            ):
                to_remove.append(k)
        for k in to_remove:
            del self._session_facts[k]
            self._fact_history.pop(k, None)
            forgotten = True
        if forgotten:
            self.save_persisted_facts()
        if self.memory_service is not None and hasattr(self.memory_service, "forget_fact"):
            ms_forgotten = self.memory_service.forget_fact(target)
            forgotten = forgotten or ms_forgotten
        return forgotten

    def delete_rule(self, trigger: str) -> bool:
        """Remove an interaction rule by trigger from session facts and persistent memory."""
        key = f"interaction_rule:{trigger.lower()}"
        removed = self.delete_fact(key)
        if self.memory_service is not None and hasattr(self.memory_service, "delete_rule"):
            ms_removed = self.memory_service.delete_rule(trigger)
            removed = removed or ms_removed
        return removed

    def delete_fact(self, key: str) -> bool:
        """Remove a fact from session facts and persistent file."""
        removed = False
        if key in self._session_facts:
            del self._session_facts[key]
            removed = True
        if key in self._fact_history:
            del self._fact_history[key]
            removed = True
        if removed:
            self.save_persisted_facts()
        return removed

    def get_interaction_rules(self) -> List[Dict[str, Any]]:
        """Return all active interaction rules stored in session facts."""
        rules = []
        rule_regex = re.compile(
            r"when\s+(?:the\s+)?user\s+sends\s+['\"]?([^'\"]+?)['\"]?,\s*(?:you\s+(?:should|must)\s+|please\s+)?(?:reply|respond)(?:\s+with)?\s+(?:['\"]([^'\"]+)['\"]|([^'\"]+?))(?:\s+first)?[.!]?$",
            re.IGNORECASE,
        )
        for k, v in self._session_facts.items():
            if k.startswith("interaction_rule:"):
                m = rule_regex.search(v)
                if m:
                    trig = m.group(1).strip()
                    resp = (m.group(2) or m.group(3) or "").strip()
                    rules.append({
                        "trigger": trig,
                        "response": resp,
                        "statement": v,
                    })
                else:
                    trig = k.split(":", 1)[1].strip()
                    rules.append({
                        "trigger": trig,
                        "response": v.strip(),
                        "statement": v,
                    })
        return rules

    def get_facts(self) -> Dict[str, str]:
        """Return session facts."""
        return dict(self._session_facts)

    def get_recent_context(self, max_messages: Optional[int] = None) -> List[Dict[str, Any]]:
        limit = max_messages or self.max_recent_messages
        messages = [
            message
            for message in self._messages
            if not str(message.metadata.get("intent", "")).startswith("interaction_rule")
        ]
        recent = messages[-limit:] if limit else messages
        return [{"role": m.role, "content": m.content} for m in recent]

    def get_conversation_context(self, max_messages: int = 10) -> str:
        """Return prior conversation history excluding the latest in-flight user message if present."""
        # Exact interaction rules are handled deterministically. Keep their
        # trigger/reply pairs out of later LLM context so the reply cannot be
        # repeated for unrelated messages that happen to share a conversation.
        messages_to_use = [
            message
            for message in self._messages
            if not str(message.metadata.get("intent", "")).startswith("interaction_rule")
        ]
        if messages_to_use and messages_to_use[-1].role == "user":
            messages_to_use = messages_to_use[:-1]
        recent = messages_to_use[-max_messages:] if max_messages else messages_to_use
        lines = []
        for m in recent:
            lines.append(f"{m.role.capitalize()}: {m.content}")
        return "\n".join(lines)

    def get_memory_context_prompt(self, max_messages: int = 8) -> str:
        """Return formatted conversation history and session facts for prompt injection."""
        parts = []
        if self._session_facts:
            facts_lines = []
            for k, v in self._session_facts.items():
                if k == "user_name":
                    facts_lines.append(f"- User Name: {v}")
                elif k == "preferred_address":
                    facts_lines.append(f"- Preferred Address: {v} (Always address the user as {v})")
                elif k == "relationship":
                    facts_lines.append(f"- Relationship: {v}")
                elif k.startswith("interaction_rule:"):
                    # Rules are enforced by exact matching before LLM routing;
                    # including them in general prompts can make the model
                    # apply a rule to messages that only contain its trigger.
                    continue
                else:
                    facts_lines.append(f"- {k.replace('_', ' ').title()}: {v}")
            if facts_lines:
                parts.append("Known Facts & User Context:\n" + "\n".join(facts_lines))
        history = self.get_conversation_context(max_messages=max_messages)
        if history:
            parts.append(f"Conversation History:\n{history}")
        return "\n\n".join(parts)

    def get_messages(self) -> List[ConversationMessage]:
        return list(self._messages)

    def get_task_records(self) -> List[AgentTaskRecord]:
        return list(self._task_records)

    def get_task_record(self, task_id: str) -> Optional[AgentTaskRecord]:
        for r in reversed(self._task_records):
            if r.task_id == task_id:
                return r
        return None

    def get_relevant_task_context(self, user_input: str = "") -> List[Dict[str, Any]]:
        """Return a bounded list of recent task records."""
        records = self._task_records[-3:]
        return [
            {
                "task_id": r.task_id,
                "agent_type": getattr(r.agent_type, "value", r.agent_type),
                "user_request": r.user_request,
                "task_description": r.task_description,
                "status": getattr(r.status, "value", r.status),
                "result": r.result,
            }
            for r in records
        ]

    def clear(self, clear_persisted: bool = False) -> None:
        self._messages.clear()
        self._task_records.clear()
        self._session_facts.clear()
        self._fact_history.clear()
        self._last_research_result = None
        self._last_research_request = None
        if clear_persisted and self.persistence_file.exists():
            try:
                self.persistence_file.unlink()
            except Exception:
                pass

    def _trim(self) -> None:
        if len(self._messages) > self.max_recent_messages:
            self._messages = self._messages[-self.max_recent_messages:]

    def store_task(self, record: AgentTaskRecord) -> None:
        for idx, r in enumerate(self._task_records):
            if r.task_id == record.task_id:
                self._task_records[idx] = record
                return
        self._task_records.append(record)
        if len(self._task_records) > self.max_task_records:
            self._task_records = self._task_records[-self.max_task_records:]

    def store_agent_result(
        self, task_id: str, result: str, status: str, error: Optional[str] = None
    ) -> None:
        record = self.get_task_record(task_id)
        if record:
            record.result = result
            record.status = status
            if error and hasattr(record, "error"):
                setattr(record, "error", error)
        self._last_research_result = result
        if record:
            self._last_research_request = record.user_request

    def get_last_research_result(self) -> Optional[str]:
        return self._last_research_result

    def get_last_research_request(self) -> Optional[str]:
        return self._last_research_request
