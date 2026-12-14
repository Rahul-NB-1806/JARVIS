"""
Research Data Models for the Autonomous Research Agent.

Structured data classes for ResearchPlan, ResearchEvaluation, ResearchState,
Claims, Sources, and components that flow through the research engine.
"""

import os
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Literal
from urllib.parse import urlparse
from pydantic import BaseModel, Field, ConfigDict


# ============================================================
# Enums (Python-side type safety)
# ============================================================

class LifecycleEvent(str, Enum):
    TASK_RECEIVED = "TASK_RECEIVED"
    RESEARCH_PLANNING = "RESEARCH_PLANNING"
    SEARCHING = "SEARCHING"
    ANALYZING = "ANALYZING"
    VALIDATING = "VALIDATING"
    MORE_RESEARCH_REQUIRED = "MORE_RESEARCH_REQUIRED"
    REPORT_GENERATION = "REPORT_GENERATION"
    TASK_COMPLETED = "TASK_COMPLETED"
    REPORT_SENT = "REPORT_SENT"


class ResearchMode(str, Enum):
    """Standardized Research Modes."""
    CONVERSATIONAL = "CONVERSATIONAL"       # Greetings/chitchat: "hi", "thanks", "what are you doing" — no research
    SIMPLE_FACTUAL = "SIMPLE_FACTUAL"       # Direct fact: "What is AWS?", "Who created Linux?"
    NORMAL_RESEARCH = "NORMAL_RESEARCH"     # Explanation: "How does RAG work?", "Explain AI agents in detail"
    DEEP_RESEARCH = "DEEP_RESEARCH"         # In-depth / comparison / multi-topic / 2000+ words


# Alias for backward compatibility
ResearchComplexity = ResearchMode


class ResearchStatus(str, Enum):
    """Standardized Research Execution Statuses."""
    NO_RESEARCH_REQUIRED = "NO_RESEARCH_REQUIRED"
    SUFFICIENT = "SUFFICIENT"
    LIMIT_REACHED = "LIMIT_REACHED"
    FAILED = "FAILED"
    # Legacy / detailed internal statuses (mapped cleanly to above in final output)
    MORE_RESEARCH_NEEDED = "MORE_RESEARCH_NEEDED"
    NO_MORE_USEFUL_RESEARCH = "NO_MORE_USEFUL_RESEARCH"
    SEARCH_FAILURE = "SEARCH_FAILURE"
    API_QUOTA_EXHAUSTED = "API_QUOTA_EXHAUSTED"
    PARTIAL_RESULT = "PARTIAL_RESULT"
    NOT_RESEARCHABLE = "NOT_RESEARCHABLE"


# Per-mode limits (Python-enforced safety caps)


class ResearchConstraints(BaseModel):
    max_rounds: int = 3
    max_model_calls: int = 8
    max_sources: int = 8
    tavily_max_results: int = 5
    max_words: Optional[int] = None
    timeout_seconds: float = 120.0


COMPLEXITY_LIMITS: Dict[ResearchMode, Dict[str, int]] = {
    ResearchMode.CONVERSATIONAL: {
        "max_rounds": 0,
        "max_sources": 0,
        "max_questions": 0,
        "max_model_calls": 0,
        "tavily_max_results": 0,
    },
    ResearchMode.SIMPLE_FACTUAL: {
        "max_rounds": 1,
        "max_sources": 5,
        "max_questions": 1,
        "max_model_calls": 2,       # synthesis only (planner is Python-side)
        "tavily_max_results": 5,
    },
    ResearchMode.NORMAL_RESEARCH: {
        "max_rounds": 2,
        "max_sources": 8,
        "max_questions": 3,
        "max_model_calls": 5,       # planner (1) + analysis (up to 2) + synthesis (1)
        "tavily_max_results": 5,
    },
    ResearchMode.DEEP_RESEARCH: {
        "max_rounds": 5,
        "max_sources": 15,
        "max_questions": 6,
        "max_model_calls": 15,
        "tavily_max_results": 8,
    },
}


# ============================================================
# Heuristic Classifiers (Pure Python, Zero LLM Call)
# ============================================================

def is_conversational(task: str) -> bool:
    """
    Detect greetings, chitchat, and conversational inquiries that require no research.
    Returns True for phrases like "hi", "hello", "hey", "hello what are you doing",
    "what are you doing?", "how are you?", "good morning", "thanks", "thank you", "bye".
    """
    if not task:
        return True
    lower = task.lower().strip()
    normalized = re.sub(r"[.!?;:,]+$", "", lower).strip()
    if not normalized:
        return True

    # Exact conversational phrases
    conversational_exact = {
        "hi", "hello", "hey", "hiya", "yo", "howdy", "greetings",
        "thanks", "thank you", "thx", "ty", "thanks a lot", "thank you so much",
        "good morning", "good afternoon", "good evening", "good night",
        "bye", "goodbye", "see you", "later", "take care",
        "ok", "okay", "yes", "no", "yeah", "yep", "nope", "sure", "cool",
        "great", "nice", "good", "fine", "perfect", "awesome",
        "how are you", "how are you doing", "how do you do", "how's it going", "how is it going",
        "what's up", "whats up", "how is your day",
        "what are you doing", "what're you doing", "what are you doing right now",
        "who are you", "what can you do", "what are your capabilities", "tell me about yourself",
        "hi there", "hey there", "hello there", "hello what are you doing", "hey what are you doing",
    }
    if normalized in conversational_exact:
        return True

    # Regex patterns for greetings combined with chitchat
    conversational_patterns = [
        r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening|day))\b.*(what\s+(are\s+you\s+doing|is\s+up|s\s+up)|how\s+(are\s+you|is\s+it\s+going|do\s+you\s+do)|howdy)",
        r"^(what\s+are\s+you\s+doing|how\s+are\s+you|how\s+is\s+it\s+going|what\s+is\s+up|whats\s+up)\b",
        r"^(thanks?|thank\s+you|goodbye|bye\s+bye|see\s+you)\b",
    ]
    for pat in conversational_patterns:
        if re.search(pat, normalized):
            return True

    # Check if starts with a greeting prefix and contains NO technical/research subject
    research_intent_indicators = (
        "what is ", "what are ", "who is ", "who founded ", "who created ", "who invented ",
        "when did ", "where is ", "why is ", "why did ", "which is ",
        "how does ", "how do ", "how to ", "how can ", "how is ",
        "explain ", "compare ", "define ", "describe ", "tell me about ",
        "list ", "analyze ", "difference between ", "research ", "summarize ",
        "in 1000", "in 5000", "in 10000", "words", "deep research", "analysis of"
    )

    greeting_prefixes = ("hi", "hello", "hey", "thanks", "thank", "good morning", "good afternoon", "good evening")
    words = normalized.split()
    if (
        len(words) <= 8
        and normalized.startswith(greeting_prefixes)
        and not any(k in lower for k in research_intent_indicators)
    ):
        return True

    return False


def classify_complexity(task: str) -> ResearchMode:
    """
    Pure-Python heuristic classifier for research mode / complexity.
    No LLM call.
    """
    if is_conversational(task):
        return ResearchMode.CONVERSATIONAL

    lower = task.lower().strip()
    words = lower.split()

    # Length-based mode upgrade: >= 2000 words requested -> DEEP_RESEARCH
    requested_words = extract_requested_output_words(task)
    if requested_words and requested_words >= 2000:
        return ResearchMode.DEEP_RESEARCH

    # Explicit deep research keywords
    if re.search(r"\b(deep research|comprehensive analysis|in-depth analysis|detailed comparison|comprehensive study|in-depth study)\b", lower):
        return ResearchMode.DEEP_RESEARCH

    # Comparison of multiple subjects
    if re.search(r"\b(compare|versus|vs\.?|trade-?offs?|pros and cons)\b", lower):
        return ResearchMode.DEEP_RESEARCH

    # "Difference between X and Y" with multiple entities
    if re.search(r"\bdifference between\b", lower) and " and " in lower:
        return ResearchMode.DEEP_RESEARCH

    # Enterprise + current-year analysis framing
    if re.search(r"\b(20\d{2})\b", lower) and re.search(
        r"\b(enterprise|production|at scale|strategy|evaluation)\b", lower
    ):
        if re.search(r"\b(compare|choose|select|best|evaluate|analysis)\b", lower):
            return ResearchMode.DEEP_RESEARCH

    # SIMPLE: short what-is / who-is / define questions
    if re.match(r"^(what (is|are)|who (is|founded|created|invented)|define)\b", lower):
        # Exclude questions that imply deeper investigation or multi-aspect technical explanation
        if not re.search(
            r"\b(how|why|advantages?|disadvantages?|benefits?|architecture|works?|mechanism|"
            r"difference|between|compared?|pros|cons|implementation|migration|in detail|detail|comprehensively)\b",
            lower,
        ):
            if len(words) <= 15:
                return ResearchMode.SIMPLE_FACTUAL

    # NORMAL: explanations of how things work / in detail / technical
    if re.search(r"\b(how (does|do)|explain how|explain|advantages? of|benefits of|architecture|mechanism|in detail)\b", lower):
        return ResearchMode.NORMAL_RESEARCH

    # NORMAL: longer what-is with additional context
    if re.match(r"^(what (is|are))\b", lower) and len(words) > 15:
        return ResearchMode.NORMAL_RESEARCH

    # Default for short definition-style
    if re.match(r"^(what (is|are))\b", lower) and len(words) <= 15:
        return ResearchMode.SIMPLE_FACTUAL

    return ResearchMode.NORMAL_RESEARCH


# Alias for classify_complexity
classify_mode = classify_complexity


class TaskType(str, Enum):
    """High-level task categorization."""
    FACTUAL = "FACTUAL"                    # "What is AWS?"
    DEFINITION = "DEFINITION"              # "Define RAG", "Explain what X is"
    TECHNICAL_EXPLANATION = "TECHNICAL_EXPLANATION"  # "How does X work?", "Explain X architecture"
    COMPARISON = "COMPARISON"              # "Compare X and Y"
    CURRENT_RESEARCH = "CURRENT_RESEARCH"  # "2026 trends", "latest developments"
    PERSONAL_PREDICTION = "PERSONAL_PREDICTION"  # "Will I get a job?"
    OPINION_ADVICE = "OPINION_ADVICE"      # "How should I prepare?"
    CREATIVE = "CREATIVE"                  # "Write a story"
    SUMMARIZATION = "SUMMARIZATION"        # "Summarize this"
    INVALID_OR_UNCLEAR = "INVALID_OR_UNCLEAR"


class OutputFormat(str, Enum):
    PARAGRAPH = "PARAGRAPH"
    BULLET_POINTS = "BULLET_POINTS"
    NUMBERED_LIST = "NUMBERED_LIST"
    COMPARISON_TABLE = "COMPARISON_TABLE"
    SINGLE_SENTENCE = "SINGLE_SENTENCE"
    FREE_FORM = "FREE_FORM"


# ============================================================
# Pydantic Models for Structured LLM Output
# ============================================================

class OutputConstraintsModel(BaseModel):
    """Output constraints extracted from user prompt."""
    max_sentences: Optional[int] = None
    max_bullets: Optional[int] = None
    max_examples: Optional[int] = None
    max_words: Optional[int] = None
    max_characters: Optional[int] = None
    concise: bool = False
    detailed: bool = False
    simple_language: bool = False
    format: str = "FREE_FORM"

    model_config = ConfigDict(use_enum_values=True)


class ResearchPlanModel(BaseModel):
    """Structured research plan generated by DeepResearcher."""
    original_task: str
    task_type: str
    research_required: bool = True
    user_intent: str
    subject: str
    requested_output_format: Any = Field(default_factory=dict)
    important_constraints: Any = Field(default_factory=list)
    research_questions: List[str] = Field(default_factory=list)
    search_strategy: str = Field(description="e.g., 'authoritative sources only', 'broad multi-angle', 'current year focus'")
    freshness_requirement: str = Field(description="e.g., 'current 2026', 'evergreen', 'historical'")
    expected_depth: str = "MODERATE"
    estimated_rounds: int = Field(default=2, ge=0, le=5)

    model_config = ConfigDict(use_enum_values=True)


class SourceModel(BaseModel):
    """Web source schema."""
    title: str
    url: str
    snippet: str
    domain: str = ""
    authority_score: float = 1.0


class ResearchEvaluationModel(BaseModel):
    """Research sufficiency evaluation."""
    status: str
    reason: str
    missing_information: Any = Field(default_factory=list)
    additional_research_needed: bool = False
    suggested_follow_up_questions: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)

    model_config = ConfigDict(use_enum_values=True)


class SearchQueriesModel(BaseModel):
    """Simplified search query output — Python handles counters, deduplication, timing."""
    search_queries: List[str] = Field(default_factory=list, description="Array of search query strings")


class FindingsModel(BaseModel):
    """Simplified findings output."""
    findings: List[str] = Field(default_factory=list, description="Array of finding strings with [Source N] citations")


class ResearchQuestionsModel(BaseModel):
    """Simplified research questions output for planner."""
    research_questions: List[str] = Field(default_factory=list, description="Array of 2-3 focused research questions")


class EvaluationSimpleModel(BaseModel):
    """Simplified evaluation output — status, reason, missing information."""
    status: str = Field(description="SUFFICIENT, MORE_RESEARCH_NEEDED, or LIMIT_REACHED")
    reason: str = Field(description="One-line justification")
    missing_information: List[str] = Field(default_factory=list, description="What is still missing if not sufficient")


# ============================================================
# Python Dataclasses (Internal State)
# ============================================================

@dataclass
class OutputConstraints:
    """Output constraints extracted from the user prompt."""
    max_sentences: Optional[int] = None
    max_bullets: Optional[int] = None
    max_examples: Optional[int] = None
    max_words: Optional[int] = None
    max_characters: Optional[int] = None
    concise: bool = False
    detailed: bool = False
    simple_language: bool = False
    format: OutputFormat = OutputFormat.FREE_FORM
    max_rounds: int = 2
    max_model_calls: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        parts = []
        if self.max_sentences is not None:
            parts.append(f"max_sentences={self.max_sentences}")
        if self.max_bullets is not None:
            parts.append(f"max_bullets={self.max_bullets}")
        if self.max_examples is not None:
            parts.append(f"max_examples={self.max_examples}")
        if self.max_words is not None:
            parts.append(f"max_words={self.max_words}")
        if self.max_characters is not None:
            parts.append(f"max_characters={self.max_characters}")
        if self.concise:
            parts.append("concise=True")
        if self.detailed:
            parts.append("detailed=True")
        if self.simple_language:
            parts.append("simple_language=True")
        if self.format != OutputFormat.FREE_FORM:
            parts.append(f"format={self.format.value}")
        return ", ".join(parts)


@dataclass
class ResearchConfig:
    """Configurable limits and settings for the research agent."""
    # Model settings
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "deepresearcher"))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))

    # Safety limits (Python-enforced, global caps)
    max_research_rounds: int = 5
    max_model_calls: int = 20
    max_searches_per_round: int = 3
    max_sources: int = 50
    max_execution_time_sec: float = 120.0
    max_output_chars: int = 50000
    tavily_cooldown_sec: float = 600.0

    # Budget thresholds
    light_words_threshold: int = 500
    normal_words_threshold: int = 2000
    deep_words_threshold: int = 5000

    def limits_for(self, complexity: ResearchMode, requested_words: Optional[int] = None) -> Dict[str, int]:
        """Get effective limits for a mode (clamped by global caps)."""
        base = COMPLEXITY_LIMITS.get(complexity, COMPLEXITY_LIMITS[ResearchMode.NORMAL_RESEARCH])
        max_rounds = base["max_rounds"]
        max_sources = base["max_sources"]
        max_questions = base["max_questions"]
        max_model_calls = base["max_model_calls"]

        # Long-form scaling: requested length >= 2000 words triggers bigger budget
        if requested_words and requested_words >= 2000 and complexity != ResearchMode.CONVERSATIONAL:
            scale = min(1.0 + (requested_words - 2000) / 6000.0, 3.0)  # 2000->1.0, 10000->~2.3
            max_sources = min(int(max_sources * scale) + 2, self.max_sources)
            max_rounds = min(max_rounds + 1, self.max_research_rounds)
            max_questions = min(max_questions + 1, 8)
            max_model_calls = min(max_model_calls + 3, self.max_model_calls)

        return {
            "max_rounds": min(max_rounds, self.max_research_rounds),
            "max_sources": min(max_sources, self.max_sources),
            "max_questions": max_questions,
            "max_model_calls": min(max_model_calls, self.max_model_calls),
            "tavily_max_results": base["tavily_max_results"],
            "requested_words": requested_words or 0,
            "long_form": bool(requested_words and requested_words >= 2000),
        }

    def __post_init__(self):
        if not self.tavily_api_key:
            self.tavily_api_key = os.environ.get("TAVILY_API_KEY", "")


@dataclass
class Source:
    """Represents a unique web source from grounding."""
    id: int
    title: str
    url: str
    snippet: str
    domain: str = ""
    authority_score: float = 1.0
    source_type: str = "web"
    round_discovered: int = 0
    evidence_extracted: List[str] = field(default_factory=list)
    grounding_metadata: Optional[Dict[str, Any]] = None

    def citation_tag(self) -> str:
        return f"[Source {self.id}]"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Finding:
    """Represents an extracted finding supported by evidence."""
    content: str
    source_ids: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Claim:
    """Represents a verified or evaluated claim extracted during research."""
    id: int
    text: str
    source_ids: List[int] = field(default_factory=list)
    supporting_sources_count: int = 0
    conflicting_sources: List[int] = field(default_factory=list)
    is_verified: bool = False
    confidence: float = 0.8
    uncertainty_note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchState:
    """Request-scoped state tracking for the autonomous research lifecycle."""
    task: str
    mode: ResearchMode = ResearchMode.NORMAL_RESEARCH
    complexity: ResearchMode = ResearchMode.NORMAL_RESEARCH  # alias for mode
    clean_task: str = ""
    subject: str = ""
    core_subject: str = ""  # alias for subject
    research_required: bool = True
    requires_search: bool = True  # alias for research_required
    requested_output_length: Optional[int] = None
    requested_output_words: Optional[int] = None  # alias
    requested_characters: Optional[int] = None
    actual_output_length: int = 0
    actual_characters: int = 0
    is_truncated: bool = False
    current_round: int = 0
    max_rounds: int = 5
    search_queries: List[str] = field(default_factory=list)
    executed_searches: List[str] = field(default_factory=list)  # alias
    sources: Dict[str, Source] = field(default_factory=dict)  # url -> Source
    findings: List[str] = field(default_factory=list)
    claims: List[Claim] = field(default_factory=list)
    verified_claims: List[Claim] = field(default_factory=list)
    research_gaps: List[str] = field(default_factory=list)
    unresolved_questions: List[str] = field(default_factory=list)  # alias
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    plan: Optional[ResearchPlanModel] = None
    constraints: OutputConstraints = field(default_factory=OutputConstraints)
    model_calls: int = 0
    tavily_calls: int = 0
    is_sufficient: bool = False
    status: ResearchStatus = ResearchStatus.PARTIAL_RESULT
    status_reason: str = ""
    stopped_early: bool = False
    agent_status: str = "IDLE"
    direct_response: str = ""
    final_report: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["sources"] = [s.to_dict() for s in self.sources.values()]
        data["claims"] = [c.to_dict() for c in self.claims]
        data["verified_claims"] = [c.to_dict() for c in self.verified_claims]
        data["plan"] = self.plan.model_dump() if self.plan else None
        data["constraints"] = self.constraints.to_dict()
        data["status"] = self.status.value if hasattr(self.status, 'value') else str(self.status)
        data["mode"] = self.mode.value if hasattr(self.mode, 'value') else str(self.mode)
        data["complexity"] = self.complexity.value if hasattr(self.complexity, 'value') else str(self.complexity)
        return data


@dataclass
class ResearchResult:
    """Structured research output returned to the Brain/Supervisor."""
    task: str
    report: str
    status: str
    sources: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    state: Dict[str, Any]
    mode: str = "NORMAL_RESEARCH"
    findings: List[str] = field(default_factory=list)
    claims: List[Dict[str, Any]] = field(default_factory=list)
    requested_output_length: Optional[int] = None
    requested_characters: Optional[int] = None
    actual_output_length: int = 0
    actual_characters: int = 0
    is_truncated: bool = False

    @property
    def answer(self) -> str:
        """Convenience property."""
        return self.report


# ============================================================
# Helpers: Deduplication & Extraction (Deterministic Python)
# ============================================================

def normalize_url(url: str) -> str:
    """Normalize URL for deduplication."""
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
        scheme = parsed.scheme.lower() or "https"
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = parsed.path.rstrip("/")
        # Filter tracking query parameters
        query_params = []
        if parsed.query:
            for q in parsed.query.split("&"):
                if not q.lower().startswith(("utm_", "fbclid=", "gclid=", "ref=")):
                    query_params.append(q)
        query = "&".join(query_params)
        normalized = f"{scheme}://{netloc}{path}"
        if query:
            normalized += f"?{query}"
        return normalized
    except Exception:
        return url.strip().lower().rstrip("/")


def normalize_title(title: str) -> str:
    """Normalize title for near-duplicate detection."""
    if not title:
        return ""
    # Search engines often append a publisher label that is not part of the
    # article title (for example, " - Wikipedia"). Ignore that suffix when
    # comparing titles returned by different sources.
    title = re.sub(r"\s+-\s+wikipedia\s*$", "", title, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^\w\s]", "", title.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_output_constraints(task: str) -> Tuple[OutputConstraints, str]:
    """
    Extract output constraints from user prompt using deterministic Python.
    Returns (constraints, clean_task).
    """
    constraints = OutputConstraints()
    working_task = task.strip()

    # Max sentences
    sent_match = re.search(
        r"(?:,\s*|\s+)(?:answer\s+in|in|make\s+it\s+in|keep\s+it\s+to)?\s*(one|1|two|2|three|3|single)\s+sentences?\??\b",
        working_task, re.IGNORECASE,
    )
    if sent_match:
        val = sent_match.group(1).lower()
        mapping = {"one": 1, "1": 1, "single": 1, "two": 2, "2": 2, "three": 3, "3": 3}
        constraints.max_sentences = mapping.get(val, 1)
        constraints.format = OutputFormat.SINGLE_SENTENCE
        working_task = working_task[:sent_match.start()] + working_task[sent_match.end():]

    # Max bullets / points
    bullet_match = re.search(
        r"(?:,\s*|\s+)(?:in|with|give\s+me)?\s*(\d+|one|two|three|four|five|six)\s+(?:points?|bullet\s*points?|bullets?)\??\b",
        working_task, re.IGNORECASE,
    )
    if bullet_match:
        val = bullet_match.group(1).lower()
        word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
        constraints.max_bullets = word_to_num.get(val, int(val) if val.isdigit() else 3)
        constraints.format = OutputFormat.BULLET_POINTS
        working_task = working_task[:bullet_match.start()] + working_task[bullet_match.end():]

    # Max examples
    ex_match = re.search(
        r"(?:,\s*|\s+)(?:give\s+me\s+)?(\d+|one|two|three|four|five)\s+examples?\??\b",
        working_task, re.IGNORECASE,
    )
    if ex_match:
        val = ex_match.group(1).lower()
        word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        constraints.max_examples = word_to_num.get(val, int(val) if val.isdigit() else 3)
        working_task = working_task[:ex_match.start()] + working_task[ex_match.end():]

    # Max characters — accept "within 5000 characters", "under 5000 chars", etc.
    chars_match = re.search(
        r"(?:,\s*|\s+)(?:in|under|within|using|with|of|about|around|approximately|roughly|nearly|"
        r"minimum(?:\s+of)?|at\s+most|at\s+least|no\s+(?:more|less)\s+than|"
        r"write|generate|create)?\s*(\d{1,7})[-\s,]*(?:characters?|chars?)\b",
        working_task, re.IGNORECASE,
    )
    if chars_match:
        constraints.max_characters = int(chars_match.group(1))
        working_task = working_task[:chars_match.start()] + working_task[chars_match.end():]

    # Max words — accept "in N words", "under N words", "using N words", etc.
    words_match = re.search(
        r"(?:,\s*|\s+)(?:in|under|within|using|with|of|about|around|approximately|roughly|nearly|"
        r"minimum(?:\s+of)?|at\s+least|no\s+(?:more|less)\s+than|"
        r"write|generate|create)?\s*(\d{1,7})[-\s,]*words?\b",
        working_task, re.IGNORECASE,
    )
    if words_match:
        constraints.max_words = int(words_match.group(1))
        working_task = working_task[:words_match.start()] + working_task[words_match.end():]

    # Concise / Short
    concise_match = re.search(
        r"\b(briefly|short\s+answer|in\s+short|concisely|quick\s+summary|tldr)\b",
        working_task, re.IGNORECASE,
    )
    if concise_match:
        constraints.concise = True
        constraints.format = OutputFormat.BULLET_POINTS
        working_task = working_task[:concise_match.start()] + working_task[concise_match.end():]

    # Detailed / Comprehensive
    detailed_match = re.search(
        r"\b(in\s+detail|in-depth|comprehensively|thoroughly|elaborate|detailed)\b",
        working_task, re.IGNORECASE,
    )
    if detailed_match:
        constraints.detailed = True
        working_task = working_task[:detailed_match.start()] + working_task[detailed_match.end():]

    # Simple language
    simple_match = re.search(
        r"\b(simply|simple\s+terms|plain\s+english|eli5|explain\s+like\s+i'?m\s+5)\b",
        working_task, re.IGNORECASE,
    )
    if simple_match:
        constraints.simple_language = True
        working_task = working_task[:simple_match.start()] + working_task[simple_match.end():]

    # Clean residual punctuation/whitespace
    clean_task = re.sub(r"\s+", " ", working_task).strip()
    clean_task = re.sub(r"^[,\-.:;]+|[,\-.:;]+$", "", clean_task).strip()

    return constraints, clean_task


def extract_requested_output_words(task: str) -> Optional[int]:
    """Extract only the requested output word-count. Returns None if not specified."""
    match = re.search(
        r"(?:in|under|within|using|with|of|about|around|approximately|roughly|nearly|"
        r"minimum(?:\s+of)?|at\s+least|no\s+(?:more|less)\s+than|"
        r"write|generate|create)?\s*(\d{1,7})[-\s,]*words?\b",
        task, re.IGNORECASE,
    )
    if match:
        return int(match.group(1))
    return None

def extract_requested_characters(task: str) -> Optional[int]:
    """Extract only the requested output character-count. Returns None if not specified."""
    match = re.search(
        r"(?:in|under|within|using|with|of|about|around|approximately|roughly|nearly|"
        r"minimum(?:\s+of)?|at\s+most|at\s+least|no\s+(?:more|less)\s+than|"
        r"write|generate|create)?\s*(\d{1,7})[-\s,]*(?:characters?|chars?)\b",
        task, re.IGNORECASE,
    )
    if match:
        return int(match.group(1))
    return None

def extract_requested_length(task: str) -> Optional[int]:
    """Alias for extract_requested_output_words."""
    return extract_requested_output_words(task)

def is_long_form(requested_words: Optional[int]) -> bool:
    """True if requested word count implies long-form output (>= 2000 words)."""
    return requested_words is not None and requested_words >= 2000



