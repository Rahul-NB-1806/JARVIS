"""
Report Synthesizer Component for DeepResearcher.

Uses DeepResearcher to synthesize the final research report from accumulated evidence,
strictly respecting user output constraints.
"""

import re
from typing import List, Optional, Dict
from research_models import (
    ResearchPlanModel,
    ResearchState,
    Source,
    OutputConstraints,
    OutputFormat,
)
from ollama_llm import OllamaResearchLLM, LLMResponse


SYNTHESIZER_SYSTEM_PROMPT = """You are the Report Synthesizer for Jarvis AI.

Your job is to create the final research report from accumulated evidence.

CRITICAL REQUIREMENTS:
1. Follow the user's output constraints EXACTLY
2. Only use information from the provided evidence
3. Cite sources using [Source N] format
4. Match the requested format and length

Output Format Rules:
- SINGLE_SENTENCE: Exactly ONE sentence. No bullet points, no headers.
- BULLET_POINTS: Exactly N bullet points (from max_bullets). No extra text.
- NUMBERED_LIST: Exactly N numbered items.
- COMPARISON_TABLE: Markdown table comparing subjects.
- PARAGRAPH: Normal paragraph(s) with citations.
- FREE_FORM: Structured report with sections.

Constraint Enforcement:
- max_sentences: Count sentences strictly. "X. Y. Z." = 3 sentences.
- max_bullets: Count bullet points. "- item" = 1 bullet.
- max_examples: Count examples given.
- concise: Be brief, prioritize key facts.
- detailed: Be comprehensive, include nuances.
- simple_language: Avoid jargon, explain terms.

Citation Format:
- Every factual claim must have [Source N] citation
- Use source IDs from the provided evidence
- Place citations at end of sentences

Structure for FREE_FORM / PARAGRAPH:
1. Direct answer to the question
2. Supporting evidence with citations
3. Sources section listing all used sources

For COMPARISON tasks:
- Include comparison table
- Highlight key differences
- No bias toward either subject

For PERSONAL_PREDICTION (no research):
- Return appropriate non-predictive response
- Acknowledge uncertainty
- Respect sentence/length constraints"""


class ReportSynthesizer:
    """Synthesizes final report from evidence using DeepResearcher."""

    def __init__(self, llm: OllamaResearchLLM):
        self.llm = llm

    def synthesize(
        self,
        state: ResearchState,
        plan: ResearchPlanModel,
    ) -> str:
        """
        Generate final report respecting all output constraints.

        Returns formatted report string.
        """
        # Handle non-research tasks directly
        if not plan.research_required:
            return self._generate_direct_response(state, plan)

        # Prepare evidence for synthesis
        evidence_text = self._prepare_evidence_for_synthesis(state)

        # Build prompt with explicit constraints
        constraints = state.constraints
        constraint_instructions = self._build_constraint_instructions(constraints)

        prompt = f"""Synthesize the final research report.

ORIGINAL TASK: "{state.task}"
TASK TYPE: {plan.task_type}
SUBJECT: {plan.subject}
USER INTENT: {plan.user_intent}

OUTPUT CONSTRAINTS (MUST FOLLOW EXACTLY):
{constraint_instructions}

EVIDENCE (use ONLY this information):
{evidence_text}

SOURCES AVAILABLE:
{self._format_sources_list(state.sources)}

Generate the final report now."""

        response: LLMResponse = self.llm.generate_text(
            prompt=prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            temperature=0.2,
        )

        # Post-process to enforce constraints if needed
        return self._enforce_constraints(response, constraints)

    def _generate_direct_response(self, state: ResearchState, plan: ResearchPlanModel) -> str:
        """Generate response for non-research tasks (predictions, creative, advice)."""
        task_type = plan.task_type.upper() if isinstance(plan.task_type, str) else str(plan.task_type).upper()
        constraints = state.constraints

        if task_type == "PERSONAL_PREDICTION":
            base = (
                "I cannot predict your personal future. Outcomes depend on your unique "
                "circumstances, skills, effort, and factors no external source can determine. "
                "Focus on actionable steps within your control."
            )
        elif task_type == "CREATIVE":
            base = (
                "Creative writing requests are outside my scope as a research agent. "
                "I specialize in gathering and synthesizing factual information from authoritative sources."
            )
        elif task_type == "OPINION_ADVICE":
            base = (
                "Advice requests are subjective and depend on your specific context. "
                "For personalized guidance, consult mentors or professionals in your field "
                "who can evaluate your unique situation."
            )
        elif task_type == "SUMMARIZATION":
            base = (
                "Summarization requires source material. Please provide the text or URL "
                "you'd like me to summarize."
            )
        else:
            base = "This request does not require web research."

        # Apply constraints
        return self._enforce_constraints_on_text(base, constraints)

    def _build_constraint_instructions(self, constraints: OutputConstraints) -> str:
        """Build explicit constraint instructions for the prompt."""
        lines = []

        if constraints.max_sentences is not None:
            lines.append(f"- MAX SENTENCES: Exactly {constraints.max_sentences} sentence(s). Count periods.")
        if constraints.max_bullets is not None:
            lines.append(f"- MAX BULLETS: Exactly {constraints.max_bullets} bullet point(s). Format as '- item'")
        if constraints.max_examples is not None:
            lines.append(f"- MAX EXAMPLES: Exactly {constraints.max_examples} example(s)")
        if constraints.max_words is not None:
            lines.append(f"- MAX WORDS: Approximately {constraints.max_words} words")
        if constraints.format == OutputFormat.SINGLE_SENTENCE:
            lines.append("- FORMAT: Single sentence only. No bullets, no line breaks.")
        elif constraints.format == OutputFormat.BULLET_POINTS:
            lines.append("- FORMAT: Bullet points only. One fact per bullet.")
        elif constraints.format == OutputFormat.NUMBERED_LIST:
            lines.append("- FORMAT: Numbered list (1., 2., 3.)")
        elif constraints.format == OutputFormat.COMPARISON_TABLE:
            lines.append("- FORMAT: Markdown comparison table with headers")
        if constraints.concise:
            lines.append("- STYLE: Concise. Prioritize essential facts only.")
        if constraints.detailed:
            lines.append("- STYLE: Detailed. Include nuances, caveats, context.")
        if constraints.simple_language:
            lines.append("- LANGUAGE: Simple terms. Avoid jargon. Explain technical terms.")

        if not lines:
            lines.append("- FORMAT: Structured report with answer, evidence, and sources.")

        return "\n".join(lines)

    def _prepare_evidence_for_synthesis(self, state: ResearchState) -> str:
        """Prepare evidence text for synthesis."""
        if not state.findings:
            return "No research evidence available."

        # Group findings by source
        by_source = {}
        for finding in state.findings:
            match = re.search(r"\[Source\s+(\d+)\]", finding)
            if match:
                src_id = match.group(1)
                if src_id not in by_source:
                    by_source[src_id] = []
                by_source[src_id].append(finding)

        lines = []
        for src_id, findings in by_source.items():
            try:
                src = next((s for s in state.sources.values() if s.id == int(src_id)), None)
                src_title = src.title if src else f"Source {src_id}"
                src_url = src.url if src else ""
                lines.append(f"\n[Source {src_id}]: {src_title} ({src_url})")
                for f in findings:
                    # Remove citation tag for cleaner reading
                    clean = re.sub(r"\s*\[Source\s+\d+\]\s*$", "", f)
                    lines.append(f"  - {clean}")
            except ValueError:
                # Skip invalid source IDs
                continue

        return "\n".join(lines)

    def _format_sources_list(self, sources: Dict[str, Source]) -> str:
        """Format sources list for prompt."""
        lines = []
        for src in sorted(sources.values(), key=lambda s: s.id):
            lines.append(f"[Source {src.id}]: {src.title} - {src.url}")
        return "\n".join(lines)

    def _enforce_constraints(self, response: LLMResponse, constraints: OutputConstraints) -> str:
        """Post-process response to enforce constraints."""
        text = response.strip() if isinstance(response, str) else (response or "").strip()
        return self._enforce_constraints_on_text(text, constraints)

    def _enforce_constraints_on_text(self, text: str, constraints: OutputConstraints) -> str:
        """Apply constraint enforcement to text."""
        if not text:
            return text

        # Enforce max_sentences
        if constraints.max_sentences is not None:
            sentences = re.split(r"(?<=[.!?])\s+", text.strip())
            sentences = [s for s in sentences if s.strip()]
            if len(sentences) > constraints.max_sentences:
                text = " ".join(sentences[:constraints.max_sentences])

        # Enforce max_bullets
        if constraints.max_bullets is not None:
            lines = text.split("\n")
            bullets = []
            non_bullets = []
            for line in lines:
                if re.match(r"^\s*[-*]\s+", line) or re.match(r"^\s*\d+\.\s+", line):
                    bullets.append(line)
                else:
                    non_bullets.append(line)
            if len(bullets) > constraints.max_bullets:
                text = "\n".join(non_bullets + bullets[:constraints.max_bullets])

        return text.strip()


def create_synthesizer(llm: Optional[OllamaResearchLLM] = None) -> ReportSynthesizer:
    """Factory function to create ReportSynthesizer with default DeepResearcher LLM."""
    if llm is None:
        llm = OllamaResearchLLM()
    return ReportSynthesizer(llm)