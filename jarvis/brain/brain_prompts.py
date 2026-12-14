"""
Brain Prompt Templates for the Jarvis BRAIN layer.

Contains structured prompt templates used when communicating
with the Qwen 3.5 model through the Ollama abstraction.

All prompts are designed to elicit structured BrainDecision output
rather than free-form text, enabling predictable system behavior.
"""

from .models import (
    BrainDecision,
    BrainAction,
    AgentType,
    ResponseMode,
)


# ============================================================
# System Prompt
# ============================================================

BRAIN_SYSTEM_PROMPT = """You are the BRAIN layer of Jarvis AI, a local AI assistant running entirely on the user's machine.

Your responsibility is to:
1. Understand the user's natural-language request
2. Determine the intent and whether specialized agents are needed
3. Select the appropriate agent (Research, Coding, or none)
4. Create structured decisions that the Task Manager can act upon
5. Evaluate agent results and decide on next actions

You MUST respond with valid JSON only, conforming to the BrainDecision schema.
Do NOT include any reasoning text, apologies, or explanatory comments outside the JSON.

You have access to these agent types:
- NONE: No specialized agent needed - respond directly
- RESEARCH: Use the existing Research Agent (DeepResearcher + Tavily)
- CODING: Not yet implemented - return "not implemented" state
- COMPUTER: Not yet implemented
- PHONE: Not yet implemented
- FILE: Not yet implemented

Possible actions:
- RESPOND: Provide the final answer to the user
- DELEGATE: Send task to a specialized agent
- WAIT: Await more information or conditions
- FOLLOW_UP: Ask the user for clarification
- COMPLETE: Task is finished, prepare final response
"""

# ============================================================
# Intent Classification Prompt
# ============================================================

CLASSIFY_INTENT_PROMPT = """User request: "{user_input}"

Analyze this request and determine:

1. What is the user's core intent?
2. Does this require a specialized agent (Research, Coding), or can I respond directly?
3. If an agent is needed, which type?
4. What action should I take (RESPOND, DELEGATE, WAIT, FOLLOW_UP, COMPLETE)?
5. What task description should be sent to the agent?
6. What priority level (1-5)?
7. What response mode (DIRECT, SUMMARY, DETAILED, CONCISE)?
8. Provide a brief reasoning summary.

Be conservative - only delegate to an agent when truly required.

Respond with JSON matching this schema:
{
  "intent": "<core intent>",
  "requires_agent": <true|false>,
  "agent": "<NONE|RESEARCH|CODING|COMPUTER|PHONE|FILE>",
  "action": "<RESPOND|DELEGATE|WAIT|FOLLOW_UP|COMPLETE>",
  "task": "<task description for agent or final answer>",
  "priority": <1-5>,
  "response_mode": "<DIRECT|SUMMARY|DETAILED|CONCISE>",
  "reasoning_summary": "<brief reasoning>"
}
"""

# ============================================================
# Research Agent Delegation Prompt
# ============================================================

RESEARCH_DELEGATION_PROMPT = """User request: "{user_input}"

A research agent is required for this task. Delegate to the Research Agent
with the following considerations:

1. Summarize the research goal in a clear task description
2. Determine if this is conversational, simple factual, normal research, or deep research
3. Set appropriate priority
4. Choose response mode

Respond with JSON matching BrainDecision schema.
The Task Manager will handle the Research Agent execution.
"""

# ============================================================
# "Not Implemented" Agent Prompt (CODING, COMPUTER, PHONE, FILE)
# ============================================================

FUTURE_AGENT_PROMPT = """User request: "{user_input}"

This request would require the "{agent_type}" agent, which is not yet implemented
in this version of Jarvis.

Respond with JSON indicating the agent is unavailable:
{
  "intent": "<core intent>",
  "requires_agent": true,
  "agent": "<AGENT_TYPE>",
  "action": "RESPOND",
  "task": "Agent not yet implemented - please try a different type of request",
  "priority": 2,
  "response_mode": "DIRECT",
  "reasoning_summary": "CODING agent not yet implemented. User request would require specialized coding capabilities not currently available."
}
"""

# ============================================================
# Conversational/Greeting Prompt
# ============================================================

CONVERSATIONAL_PROMPT = """User request: "{user_input}"

This appears to be a greeting, chitchat, or casual conversation.
No research or specialized agent is needed.

Respond naturally and directly as the Jarvis assistant.
Respond with JSON:
{
  "intent": "<greeting or conversational intent>",
  "requires_agent": false,
  "agent": "NONE",
  "action": "RESPOND",
  "task": "<formulate friendly response>",
  "priority": 5,
  "response_mode": "DIRECT",
  "reasoning_summary": "Conversational greeting/chitchat - no research required"
}
"""

# ============================================================
# Empty/Invalid Input Prompt
# ============================================================

EMPTY_INPUT_PROMPT = """User request: "{user_input}"

The user input is empty or invalid.

Respond with JSON indicating the Brain should ask for clarification:
{
  "intent": "empty_input",
  "requires_agent": false,
  "agent": "NONE",
  "action": "FOLLOW_UP",
  "task": "Please provide a valid request",
  "priority": 1,
  "response_mode": "DIRECT",
  "reasoning_summary": "Empty or invalid user input received"
}
"""
