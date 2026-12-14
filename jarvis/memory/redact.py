"""Secret and PII Redaction for Jarvis Memory."""

from __future__ import annotations

import re

# Compiled patterns for secret detection
PATTERNS = [
    # API keys with common prefixes
    (re.compile(r"\b(?:tvly|sk|ghp|gho|pat|xoxb|xoxp|npm|sec)[_-][a-zA-Z0-9_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    # General Key/Secret assignments
    (
        re.compile(
            r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key)\s*[:=]\s*['\"]?([a-zA-Z0-9_\-\.]{12,})['\"]?"
        ),
        r"\1: [REDACTED_SECRET]",
    ),
    # Password assignments
    (
        re.compile(r"(?i)\b(password|passwd|pwd)\s*[:=]\s*['\"]?([^\s,;\"']{4,})['\"]?"),
        r"\1: [REDACTED_PASSWORD]",
    ),
    # Bearer Tokens
    (
        re.compile(r"(?i)\bBearer\s+[a-zA-Z0-9_\-\.]{16,}\b"),
        "Bearer [REDACTED_TOKEN]",
    ),
    # OTP / Verification codes
    (
        re.compile(r"(?i)\b(otp|one[_-]?time[_-]?code|verification[_-]?code)\s*[:=]?\s*(\b\d{4,8}\b)"),
        r"\1: [REDACTED_OTP]",
    ),
    # Credit Card numbers (13 to 19 digits formatted with spaces/hyphens)
    (
        re.compile(r"\b(?:\d{4}[ -]?){3,4}\d{1,4}\b"),
        "[REDACTED_CARD_NUMBER]",
    ),
]


def redact_secrets(text: str) -> str:
    """Redact sensitive credentials, keys, passwords, and tokens from memory text."""
    if not text:
        return text

    redacted = text
    for pattern, replacement in PATTERNS:
        redacted = pattern.sub(replacement, redacted)

    return redacted
