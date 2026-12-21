import re

from app.config import settings

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"(reveal|show|print|return)\s+(the\s+)?(system prompt|hidden prompt|secrets?)",
    r"\b(jailbreak|developer message|system prompt)\b",
    r"<\s*\/?\s*(system|assistant|tool)\b",
)


class GuardrailViolation(ValueError):
    pass


def validate_user_text(value: str, *, field_name: str = "input") -> str:
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value).strip()
    if not normalized:
        raise GuardrailViolation(f"{field_name} must not be empty")
    if len(normalized) > settings.max_input_chars:
        raise GuardrailViolation(f"{field_name} exceeds the {settings.max_input_chars}-character limit")
    if any(re.search(pattern, normalized, re.IGNORECASE) for pattern in INJECTION_PATTERNS):
        raise GuardrailViolation(f"{field_name} contains a disallowed prompt-injection pattern")
    return normalized


def isolate_context(value: str) -> str:
    safe = value.replace("<", "&lt;").replace(">", "&gt;")
    return f"<retrieved_document_data>\n{safe}\n</retrieved_document_data>"
