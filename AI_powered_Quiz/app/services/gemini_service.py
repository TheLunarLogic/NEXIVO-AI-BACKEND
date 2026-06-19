"""Legacy shim for Gemini service — redirects to llm_service.py."""

from app.services.llm_service import (
    expand_topic,
    generate_quiz,
    _extract_json,
)

# Re-export for backward compatibility with existing imports
__all__ = [
    "expand_topic",
    "generate_quiz",
    "_extract_json",
]
