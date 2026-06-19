"""LLM integration (AWS Bedrock via LiteLLM) — topic expansion and quiz generation."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any
import sys
import os

# Add root directory to sys.path to access the shared module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from shared.llm_provider import acompletion_with_fallback

from app.core.config import settings
from app.core.logging import logger

# Quiz generation can produce large JSON — generous timeout
_QUIZ_TIMEOUT = 90  # seconds


async def _call_llm(prompt: str) -> str:
    """Make a call to the centralized LiteLLM → Bedrock provider."""
    messages = [{"role": "user", "content": prompt}]
    try:
        response = await acompletion_with_fallback(
            messages=messages,
            temperature=settings.LLM_TEMPERATURE,
            timeout=_QUIZ_TIMEOUT,
        )
        return response["choices"][0]["message"]["content"]
    except Exception as exc:
        logger.error("LLM Provider failed: %s", exc)
        raise ValueError(f"Could not get response from LLM: {exc}")


# ── Topic expansion ─────────────────────────────────────────────────────────── #

TOPIC_EXPANSION_PROMPT = """\
You are a subject-matter expert. Given the topic below, produce comprehensive,
structured learning content that covers the key concepts, definitions,
important facts, and nuances. The content should be rich enough to generate
quiz questions from.

Topic: {topic}

Respond ONLY with the educational content — no meta-commentary.
"""


async def expand_topic(topic: str) -> str:
    """Use LLM to expand a short topic into structured learning content."""
    prompt = TOPIC_EXPANSION_PROMPT.format(topic=topic)

    for attempt in range(1, settings.LLM_MAX_RETRIES + 1):
        try:
            text = await _call_llm(prompt)
            text = text.strip()
            logger.info("Topic expanded (%d chars, attempt %d)", len(text), attempt)
            return text
        except Exception as exc:
            logger.warning("expand_topic attempt %d failed: %s", attempt, exc)
            if attempt == settings.LLM_MAX_RETRIES:
                raise RuntimeError(
                    f"Failed to expand topic after {settings.LLM_MAX_RETRIES} attempts"
                ) from exc
            await asyncio.sleep(2 ** attempt)

    return ""  # unreachable but keeps mypy happy


# ── Quiz generation ──────────────────────────────────────────────────────── #

QUIZ_PROMPT_TEMPLATE = """\
You are an expert educator and assessment designer.
Your task is to generate a high-quality quiz strictly based on the provided content.

RULES:
- Do NOT hallucinate facts
- Questions MUST come ONLY from the provided content
- Each question must test understanding, not trivial recall
- Ensure only ONE correct answer
- Distractors must be plausible but incorrect
- Provide a clear explanation for the correct answer
- Maintain difficulty level as instructed: {difficulty_instruction}
- {length_instruction}
- CRITICAL: Do NOT prefix the options with A, B, C, D (e.g., "Option Text", NOT "A: Option Text")
- CRITICAL: The `answer` string MUST exactly match one of the strings in the `options` array.

OUTPUT FORMAT (STRICT JSON ONLY, NO TEXT OUTSIDE JSON):
{{
  "quiz": [
    {{
      "question": "...",
      "options": ["First option", "Second option", "Third option", "Fourth option"],
      "answer": "First option",
      "explanation": "...",
      "difficulty": "easy|medium|hard"
    }}
  ]
}}

Generate exactly {num_questions} quiz questions based on the following content.

--- CONTENT ---
{content}
--- END CONTENT ---
"""

TOPIC_QUIZ_PROMPT_TEMPLATE = """\
You are an expert educator and assessment designer.
Your task is to generate a high-quality quiz about the following TOPIC using your internal knowledge.

RULES:
- Ensure questions are accurate and relevant to the topic
- Each question must test understanding, not trivial recall
- Ensure only ONE correct answer
- Distractors must be plausible but incorrect
- Provide a clear explanation for the correct answer
- Maintain difficulty level as instructed: {difficulty_instruction}
- {length_instruction}
- CRITICAL: Do NOT prefix the options with A, B, C, D
- CRITICAL: The `answer` string MUST exactly match one of the strings in the `options` array.

OUTPUT FORMAT (STRICT JSON ONLY, NO TEXT OUTSIDE JSON):
{{
  "quiz": [
    {{
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer": "...",
      "explanation": "...",
      "difficulty": "easy|medium|hard"
    }}
  ]
}}

Generate exactly {num_questions} quiz questions about the following topic.
Respond ONLY with a raw JSON object. Do NOT include markdown code blocks (```json), no explanations, and no text outside the JSON.

--- TOPIC ---
{topic}
--- END TOPIC ---
"""


def _extract_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from potentially wrapped LLM output."""
    text = text.strip()
    
    # 1. Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Try removing markdown fences if they exist
    # This handles ```json { ... } ``` or just ``` { ... } ```
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 3. Last resort: find the first '{' and the last '}'
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            json_str = text[start : end + 1]
            return json.loads(json_str)
    except Exception as e:
        logger.error("Final JSON extraction attempt failed: %s", e)

    raise ValueError("Could not extract valid JSON from LLM response")


async def generate_quiz(
    content: str,
    num_questions: int = 5,
    difficulty: str = "mixed",
    is_topic: bool = False,
) -> dict[str, Any]:
    """Call LLM (Bedrock) to generate a quiz and parse the JSON response."""
    
    # Truncate content to avoid token overflow (~120k char safety margin)
    max_content_chars = 120_000
    if len(content) > max_content_chars:
        content = content[:max_content_chars]
        logger.warning("Content truncated to %d chars to avoid token overflow", max_content_chars)
        
    difficulty_instruction = (
        f"All questions should be {difficulty} difficulty."
        if difficulty != "mixed"
        else "Include a mix of easy, medium, and hard questions."
    )

    # Determine question length constraint based on the number of questions requested
    if num_questions <= 5:
        length_instruction = "Make the questions short and concise."
    elif num_questions > 10:
        length_instruction = "Make the questions more shorter."
    else:
        length_instruction = "Keep the questions balanced in length."

    if is_topic:
        prompt = TOPIC_QUIZ_PROMPT_TEMPLATE.format(
            difficulty_instruction=difficulty_instruction,
            length_instruction=length_instruction,
            num_questions=num_questions,
            topic=content,
        )
    else:
        prompt = QUIZ_PROMPT_TEMPLATE.format(
            difficulty_instruction=difficulty_instruction,
            length_instruction=length_instruction,
            num_questions=num_questions,
            content=content,
        )

    for attempt in range(1, settings.LLM_MAX_RETRIES + 1):
        try:
            raw = await _call_llm(prompt)
            raw = raw.strip()
            parsed = _extract_json(raw)
            logger.info("Quiz generated (%d questions, attempt %d)",
                        len(parsed.get("quiz", [])), attempt)
            return parsed
        except json.JSONDecodeError as exc:
            logger.warning("JSON parse failed (attempt %d): %s", attempt, exc)
        except Exception as exc:
            logger.warning("generate_quiz attempt %d failed: %s", attempt, exc)

        if attempt < settings.LLM_MAX_RETRIES:
            await asyncio.sleep(min(2 ** attempt, 4))

    raise RuntimeError(
        f"Failed to generate a valid quiz after {settings.LLM_MAX_RETRIES} attempts"
    )
