"""Quiz output validation — schema enforcement, deduplication, correctness."""

from __future__ import annotations

from typing import Any

from app.core.logging import logger


def validate_quiz_output(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and clean the raw quiz JSON returned by the LLM.

    * Ensures the top-level ``quiz`` key exists and is a list.
    * Ensures every question has the required fields.
    * Removes duplicate questions (by question text).
    * Validates that ``answer`` is one of the ``options``.

    Returns the cleaned quiz dict.
    Raises ``ValueError`` on unrecoverable issues.
    """
    if "quiz" not in raw or not isinstance(raw["quiz"], list):
        raise ValueError("LLM output missing 'quiz' key or it is not a list")

    questions: list[dict[str, Any]] = raw["quiz"]
    valid: list[dict[str, Any]] = []
    seen_questions: set[str] = set()

    required_keys = {"question", "options", "answer", "explanation", "difficulty"}

    for idx, q in enumerate(questions):
        # ── Field presence ──
        missing = required_keys - set(q.keys())
        if missing:
            logger.warning("Question %d missing keys %s — skipped", idx, missing)
            continue

        # ── Options length ──
        if not isinstance(q["options"], list) or len(q["options"]) != 4:
            logger.warning("Question %d has %s options instead of 4 — skipped",
                           idx, len(q.get("options", [])))
            continue

        # ── Answer exact match or fallback ──
        # Check if exact match
        if q["answer"] not in q["options"]:
            # Fallback 1: did it just output A, B, C, or D?
            ans = q["answer"].strip().upper()
            if len(ans) == 1 and ans in "ABCD":
                idx_map = {"A": 0, "B": 1, "C": 2, "D": 3}
                q["answer"] = q["options"][idx_map[ans]]
                logger.info("Question %d: Auto-fixed single-letter answer '%s'", idx, ans)
            # Fallback 2: did options get prefixed with A:, B: but answer is exact text?
            else:
                option_matched = False
                for opt in q["options"]:
                    if q["answer"] in opt or opt in q["answer"]:
                        q["answer"] = opt
                        option_matched = True
                        logger.info("Question %d: Auto-fixed partial match answer", idx)
                        break
                
                if not option_matched:
                    logger.warning(
                        "Question %d answer '%s' not in options %s — skipped",
                        idx, q["answer"], q["options"],
                    )
                    continue

        # ── Difficulty normalization ──
        q["difficulty"] = q["difficulty"].lower()
        if q["difficulty"] not in {"easy", "medium", "hard"}:
            q["difficulty"] = "medium"

        # ── Dedup ──
        q_text = q["question"].strip().lower()
        if q_text in seen_questions:
            logger.info("Duplicate question at index %d — removed", idx)
            continue
        seen_questions.add(q_text)

        valid.append(q)

    if not valid:
        raise ValueError("No valid questions remained after validation")

    logger.info("Quiz validated: %d/%d questions passed", len(valid), len(questions))
    return {"quiz": valid}
