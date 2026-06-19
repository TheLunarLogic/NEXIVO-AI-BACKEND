"""Pydantic schemas for quiz request / response validation."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Difficulty(str, Enum):
    """Allowed difficulty levels."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    MIXED = "mixed"


# ---------- Request ---------- #


class QuizRequest(BaseModel):
    """Validated quiz generation request (built from form data in the route)."""

    topic: Optional[str] = None
    num_questions: int = Field(default=5, ge=1, le=20)
    difficulty: Difficulty = Difficulty.MIXED

    @field_validator("num_questions")
    @classmethod
    def cap_questions(cls, v: int) -> int:
        if v > 20:
            raise ValueError("num_questions must be 20 or fewer")
        return v


# ---------- Response ---------- #


class QuizQuestion(BaseModel):
    """A single quiz question."""

    question: str
    options: list[str] = Field(..., min_length=4, max_length=4)
    answer: str
    explanation: str
    difficulty: str


class QuizResponse(BaseModel):
    """Final quiz payload returned to the client."""

    quiz: list[QuizQuestion]


class ErrorResponse(BaseModel):
    """Standard error envelope."""

    error: str
