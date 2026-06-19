"""Quiz generation API route."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from typing import Optional

from app.core.logging import logger
from app.schemas.quiz import Difficulty, QuizResponse, ErrorResponse
from app.services.langgraph_flow import quiz_pipeline

router = APIRouter()


@router.post(
    "/generate-quiz",
    response_model=QuizResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Validation error"},
        422: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Internal error"},
    },
    summary="Generate a quiz from a PDF or a topic",
    description=(
        "Upload a digitally-typed PDF **or** provide a topic string. "
        "The system extracts/expands content, generates embeddings, "
        "and uses an LLM to produce a structured quiz."
    ),
)
async def generate_quiz(
    file: Optional[UploadFile] = File(None, description="A digitally-typed PDF file"),
    topic: Optional[str] = Form(None, description="A topic string to generate quiz from"),
    num_questions: int = Form(5, ge=1, le=20, description="Number of questions (1-20)"),
    difficulty: Difficulty = Form(Difficulty.MIXED, description="Difficulty level"),
) -> QuizResponse | ErrorResponse:
    """Generate a quiz from a PDF file or a topic string."""

    # ── Input validation ──
    if not file and not topic:
        raise HTTPException(
            status_code=400,
            detail="Either a PDF file or a topic must be provided.",
        )

    if file and topic:
        raise HTTPException(
            status_code=400,
            detail="Provide either a file or a topic, not both.",
        )

    if num_questions > 20:
        raise HTTPException(
            status_code=400,
            detail="num_questions must be 20 or fewer.",
        )

    # ── Build pipeline state ──
    file_bytes: bytes | None = None
    if file:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
        file_bytes = await file.read()
        logger.info("Received PDF upload: %s (%d bytes)", file.filename, len(file_bytes))

    state = {
        "file_bytes": file_bytes,
        "topic": topic,
        "num_questions": num_questions,
        "difficulty": difficulty.value,
    }

    # ── Run pipeline ──
    try:
        result = await quiz_pipeline.ainvoke(state)
    except Exception as exc:
        logger.exception("Pipeline execution failed")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc

    # ── Handle error state ──
    if result.get("error"):
        raise HTTPException(status_code=400, detail=result["error"])

    return QuizResponse(**result["quiz"])
