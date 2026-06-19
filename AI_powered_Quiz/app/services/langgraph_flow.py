"""LangGraph workflow — orchestrates the full quiz-generation pipeline."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.core.logging import logger
from app.services import (
    embedding_service,
    llm_service,
    pdf_service,
    quiz_service,
)


# ── State schema ─────────────────────────────────────────────────────────── #


class PipelineState(TypedDict, total=False):
    """Mutable state flowing through the graph."""

    # Inputs
    input_type: str           # "pdf" | "topic"
    file_bytes: bytes | None
    topic: str | None
    num_questions: int
    difficulty: str

    # Intermediates
    raw_text: str
    chunks: list[str]
    embeddings: list[list[float]]
    content_for_quiz: str

    # Output
    quiz: dict[str, Any]
    error: str | None


# ── Node functions ───────────────────────────────────────────────────────── #


async def input_node(state: PipelineState) -> PipelineState:
    """Detect whether the user supplied a PDF or a topic."""
    if state.get("file_bytes"):
        state["input_type"] = "pdf"
        logger.info("Input detected: PDF file")
    elif state.get("topic"):
        state["input_type"] = "topic"
        logger.info("Input detected: topic '%s'", state["topic"])
    else:
        state["error"] = "Either a PDF file or a topic must be provided."
    return state


async def validation_node(state: PipelineState) -> PipelineState:
    """Validate the PDF (only runs for PDF input)."""
    if state.get("error"):
        return state

    if state["input_type"] == "pdf":
        try:
            text = await pdf_service.validate_typed_pdf(state["file_bytes"])  # type: ignore[arg-type]
            state["raw_text"] = text
        except ValueError as exc:
            state["error"] = str(exc)
    return state


async def content_processing_node(state: PipelineState) -> PipelineState:
    """Extract + chunk (PDF) or expand (topic)."""
    if state.get("error"):
        return state

    if state["input_type"] == "pdf":
        cleaned = pdf_service.clean_text(state["raw_text"])
        state["chunks"] = pdf_service.chunk_text(cleaned)
        state["content_for_quiz"] = cleaned
    else:
        # Optimization: Skip expansion for topics, use direct topic-based prompt later
        state["content_for_quiz"] = state["topic"]
        state["chunks"] = []
    return state


async def embedding_node(state: PipelineState) -> PipelineState:
    """Generate embeddings and deduplicate chunks."""
    if state.get("error") or state.get("input_type") == "topic":
        return state

    try:
        embeddings = await embedding_service.generate_embeddings(state["chunks"])
        state["chunks"], state["embeddings"] = embedding_service.deduplicate_chunks(
            state["chunks"], embeddings
        )
        # Rebuild content from deduplicated chunks
        state["content_for_quiz"] = "\n\n".join(state["chunks"])
    except Exception as exc:
        logger.warning("Embedding step failed, continuing without dedup: %s", exc)
        # Non-fatal — we still have the original content
    return state


async def quiz_generation_node(state: PipelineState) -> PipelineState:
    """Call LLM (Bedrock) to generate the quiz."""
    if state.get("error"):
        return state

    try:
        raw_quiz = await llm_service.generate_quiz(
            content=state["content_for_quiz"],  # type: ignore[arg-type]
            num_questions=state.get("num_questions", 5),
            difficulty=state.get("difficulty", "mixed"),
            is_topic=(state["input_type"] == "topic"),
        )
        state["quiz"] = raw_quiz
    except Exception as exc:
        state["error"] = f"Quiz generation failed: {exc}"
    return state


async def output_validation_node(state: PipelineState) -> PipelineState:
    """Validate / clean the LLM quiz output."""
    if state.get("error"):
        return state

    try:
        state["quiz"] = quiz_service.validate_quiz_output(state["quiz"])
    except ValueError as exc:
        state["error"] = f"Quiz validation failed: {exc}"
    return state


async def output_node(state: PipelineState) -> PipelineState:
    """Final node — just passes through (state already contains quiz or error)."""
    return state


# ── Graph assembly ───────────────────────────────────────────────────────── #


def _should_continue(state: PipelineState) -> str:
    """Edge condition: stop early on error."""
    return "output_node" if state.get("error") else "continue"


def build_graph() -> StateGraph:
    """Construct and compile the LangGraph pipeline."""
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("input_node", input_node)
    graph.add_node("validation_node", validation_node)
    graph.add_node("content_processing_node", content_processing_node)
    graph.add_node("embedding_node", embedding_node)
    graph.add_node("quiz_generation_node", quiz_generation_node)
    graph.add_node("output_validation_node", output_validation_node)
    graph.add_node("output_node", output_node)

    # Entry point
    graph.set_entry_point("input_node")

    # Edges — linear with short-circuit on error
    graph.add_conditional_edges(
        "input_node",
        _should_continue,
        {"output_node": "output_node", "continue": "validation_node"},
    )
    graph.add_conditional_edges(
        "validation_node",
        _should_continue,
        {"output_node": "output_node", "continue": "content_processing_node"},
    )
    graph.add_conditional_edges(
        "content_processing_node",
        _should_continue,
        {"output_node": "output_node", "continue": "embedding_node"},
    )
    graph.add_conditional_edges(
        "embedding_node",
        _should_continue,
        {"output_node": "output_node", "continue": "quiz_generation_node"},
    )
    graph.add_conditional_edges(
        "quiz_generation_node",
        _should_continue,
        {"output_node": "output_node", "continue": "output_validation_node"},
    )
    graph.add_edge("output_validation_node", "output_node")
    graph.add_edge("output_node", END)

    return graph.compile()


# Pre-built compiled graph
quiz_pipeline = build_graph()
