"""
Router for POST /api/generate-code

Validates the incoming flowchart, serializes it, calls the LLM,
and returns the structured response.
"""

import logging

from fastapi import APIRouter, HTTPException

from models.flow_schemas import GenerateCodeRequest, GenerateCodeResponse
from services.graph_serializer import serialize_graph, GraphSerializationError
from services.llm_service import generate_code_from_graph

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Code Generation"])


@router.post(
    "/generate-code",
    response_model=GenerateCodeResponse,
    summary="Convert a flowchart graph to executable source code",
    responses={
        422: {"description": "Validation error (bad nodes/edges/language)"},
        500: {"description": "Failed to parse LLM response"},
        502: {"description": "LLM service unavailable"},
    },
)
async def generate_code(request: GenerateCodeRequest) -> GenerateCodeResponse:
    # ── 1. Validate edge references & serialize the graph ──────────────
    try:
        serialized = serialize_graph(request.nodes, request.edges)
    except GraphSerializationError as exc:
        logger.warning("Graph validation failed: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc))

    logger.info(
        "Graph serialized — %d nodes, %d edges, language=%s",
        len(request.nodes),
        len(request.edges),
        request.language,
    )

    # ── 2. Call LLM via LiteLLM → Bedrock ──────────────────────────────
    try:
        result = generate_code_from_graph(request.language, serialized)
    except RuntimeError as exc:
        # LLM / Bedrock infrastructure failure
        raise HTTPException(status_code=502, detail=str(exc))
    except ValueError as exc:
        # LLM returned garbage that couldn't be parsed
        raise HTTPException(status_code=500, detail=str(exc))

    return GenerateCodeResponse(**result)
