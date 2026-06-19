"""Roadmap Generator API router.

Exposes /generate and /health endpoints.
The /generate response includes a `model_used` field indicating which
AI model served the request (bedrock).
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
from agents.learning_curriculum_workflow import LearningCurriculumWorkflow
import json

router = APIRouter()


class RoadmapRequest(BaseModel):
    learning_goal: str
    use_cache: Optional[bool] = False


@router.post("/generate")
async def generate_roadmap(request: RoadmapRequest):
    """
    Generate a personalized learning curriculum roadmap.

    Returns the full curriculum with per-week resources.
    The `model_used` field in the response indicates whether
    Gemini, Gemma, or both models were used during generation.
    """
    try:
        session_id = (
            f"api-roadmap-{request.learning_goal[:30].lower().replace(' ', '-')}"
        )
        workflow = LearningCurriculumWorkflow(
            session_id=session_id,
            debug_mode=False,
        )

        response = workflow.run_workflow(
            learning_goal=request.learning_goal,
            use_cache=request.use_cache,
        )

        if response and hasattr(response, "content") and response.content:
            content = response.content

            # If content is a string (unexpected), try to parse it
            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except json.JSONDecodeError:
                    return {
                        "error": "Invalid roadmap format returned",
                        "raw": content,
                        "model_used": "unknown",
                    }

            # Surface the error from the workflow if it bubbled up
            if isinstance(content, dict) and "error" in content:
                raise HTTPException(
                    status_code=500,
                    detail=content["error"],
                )

            # model_used is already embedded by the workflow;
            # add a top-level alias for convenience
            model_tag = content.get("model_used", "bedrock")

            return {
                "status": "success",
                "model_used": model_tag,
                "data": content,
            }

        raise HTTPException(
            status_code=500,
            detail="Failed to generate curriculum — workflow returned empty response",
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/health")
async def health():
    return {"status": "healthy", "service": "Roadmap Generator"}
