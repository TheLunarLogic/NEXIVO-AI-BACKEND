"""
Pydantic models for the Flowchart-to-Code API.

Defines the exact request/response contract between the frontend canvas
and the backend code-generation pipeline.
"""

from pydantic import BaseModel, field_validator
from typing import Literal, Optional, Any


class FlowNodeJSON(BaseModel):
    """A single node in the flowchart graph."""
    id: str
    type: Literal["start", "end", "input", "process", "decision", "loop", "output"]
    data: dict[str, Any]


class FlowEdgeJSON(BaseModel):
    """A directed edge connecting two nodes."""
    source: str
    target: str
    label: Optional[str] = None  # "true" | "false" on decision branches


class GenerateCodeRequest(BaseModel):
    """Incoming request payload from the frontend."""
    nodes: list[FlowNodeJSON]
    edges: list[FlowEdgeJSON]
    language: Literal[
        "python", "javascript", "java", "c", "cpp", "typescript", "go", "rust"
    ]

    @field_validator("nodes")
    @classmethod
    def nodes_must_not_be_empty(cls, v: list[FlowNodeJSON]) -> list[FlowNodeJSON]:
        if not v:
            raise ValueError("nodes array must not be empty")
        return v


class GenerateCodeResponse(BaseModel):
    """Response returned to the frontend after LLM generation."""
    code: str
    explanation: str
    dryRun: str
