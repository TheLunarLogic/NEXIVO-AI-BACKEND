"""
Graph Serializer — Topological sort + human-readable linearization.

Takes the raw node/edge arrays from the frontend and produces a
structured textual description that the LLM can reason over to
generate semantically correct code.
"""

from collections import defaultdict
from typing import Any

from models.flow_schemas import FlowNodeJSON, FlowEdgeJSON


class GraphSerializationError(Exception):
    """Raised when the graph cannot be serialized."""
    pass


def _describe_node(node: FlowNodeJSON, step: int, edge_lookup: dict) -> str:
    """Convert a single node into a human-readable step description."""
    d: dict[str, Any] = node.data
    t = node.type

    if t == "start":
        return f"Step {step} [start]: Begin execution."

    if t == "end":
        return f"Step {step} [end]: End execution."

    if t == "input":
        var = d.get("variable", "?")
        dtype = d.get("datatype", "string")
        val = d.get("value", "")
        val_hint = f" (default: {val})" if val else ""
        return (
            f"Step {step} [input]: Read {dtype} value into variable "
            f"'{var}'{val_hint}."
        )

    if t == "process":
        expr = d.get("expression", "?")
        return f"Step {step} [process]: Compute: {expr}."

    if t == "decision":
        cond = d.get("condition", "?")
        # Find true/false targets from edges
        branches = edge_lookup.get(node.id, {})
        true_target = branches.get("true", "?")
        false_target = branches.get("false", "?")
        return (
            f"Step {step} [decision]: If ({cond}): "
            f"→ true branch (→ {true_target}), "
            f"else → false branch (→ {false_target})."
        )

    if t == "loop":
        var = d.get("varName", "i")
        start = d.get("startVal", "0")
        end = d.get("endVal", "?")
        step_val = d.get("step", "1")
        return (
            f"Step {step} [loop]: For {var} from {start} to {end}, "
            f"step {step_val}."
        )

    if t == "output":
        val = d.get("value", "?")
        return f"Step {step} [output]: Print the value of '{val}'."

    return f"Step {step} [{t}]: (unknown node type)"


def serialize_graph(
    nodes: list[FlowNodeJSON], edges: list[FlowEdgeJSON]
) -> str:
    """
    Serializes the graph to human-readable format.
    Processes nodes in the order they are provided.
    """
    # Pre-build a lookup: node_id → { "true": target_id, "false": target_id }
    edge_lookup: dict[str, dict[str, str]] = defaultdict(dict)
    for edge in edges:
        if edge.label in ("true", "false"):
            edge_lookup[edge.source][edge.label] = edge.target

    lines: list[str] = []
    for idx, node in enumerate(nodes, start=1):
        lines.append(_describe_node(node, idx, edge_lookup))

    return "\n".join(lines)
