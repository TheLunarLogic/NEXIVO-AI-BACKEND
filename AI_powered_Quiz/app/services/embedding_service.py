"""Embedding service — generate embeddings via AWS Bedrock (LiteLLM) and deduplicate chunks."""

from __future__ import annotations

import asyncio
import os
import sys

# Add root directory to sys.path to access the shared module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

import litellm
import numpy as np

from app.core.config import settings
from app.core.logging import logger

# Bedrock embedding model
_EMBEDDING_MODEL = os.getenv(
    "BEDROCK_EMBEDDING_MODEL",
    "bedrock/amazon.titan-embed-text-v2:0",
)


async def _embed_single(text: str) -> list[float]:
    """Call LiteLLM embedding for a single text string via Bedrock."""
    response = await litellm.aembedding(
        model=_EMBEDDING_MODEL,
        input=[text],
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        aws_region_name=os.getenv("AWS_REGION", "us-east-1"),
    )
    return response["data"][0]["embedding"]


async def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts, with concurrency control."""
    semaphore = asyncio.Semaphore(5)  # limit concurrent requests

    async def _task(text: str) -> list[float]:
        async with semaphore:
            return await _embed_single(text)

    tasks = [_task(t) for t in texts]
    embeddings = await asyncio.gather(*tasks)

    logger.info("Generated embeddings for %d texts", len(embeddings))
    return list(embeddings)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def deduplicate_chunks(
    chunks: list[str],
    embeddings: list[list[float]],
    threshold: float | None = None,
) -> tuple[list[str], list[list[float]]]:
    """Remove near-duplicate chunks based on cosine similarity.

    Returns filtered (chunks, embeddings).
    """
    if threshold is None:
        threshold = settings.SIMILARITY_THRESHOLD

    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")

    keep_indices: list[int] = []
    for i in range(len(chunks)):
        is_dup = False
        for j in keep_indices:
            if cosine_similarity(embeddings[i], embeddings[j]) >= threshold:
                is_dup = True
                break
        if not is_dup:
            keep_indices.append(i)

    filtered_chunks = [chunks[i] for i in keep_indices]
    filtered_embeddings = [embeddings[i] for i in keep_indices]

    removed = len(chunks) - len(filtered_chunks)
    if removed:
        logger.info("Deduplicated %d/%d chunks (threshold=%.2f)",
                    removed, len(chunks), threshold)

    return filtered_chunks, filtered_embeddings
