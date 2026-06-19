import os
import logging
import asyncio
import time
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
load_dotenv()

import litellm

logger = logging.getLogger("llm_provider")

print("Using AWS KEY:", str(os.getenv("AWS_ACCESS_KEY_ID", ""))[:6])
print("Using REGION:", os.getenv("AWS_REGION"))

# ── Environment configuration ─────────────────────────────────────────────── #
LLM_MODEL = os.getenv("LLM_MODEL", "bedrock/google.gemma-3-12b-it")
TIMEOUT = int(os.getenv("LLM_TIMEOUT", "190"))
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))

# Basic token cap to prevent cost explosion
DEFAULT_MAX_TOKENS = 4096

def _build_kwargs(
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: Optional[int],
    timeout: Optional[int] = None,
    stream: bool = False,
) -> Dict[str, Any]:
    return {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens or DEFAULT_MAX_TOKENS,
        "timeout": timeout or TIMEOUT,
        "stream": stream,
        "aws_access_key_id": os.getenv("AWS_ACCESS_KEY_ID"),
        "aws_secret_access_key": os.getenv("AWS_SECRET_ACCESS_KEY"),
        "aws_region_name": os.getenv("AWS_REGION"),
    }

async def acompletion_with_fallback(
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    timeout: Optional[int] = None,
    stream: bool = False,
) -> Any:
    """
    Asynchronous litellm completion with retry logic (NO fallback models).
    Callers can override timeout (seconds) for heavier workloads.
    """
    kwargs = _build_kwargs(messages, temperature, max_tokens, timeout, stream)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.debug(f"Calling model: {LLM_MODEL} (attempt {attempt})")
            return await litellm.acompletion(model=LLM_MODEL, **kwargs)
        except Exception as e:
            logger.warning(f"Model {LLM_MODEL} failed on attempt {attempt}: {e}")
            if attempt == MAX_RETRIES:
                logger.error(f"Model {LLM_MODEL} failed after {MAX_RETRIES} attempts.")
                raise RuntimeError(f"LLM provider failed after {MAX_RETRIES} attempts: {e}")
            await asyncio.sleep(min(2 ** attempt, 4))  # Capped exponential backoff

def completion_with_fallback(
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    timeout: Optional[int] = None,
    stream: bool = False,
) -> Any:
    """
    Synchronous litellm completion with retry logic (NO fallback models).
    Callers can override timeout (seconds) for heavier workloads.
    """
    kwargs = _build_kwargs(messages, temperature, max_tokens, timeout, stream)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.debug(f"Calling model: {LLM_MODEL} (attempt {attempt})")
            return litellm.completion(model=LLM_MODEL, **kwargs)
        except Exception as e:
            logger.warning(f"Model {LLM_MODEL} failed on attempt {attempt}: {e}")
            if attempt == MAX_RETRIES:
                logger.error(f"Model {LLM_MODEL} failed after {MAX_RETRIES} attempts.")
                raise RuntimeError(f"LLM provider failed after {MAX_RETRIES} attempts: {e}")
            time.sleep(min(2 ** attempt, 4))  # Capped exponential backoff
