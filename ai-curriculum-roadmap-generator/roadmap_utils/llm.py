import os
import sys
from typing import Any, Iterator, List, Optional

# Add root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from agno.models.base import Model, Message
from agno.models.response import ModelResponse
from agno.utils.log import logger

from shared.llm_provider import acompletion_with_fallback, completion_with_fallback

# Curriculum generation is a heavy workload — generous timeout & token budget
_ROADMAP_TIMEOUT = 120   # seconds
_ROADMAP_MAX_TOKENS = 8192

class BedrockLiteLLMWrapper(Model):
    id: str = "bedrock-litellm"
    name: str = "BedrockLiteLLMWrapper"
    provider: str = "Bedrock"

    def __init__(self, **data):
        super().__init__(id=self.id, name=self.name, provider=self.provider, **data)

    @property
    def supports_tools(self) -> bool:
        return False

    def _messages_to_litellm(self, messages: List[Message]) -> list:
        litellm_messages = []
        for msg in messages:
            role = getattr(msg, "role", "user")
            content = getattr(msg, "content", "") or ""
            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                )
            litellm_messages.append({"role": role, "content": content})
        return litellm_messages

    def _parse_provider_response(self, response: Any) -> ModelResponse:
        content = response["choices"][0]["message"]["content"]
        return ModelResponse(content=content, role="assistant")

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return self._parse_provider_response(response)

    def invoke(self, messages: List[Message], **kwargs) -> Any:
        litellm_msgs = self._messages_to_litellm(messages)
        resp = completion_with_fallback(
            litellm_msgs, timeout=_ROADMAP_TIMEOUT, max_tokens=_ROADMAP_MAX_TOKENS
        )
        return self._parse_provider_response(resp)

    def invoke_stream(self, messages: List[Message], **kwargs) -> Iterator[Any]:
        yield self.invoke(messages, **kwargs)

    async def ainvoke(self, messages: List[Message], **kwargs) -> Any:
        litellm_msgs = self._messages_to_litellm(messages)
        resp = await acompletion_with_fallback(
            litellm_msgs, timeout=_ROADMAP_TIMEOUT, max_tokens=_ROADMAP_MAX_TOKENS
        )
        return self._parse_provider_response(resp)

    async def ainvoke_stream(self, messages: List[Message], **kwargs) -> Any:
        result = await self.ainvoke(messages, **kwargs)
        yield result

    def response(self, messages: List[Message], **kwargs) -> ModelResponse:
        return self.invoke(messages, **kwargs)

    def response_stream(self, messages: List[Message], **kwargs) -> Iterator[ModelResponse]:
        yield self.invoke(messages, **kwargs)

def get_model() -> BedrockLiteLLMWrapper:
    """Return the primary Bedrock model wrapped for Agno."""
    logger.info("Using BedrockLiteLLMWrapper as primary model.")
    return BedrockLiteLLMWrapper()


def is_quota_error(exc: BaseException) -> bool:
    return False

def is_empty_response(content: Any) -> bool:
    if content is None:
        return True
    if isinstance(content, str) and not content.strip():
        return True
    if isinstance(content, dict) and "error" in content:
        return True
    return False

