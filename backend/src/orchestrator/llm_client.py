"""Unified LLM client supporting OpenAI and Anthropic with function calling."""

from __future__ import annotations

import json
import logging

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

_client: AsyncOpenAI | None = None


def get_openai_client(api_key: str) -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=api_key)
    return _client


async def chat_completion(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    tools: Optional[List[dict]] = None,
    temperature: float = 0.1,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Make an LLM call with optional function calling. Returns parsed response."""
    client = get_openai_client(api_key)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "required"

    response = await client.chat.completions.create(**kwargs)
    choice = response.choices[0]

    # If function call, parse and return
    if choice.message.tool_calls:
        tool_call = choice.message.tool_calls[0]
        return {
            "type": "function_call",
            "name": tool_call.function.name,
            "arguments": json.loads(tool_call.function.arguments),
        }

    return {
        "type": "text",
        "content": choice.message.content or "",
    }
