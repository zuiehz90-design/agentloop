"""Anthropic's Messages API with tool use.

Anthropic differs from OpenAI in three places that matter here: the system
prompt is a top-level field, tool results are content blocks in a user message,
and the response content is a list of typed blocks.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from agentloop.config import GenerationConfig, ModelConfig
from agentloop.errors import ConfigError, LLMError
from agentloop.llm.base import ChatMessage, LLMResponse, ToolCall, Usage
from agentloop.llm.http import post_json
from agentloop.llm.pricing import Pricing
from agentloop.tools.base import ToolSpec
from agentloop.utils import canonical_json, sha256_text

_KEYS = {
    "base_url",
    "api_key_env",
    "pricing",
    "extra_headers",
    "timeout_s",
    "api_version",
    "retry_attempts",
    "retry_backoff_s",
}
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_VERSION = "2023-06-01"


class AnthropicLLM:
    def __init__(
        self,
        *,
        name: str,
        label: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        api_key_env: str = "ANTHROPIC_API_KEY",
        pricing: Pricing | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = 0,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 120.0,
        retry_attempts: int = 3,
        retry_backoff_s: float = 0.5,
        api_version: str = DEFAULT_VERSION,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ConfigError(f"base_url must be an HTTP(S) URL, got {base_url!r}")
        if timeout_s <= 0:
            raise ConfigError("timeout_s must be positive")
        if retry_attempts < 1:
            raise ConfigError("retry_attempts must be at least 1")
        if retry_backoff_s < 0:
            raise ConfigError("retry_backoff_s must be non-negative")
        key = os.environ.get(api_key_env)
        if not key:
            raise ConfigError(
                f"environment variable {api_key_env} is not set; "
                "add it to .env or export it before running"
            )
        self._name = name
        self._label = label or name
        self._base_url = base_url.rstrip("/")
        self._pricing = pricing
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._seed = seed
        self._timeout_s = timeout_s
        self._retry_attempts = retry_attempts
        self._retry_backoff_s = retry_backoff_s
        self._headers = {
            "x-api-key": key,
            "anthropic-version": api_version,
            **dict(extra_headers or {}),
        }
        self._client = client or httpx.AsyncClient(transport=transport)
        self._owns_client = client is None

    @classmethod
    def from_config(cls, config: ModelConfig, generation: GenerationConfig) -> AnthropicLLM:
        params: Mapping[str, Any] = config.params
        unknown = sorted(set(params) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown anthropic parameter(s): {', '.join(unknown)}")
        base_url = params.get("base_url", DEFAULT_BASE_URL)
        api_key_env = params.get("api_key_env", "ANTHROPIC_API_KEY")
        api_version = params.get("api_version", DEFAULT_VERSION)
        timeout_s = params.get("timeout_s", 120.0)
        retry_attempts = params.get("retry_attempts", 3)
        retry_backoff_s = params.get("retry_backoff_s", 0.5)
        if not isinstance(base_url, str) or not base_url:
            raise ConfigError("anthropic.base_url must be a non-empty string")
        if not isinstance(api_key_env, str) or not api_key_env:
            raise ConfigError("anthropic.api_key_env must be a non-empty string")
        if not isinstance(api_version, str) or not api_version:
            raise ConfigError("anthropic.api_version must be a non-empty string")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ConfigError("anthropic.timeout_s must be a positive number")
        if isinstance(retry_attempts, bool) or not isinstance(retry_attempts, int):
            raise ConfigError("anthropic.retry_attempts must be an integer")
        if (
            isinstance(retry_backoff_s, bool)
            or not isinstance(retry_backoff_s, (int, float))
            or retry_backoff_s < 0
        ):
            raise ConfigError("anthropic.retry_backoff_s must be non-negative")
        extra_headers = params.get("extra_headers", {})
        if not isinstance(extra_headers, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in extra_headers.items()
        ):
            raise ConfigError("anthropic.extra_headers must map strings to strings")
        return cls(
            name=config.name,
            label=config.label,
            base_url=base_url,
            api_key_env=api_key_env,
            pricing=Pricing.parse(params.get("pricing")),
            temperature=generation.temperature,
            max_tokens=generation.max_tokens,
            seed=generation.seed,
            extra_headers=extra_headers,
            timeout_s=float(timeout_s),
            retry_attempts=retry_attempts,
            retry_backoff_s=float(retry_backoff_s),
            api_version=api_version,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._label

    @property
    def fingerprint(self) -> str:
        payload = {
            "type": "anthropic",
            "name": self._name,
            "base_url": self._base_url,
            "api_version": self._headers["anthropic-version"],
        }
        return sha256_text(canonical_json(payload))

    async def complete(
        self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]
    ) -> LLMResponse:
        system, converted = _convert_messages(messages)
        if not converted:
            raise LLMError("Anthropic requires at least one user or assistant message")
        payload: dict[str, Any] = {
            "model": self._name,
            "messages": converted,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [tool.as_anthropic_schema() for tool in tools]
        data = await post_json(
            self._client,
            f"{self._base_url}/v1/messages",
            payload,
            headers=self._headers,
            timeout_s=self._timeout_s,
            max_attempts=self._retry_attempts,
            backoff_s=self._retry_backoff_s,
        )
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise LLMError("response contains no content blocks")
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif block.get("type") == "tool_use":
                name = block.get("name")
                call_id = block.get("id")
                arguments = block.get("input", {})
                if not isinstance(name, str) or not name:
                    continue
                if not isinstance(call_id, str) or not call_id:
                    call_id = f"call_{len(calls) + 1}"
                if not isinstance(arguments, Mapping):
                    arguments = {}
                calls.append(ToolCall(id=call_id, name=name, arguments=dict(arguments)))
        usage_block = data.get("usage")
        usage_block = usage_block if isinstance(usage_block, dict) else {}
        prompt_tokens = _token_count(usage_block.get("input_tokens"))
        completion_tokens = _token_count(usage_block.get("output_tokens"))
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=(
                self._pricing.cost(prompt_tokens, completion_tokens) if self._pricing else None
            ),
        )
        stop_reason = data.get("stop_reason")
        return LLMResponse(
            message=ChatMessage(
                role="assistant", content="".join(text_parts), tool_calls=tuple(calls)
            ),
            usage=usage,
            finish_reason=stop_reason if isinstance(stop_reason, str) else None,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _convert_messages(messages: Sequence[ChatMessage]) -> tuple[str, list[dict[str, Any]]]:
    system = "\n\n".join(message.content for message in messages if message.role == "system")
    converted: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        if message.role == "tool":
            pending_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id,
                    "content": message.content,
                }
            )
            continue
        if pending_results:
            converted.append({"role": "user", "content": pending_results})
            pending_results = []
        if message.role == "user":
            converted.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            for call in message.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": dict(call.arguments),
                    }
                )
            if blocks:
                converted.append({"role": "assistant", "content": blocks})
    if pending_results:
        converted.append({"role": "user", "content": pending_results})
    return system, converted


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) and value >= 0 else None
