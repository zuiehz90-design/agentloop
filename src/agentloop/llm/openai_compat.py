"""OpenAI-compatible chat completions with function calling.

The same wire format is served by OpenAI, Mistral, OpenRouter, Ollama, vLLM and
llama.cpp, so one adapter covers hosted and local models.
"""

from __future__ import annotations

import json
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
    "retry_attempts",
    "retry_backoff_s",
}
DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        name: str,
        label: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        api_key_env: str | None = "OPENAI_API_KEY",
        pricing: Pricing | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = 0,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 120.0,
        retry_attempts: int = 3,
        retry_backoff_s: float = 0.5,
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
        self._headers = dict(extra_headers or {})
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise ConfigError(
                    f"environment variable {api_key_env} is not set; "
                    "add it to .env or export it before running"
                )
            self._headers["Authorization"] = f"Bearer {key}"
        self._client = client or httpx.AsyncClient(transport=transport)
        self._owns_client = client is None

    @classmethod
    def from_config(cls, config: ModelConfig, generation: GenerationConfig) -> OpenAICompatibleLLM:
        params: Mapping[str, Any] = config.params
        unknown = sorted(set(params) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown openai_compatible parameter(s): {', '.join(unknown)}")
        base_url = params.get("base_url", DEFAULT_BASE_URL)
        if not isinstance(base_url, str) or not base_url:
            raise ConfigError("openai_compatible.base_url must be a non-empty string")
        api_key_env = params.get("api_key_env", "OPENAI_API_KEY")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env):
            raise ConfigError("openai_compatible.api_key_env must be a non-empty string or null")
        extra_headers = params.get("extra_headers", {})
        if not isinstance(extra_headers, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in extra_headers.items()
        ):
            raise ConfigError("openai_compatible.extra_headers must map strings to strings")
        timeout_s = params.get("timeout_s", 120.0)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ConfigError("openai_compatible.timeout_s must be a positive number")
        retry_attempts = params.get("retry_attempts", 3)
        if isinstance(retry_attempts, bool) or not isinstance(retry_attempts, int):
            raise ConfigError("openai_compatible.retry_attempts must be an integer")
        retry_backoff_s = params.get("retry_backoff_s", 0.5)
        if (
            isinstance(retry_backoff_s, bool)
            or not isinstance(retry_backoff_s, (int, float))
            or retry_backoff_s < 0
        ):
            raise ConfigError("openai_compatible.retry_backoff_s must be non-negative")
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
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._label

    @property
    def fingerprint(self) -> str:
        payload = {"type": "openai_compatible", "name": self._name, "base_url": self._base_url}
        return sha256_text(canonical_json(payload))

    async def complete(
        self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._name,
            "messages": [_message_payload(message) for message in messages],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._seed is not None:
            payload["seed"] = self._seed
        if tools:
            payload["tools"] = [tool.as_openai_schema() for tool in tools]
            payload["tool_choice"] = "auto"
        data = await post_json(
            self._client,
            f"{self._base_url}/chat/completions",
            payload,
            headers=self._headers,
            timeout_s=self._timeout_s,
            max_attempts=self._retry_attempts,
            backoff_s=self._retry_backoff_s,
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("response contains no choices")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise LLMError("response contains a malformed choice")
        message = choice["message"]
        content = _content_text(message.get("content"))
        calls: list[ToolCall] = []
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list):
            for index, raw in enumerate(raw_calls, start=1):
                if not isinstance(raw, dict):
                    continue
                function = raw.get("function")
                if not isinstance(function, dict):
                    continue
                name = function.get("name")
                if not isinstance(name, str) or not name:
                    continue
                call_id = raw.get("id") if isinstance(raw.get("id"), str) else f"call_{index}"
                arguments, error = _parse_arguments(function.get("arguments"))
                calls.append(
                    ToolCall(id=call_id, name=name, arguments=arguments, argument_error=error)
                )
        usage_block = data.get("usage")
        usage_block = usage_block if isinstance(usage_block, dict) else {}
        prompt_tokens = _token_count(usage_block.get("prompt_tokens"))
        completion_tokens = _token_count(usage_block.get("completion_tokens"))
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=(
                self._pricing.cost(prompt_tokens, completion_tokens) if self._pricing else None
            ),
        )
        finish_reason = choice.get("finish_reason")
        return LLMResponse(
            message=ChatMessage(role="assistant", content=content, tool_calls=tuple(calls)),
            usage=usage,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _message_payload(message: ChatMessage) -> dict[str, Any]:
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ],
        }
    return {"role": message.role, "content": message.content}


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw, Mapping):
        return dict(raw), None
    if raw is None or raw == "":
        return {}, None
    if not isinstance(raw, str):
        return {}, f"tool arguments must be a JSON string, got {type(raw).__name__}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"tool arguments are not valid JSON: {exc}"
    if not isinstance(parsed, dict):
        return {}, "tool arguments must be a JSON object"
    return parsed, None


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) and value >= 0 else None
