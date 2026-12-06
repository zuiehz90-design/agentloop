"""A model whose responses are a script.

This is how the loop is tested: no API, no cost, and a failure points at the
harness rather than at a provider. The script is also a readable trace of what
the agent is expected to do.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from agentloop.config import GenerationConfig, ModelConfig
from agentloop.errors import ConfigError, LLMError
from agentloop.llm.base import ChatMessage, LLMResponse, ToolCall, Usage
from agentloop.tools.base import ToolSpec
from agentloop.utils import canonical_json, sha256_text

_KEYS = {"script", "responses"}
_RESPONSE_KEYS = {"content", "tool_calls", "usage", "finish_reason"}
_CALL_KEYS = {"id", "name", "arguments"}
_USAGE_KEYS = {"prompt_tokens", "completion_tokens", "cost_usd"}


def _parse_usage(value: Any, index: int) -> Usage:
    if value is None:
        return Usage(prompt_tokens=40, completion_tokens=20, cost_usd=0.0)
    if not isinstance(value, Mapping):
        raise ConfigError(f"scripted response {index}: usage must be a mapping")
    unknown = sorted(set(value) - _USAGE_KEYS)
    if unknown:
        raise ConfigError(f"scripted response {index}: unknown usage key(s): {', '.join(unknown)}")
    parsed: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens"):
        if key in value:
            count = value[key]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ConfigError(
                    f"scripted response {index}: {key} must be a non-negative integer"
                )
            parsed[key] = count
    if "cost_usd" in value:
        cost = value["cost_usd"]
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost < 0:
            raise ConfigError(f"scripted response {index}: cost_usd must be non-negative")
        parsed["cost_usd"] = float(cost)
    return Usage(
        prompt_tokens=parsed.get("prompt_tokens", 40),
        completion_tokens=parsed.get("completion_tokens", 20),
        cost_usd=parsed.get("cost_usd", 0.0),
    )


def _parse_response(entry: Any, index: int, seen_ids: set[str]) -> LLMResponse:
    if not isinstance(entry, Mapping):
        raise ConfigError(f"scripted response {index} must be a mapping")
    unknown = sorted(set(entry) - _RESPONSE_KEYS)
    if unknown:
        raise ConfigError(f"scripted response {index}: unknown key(s): {', '.join(unknown)}")
    content = entry.get("content", "")
    if not isinstance(content, str):
        raise ConfigError(f"scripted response {index}: content must be a string")
    calls: list[ToolCall] = []
    raw_calls = entry.get("tool_calls", [])
    if not isinstance(raw_calls, (list, tuple)):
        raise ConfigError(f"scripted response {index}: tool_calls must be a list")
    for call_index, raw in enumerate(raw_calls, start=1):
        if not isinstance(raw, Mapping):
            raise ConfigError(f"scripted response {index}: tool call must be a mapping")
        unknown = sorted(set(raw) - _CALL_KEYS)
        if unknown:
            raise ConfigError(
                f"scripted response {index}: unknown tool call key(s): {', '.join(unknown)}"
            )
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"scripted response {index}: tool call needs a name")
        arguments = raw.get("arguments", {})
        if not isinstance(arguments, Mapping):
            raise ConfigError(f"scripted response {index}: arguments must be a mapping")
        call_id = raw.get("id") or f"call_{index}_{call_index}"
        if not isinstance(call_id, str) or not call_id:
            raise ConfigError(f"scripted response {index}: tool call id must be a string")
        if call_id in seen_ids:
            raise ConfigError(f"scripted tool call id is duplicated: {call_id}")
        seen_ids.add(call_id)
        calls.append(ToolCall(id=call_id, name=name, arguments=dict(arguments)))
    finish_reason = entry.get("finish_reason", "tool_calls" if calls else "stop")
    if not isinstance(finish_reason, str):
        raise ConfigError(f"scripted response {index}: finish_reason must be a string")
    return LLMResponse(
        message=ChatMessage(role="assistant", content=content, tool_calls=tuple(calls)),
        usage=_parse_usage(entry.get("usage"), index),
        finish_reason=finish_reason,
    )


class ScriptedLLM:
    def __init__(
        self,
        responses: Sequence[Mapping[str, Any]],
        *,
        name: str = "scripted",
        label: str | None = None,
    ) -> None:
        seen: set[str] = set()
        self._responses = [
            _parse_response(entry, index, seen) for index, entry in enumerate(responses, start=1)
        ]
        if not self._responses:
            raise ConfigError("scripted model needs at least one response")
        self._name = name
        self._label = label or name
        self._index = 0
        self._fingerprint = sha256_text(
            canonical_json([r.message.as_dict() for r in self._responses])
        )
        self.calls: list[tuple[ChatMessage, ...]] = []

    @classmethod
    def from_config(
        cls, config: ModelConfig, generation: GenerationConfig | None = None
    ) -> ScriptedLLM:
        unknown = sorted(set(config.params) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown scripted parameter(s): {', '.join(unknown)}")
        if ("script" in config.params) == ("responses" in config.params):
            raise ConfigError("scripted model needs exactly one of script or responses")
        if "script" in config.params:
            path = config.params["script"]
            if not isinstance(path, str) or not path:
                raise ConfigError("scripted.script must be a path string")
            try:
                payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            except OSError as exc:
                raise ConfigError(f"cannot read script {path}: {exc}") from exc
            except yaml.YAMLError as exc:
                raise ConfigError(f"invalid YAML in script {path}: {exc}") from exc
            if not isinstance(payload, Mapping) or not isinstance(payload.get("responses"), list):
                raise ConfigError(f"script {path} must contain a responses list")
            unknown = sorted(set(payload) - {"responses"})
            if unknown:
                raise ConfigError(f"script {path}: unknown key(s): {', '.join(unknown)}")
            responses = payload["responses"]
        else:
            responses = config.params["responses"]
            if not isinstance(responses, list):
                raise ConfigError("scripted.responses must be a list")
        return cls(responses, name=config.name, label=config.label)

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._label

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    async def complete(
        self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]
    ) -> LLMResponse:
        self.calls.append(tuple(messages))
        if self._index >= len(self._responses):
            raise LLMError(
                f"scripted model exhausted after {len(self._responses)} responses",
                retryable=False,
            )
        response = self._responses[self._index]
        self._index += 1
        return response

    async def aclose(self) -> None:
        return None
