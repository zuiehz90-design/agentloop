"""LLM adapter registry."""

from __future__ import annotations

from agentloop.config import GenerationConfig, ModelConfig
from agentloop.errors import ConfigError
from agentloop.llm.anthropic import AnthropicLLM
from agentloop.llm.base import LLM, ChatMessage, LLMResponse, ToolCall, Usage
from agentloop.llm.openai_compat import OpenAICompatibleLLM
from agentloop.llm.scripted import ScriptedLLM

_BUILDERS = {
    "anthropic": AnthropicLLM.from_config,
    "openai_compatible": OpenAICompatibleLLM.from_config,
    "scripted": ScriptedLLM.from_config,
}

MODEL_TYPES = tuple(sorted(_BUILDERS))


def build_llm(config: ModelConfig, generation: GenerationConfig) -> LLM:
    builder = _BUILDERS.get(config.type)
    if builder is None:
        raise ConfigError(
            f"unknown model type {config.type!r}; available: {', '.join(MODEL_TYPES)}"
        )
    return builder(config, generation)


__all__ = [
    "LLM",
    "MODEL_TYPES",
    "AnthropicLLM",
    "ChatMessage",
    "LLMResponse",
    "OpenAICompatibleLLM",
    "ScriptedLLM",
    "ToolCall",
    "Usage",
    "build_llm",
]
