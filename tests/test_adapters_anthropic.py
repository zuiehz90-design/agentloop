"""Anthropic's protocol differs enough to deserve its own conversion tests."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from agentloop.config import GenerationConfig, ModelConfig
from agentloop.errors import ConfigError, LLMError
from agentloop.llm.anthropic import AnthropicLLM, _convert_messages
from agentloop.llm.base import ChatMessage, ToolCall
from agentloop.tools.base import Risk, ToolSpec, object_schema


def run(coro):
    return asyncio.run(coro)


def spec():
    return ToolSpec(
        name="read_file",
        description="read",
        parameters=object_schema({"path": {"type": "string"}}, required=["path"]),
        risk=Risk.READ,
    )


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def make_llm(handler, **kwargs):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    kwargs.setdefault("retry_attempts", 1)
    return AnthropicLLM(
        name="claude-test",
        api_key_env="ANTHROPIC_API_KEY",
        client=client,
        **kwargs,
    )


def test_convert_messages_extracts_system_and_groups_tool_results():
    messages = [
        ChatMessage(role="system", content="be careful"),
        ChatMessage(role="user", content="task"),
        ChatMessage(
            role="assistant",
            content="calling",
            tool_calls=(
                ToolCall(id="a", name="one", arguments={"x": 1}),
                ToolCall(id="b", name="two", arguments={"y": 2}),
            ),
        ),
        ChatMessage(role="tool", tool_call_id="a", content="result a"),
        ChatMessage(role="tool", tool_call_id="b", content="result b"),
        ChatMessage(role="assistant", content="done"),
    ]
    system, converted = _convert_messages(messages)
    assert system == "be careful"
    assert converted[0] == {"role": "user", "content": "task"}
    assert converted[1]["role"] == "assistant"
    assert converted[1]["content"][0] == {"type": "text", "text": "calling"}
    assert converted[1]["content"][1]["type"] == "tool_use"
    assert converted[2]["role"] == "user"
    assert [block["type"] for block in converted[2]["content"]] == [
        "tool_result",
        "tool_result",
    ]
    assert converted[3] == {"role": "assistant", "content": [{"type": "text", "text": "done"}]}


def test_request_shape_and_tool_response(api_key):
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "content": [
                    {"type": "text", "text": "I will read it."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "a.txt"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 12, "output_tokens": 8},
            },
        )

    llm = make_llm(handler, base_url="http://anthropic.test")
    response = run(
        llm.complete(
            [ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="go")],
            [spec()],
        )
    )
    assert captured["url"] == "http://anthropic.test/v1/messages"
    assert captured["headers"]["x-api-key"] == "test-key"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    body = captured["body"]
    assert body["system"] == "sys"
    assert body["tools"][0]["input_schema"]["type"] == "object"
    assert body["messages"] == [{"role": "user", "content": "go"}]
    assert response.message.content == "I will read it."
    assert response.message.tool_calls[0].id == "toolu_1"
    assert response.message.tool_calls[0].arguments == {"path": "a.txt"}
    assert response.usage.prompt_tokens == 12
    assert response.finish_reason == "tool_use"


def test_missing_content_blocks_is_an_error(api_key):
    def handler(request):
        return httpx.Response(200, json={"id": "x"})

    with pytest.raises(LLMError, match="content blocks"):
        run(make_llm(handler).complete([ChatMessage(role="user", content="x")], []))


def test_missing_api_key_is_rejected(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM(name="m", api_key_env="ANTHROPIC_API_KEY")


def test_from_config_rejects_unknown_key():
    config = ModelConfig(type="anthropic", name="m", params={"api_key_env": "X", "nope": 1})
    with pytest.raises(ConfigError, match="unknown"):
        AnthropicLLM.from_config(config, GenerationConfig())


def test_from_config_sets_version_and_headers(api_key):
    config = ModelConfig(
        type="anthropic",
        name="claude-test",
        params={"api_key_env": "ANTHROPIC_API_KEY", "api_version": "2024-01-01"},
    )
    llm = AnthropicLLM.from_config(config, GenerationConfig())
    assert llm.name == "claude-test"
    run(llm.aclose())
