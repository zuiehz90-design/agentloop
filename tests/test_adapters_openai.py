"""OpenAI-compatible adapters are tested at the wire level, with no network."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from agentloop.config import GenerationConfig, ModelConfig
from agentloop.errors import ConfigError, LLMError
from agentloop.llm.base import ChatMessage, ToolCall
from agentloop.llm.openai_compat import OpenAICompatibleLLM
from agentloop.llm.pricing import Pricing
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


def make_llm(handler, **kwargs):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    kwargs.setdefault("retry_attempts", 1)
    return OpenAICompatibleLLM(
        name="test-model",
        api_key_env=None,
        client=client,
        **kwargs,
    )


def response_payload(content="hello", tool_calls=None, usage=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
    }


def test_request_contains_messages_and_tool_schema():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=response_payload())

    llm = make_llm(handler, base_url="http://provider.test/v1")
    run(llm.complete([ChatMessage(role="user", content="hi")], [spec()]))
    assert captured["url"] == "http://provider.test/v1/chat/completions"
    body = captured["body"]
    assert body["model"] == "test-model"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["tools"][0]["function"]["name"] == "read_file"
    assert body["tool_choice"] == "auto"


def test_tool_call_arguments_are_parsed_from_json():
    def handler(request):
        return httpx.Response(
            200,
            json=response_payload(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "notes.txt"}',
                        },
                    }
                ],
            ),
        )

    response = run(make_llm(handler).complete([ChatMessage(role="assistant", content="x")], []))
    call = response.message.tool_calls[0]
    assert call.id == "call_1"
    assert call.arguments == {"path": "notes.txt"}
    assert call.argument_error is None


def test_malformed_tool_arguments_are_recorded_not_raised():
    def handler(request):
        return httpx.Response(
            200,
            json=response_payload(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{not json"},
                    }
                ],
            ),
        )

    response = run(make_llm(handler).complete([ChatMessage(role="user", content="x")], []))
    call = response.message.tool_calls[0]
    assert call.arguments == {}
    assert call.argument_error and "JSON" in call.argument_error


def test_usage_is_mapped_and_cost_is_computed():
    def handler(request):
        return httpx.Response(
            200,
            json=response_payload(usage={"prompt_tokens": 1_000_000, "completion_tokens": 500_000}),
        )

    llm = make_llm(handler, pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0))
    response = run(llm.complete([ChatMessage(role="user", content="x")], []))
    assert response.usage.prompt_tokens == 1_000_000
    assert response.usage.completion_tokens == 500_000
    assert response.usage.cost_usd == 2.0


def test_http_error_is_an_llm_error_with_retryability():
    def handler(request):
        return httpx.Response(500, json={"error": {"message": "upstream down"}})

    with pytest.raises(LLMError) as info:
        run(make_llm(handler).complete([ChatMessage(role="user", content="x")], []))
    assert info.value.retryable is True
    assert info.value.status == 500
    assert "upstream down" in str(info.value)


def test_client_error_is_not_retryable():
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    with pytest.raises(LLMError) as info:
        run(make_llm(handler).complete([ChatMessage(role="user", content="x")], []))
    assert info.value.retryable is False


def test_retry_after_header_is_parsed():
    def handler(request):
        return httpx.Response(
            429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}}
        )

    with pytest.raises(LLMError) as info:
        run(make_llm(handler).complete([ChatMessage(role="user", content="x")], []))
    assert info.value.retry_after_s == 7.0


def test_transient_error_is_retried():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "wait"}})
        return httpx.Response(200, json=response_payload(content="second try"))

    llm = make_llm(handler, retry_attempts=2, retry_backoff_s=0.0)
    response = run(llm.complete([ChatMessage(role="user", content="x")], []))
    assert response.message.content == "second try"
    assert len(calls) == 2


def test_retry_exhaustion_raises_the_last_error():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={"error": {"message": "still down"}})

    llm = make_llm(handler, retry_attempts=2, retry_backoff_s=0.0)
    with pytest.raises(LLMError) as info:
        run(llm.complete([ChatMessage(role="user", content="x")], []))
    assert info.value.status == 503
    assert len(calls) == 2


def test_tool_messages_are_serialised_with_tool_call_id():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=response_payload())

    messages = [
        ChatMessage(role="assistant", content="", tool_calls=(ToolCall(id="c1", name="x"),)),
        ChatMessage(role="tool", tool_call_id="c1", content="result"),
    ]
    run(make_llm(handler).complete(messages, []))
    sent = captured["body"]["messages"]
    assert sent[0]["tool_calls"][0]["id"] == "c1"
    assert sent[1] == {"role": "tool", "tool_call_id": "c1", "content": "result"}


def test_api_key_is_required_when_configured(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        OpenAICompatibleLLM(name="m", api_key_env="OPENAI_API_KEY")


def test_from_config_maps_generation_and_pricing():
    config = ModelConfig(
        type="openai_compatible",
        name="gpt-test",
        label="GPT test",
        params={
            "base_url": "http://localhost:11434/v1",
            "api_key_env": None,
            "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
        },
    )
    llm = OpenAICompatibleLLM.from_config(
        config, GenerationConfig(temperature=0.2, max_tokens=99, seed=7)
    )
    assert llm.display_name == "GPT test"
    assert llm.name == "gpt-test"
    run(llm.aclose())


def test_from_config_rejects_unknown_parameter():
    config = ModelConfig(
        type="openai_compatible",
        name="m",
        params={"api_key_env": None, "temperature": 1},
    )
    with pytest.raises(ConfigError, match="unknown"):
        OpenAICompatibleLLM.from_config(config, GenerationConfig())


def test_malformed_response_is_an_llm_error():
    def handler(request):
        return httpx.Response(200, json={"choices": []})

    with pytest.raises(LLMError, match="no choices"):
        run(make_llm(handler).complete([ChatMessage(role="user", content="x")], []))
