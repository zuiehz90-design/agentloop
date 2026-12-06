"""The scripted model is the test harness: validate its own contract."""

from __future__ import annotations

import asyncio

import pytest
import yaml

from agentloop.config import GenerationConfig, ModelConfig
from agentloop.errors import ConfigError, LLMError
from agentloop.llm.base import ChatMessage
from agentloop.llm.scripted import ScriptedLLM
from agentloop.tools.base import ToolSpec


def model_config(**params):
    return ModelConfig(type="scripted", name="scripted-test", params=params)


def run(coro):
    return asyncio.run(coro)


def test_responses_are_returned_in_order():
    model = ScriptedLLM([{"content": "first"}, {"content": "second"}])
    first = run(model.complete([], []))
    second = run(model.complete([], []))
    assert first.message.content == "first"
    assert second.message.content == "second"


def test_exhausted_script_raises_llm_error():
    model = ScriptedLLM([{"content": "only"}])
    run(model.complete([], []))
    with pytest.raises(LLMError, match="exhausted"):
        run(model.complete([], []))


def test_empty_script_rejected():
    with pytest.raises(ConfigError, match="at least one response"):
        ScriptedLLM([])


def test_duplicate_call_ids_rejected():
    with pytest.raises(ConfigError, match="duplicated"):
        ScriptedLLM(
            [
                {
                    "tool_calls": [
                        {"id": "same", "name": "read_file", "arguments": {}},
                        {"id": "same", "name": "read_file", "arguments": {}},
                    ]
                }
            ]
        )


def test_tool_call_is_parsed():
    model = ScriptedLLM(
        [
            {
                "content": "thinking",
                "tool_calls": [{"id": "c1", "name": "read_file", "arguments": {"path": "a.txt"}}],
            }
        ]
    )
    response = run(model.complete([], []))
    assert response.message.tool_calls[0].id == "c1"
    assert response.message.tool_calls[0].arguments == {"path": "a.txt"}
    assert response.finish_reason == "tool_calls"


def test_usage_defaults_are_accounted():
    model = ScriptedLLM([{"content": "x"}])
    response = run(model.complete([], []))
    assert response.usage.prompt_tokens == 40
    assert response.usage.completion_tokens == 20
    assert response.usage.cost_usd == 0.0


def test_usage_can_be_zero_and_custom():
    model = ScriptedLLM(
        [{"content": "x", "usage": {"prompt_tokens": 0, "completion_tokens": 7, "cost_usd": 0.5}}]
    )
    response = run(model.complete([], []))
    assert response.usage.prompt_tokens == 0
    assert response.usage.completion_tokens == 7
    assert response.usage.cost_usd == 0.5


def test_invalid_usage_rejected():
    with pytest.raises(ConfigError, match="prompt_tokens"):
        ScriptedLLM([{"content": "x", "usage": {"prompt_tokens": -1}}])


def test_missing_tool_name_rejected():
    with pytest.raises(ConfigError, match="name"):
        ScriptedLLM([{"tool_calls": [{"id": "c1", "arguments": {}}]}])


def test_unknown_response_key_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        ScriptedLLM([{"content": "x", "tool": []}])


def test_calls_are_recorded():
    model = ScriptedLLM([{"content": "x"}])
    messages = [ChatMessage(role="user", content="hello")]
    run(model.complete(messages, []))
    assert model.calls == [tuple(messages)]


def test_from_config_reads_responses():
    model = ScriptedLLM.from_config(
        model_config(responses=[{"content": "from-config"}]),
        GenerationConfig(),
    )
    assert run(model.complete([], [])).message.content == "from-config"


def test_from_config_requires_exactly_one_source():
    with pytest.raises(ConfigError, match="exactly one"):
        ScriptedLLM.from_config(model_config(), GenerationConfig())
    with pytest.raises(ConfigError, match="exactly one"):
        ScriptedLLM.from_config(
            model_config(script="x.yaml", responses=[{"content": "x"}]), GenerationConfig()
        )


def test_from_config_reads_script_file(tmp_path):
    script = tmp_path / "script.yaml"
    script.write_text(yaml.safe_dump({"responses": [{"content": "from-file"}]}), encoding="utf-8")
    model = ScriptedLLM.from_config(model_config(script=str(script)), GenerationConfig())
    assert run(model.complete([], [])).message.content == "from-file"


def test_from_config_rejects_script_without_responses(tmp_path):
    script = tmp_path / "script.yaml"
    script.write_text(yaml.safe_dump({"steps": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="responses list"):
        ScriptedLLM.from_config(model_config(script=str(script)), GenerationConfig())


def test_fingerprint_is_stable_and_content_sensitive():
    a = ScriptedLLM([{"content": "a"}])
    b = ScriptedLLM([{"content": "a"}])
    c = ScriptedLLM([{"content": "c"}])
    assert a.fingerprint == b.fingerprint
    assert a.fingerprint != c.fingerprint


def test_spec_schemas_are_available_to_the_scripted_model():
    class Dummy:
        spec = ToolSpec(
            name="dummy",
            description="d",
            parameters={"type": "object", "properties": {}},
            risk="read",
        )

        async def execute(self, arguments):
            raise AssertionError

    model = ScriptedLLM([{"content": "x"}])
    run(model.complete([], [Dummy().spec]))
    assert model.calls
