"""The loop is tested against a scripted model, never a paid API."""

from __future__ import annotations

import asyncio

from agentloop.agent import Agent
from agentloop.llm.base import ChatMessage, LLMResponse, ToolCall, Usage
from agentloop.llm.scripted import ScriptedLLM
from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema
from agentloop.tools.finish import FinishTool
from agentloop.tools.human import AskHumanTool
from agentloop.tools.registry import Toolbox
from tests.helpers import build_agent, call, finish, make_config


def run(coro):
    return asyncio.run(coro)


def test_success_requires_and_accepts_evidence(tmp_path):
    responses = [
        call(
            "call_plan",
            "update_plan",
            {
                "steps": [
                    {"id": "compute", "description": "compute 6*7", "status": "in_progress"},
                    {"id": "finish", "description": "finish", "status": "pending"},
                ]
            },
        ),
        call("call_python", "run_python", {"code": "print(6 * 7)"}),
        call("call_write", "write_file", {"path": "answer.txt", "content": "42\n"}),
        finish(
            ["call_python", "call_write"],
            answer="6*7 = 42, printed by Python and persisted.",
            call_id="call_done",
        ),
    ]
    agent, provider, _config, _, _, workspace = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "success"
    assert result.answer and "42" in result.answer
    assert (workspace / "answer.txt").read_text(encoding="utf-8") == "42\n"
    assert result.summary["steps"] == 4
    assert result.summary["tool_calls"]["run_python"] == 1
    assert result.summary["plan"][0]["id"] == "compute"
    assert [event.kind for event in result.events].count("finish") == 1
    assert provider.calls


def test_finish_without_evidence_is_rejected_then_corrected(tmp_path):
    responses = [
        call("call_python", "run_python", {"code": "print(1)"}),
        finish([], call_id="call_bad"),
        finish(["call_python"], call_id="call_good"),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "success"
    failures = [
        event for event in result.events if event.kind == "tool_result" and not event.payload["ok"]
    ]
    assert len(failures) == 1
    assert "evidence" in failures[0].payload["error"]


def test_finish_with_unknown_evidence_id_is_rejected(tmp_path):
    responses = [
        finish(["invented"], call_id="call_bad"),
        call("call_read", "list_dir", {}),
        finish(["call_read"], call_id="call_good"),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "success"
    errors = [
        event.payload["error"]
        for event in result.events
        if event.kind == "tool_result" and not event.payload["ok"]
    ]
    assert any("not tool calls" in error for error in errors)


def test_finish_with_failed_call_evidence_is_rejected(tmp_path):
    responses = [
        call("call_fail", "run_python", {"code": "raise SystemExit(3)"}),
        finish(["call_fail"], call_id="call_bad"),
        call("call_ok", "run_python", {"code": "print('ok')"}),
        finish(["call_ok"], call_id="call_good"),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "success"
    errors = [
        event.payload["error"]
        for event in result.events
        if event.kind == "tool_result" and not event.payload["ok"]
    ]
    assert any("failed calls" in error for error in errors)


def test_unknown_tool_does_not_crash_the_loop(tmp_path):
    responses = [
        call("call_unknown", "not_a_tool", {}),
        call(
            "call_ask",
            "ask_human",
            {"question": "Should I continue after the unknown tool?"},
        ),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "needs_human"
    errors = [
        event.payload["error"]
        for event in result.events
        if event.kind == "tool_result" and not event.payload["ok"]
    ]
    assert "unknown tool" in errors[0]


def test_invalid_arguments_are_caught_before_execution(tmp_path):
    responses = [
        call("call_bad", "read_file", {}),
        call("call_ask", "ask_human", {"question": "What now?"}),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "needs_human"
    errors = [
        event.payload["error"]
        for event in result.events
        if event.kind == "tool_result" and not event.payload["ok"]
    ]
    assert any("invalid arguments" in error for error in errors)


def test_ask_human_stops_with_the_question(tmp_path):
    responses = [call("call_ask", "ask_human", {"question": "Which API key should I use?"})]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "needs_human"
    assert result.answer is None
    assert result.summary["human_question"] == "Which API key should I use?"


def test_step_budget_stops_the_loop(tmp_path):
    responses = [
        call("call_1", "list_dir", {"path": "."}),
        call("call_2", "list_dir", {"path": "."}),
        call("call_3", "list_dir", {"path": "."}),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses, max_steps=2, max_identical_actions=10)
    result = run(agent.run())
    assert result.status == "budget"
    assert "step budget" in (result.stop_reason or "")
    assert result.summary["steps"] == 2


def test_token_budget_stops_after_the_first_response(tmp_path):
    responses = [call("call_1", "list_dir", {})]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses, max_tokens=30)
    result = run(agent.run())
    assert result.status == "budget"
    assert "token budget" in (result.stop_reason or "")
    assert result.summary["steps"] == 1


def test_cost_budget_stops_after_an_expensive_response(tmp_path):
    response = call("call_1", "list_dir", {})
    response["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.5}
    agent, _, _, _, _, _ = build_agent(tmp_path, [response], max_cost_usd=0.2)
    result = run(agent.run())
    assert result.status == "budget"
    assert "cost budget" in (result.stop_reason or "")
    assert result.summary["cost_usd"] == 0.5


def test_time_budget_stops_before_the_first_call(tmp_path):
    agent, provider, _, _, _, _ = build_agent(
        tmp_path, [call("call_1", "list_dir", {})], max_seconds=1e-9
    )
    result = run(agent.run())
    assert result.status == "budget"
    assert "time budget" in (result.stop_reason or "")
    assert provider.calls == []


def test_identical_action_limit_blocks_a_loop(tmp_path):
    responses = [
        call("call_1", "list_dir", {"path": "."}),
        call("call_2", "list_dir", {"path": "."}),
        call("call_3", "list_dir", {"path": "."}),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses, max_identical_actions=1)
    result = run(agent.run())
    assert result.status == "blocked"
    assert "repeated identical action" in (result.stop_reason or "")
    assert result.summary["steps"] == 2


def test_no_tool_call_receives_a_reminder_then_continues(tmp_path):
    responses = [
        {"content": "I think the answer is 42."},
        call("call_dir", "list_dir", {}),
        finish(["call_dir"], call_id="call_done"),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "success"
    assert any(event.kind == "no_tool_call" for event in result.events)
    reminder = [
        message
        for message in agent.messages
        if message.role == "user" and "without calling a tool" in message.content
    ]
    assert len(reminder) == 1


def test_dangerous_action_denied_by_callback(tmp_path):
    seen: list[str] = []

    async def deny(tool, arguments):
        seen.append(tool)
        return False

    responses = [
        call("call_python", "run_python", {"code": "print('never')"}),
        call("call_ask", "ask_human", {"question": "The action was denied; how should I proceed?"}),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses, approval_callback=deny, dangerous="ask")
    result = run(agent.run())
    assert result.status == "needs_human"
    assert seen == ["run_python"]
    assert agent.approvals and agent.approvals[0]["approved"] is False
    denied = next(
        event
        for event in result.events
        if event.kind == "tool_result" and event.payload["name"] == "run_python"
    )
    assert denied.payload["ok"] is False
    assert "not approved" in denied.payload["error"]


def test_dangerous_action_allowed_by_callback(tmp_path):
    async def allow(tool, arguments):
        return True

    responses = [
        call("call_python", "run_python", {"code": "print(17 * 23)"}),
        finish(["call_python"], answer="391"),
    ]
    agent, _, _, _, _, _ = build_agent(
        tmp_path, responses, approval_callback=allow, dangerous="ask"
    )
    result = run(agent.run())
    assert result.status == "success"
    assert agent.approvals[0]["approved"] is True


def test_dangerous_action_without_a_human_is_denied(tmp_path):
    responses = [
        call("call_python", "run_python", {"code": "print('no')"}),
        call("call_ask", "ask_human", {"question": "No human is available; stop?"}),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses, dangerous="ask")
    result = run(agent.run())
    assert result.status == "needs_human"
    approval = next(event for event in result.events if event.kind == "approval")
    assert approval.payload["approved"] is False
    assert approval.payload["reason"] == "no human available"


def test_deny_policy_never_runs_dangerous_tools(tmp_path):
    responses = [
        call("call_python", "run_python", {"code": "print('no')"}),
        call("call_ask", "ask_human", {"question": "Stopped?"}),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses, dangerous="deny")
    result = run(agent.run())
    assert result.status == "needs_human"
    approval = next(event for event in result.events if event.kind == "approval")
    assert approval.payload["policy"] == "deny"


def test_read_only_autonomy_refuses_writes(tmp_path):
    responses = [
        call("call_write", "write_file", {"path": "x.txt", "content": "x"}),
        call("call_ask", "ask_human", {"question": "Read-only mode blocked the write."}),
    ]
    agent, _, _, _, _, workspace = build_agent(
        tmp_path, responses, autonomy="read_only", dangerous="allow"
    )
    result = run(agent.run())
    assert result.status == "needs_human"
    assert not (workspace / "x.txt").exists()
    approval = next(event for event in result.events if event.kind == "approval")
    assert approval.payload["policy"] == "read_only"


def test_multiple_calls_in_one_message_execute_in_order(tmp_path):
    responses = [
        {
            "content": "plan then compute",
            "tool_calls": [
                {
                    "id": "call_plan",
                    "name": "update_plan",
                    "arguments": {
                        "steps": [{"id": "s", "description": "do it", "status": "in_progress"}]
                    },
                },
                {
                    "id": "call_python",
                    "name": "run_python",
                    "arguments": {"code": "print(2 + 2)"},
                },
            ],
        },
        finish(["call_plan", "call_python"], answer="4"),
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "success"
    ids = [event.payload.get("call_id") for event in result.events if event.kind == "tool_result"]
    assert ids[:2] == ["call_plan", "call_python"]


def test_calls_after_stop_are_skipped(tmp_path):
    responses = [
        {
            "content": "ask then try to continue",
            "tool_calls": [
                {"id": "call_ask", "name": "ask_human", "arguments": {"question": "Stop?"}},
                {"id": "call_dir", "name": "list_dir", "arguments": {}},
            ],
        }
    ]
    agent, _, _, _, _, _ = build_agent(tmp_path, responses)
    result = run(agent.run())
    assert result.status == "needs_human"
    assert any(event.kind == "tool_skipped" for event in result.events)


class BigOutputTool:
    spec = ToolSpec(
        name="big",
        description="returns a large output",
        parameters=object_schema({}),
        risk=Risk.READ,
    )

    async def execute(self, arguments):
        return ToolResult.success("a" * 500)


def test_tool_output_is_truncated_before_journaling(tmp_path):
    config = make_config(tmp_path, responses=[], max_output_chars=100)
    toolbox = Toolbox([BigOutputTool(), AskHumanTool(), FinishTool()])
    provider = ScriptedLLM(
        [
            call("call_big", "big", {}),
            call("call_ask", "ask_human", {"question": "Stop after the big output?"}),
        ]
    )
    agent = Agent(
        task="truncate",
        provider=provider,
        toolbox=toolbox,
        config=config,
        workspace=tmp_path / "workspace",
    )
    result = run(agent.run())
    event = next(
        event
        for event in result.events
        if event.kind == "tool_result" and event.payload["name"] == "big"
    )
    assert event.payload["truncated"] is True
    assert len(event.payload["content"]) <= 100
    assert "[truncated]" in event.payload["content"]


class SlowTool:
    spec = ToolSpec(
        name="slow",
        description="sleeps",
        parameters=object_schema({}),
        risk=Risk.READ,
    )

    async def execute(self, arguments):
        await asyncio.sleep(1)
        return ToolResult.success("too late")


def test_tool_timeout_is_a_tool_failure(tmp_path):
    config = make_config(tmp_path, responses=[], tool_timeout_s=0.05)
    toolbox = Toolbox([SlowTool(), AskHumanTool(), FinishTool()])
    provider = ScriptedLLM(
        [
            call("call_slow", "slow", {}),
            call("call_ask", "ask_human", {"question": "Tool timed out; stop?"}),
        ]
    )
    agent = Agent(
        task="timeout",
        provider=provider,
        toolbox=toolbox,
        config=config,
        workspace=tmp_path / "workspace",
    )
    result = run(agent.run())
    assert result.status == "needs_human"
    error = next(
        event.payload["error"]
        for event in result.events
        if event.kind == "tool_result" and not event.payload["ok"]
    )
    assert "timed out" in error


def test_max_steps_of_one_allows_immediate_finish(tmp_path):
    responses = [finish(["call_none"], call_id="call_done")]
    # The evidence is invalid, so this run cannot finish; it should stop on budget.
    agent, _, _, _, _, _ = build_agent(tmp_path, responses, max_steps=1)
    result = run(agent.run())
    assert result.status == "budget"


def test_duplicate_provider_call_ids_are_renamed(tmp_path):
    class DuplicateLLM:
        def __init__(self):
            self.calls = 0

        @property
        def name(self):
            return "duplicate"

        @property
        def display_name(self):
            return "duplicate"

        @property
        def fingerprint(self):
            return "duplicate"

        async def complete(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=(ToolCall(id="same", name="list_dir", arguments={}),),
                    ),
                    usage=Usage(1, 1, 0.0),
                )
            return LLMResponse(
                message=ChatMessage(
                    role="assistant",
                    tool_calls=(ToolCall(id="same", name="list_dir", arguments={"path": "."}),),
                ),
                usage=Usage(1, 1, 0.0),
            )

        async def aclose(self):
            return None

    config = make_config(tmp_path)
    from agentloop.sandbox import LocalSandbox
    from agentloop.tools.registry import build_toolbox

    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    sandbox = LocalSandbox(config.sandbox, workspace)
    toolbox = build_toolbox(config.tools, workspace, sandbox)
    agent = Agent(
        task="dupes",
        provider=DuplicateLLM(),
        toolbox=toolbox,
        config=config,
        workspace=workspace,
    )
    result = run(agent.run())
    assert result.status in {"budget", "blocked", "error"}
    assert any(event.kind == "warning" for event in result.events)
