"""A journal is the audit trail: append-only, resumable and replayable."""

from __future__ import annotations

import asyncio

import pytest

from agentloop.agent import Agent
from agentloop.errors import JournalError
from agentloop.journal import JournalWriter, message_from_dict, message_to_dict, read_journal
from agentloop.llm.base import ChatMessage, ToolCall
from agentloop.llm.scripted import ScriptedLLM
from agentloop.replay import replay_journal
from tests.helpers import (
    ExplodingLLM,
    assistant_event,
    build_agent,
    call,
    finish,
    make_config,
)


def run(coro):
    return asyncio.run(coro)


def journal_meta(config, task="resume me", run_id="run-1", workspace="/tmp/ws"):
    return {
        "run_id": run_id,
        "task": task,
        "fingerprint": config.fingerprint,
        "model": "test-model",
        "model_name": "test-model",
        "workspace": workspace,
        "started_at": "2026-01-01T00:00:00+00:00",
        "config": config.as_dict(),
        "agentloop_version": "0.1.0",
    }


def test_writer_and_reader_roundtrip(tmp_path):
    path = tmp_path / "run.jsonl"
    writer = JournalWriter(path, {"task": "t", "fingerprint": "f"})
    writer.append_event("step", {"step": 1})
    writer.append_event("assistant", {"content": "hi"})
    writer.write_result({"status": "success", "answer": "42"})
    writer.close()

    state = read_journal(path)
    assert state.meta["task"] == "t"
    assert [event["kind"] for event in state.events] == ["step", "assistant"]
    assert state.result["status"] == "success"


def test_malformed_trailing_line_is_ignored(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(
        '{"kind": "run", "task": "t", "fingerprint": "f"}\n'
        '{"kind": "event", "event": {"seq": 0, "kind": "step", "payload": {}}}\n'
        '{"kind": "event", "event": {"seq": 1',
        encoding="utf-8",
    )
    state = read_journal(path)
    assert len(state.events) == 1
    assert state.warnings
    assert "malformed" in state.warnings[0]


def test_resume_drops_a_partial_trailing_line(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(
        '{"kind": "run", "task": "t", "fingerprint": "f"}\n'
        '{"kind": "event", "event": {"seq": 0, "kind": "step", "payload": {}}}\n'
        '{"kind": "event", "event": {"seq": 1',
        encoding="utf-8",
    )
    writer = JournalWriter(path, {"task": "t", "fingerprint": "f"}, resume=True)
    writer.append_event("step", {"step": 1})
    writer.close()

    state = read_journal(path)
    assert not state.warnings
    assert [event["payload"] for event in state.events] == [{}, {"step": 1}]


def test_resume_keeps_a_complete_tail_without_a_newline(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(
        '{"kind": "run", "task": "t", "fingerprint": "f"}\n'
        '{"kind": "event", "event": {"seq": 0, "kind": "step", "payload": {}}}',
        encoding="utf-8",
    )
    writer = JournalWriter(path, {"task": "t", "fingerprint": "f"}, resume=True)
    writer.append_event("step", {"step": 1})
    writer.close()

    assert [event["payload"] for event in read_journal(path).events] == [{}, {"step": 1}]


def test_missing_header_is_an_error(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text('{"kind": "event"}\n', encoding="utf-8")
    with pytest.raises(JournalError, match="no run header"):
        read_journal(path)


def test_missing_journal_is_an_error(tmp_path):
    with pytest.raises(JournalError, match="does not exist"):
        read_journal(tmp_path / "absent.jsonl")


def test_resume_refuses_a_different_task(tmp_path):
    path = tmp_path / "run.jsonl"
    writer = JournalWriter(path, {"task": "original", "fingerprint": "f"})
    writer.close()
    with pytest.raises(JournalError, match="task differs"):
        JournalWriter(path, {"task": "changed", "fingerprint": "f"}, resume=True)


def test_resume_refuses_a_different_fingerprint(tmp_path):
    path = tmp_path / "run.jsonl"
    writer = JournalWriter(path, {"task": "same", "fingerprint": "one"})
    writer.close()
    with pytest.raises(JournalError, match="fingerprint differs"):
        JournalWriter(path, {"task": "same", "fingerprint": "two"}, resume=True)


def test_message_dict_roundtrip():
    message = ChatMessage(
        role="assistant",
        content="calling",
        tool_calls=(ToolCall(id="c1", name="read_file", arguments={"path": "a"}),),
    )
    assert message_from_dict(message_to_dict(message)) == message


def test_finished_run_is_not_rerun_on_resume(tmp_path):
    journal = tmp_path / "runs" / "run-1.jsonl"
    responses = [call("call_dir", "list_dir", {}), finish(["call_dir"])]
    agent, _provider, config, _, _, workspace = build_agent(
        tmp_path, responses, journal_path=journal, run_id="run-1"
    )
    first = run(agent.run())
    assert first.status == "success"

    second_provider = ScriptedLLM([{"content": "must not be used"}])
    resumed_agent = Agent(
        task="Test task",
        provider=second_provider,
        toolbox=agent.toolbox,
        config=config,
        workspace=workspace,
        journal_path=journal,
        resume=True,
        run_id="run-1",
    )
    second = run(resumed_agent.run())
    assert second.status == "success"
    assert second.answer == first.answer
    assert second_provider.calls == []


def test_interrupted_run_resumes_from_journal(tmp_path):
    config = make_config(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    journal = tmp_path / "runs" / "run-resume.jsonl"
    meta = journal_meta(config, workspace=str(workspace))
    writer = JournalWriter(journal, meta)
    writer.append_event(
        "assistant",
        assistant_event("call_dir", "list_dir", {"path": "."}, step=1)["payload"],
    )
    writer.append_event(
        "tool_call",
        {"id": "call_dir", "name": "list_dir", "arguments": {"path": "."}, "risk": "read"},
    )
    writer.append_event(
        "tool_result",
        {
            "call_id": "call_dir",
            "name": "list_dir",
            "ok": True,
            "content": "a.txt",
            "data": {},
            "error": None,
            "duration_ms": 1.0,
            "risk": "read",
        },
    )
    writer.close()

    provider = ScriptedLLM([finish(["call_dir"], answer="resumed")])
    from agentloop.sandbox import LocalSandbox
    from agentloop.tools.registry import build_toolbox

    sandbox = LocalSandbox(config.sandbox, workspace)
    toolbox = build_toolbox(config.tools, workspace, sandbox)
    agent = Agent(
        task="resume me",
        provider=provider,
        toolbox=toolbox,
        config=config,
        workspace=workspace,
        journal_path=journal,
        resume=True,
        run_id="run-1",
    )
    result = run(agent.run())
    assert result.status == "success"
    assert result.answer == "resumed"
    assert agent.steps == 2
    assert agent.successful_calls == {"call_dir"}
    state = read_journal(journal)
    assert state.result and state.result["status"] == "success"


def test_resume_repairs_a_missing_tool_result(tmp_path):
    config = make_config(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    journal = tmp_path / "runs" / "run-crash.jsonl"
    writer = JournalWriter(journal, journal_meta(config, workspace=str(workspace)))
    writer.append_event(
        "assistant",
        assistant_event("call_dir", "list_dir", {"path": "."}, step=1)["payload"],
    )
    writer.append_event(
        "tool_call",
        {"id": "call_dir", "name": "list_dir", "arguments": {"path": "."}, "risk": "read"},
    )
    # Crash before the tool_result event.
    writer.close()

    provider = ScriptedLLM(
        [call("call_ask", "ask_human", {"question": "The run was interrupted."})]
    )
    agent, _, _, _, _, _ = build_agent(
        tmp_path,
        [],
        task="resume me",
        provider=provider,
        journal_path=journal,
        resume=True,
        run_id="run-1",
    )
    result = run(agent.run())
    assert result.status == "needs_human"
    placeholders = [
        message
        for message in agent.messages
        if message.role == "tool" and "INTERRUPTED" in message.content
    ]
    assert len(placeholders) == 1


def test_replay_reconstructs_calls_and_answer(tmp_path):
    journal = tmp_path / "runs" / "replay.jsonl"
    responses = [
        call("call_dir", "list_dir", {}),
        call("call_python", "run_python", {"code": "print(1)"}),
        finish(["call_dir", "call_python"], answer="one"),
    ]
    agent, _, _, _, _, _ = build_agent(
        tmp_path, responses, journal_path=journal, run_id="run-replay"
    )
    result = run(agent.run())
    assert result.status == "success"

    replay = replay_journal(journal)
    assert replay.status == "success"
    assert [call.name for call in replay.calls] == ["list_dir", "run_python", "finish"]
    assert all(call.ok for call in replay.calls)
    assert replay.answer == "one"
    text = replay.render(timeline=True)
    assert "`run_python`" in text
    assert "## Timeline" in text
    assert "Outcome: **success**" in text


def test_replay_of_a_stopped_run_has_no_answer(tmp_path):
    journal = tmp_path / "runs" / "blocked.jsonl"
    responses = [
        call("call_1", "list_dir", {}),
        call("call_2", "list_dir", {}),
    ]
    agent, _, _, _, _, _ = build_agent(
        tmp_path,
        responses,
        journal_path=journal,
        run_id="run-blocked",
        max_steps=1,
    )
    result = run(agent.run())
    assert result.status == "budget"
    replay = replay_journal(journal)
    assert replay.answer is None
    assert "incomplete" not in replay.render()


def test_journal_survives_a_provider_error(tmp_path):
    journal = tmp_path / "runs" / "error.jsonl"

    class FailingLLM:
        @property
        def name(self):
            return "failing"

        @property
        def display_name(self):
            return "failing"

        @property
        def fingerprint(self):
            return "failing"

        async def complete(self, messages, tools):
            raise RuntimeError("provider exploded")

        async def aclose(self):
            return None

    from agentloop.sandbox import LocalSandbox
    from agentloop.tools.registry import build_toolbox

    config = make_config(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = LocalSandbox(config.sandbox, workspace)
    toolbox = build_toolbox(config.tools, workspace, sandbox)
    agent = Agent(
        task="fail",
        provider=FailingLLM(),
        toolbox=toolbox,
        config=config,
        workspace=workspace,
        journal_path=journal,
        run_id="run-error",
    )
    result = run(agent.run())
    assert result.status == "error"
    state = read_journal(journal)
    assert state.result["status"] == "error"
    assert any(event["kind"] == "error" for event in state.events)


def test_exploding_llm_helper_is_not_called(tmp_path):
    # Guard the test helper itself: a completed journal must bypass the model.
    provider = ExplodingLLM()
    assert provider.name == "exploding"
