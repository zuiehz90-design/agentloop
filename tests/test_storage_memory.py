"""History and memory must survive process boundaries."""

from __future__ import annotations

import asyncio

import pytest

from agentloop.agent import Agent
from agentloop.storage import MemoryStore
from agentloop.tools.memory import RecallTool, RememberTool
from tests.helpers import build_agent, call, finish, make_config


def run(coro):
    return asyncio.run(coro)


def test_runs_are_recorded_and_listed(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    store.record_run(
        run_id="r1",
        task="first task",
        status="success",
        summary={"steps": 3, "cost_usd": 0.01},
        answer="done",
        model="mock",
    )
    store.record_run(
        run_id="r2",
        task="second task",
        status="budget",
        summary={"steps": 5, "cost_usd": None},
        answer=None,
        model="mock",
    )
    runs = store.recent_runs()
    assert [run.run_id for run in runs] == ["r2", "r1"]
    assert runs[0].status == "budget"
    assert store.count_runs() == 2
    store.close()


def test_record_run_is_upsert(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    store.record_run(run_id="r1", task="t", status="budget", summary={})
    store.record_run(run_id="r1", task="t", status="success", summary={"steps": 2})
    assert store.count_runs() == 1
    assert store.recent_runs()[0].status == "success"
    store.close()


def test_notes_persist_across_instances(tmp_path):
    path = tmp_path / "state.db"
    first = MemoryStore(path)
    first.add_note("Docker build needs the proxy environment variable", run_id="r1", task="build")
    first.close()

    second = MemoryStore(path)
    notes = second.list_notes()
    assert notes == ["Docker build needs the proxy environment variable"]
    assert second.count_notes() == 1
    second.close()


def test_search_notes_returns_relevant_notes(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    store.add_note("The CSV uses semicolons, not commas")
    store.add_note("The API needs a trailing slash")
    results = store.search_notes("csv semicolons")
    assert results and "semicolons" in results[0]
    assert store.search_notes("unrelatedword") == []
    store.close()


def test_empty_note_is_rejected(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    with pytest.raises(ValueError, match="empty"):
        store.add_note("   ")
    store.close()


def test_remember_and_recall_tools(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    remember = RememberTool(store, run_id="r1", task="task")
    result = run(remember.execute({"note": "pytest -k 'not slow' is the fast suite"}))
    assert result.ok
    assert result.data["note_id"] >= 1

    recall = RecallTool(store)
    found = run(recall.execute({"query": "fast suite"}))
    assert found.ok
    assert "pytest" in found.content
    assert "<untrusted-memory-notes>" in found.content
    assert "no matching" in run(recall.execute({"query": "zebra"})).content
    store.close()


def test_memory_tools_without_a_store_fail_cleanly():
    assert run(RememberTool(None).execute({"note": "x"})).ok is False
    assert run(RecallTool(None).execute({"query": "x"})).ok is False


def test_agent_recalls_notes_before_the_first_call(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    store.add_note("When computing products, print the value before writing it")
    config = make_config(tmp_path)
    agent, _, _, _, _, _ = build_agent(
        tmp_path,
        [finish(["call_dir"])],
        task="compute products for the report",
        max_steps=1,
        memory=store,
    )
    assert any("products" in note for note in agent.notes)
    # The note is in the prompt context, not silently dropped.
    from agentloop.prompts import build_system_prompt

    prompt = build_system_prompt(agent.task, config, tmp_path, notes=agent.notes)
    assert "When computing products" in prompt
    store.close()


def test_remember_tool_adds_to_the_current_notes(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    responses = [
        call("call_remember", "remember", {"note": "Use --no-header when parsing"}),
        finish(["call_remember"], answer="remembered"),
    ]
    agent, _, _, toolbox, sandbox, _ = build_agent(tmp_path, responses)
    # Rebuild the toolbox with memory so the tool has a store.
    from agentloop.tools.registry import build_toolbox

    toolbox = build_toolbox(
        agent.config.tools,
        agent.workspace,
        sandbox,
        memory=store,
        run_id=agent.run_id,
        task=agent.task,
    )
    agent.toolbox = toolbox
    agent.memory = store
    result = run(agent.run())
    assert result.status == "success"
    assert any("--no-header" in note for note in agent.notes)
    store.close()


def test_runner_records_the_run_and_creates_the_database(tmp_path, monkeypatch):
    from agentloop.demo import run_demo

    monkeypatch.chdir(tmp_path)
    artifacts = run(run_demo())
    db = artifacts.journal_path.parent / "agentloop.db"
    assert db.is_file()
    store = MemoryStore(db)
    runs = store.recent_runs()
    assert runs and runs[0].run_id == artifacts.run_id
    assert runs[0].status == "success"
    store.close()


def test_agent_can_call_recall_from_the_toolbox(tmp_path):
    store = MemoryStore(tmp_path / "state.db")
    store.add_note("The answer is stored in answer.txt")
    config = make_config(tmp_path)
    from agentloop.sandbox import LocalSandbox
    from agentloop.tools.registry import build_toolbox

    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    sandbox = LocalSandbox(config.sandbox, workspace)
    toolbox = build_toolbox(config.tools, workspace, sandbox, memory=store)
    from agentloop.llm.scripted import ScriptedLLM

    provider = ScriptedLLM(
        [
            call("call_recall", "recall", {"query": "answer.txt"}),
            finish(["call_recall"], answer="recalled"),
        ]
    )
    agent = Agent(
        task="find the answer",
        provider=provider,
        toolbox=toolbox,
        config=config,
        workspace=workspace,
        memory=store,
    )
    result = run(agent.run())
    assert result.status == "success"
    assert any("answer.txt" in note for note in agent.notes)
    store.close()
