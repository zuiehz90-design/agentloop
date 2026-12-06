"""Compaction must keep the objective, plan and notes while dropping bulk."""

from __future__ import annotations

from pathlib import Path

from agentloop.config import RunConfig
from agentloop.llm.base import ChatMessage
from agentloop.prompts import (
    build_system_prompt,
    compact_messages,
    conversation_chars,
    estimate_conversation_tokens,
)


def config(**overrides):
    payload = {
        "model": {
            "type": "scripted",
            "name": "s",
            "params": {"responses": [{"content": "x"}]},
        },
        "run": {"max_steps": 9, "max_tokens": 1234, "max_seconds": 12, "max_cost_usd": 0.5},
    }
    payload.update(overrides)
    return RunConfig.parse(payload)


def test_system_prompt_contains_objective_budgets_and_autonomy(tmp_path: Path):
    prompt = build_system_prompt("Find the answer in the CSV", config(), tmp_path)
    assert "Find the answer in the CSV" in prompt
    assert "read-only" in prompt.lower() or "supervised" in prompt.lower()
    assert "9 model steps" in prompt
    assert "1234 tokens" in prompt
    assert "12s" in prompt
    assert "$0.50" in prompt
    assert "untrusted" in prompt.lower()


def test_system_prompt_includes_plan_and_notes(tmp_path: Path):
    prompt = build_system_prompt(
        "task",
        config(),
        tmp_path,
        plan=[{"id": "a", "description": "first", "status": "done"}],
        notes=["run_python failed: boom"],
    )
    assert "- [done] a: first" in prompt
    assert "run_python failed: boom" in prompt


def test_compaction_keeps_recent_messages_and_summarises_old_ones():
    messages = [ChatMessage(role="user", content="objective")]
    for index in range(10):
        messages.append(ChatMessage(role="assistant", content=f"thought {index} " + "x" * 200))
        messages.append(ChatMessage(role="tool", tool_call_id=f"c{index}", content="y" * 200))
    compacted = compact_messages(
        messages,
        task="objective",
        plan=[{"id": "a", "description": "first", "status": "in_progress"}],
        notes=["remember this"],
        keep_recent=6,
    )
    assert len(compacted) < len(messages)
    assert compacted[0].role == "user"
    assert "Objective: objective" in compacted[0].content
    assert "Summary of" in compacted[0].content
    assert "remember this" in compacted[0].content
    assert "[in_progress] a" in compacted[0].content
    assert compacted[-1].content == "y" * 200


def test_compaction_does_not_split_a_tool_pair():
    messages = [ChatMessage(role="user", content="start")]
    for index in range(6):
        messages.append(ChatMessage(role="assistant", content=f"a{index}"))
        messages.append(ChatMessage(role="tool", tool_call_id=f"c{index}", content="result"))
    compacted = compact_messages(messages, task="t", plan=[], notes=[], keep_recent=5)
    # If the cut landed on a tool message, the assistant that requested it would
    # be missing. Every tool message must still follow its assistant message.
    for index, message in enumerate(compacted):
        if message.role == "tool" and index > 0:
            assert compacted[index - 1].role in {"assistant", "tool"}


def test_short_conversations_are_not_compacted():
    messages = [ChatMessage(role="user", content="only")]
    assert compact_messages(messages, task="t", plan=[], notes=[]) == messages


def test_conversation_size_helpers():
    messages = [
        ChatMessage(role="user", content="abcd"),
        ChatMessage(role="assistant", content="efgh"),
    ]
    assert conversation_chars(messages) == 8
    assert estimate_conversation_tokens(messages) == 2
