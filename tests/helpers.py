"""Shared builders for tests.

Tests use the local sandbox deliberately: it is fast, needs no Docker daemon,
and the sandbox contract itself is tested separately. Production configs
default to Docker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentloop.agent import Agent, ApprovalCallback
from agentloop.config import RunConfig
from agentloop.llm.base import ChatMessage, ToolCall
from agentloop.llm.scripted import ScriptedLLM
from agentloop.sandbox import LocalSandbox
from agentloop.storage import MemoryStore
from agentloop.tools.registry import Toolbox, build_toolbox

DEFAULT_TOOLS = [
    "list_dir",
    "read_file",
    "write_file",
    "run_python",
    "update_plan",
    "remember",
    "recall",
    "ask_human",
]


def scripted(responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return responses


def call(call_id: str, name: str, arguments: dict[str, Any], *, content: str = "") -> dict:
    return {
        "content": content,
        "tool_calls": [{"id": call_id, "name": name, "arguments": arguments}],
    }


def finish(
    evidence: list[str],
    *,
    answer: str = "Verified answer.",
    call_id: str = "call_finish",
) -> dict:
    return call(call_id, "finish", {"answer": answer, "evidence": evidence})


def make_config(
    tmp_path: Path,
    *,
    responses: list[dict[str, Any]] | None = None,
    enabled: list[str] | None = None,
    max_steps: int = 12,
    max_tokens: int = 100_000,
    max_cost_usd: float = 1.0,
    max_seconds: float = 30.0,
    max_identical_actions: int = 3,
    max_context_chars: int = 60_000,
    autonomy: str = "supervised",
    dangerous: str = "allow",
    tool_timeout_s: float = 5.0,
    max_output_chars: int = 8_000,
    allow_unsafe_local: bool = True,
) -> RunConfig:
    payload: dict[str, Any] = {
        "run": {
            "workspace": str(tmp_path / "workspace"),
            "workdir": str(tmp_path / "runs"),
            "max_steps": max_steps,
            "max_tokens": max_tokens,
            "max_cost_usd": max_cost_usd,
            "max_seconds": max_seconds,
            "max_identical_actions": max_identical_actions,
            "max_context_chars": max_context_chars,
        },
        "model": {
            "type": "scripted",
            "name": "test-model",
            "params": {"responses": responses or [{"content": "unused"}]},
        },
        "sandbox": {
            "backend": "local",
            "allow_unsafe_local": allow_unsafe_local,
            "timeout_s": 10,
        },
        "tools": {
            "enabled": enabled if enabled is not None else DEFAULT_TOOLS,
            "max_output_chars": max_output_chars,
            "tool_timeout_s": tool_timeout_s,
        },
        "autonomy": autonomy,
        "approvals": {"dangerous": dangerous},
    }
    return RunConfig.parse(payload)


def build_agent(
    tmp_path: Path,
    responses: list[dict[str, Any]],
    *,
    task: str = "Test task",
    approval_callback: ApprovalCallback | None = None,
    journal_path: Path | None = None,
    resume: bool = False,
    run_id: str | None = None,
    provider: ScriptedLLM | None = None,
    toolbox: Toolbox | None = None,
    memory: MemoryStore | None = None,
    **config_kwargs: Any,
) -> tuple[Agent, ScriptedLLM, RunConfig, Toolbox, LocalSandbox, Path]:
    config = make_config(tmp_path, responses=responses, **config_kwargs)
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    sandbox = LocalSandbox(config.sandbox, workspace)
    if toolbox is None:
        toolbox = build_toolbox(config.tools, workspace, sandbox, memory=memory, task=task)
    if provider is None:
        provider = ScriptedLLM(responses=responses, name="test-model")
    agent = Agent(
        task=task,
        provider=provider,
        toolbox=toolbox,
        config=config,
        workspace=workspace,
        journal_path=journal_path,
        resume=resume,
        run_id=run_id,
        approval_callback=approval_callback,
        memory=memory,
    )
    return agent, provider, config, toolbox, sandbox, workspace


def assistant_event(call_id: str, name: str, arguments: dict[str, Any], step: int) -> dict:
    message = ChatMessage(
        role="assistant",
        content="working",
        tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
    )
    return {
        "kind": "assistant",
        "payload": {
            "step": step,
            "message": message.as_dict(),
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.0},
            "finish_reason": "tool_calls",
            "latency_ms": 1.0,
        },
    }


class ExplodingLLM:
    @property
    def name(self) -> str:
        return "exploding"

    @property
    def display_name(self) -> str:
        return "exploding"

    @property
    def fingerprint(self) -> str:
        return "exploding"

    async def complete(self, messages, tools):  # pragma: no cover - must not run
        raise AssertionError("the model must not be called")

    async def aclose(self) -> None:
        return None
