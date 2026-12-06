"""The agent loop.

One iteration is one model decision: either a tool call, a question or a
completion. The loop owns the hard stops (budgets, repeated actions, missing
evidence) so the model cannot talk its way past them.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jsonschema

from agentloop import __version__
from agentloop.config import RunConfig
from agentloop.errors import AgentloopError, ConfigError, JournalError, LLMError
from agentloop.journal import JournalWriter, message_from_dict, message_to_dict, read_journal
from agentloop.llm.base import LLM, ChatMessage, ToolCall, Usage
from agentloop.prompts import (
    build_system_prompt,
    compact_messages,
    conversation_chars,
)
from agentloop.storage import MemoryStore
from agentloop.tools.base import Risk, ToolResult, ToolSpec
from agentloop.tools.finish import FinishTool
from agentloop.tools.human import AskHumanTool
from agentloop.tools.memory import RememberTool
from agentloop.tools.plan import UpdatePlanTool
from agentloop.tools.registry import Toolbox
from agentloop.utils import (
    canonical_json,
    estimate_tokens,
    get_git_state,
    new_run_id,
    truncate_text,
    utc_now_iso,
)

ApprovalCallback = Callable[[str, Mapping[str, Any]], Awaitable[bool]]

_TERMINAL = {"success", "budget", "blocked", "needs_human", "error"}


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    kind: str
    payload: Mapping[str, Any]
    at: str


@dataclass(slots=True)
class RunResult:
    status: str
    answer: str | None
    stop_reason: str | None
    events: list[Event]
    summary: Mapping[str, Any]

    @property
    def ok(self) -> bool:
        return self.status == "success"


class Agent:
    def __init__(
        self,
        *,
        task: str,
        provider: LLM,
        toolbox: Toolbox,
        config: RunConfig,
        workspace: Path,
        journal_path: Path | None = None,
        resume: bool = False,
        run_id: str | None = None,
        approval_callback: ApprovalCallback | None = None,
        memory: MemoryStore | None = None,
    ) -> None:
        if not task.strip():
            raise ConfigError("task must not be empty")
        self.task = task.strip()
        self.provider = provider
        self.toolbox = toolbox
        self.config = config
        self.workspace = workspace
        self.journal_path = journal_path
        self.resume = resume
        self.run_id = run_id or new_run_id()
        self.approval_callback = approval_callback
        self.memory = memory

        self.messages: list[ChatMessage] = [ChatMessage(role="user", content=f"Task: {self.task}")]
        self.plan: list[dict[str, str]] = []
        self.notes: list[str] = (
            memory.search_notes(self.task, limit=5) if memory is not None else []
        )
        self.events: list[Event] = []
        self.steps = 0
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0
        self.cost_known = True
        self.token_estimated = False
        self.tool_counts: Counter[str] = Counter()
        self.valid_calls: set[str] = set()
        self.successful_calls: set[str] = set()
        self.seen_call_ids: set[str] = set()
        self.action_counts: Counter[str] = Counter()
        self.approvals: list[dict[str, Any]] = []
        self.human_question: str | None = None
        self.answer: str | None = None
        self.status: str | None = None
        self.stop_reason: str | None = None
        self._started = time.monotonic()
        self._journal: JournalWriter | None = None
        self._ran = False

    # -- public -------------------------------------------------------------

    async def run(self) -> RunResult:
        if self._ran:
            raise ConfigError("an Agent instance runs once; create a new one to run again")
        self._ran = True
        meta = self._meta()
        if self.journal_path is not None:
            try:
                self._journal = JournalWriter(self.journal_path, meta, resume=self.resume)
            except JournalError:
                raise
            if self._journal.existing_result is not None:
                stored_status = str(self._journal.existing_result.get("status") or "")
                if stored_status in _TERMINAL:
                    completed = self._completed_result(self._journal.existing_result)
                    self._journal.close()
                    return completed
            if self._journal.resumed:
                self._restore(self._journal.events)
        self._emit(
            "run_started",
            {
                "task": self.task,
                "resumed": bool(self._journal and self._journal.resumed),
                "steps_used": self.steps,
            },
        )
        try:
            await self._loop()
        finally:
            if self.status is None:
                self._stop("error", "loop ended without a terminal state")
            result = self._result()
            if self.memory is not None and result.status in {"blocked", "needs_human", "error"}:
                with contextlib.suppress(Exception):
                    self.memory.add_note(
                        f"{self.task[:120]} -> {result.status}: {result.stop_reason or ''}",
                        run_id=self.run_id,
                        task=self.task,
                    )
            if self._journal is not None:
                self._journal.write_result(
                    {
                        "status": result.status,
                        "answer": result.answer,
                        "stop_reason": result.stop_reason,
                        "finished_at": utc_now_iso(),
                        "summary": dict(result.summary),
                    }
                )
                self._journal.close()
        return self._result()

    # -- loop ---------------------------------------------------------------

    async def _loop(self) -> None:
        while self.status is None:
            budget = self._budget_reason()
            if budget:
                self._stop("budget", budget)
                break
            self.steps += 1
            self._emit("step", {"step": self.steps})
            self._compact_if_needed()
            messages = self._model_messages()
            started = time.perf_counter()
            try:
                response = await self.provider.complete(messages, self.toolbox.specs)
            except LLMError as exc:
                self._emit("error", {"where": "model", "message": str(exc)})
                self._stop("error", f"model call failed: {exc}")
                break
            except Exception as exc:  # a provider bug must not lose the journal
                self._emit(
                    "error",
                    {"where": "model", "message": f"{type(exc).__name__}: {exc}"},
                )
                self._stop("error", f"unexpected model error: {type(exc).__name__}: {exc}")
                break
            latency_ms = (time.perf_counter() - started) * 1000
            self.llm_calls += 1
            message = self._normalise_call_ids(response.message)
            response = replace(response, message=message)
            self._record_usage(response.usage, messages, message)
            self.messages.append(message)
            self._emit(
                "assistant",
                {
                    "step": self.steps,
                    "message": message_to_dict(message),
                    "usage": _usage_dict(response.usage),
                    "finish_reason": response.finish_reason,
                    "latency_ms": round(latency_ms, 2),
                },
            )

            if not message.tool_calls:
                self._emit("no_tool_call", {"step": self.steps})
                self.messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            "You replied without calling a tool. Use one tool now, or call "
                            "finish with evidence from successful calls."
                        ),
                    )
                )
                continue

            for call in message.tool_calls:
                if self.status is not None:
                    self._emit(
                        "tool_skipped",
                        {"call_id": call.id, "name": call.name, "reason": "run already stopped"},
                    )
                    self.messages.append(
                        ChatMessage(
                            role="tool",
                            tool_call_id=call.id,
                            content="SKIPPED: the run stopped before this call ran.",
                        )
                    )
                    continue
                result = await self._execute_call(call)
                result = replace(
                    result,
                    content=truncate_text(result.content, self.config.tools.max_output_chars),
                )
                self.messages.append(
                    ChatMessage(
                        role="tool",
                        tool_call_id=call.id,
                        name=call.name,
                        content=result.for_llm(),
                    )
                )

    # -- tools --------------------------------------------------------------

    async def _execute_call(self, call: ToolCall) -> ToolResult:
        tool = self.toolbox.get(call.name)
        risk = tool.spec.risk if tool is not None else None
        self._emit(
            "tool_call",
            {
                "id": call.id,
                "name": call.name,
                "arguments": dict(call.arguments),
                "risk": risk.value if risk else None,
            },
        )
        started = time.perf_counter()
        if call.id in self.valid_calls:
            result = ToolResult.failure(f"duplicate tool call id: {call.id}")
            self._emit_result(call, result, started, risk)
            return result

        key = call.name + ":" + canonical_json(dict(call.arguments))
        self.action_counts[key] += 1
        if self.action_counts[key] > self.config.run.max_identical_actions:
            self._stop(
                "blocked",
                f"repeated identical action {self.action_counts[key]} times: {call.name}",
            )
            result = ToolResult.failure(
                "run stopped: this identical action was repeated without progress"
            )
            self._emit_result(call, result, started, risk)
            return result

        self.valid_calls.add(call.id)
        self.tool_counts[call.name] += 1
        if tool is None:
            result = ToolResult.failure(f"unknown tool: {call.name}")
            self._emit_result(call, result, started, risk)
            return result
        if call.argument_error:
            result = ToolResult.failure(call.argument_error)
            self._emit_result(call, result, started, risk)
            return result
        invalid = _validate_arguments(tool.spec, call.arguments)
        if invalid:
            result = ToolResult.failure(invalid)
            self._emit_result(call, result, started, risk)
            return result

        if isinstance(tool, FinishTool):
            result = self._finish(call.arguments)
            self._emit_result(call, result, started, risk)
            return result
        if isinstance(tool, AskHumanTool):
            result = await tool.execute(call.arguments)
            question = call.arguments.get("question")
            self.human_question = str(question) if question else None
            self._emit("human_question", {"question": self.human_question})
            self._stop("needs_human", "agent asked a question")
            self._emit_result(call, result, started, risk)
            return result

        approved = await self._approval(tool.spec, call.arguments)
        if not approved:
            result = ToolResult.failure(
                f"action {call.name!r} was not approved; choose another approach or ask the human"
            )
            self._emit_result(call, result, started, risk)
            return result

        try:
            result = await asyncio.wait_for(
                tool.execute(call.arguments), timeout=self.config.tools.tool_timeout_s
            )
        except TimeoutError:
            result = ToolResult.failure(
                f"tool {call.name} timed out after {self.config.tools.tool_timeout_s:.0f}s"
            )
        except AgentloopError as exc:
            result = ToolResult.failure(str(exc))
        except Exception as exc:
            result = ToolResult.failure(f"tool {call.name} failed: {type(exc).__name__}: {exc}")

        if result.ok:
            self.successful_calls.add(call.id)
            if isinstance(tool, RememberTool):
                note = result.data.get("note")
                if isinstance(note, str) and note not in self.notes:
                    self.notes.append(note)
                    if len(self.notes) > 12:
                        del self.notes[0]
        else:
            self._note_failure(call.name, result.error or result.content)
        if isinstance(tool, UpdatePlanTool) and result.ok:
            steps = result.data.get("plan")
            if isinstance(steps, list):
                self.plan = [dict(step) for step in steps if isinstance(step, dict)]
                self._emit("plan", {"steps": self.plan})
        self._emit_result(call, result, started, risk)
        return result

    def _finish(self, arguments: Mapping[str, Any]) -> ToolResult:
        answer = arguments.get("answer")
        evidence = arguments.get("evidence")
        if not isinstance(answer, str) or not answer.strip():
            return ToolResult.failure("answer must be a non-empty string")
        if not isinstance(evidence, list) or not evidence:
            return ToolResult.failure("finish needs at least one evidence tool_call_id")
        ids = [str(item) for item in evidence]
        unknown = [item for item in ids if item not in self.valid_calls]
        failed = [
            item for item in ids if item in self.valid_calls and item not in self.successful_calls
        ]
        if unknown:
            return ToolResult.failure(
                "evidence ids were not tool calls in this run: " + ", ".join(unknown)
            )
        if failed:
            return ToolResult.failure("evidence ids refer to failed calls: " + ", ".join(failed))
        self.answer = answer.strip()
        self._emit("finish", {"answer": self.answer, "evidence": ids})
        self._stop("success", "finish accepted with evidence: " + ", ".join(ids))
        return ToolResult.success("Task complete. The answer and evidence were recorded.")

    def _emit_result(
        self,
        call: ToolCall,
        result: ToolResult,
        started: float,
        risk: Risk | None,
    ) -> None:
        content = truncate_text(result.content, self.config.tools.max_output_chars)
        self._emit(
            "tool_result",
            {
                "call_id": call.id,
                "name": call.name,
                "ok": result.ok,
                "content": content,
                "truncated": len(content) < len(result.content),
                "data": dict(result.data),
                "error": result.error,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "risk": risk.value if risk else None,
            },
        )

    async def _approval(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> bool:
        if self.config.autonomy == "read_only" and spec.risk is not Risk.READ:
            self._emit(
                "approval",
                {
                    "tool": spec.name,
                    "risk": spec.risk.value,
                    "approved": False,
                    "policy": "read_only",
                },
            )
            return False
        if spec.risk is not Risk.DANGER:
            return True
        policy = self.config.approvals.dangerous
        if policy == "deny":
            self._emit(
                "approval",
                {"tool": spec.name, "risk": spec.risk.value, "approved": False, "policy": "deny"},
            )
            return False
        if policy == "allow":
            self._emit(
                "approval",
                {"tool": spec.name, "risk": spec.risk.value, "approved": True, "policy": "allow"},
            )
            return True
        if self.approval_callback is None:
            self._emit(
                "approval",
                {
                    "tool": spec.name,
                    "risk": spec.risk.value,
                    "approved": False,
                    "policy": "ask",
                    "reason": "no human available",
                },
            )
            return False
        try:
            approved = bool(await self.approval_callback(spec.name, dict(arguments)))
        except Exception as exc:
            self._emit(
                "approval",
                {
                    "tool": spec.name,
                    "risk": spec.risk.value,
                    "approved": False,
                    "policy": "ask",
                    "reason": f"callback error: {type(exc).__name__}: {exc}",
                },
            )
            return False
        record = {
            "tool": spec.name,
            "risk": spec.risk.value,
            "approved": approved,
            "policy": "ask",
            "arguments": dict(arguments),
        }
        self.approvals.append(record)
        self._emit("approval", record)
        return approved

    # -- budgets and context ------------------------------------------------

    def _budget_reason(self) -> str | None:
        if self.steps >= self.config.run.max_steps:
            return f"step budget exhausted ({self.config.run.max_steps})"
        elapsed = time.monotonic() - self._started
        if elapsed >= self.config.run.max_seconds:
            return f"time budget exhausted ({self.config.run.max_seconds:.0f}s)"
        used_tokens = self.prompt_tokens + self.completion_tokens
        if used_tokens >= self.config.run.max_tokens:
            return f"token budget exhausted ({used_tokens}/{self.config.run.max_tokens})"
        if self.cost_known and self.cost_usd >= self.config.run.max_cost_usd:
            return f"cost budget exhausted (${self.cost_usd:.4f})"
        return None

    def _compact_if_needed(self) -> None:
        system = build_system_prompt(
            self.task, self.config, self.workspace, plan=self.plan, notes=self.notes
        )
        if conversation_chars(self.messages) + len(system) <= self.config.run.max_context_chars:
            return
        before = len(self.messages)
        compacted = compact_messages(
            self.messages,
            task=self.task,
            plan=self.plan,
            notes=self.notes,
            keep_recent=8,
        )
        if len(compacted) < before:
            self.messages = compacted
            self._emit(
                "compacted",
                {
                    "removed": before - len(compacted),
                    "kept": len(compacted),
                    "chars": conversation_chars(compacted),
                },
            )

    def _model_messages(self) -> list[ChatMessage]:
        system = build_system_prompt(
            self.task, self.config, self.workspace, plan=self.plan, notes=self.notes
        )
        return [ChatMessage(role="system", content=system), *self.messages]

    def _record_usage(
        self, usage: Usage, messages: Sequence[ChatMessage], message: ChatMessage
    ) -> None:
        prompt = usage.prompt_tokens
        completion = usage.completion_tokens
        if prompt is None:
            prompt = sum(estimate_tokens(item.content) for item in messages)
            self.token_estimated = True
        if completion is None:
            completion = estimate_tokens(message.content)
            self.token_estimated = True
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        if usage.cost_usd is None:
            self.cost_known = False
        else:
            self.cost_usd += usage.cost_usd

    def _normalise_call_ids(self, message: ChatMessage) -> ChatMessage:
        if not message.tool_calls:
            return message
        calls: list[ToolCall] = []
        changed = False
        for index, call in enumerate(message.tool_calls, start=1):
            call_id = call.id or f"call_{self.steps}_{index}"
            base = call_id
            suffix = 1
            while call_id in self.seen_call_ids:
                call_id = f"{base}_{suffix}"
                suffix += 1
            if call_id != call.id:
                changed = True
                call = replace(call, id=call_id)
            self.seen_call_ids.add(call_id)
            calls.append(call)
        if not changed:
            return message
        self._emit("warning", {"message": "duplicate tool call id(s) were renamed"})
        return replace(message, tool_calls=tuple(calls))

    def _note_failure(self, name: str, detail: str | None) -> None:
        text = " ".join((detail or "").split())
        if len(text) > 160:
            text = text[:159] + "…"
        note = f"{name} failed: {text}" if text else f"{name} failed"
        if note not in self.notes:
            self.notes.append(note)
        if len(self.notes) > 12:
            del self.notes[0]

    # -- journal ------------------------------------------------------------

    def _meta(self) -> dict[str, Any]:
        commit, dirty = get_git_state()
        return {
            "run_id": self.run_id,
            "task": self.task,
            "model": self.provider.display_name,
            "model_name": self.provider.name,
            "provider_fingerprint": self.provider.fingerprint,
            "fingerprint": self.config.fingerprint,
            "config": self.config.as_dict(),
            "workspace": str(self.workspace),
            "started_at": utc_now_iso(),
            "git_commit": commit,
            "git_dirty": dirty,
            "agentloop_version": __version__,
        }

    def _emit(self, kind: str, payload: Mapping[str, Any]) -> None:
        if self._journal is not None:
            stored = self._journal.append_event(kind, payload)
            self.events.append(
                Event(
                    seq=int(stored["seq"]),
                    kind=kind,
                    payload=dict(payload),
                    at=str(stored["at"]),
                )
            )
            return
        self.events.append(
            Event(seq=len(self.events), kind=kind, payload=dict(payload), at=utc_now_iso())
        )

    def _stop(self, status: str, reason: str | None) -> None:
        if status not in _TERMINAL:
            raise ConfigError(f"unknown terminal status: {status}")
        if self.status is None:
            self.status = status
            self.stop_reason = reason
            self._emit("stopped", {"status": status, "reason": reason})

    def _restore(self, events: Sequence[Mapping[str, Any]]) -> None:
        self.messages = [ChatMessage(role="user", content=f"Task: {self.task}")]
        steps = 0
        for event in events:
            kind = event.get("kind")
            payload = event.get("payload") or {}
            if kind == "assistant":
                try:
                    message = message_from_dict(payload["message"])
                except JournalError:
                    continue
                self.messages.append(message)
                steps = max(steps, int(payload.get("step") or 0))
                self.llm_calls += 1
                usage = payload.get("usage") or {}
                prompt = usage.get("prompt_tokens")
                completion = usage.get("completion_tokens")
                cost = usage.get("cost_usd")
                if isinstance(prompt, int):
                    self.prompt_tokens += prompt
                else:
                    self.token_estimated = True
                if isinstance(completion, int):
                    self.completion_tokens += completion
                else:
                    self.token_estimated = True
                if isinstance(cost, (int, float)):
                    self.cost_usd += float(cost)
                else:
                    self.cost_known = False
            elif kind == "tool_call":
                call_id = str(payload.get("id", ""))
                if not call_id:
                    continue
                self.valid_calls.add(call_id)
                self.seen_call_ids.add(call_id)
                name = str(payload.get("name", ""))
                arguments = payload.get("arguments") or {}
                key = name + ":" + canonical_json(dict(arguments))
                self.action_counts[key] += 1
                self.tool_counts[name] += 1
                self.messages.append(
                    ChatMessage(
                        role="tool",
                        tool_call_id=call_id,
                        name=name or None,
                        content="INTERRUPTED: this tool call has no recorded result.",
                    )
                )
            elif kind == "tool_result":
                call_id = str(payload.get("call_id", ""))
                ok = bool(payload.get("ok"))
                content = str(payload.get("content") or "")
                for index in range(len(self.messages) - 1, -1, -1):
                    message = self.messages[index]
                    if message.role == "tool" and message.tool_call_id == call_id:
                        self.messages[index] = ChatMessage(
                            role="tool",
                            tool_call_id=call_id,
                            name=message.name,
                            content=content,
                        )
                        break
                if ok:
                    self.successful_calls.add(call_id)
            elif kind == "plan":
                steps_payload = payload.get("steps")
                if isinstance(steps_payload, list):
                    self.plan = [dict(step) for step in steps_payload if isinstance(step, dict)]
            elif kind == "human_question":
                question = payload.get("question")
                if isinstance(question, str):
                    self.human_question = question
            elif kind == "finish":
                answer = payload.get("answer")
                if isinstance(answer, str):
                    self.answer = answer
        self.steps = steps
        self._repair_tool_pairs()

    def _repair_tool_pairs(self) -> None:
        """A crash can leave an assistant tool call without a result.

        Providers reject a conversation where a tool call has no tool message.
        Resume inserts an explicit interrupted result so the model can replan
        instead of the whole run failing to load.
        """
        answered = {message.tool_call_id for message in self.messages if message.role == "tool"}
        rebuilt: list[ChatMessage] = []
        for message in self.messages:
            rebuilt.append(message)
            for call in message.tool_calls:
                if call.id not in answered:
                    rebuilt.append(
                        ChatMessage(
                            role="tool",
                            tool_call_id=call.id,
                            name=call.name,
                            content="INTERRUPTED: this tool call has no recorded result.",
                        )
                    )
                    answered.add(call.id)
        self.messages = rebuilt

    def _completed_result(self, stored: Mapping[str, Any]) -> RunResult:
        summary = stored.get("summary") or {}
        try:
            if self.journal_path is None:
                raise JournalError("no journal path")
            events = [
                Event(
                    seq=int(item.get("seq", 0)),
                    kind=str(item.get("kind", "")),
                    payload=item.get("payload") or {},
                    at=str(item.get("at", "")),
                )
                for item in read_journal(self.journal_path).events
            ]
        except (JournalError, OSError):
            events = []
        return RunResult(
            status=str(stored.get("status") or "error"),
            answer=stored.get("answer"),
            stop_reason=stored.get("stop_reason"),
            events=events,
            summary=summary,
        )

    def _result(self) -> RunResult:
        if self.status is None:
            self._stop("error", "run has no result")
        assert self.status is not None
        elapsed = time.monotonic() - self._started
        summary = {
            "steps": self.steps,
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "token_estimated": self.token_estimated,
            "cost_usd": round(self.cost_usd, 8) if self.cost_known else None,
            "cost_known": self.cost_known,
            "elapsed_s": round(elapsed, 3),
            "tool_calls": dict(self.tool_counts),
            "plan": self.plan,
            "notes": list(self.notes),
            "approvals": list(self.approvals),
            "human_question": self.human_question,
            "workspace": str(self.workspace),
        }
        return RunResult(
            status=self.status,
            answer=self.answer,
            stop_reason=self.stop_reason,
            events=list(self.events),
            summary=summary,
        )


def _usage_dict(usage: Usage) -> dict[str, Any]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cost_usd": usage.cost_usd,
    }


def _validate_arguments(spec: ToolSpec, arguments: Mapping[str, Any]) -> str | None:
    try:
        jsonschema.validate(instance=dict(arguments), schema=dict(spec.parameters))
    except jsonschema.ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path)
        suffix = f" at {location}" if location else ""
        return f"invalid arguments for {spec.name}{suffix}: {exc.message}"
    except jsonschema.SchemaError as exc:
        return f"tool {spec.name} has an invalid parameter schema: {exc.message}"
    return None


def parse_json_arguments(raw: str) -> tuple[dict[str, Any], str | None]:
    """Exposed for tests and adapters that receive JSON-encoded arguments."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"arguments are not valid JSON: {exc}"
    if not isinstance(value, dict):
        return {}, "arguments must be a JSON object"
    return value, None
