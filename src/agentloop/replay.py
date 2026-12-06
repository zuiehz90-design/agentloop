"""Replay a journal without a model.

Replay does not re-run tools: it reconstructs what happened from the recorded
calls and results. That is what makes a run auditable after the fact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentloop.journal import JournalState, read_journal


@dataclass(slots=True)
class ReplayedCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    risk: str | None = None
    ok: bool | None = None
    content: str | None = None
    error: str | None = None
    duration_ms: float | None = None
    skipped: bool = False


@dataclass(slots=True)
class Replay:
    state: JournalState
    calls: list[ReplayedCall] = field(default_factory=list)
    plan: list[dict[str, str]] = field(default_factory=list)
    answer: str | None = None

    @property
    def status(self) -> str | None:
        return (self.state.result or {}).get("status")

    def render(self, *, timeline: bool = False) -> str:
        meta = self.state.meta
        result = self.state.result or {}
        summary = result.get("summary") or {}
        lines = [
            f"# Run {meta.get('run_id', 'unknown')}",
            "",
            f"- Task: {meta.get('task', '')}",
            f"- Model: {meta.get('model', '')}",
            f"- Fingerprint: `{meta.get('fingerprint', '')}`",
            f"- Started: {meta.get('started_at', '?')}",
            f"- Finished: {result.get('finished_at', '?')}",
            f"- Outcome: **{result.get('status', 'incomplete')}**"
            + (f" ({result.get('stop_reason')})" if result.get("stop_reason") else ""),
            f"- Steps: {summary.get('steps', '?')}",
        ]
        if summary.get("cost_usd") is not None:
            lines.append(f"- Cost: ${summary['cost_usd']:.4f}")
        if self.plan:
            lines.extend(["", "## Plan", ""])
            lines.extend(
                f"- [{step['status']}] {step['id']}: {step['description']}" for step in self.plan
            )
        lines.extend(["", "## Tool calls", ""])
        if not self.calls:
            lines.append("No tool calls.")
        for index, call in enumerate(self.calls, start=1):
            if call.skipped:
                status = "skipped"
            elif call.ok is None:
                status = "no result"
            else:
                status = "ok" if call.ok else "failed"
            duration = f" {call.duration_ms:.0f} ms" if call.duration_ms is not None else ""
            lines.append(f"{index}. `{call.name}` [{call.risk or '?'}] - {status}{duration}")
            lines.append(
                "   args: " + json.dumps(call.arguments, ensure_ascii=False, sort_keys=True)[:400]
            )
            body = call.error if not call.ok and call.error else call.content
            if body:
                first = " ".join(body.split())
                if len(first) > 500:
                    first = first[:499] + "…"
                lines.append(f"   result: {first}")
        if self.answer:
            lines.extend(["", "## Answer", "", self.answer])
        if self.state.warnings:
            lines.extend(["", "## Warnings", ""])
            lines.extend(f"- {warning}" for warning in self.state.warnings)
        if timeline:
            lines.extend(["", "## Timeline", ""])
            for event in self.state.events:
                payload = event.get("payload") or {}
                detail = payload.get("name") or payload.get("step") or ""
                lines.append(f"- `{event.get('seq')}` {event.get('kind')} {detail}".rstrip())
        return "\n".join(lines) + "\n"


def replay_journal(path: Path) -> Replay:
    state = read_journal(path)
    replay = Replay(state=state)
    by_id: dict[str, ReplayedCall] = {}

    for event in state.events:
        kind = event.get("kind")
        payload = event.get("payload") or {}
        if kind == "tool_call":
            call = ReplayedCall(
                call_id=str(payload.get("id", "")),
                name=str(payload.get("name", "")),
                arguments=dict(payload.get("arguments") or {}),
                risk=payload.get("risk"),
            )
            replay.calls.append(call)
            by_id[call.call_id] = call
        elif kind == "tool_result":
            call = by_id.get(str(payload.get("call_id", "")))
            if call is None:
                continue
            call.ok = bool(payload.get("ok"))
            call.content = payload.get("content")
            call.error = payload.get("error")
            duration = payload.get("duration_ms")
            call.duration_ms = float(duration) if isinstance(duration, (int, float)) else None
        elif kind == "tool_skipped":
            call = by_id.get(str(payload.get("call_id", "")))
            if call is not None:
                call.skipped = True
        elif kind == "plan":
            steps = payload.get("steps")
            if isinstance(steps, list):
                replay.plan = [dict(step) for step in steps if isinstance(step, dict)]
        elif kind == "finish":
            answer = payload.get("answer")
            if isinstance(answer, str):
                replay.answer = answer

    if replay.answer is None and isinstance((state.result or {}).get("answer"), str):
        replay.answer = (state.result or {})["answer"]
    return replay
