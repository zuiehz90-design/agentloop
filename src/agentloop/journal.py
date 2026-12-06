"""Append-only journal of every run.

The journal is the source of truth for observability and replay. Events are
written as they happen, so a crashed run still leaves a readable trace, and a
finished run can be inspected without a model.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentloop.errors import JournalError
from agentloop.llm.base import ChatMessage, ToolCall
from agentloop.utils import utc_now_iso


def message_to_dict(message: ChatMessage) -> dict[str, Any]:
    return message.as_dict()


def message_from_dict(payload: Mapping[str, Any]) -> ChatMessage:
    try:
        calls = tuple(
            ToolCall(
                id=str(call["id"]),
                name=str(call["name"]),
                arguments=dict(call.get("arguments") or {}),
            )
            for call in payload.get("tool_calls") or []
        )
        return ChatMessage(
            role=payload["role"],
            content=str(payload.get("content") or ""),
            tool_calls=calls,
            tool_call_id=payload.get("tool_call_id"),
            name=payload.get("name"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise JournalError(f"malformed message in journal: {exc}") from exc


@dataclass(slots=True)
class JournalState:
    meta: Mapping[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    path: Path | None = None


def read_journal(path: Path) -> JournalState:
    state = JournalState(path=path)
    if not path.is_file():
        raise JournalError(f"journal does not exist: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise JournalError(f"cannot read journal {path}: {exc}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            # A crash can leave a partial final line. Keep the good prefix.
            state.warnings.append(f"ignored malformed line {number}")
            continue
        if not isinstance(record, dict):
            state.warnings.append(f"ignored non-object line {number}")
            continue
        kind = record.get("kind")
        if kind == "run":
            state.meta = record
        elif kind == "event":
            event = record.get("event")
            if isinstance(event, dict):
                state.events.append(event)
        elif kind == "result":
            state.result = record
        else:
            state.warnings.append(f"ignored unknown record kind {kind!r} on line {number}")
    if not state.meta:
        raise JournalError(f"journal {path} has no run header")
    return state


def _prepare_append(path: Path) -> None:
    """Make a journal safe to append to after a crash.

    A crash can leave a partial final line without a newline. Appending straight
    onto it would concatenate two records and lose both, so keep a complete
    tail record (adding only the missing newline) or drop a partial one.
    """
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    boundary = data.rfind(b"\n") + 1
    tail = data[boundary:]
    try:
        json.loads(tail.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        path.write_bytes(data[:boundary])
    else:
        with path.open("ab") as handle:
            handle.write(b"\n")


class JournalWriter:
    """Writes a header, then one JSON object per line."""

    def __init__(
        self,
        path: Path,
        meta: Mapping[str, Any],
        *,
        resume: bool = False,
    ) -> None:
        self.path = path
        self.meta = dict(meta)
        self.events: list[dict[str, Any]] = []
        self.existing_result: dict[str, Any] | None = None
        self.resumed = False
        self._handle: Any = None
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume and path.is_file():
            state = read_journal(path)
            stored = state.meta
            for key in ("fingerprint", "task"):
                if stored.get(key) != meta.get(key):
                    raise JournalError(
                        f"cannot resume: journal {key} differs from this run "
                        f"({stored.get(key)!r} != {meta.get(key)!r})"
                    )
            self.events = state.events
            self.existing_result = state.result
            self.resumed = True
            _prepare_append(path)
            self._handle = path.open("a", encoding="utf-8")
        else:
            self._handle = path.open("w", encoding="utf-8")
            self._write({"kind": "run", **meta})
        seqs: list[int] = []
        for event in self.events:
            try:
                seqs.append(int(event.get("seq", -1)))
            except (TypeError, ValueError):
                continue
        self._seq = max(seqs, default=-1) + 1

    def _write(self, record: Mapping[str, Any]) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._handle.flush()

    def append_event(self, kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        event = {
            "seq": self._seq,
            "kind": kind,
            "at": utc_now_iso(),
            "payload": dict(payload),
        }
        self.events.append(event)
        self._seq += 1
        self._write({"kind": "event", "event": event})
        return event

    def write_result(self, payload: Mapping[str, Any]) -> None:
        self._write({"kind": "result", **payload})

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def journal_summary(path: Path) -> dict[str, Any]:
    state = read_journal(path)
    result = state.result or {}
    return {
        "task": state.meta.get("task"),
        "model": state.meta.get("model"),
        "status": result.get("status"),
        "answer": result.get("answer"),
        "summary": result.get("summary"),
        "events": len(state.events),
    }


def journal_events(path: Path) -> Iterable[dict[str, Any]]:
    yield from read_journal(path).events
