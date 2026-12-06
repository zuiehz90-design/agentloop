"""The contract every tool implements."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class Risk(StrEnum):
    READ = "read"
    WRITE = "write"
    DANGER = "danger"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Any]
    risk: Risk

    def as_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }

    def as_anthropic_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": dict(self.parameters),
        }


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    content: str
    data: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None

    @classmethod
    def success(cls, content: str, data: Mapping[str, Any] | None = None) -> ToolResult:
        return cls(ok=True, content=content, data=dict(data or {}), error=None)

    @classmethod
    def failure(cls, error: str, *, content: str | None = None) -> ToolResult:
        return cls(ok=False, content=content or f"ERROR: {error}", error=error)

    def for_llm(self) -> str:
        if self.ok:
            return self.content
        return f"ERROR: {self.error}"


@runtime_checkable
class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    async def execute(self, arguments: Mapping[str, Any]) -> ToolResult: ...


def object_schema(
    properties: Mapping[str, Any],
    *,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": dict(properties),
        "required": required or [],
        "additionalProperties": False,
    }
