"""The execution sandbox contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@runtime_checkable
class Sandbox(Protocol):
    """Runs shell commands and Python code away from the host filesystem.

    The Docker implementation is the supported one. The local implementation
    exists only for development and requires an explicit opt-in.
    """

    async def run_shell(self, command: str, *, timeout_s: float | None = None) -> SandboxResult: ...

    async def run_python(self, code: str, *, timeout_s: float | None = None) -> SandboxResult: ...

    async def aclose(self) -> None: ...
