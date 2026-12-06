"""An explicitly unsafe local sandbox.

It runs commands as the current user on the host. It exists so the project can
be demonstrated on a machine without Docker, and it refuses to start unless the
configuration sets ``sandbox.allow_unsafe_local: true``. Never use it for
untrusted models or tasks.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

from agentloop.config import SandboxConfig
from agentloop.sandbox.base import SandboxResult

# The host environment can contain API keys and CI tokens. A local sandbox is
# already unsafe, but it should not hand those secrets to generated code.
_SAFE_ENV = {
    "PATH",
    "HOME",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PYTHONIOENCODING",
}


def _safe_environment() -> dict[str, str]:
    return {key: os.environ[key] for key in _SAFE_ENV if key in os.environ}


class LocalSandbox:
    def __init__(self, config: SandboxConfig, workspace: Path) -> None:
        if config.backend != "local" or not config.allow_unsafe_local:
            raise ValueError("LocalSandbox requires backend 'local' and allow_unsafe_local")
        self.config = config
        self.workspace = workspace

    async def _run(self, command: list[str], timeout_s: float | None) -> SandboxResult:
        self.workspace.mkdir(parents=True, exist_ok=True)
        timeout = timeout_s if timeout_s is not None else self.config.timeout_s
        started = time.perf_counter()
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=self.workspace,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=_safe_environment(),
            )
        except FileNotFoundError as exc:
            return SandboxResult(
                exit_code=127,
                stdout="",
                stderr=str(exc),
                timed_out=False,
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
            timed_out = False
        except TimeoutError:
            process.kill()
            stdout, stderr = await process.communicate()
            timed_out = True
        return SandboxResult(
            exit_code=process.returncode,
            stdout=stdout.decode("utf-8", "replace"),
            stderr=stderr.decode("utf-8", "replace"),
            timed_out=timed_out,
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    async def run_shell(self, command: str, *, timeout_s: float | None = None) -> SandboxResult:
        if os.name == "nt":
            return await self._run(["cmd", "/c", command], timeout_s)
        return await self._run(["sh", "-lc", command], timeout_s)

    async def run_python(self, code: str, *, timeout_s: float | None = None) -> SandboxResult:
        return await self._run([sys.executable, "-c", code], timeout_s)

    async def aclose(self) -> None:
        return None
