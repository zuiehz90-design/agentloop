"""Docker-backed execution.

The container has no network by default, a read-only root filesystem, a
writable workspace mount, a memory cap, a CPU cap and a PID cap. The image is
built from ``sandbox/Dockerfile``; Docker itself must already be installed.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from agentloop.config import SandboxConfig
from agentloop.errors import SandboxError
from agentloop.sandbox.base import SandboxResult

Runner = Callable[[Sequence[str], float], Awaitable[SandboxResult]]


class DockerSandbox:
    def __init__(
        self,
        config: SandboxConfig,
        workspace: Path,
        *,
        runner: Runner | None = None,
    ) -> None:
        self.config = config
        self.workspace = workspace
        self._runner = runner or _run_subprocess

    def _command(self, command: Sequence[str]) -> list[str]:
        args = [
            "docker",
            "run",
            "--rm",
        ]
        # A bind mount is owned by the host user. On POSIX, run as that uid so
        # the non-root image user can still write the workspace. Docker Desktop
        # on Windows maps ownership itself, so no flag is added there.
        if os.name != "nt" and hasattr(os, "getuid"):
            args.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        args.extend(
            [
                "--network",
                "bridge" if self.config.network else "none",
                "--memory",
                self.config.memory,
                "--cpus",
                str(self.config.cpus),
                "--pids-limit",
                str(self.config.pids_limit),
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "-v",
                f"{self.workspace.resolve()}:/workspace:rw",
                "-w",
                "/workspace",
                self.config.image,
                *command,
            ]
        )
        return args

    async def _run(self, command: Sequence[str], timeout_s: float | None) -> SandboxResult:
        self.workspace.mkdir(parents=True, exist_ok=True)
        timeout = timeout_s if timeout_s is not None else self.config.timeout_s
        if timeout <= 0:
            raise SandboxError("sandbox timeout must be positive")
        return await self._runner(self._command(command), timeout)

    async def run_shell(self, command: str, *, timeout_s: float | None = None) -> SandboxResult:
        return await self._run(["sh", "-lc", command], timeout_s)

    async def run_python(self, code: str, *, timeout_s: float | None = None) -> SandboxResult:
        return await self._run(["python", "-c", code], timeout_s)

    async def aclose(self) -> None:
        return None


async def _run_subprocess(command: Sequence[str], timeout_s: float) -> SandboxResult:
    started = time.perf_counter()
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise SandboxError(
            "docker is not installed or not on PATH; install Docker Desktop or use "
            "sandbox.backend 'local' only for development"
        ) from exc
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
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
