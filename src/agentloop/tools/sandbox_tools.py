"""Shell and Python execution, always through the sandbox."""

from __future__ import annotations

from collections.abc import Mapping

from agentloop.errors import SandboxError
from agentloop.sandbox.base import Sandbox, SandboxResult
from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema


def _format(result: SandboxResult, label: str) -> str:
    lines = [f"{label} finished with exit code {result.exit_code}"]
    if result.timed_out:
        lines[0] = f"{label} timed out after {result.duration_ms / 1000:.1f}s"
    if result.stdout:
        lines.extend(["", "stdout:", result.stdout.rstrip()])
    if result.stderr:
        lines.extend(["", "stderr:", result.stderr.rstrip()])
    return "\n".join(lines)


class RunShellTool:
    spec = ToolSpec(
        name="run_shell",
        description=(
            "Run a shell command inside the isolated sandbox, with the workspace as "
            "the working directory. Use it for tests, builds and file inspection. "
            "The sandbox has no network by default."
        ),
        parameters=object_schema(
            {"command": {"type": "string", "description": "Shell command to execute"}},
            required=["command"],
        ),
        risk=Risk.DANGER,
    )

    def __init__(self, sandbox: Sandbox) -> None:
        self.sandbox = sandbox

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return ToolResult.failure("command must be a non-empty string")
        try:
            result = await self.sandbox.run_shell(command)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))
        content = _format(result, "command")
        if result.ok:
            return ToolResult.success(content, {"exit_code": result.exit_code})
        error = "timed out" if result.timed_out else f"exit code {result.exit_code}"
        return ToolResult(ok=False, content=content, error=error)


class RunPythonTool:
    spec = ToolSpec(
        name="run_python",
        description=(
            "Run a Python snippet inside the isolated sandbox. Use it for calculations, "
            "data analysis and quick verification; print what you need to see."
        ),
        parameters=object_schema(
            {"code": {"type": "string", "description": "Python source code to execute"}},
            required=["code"],
        ),
        risk=Risk.DANGER,
    )

    def __init__(self, sandbox: Sandbox) -> None:
        self.sandbox = sandbox

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            return ToolResult.failure("code must be a non-empty string")
        try:
            result = await self.sandbox.run_python(code)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))
        content = _format(result, "python")
        if result.ok:
            return ToolResult.success(content, {"exit_code": result.exit_code})
        error = "timed out" if result.timed_out else f"exit code {result.exit_code}"
        return ToolResult(ok=False, content=content, error=error)
