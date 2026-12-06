"""Filesystem tools confined to the run's workspace.

Every path is resolved before use, so ``..`` and symlinks cannot escape. A tool
that writes outside its workspace would make the sandbox pointless.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema

MAX_READ_BYTES = 256_000
MAX_WRITE_BYTES = 512_000
MAX_LIST_ENTRIES = 300


def resolve_in_workspace(workspace: Path, raw: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("path must be a non-empty string")
    if "\x00" in raw:
        raise ValueError("path contains a NUL byte")
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.drive:
        raise ValueError("absolute paths are not allowed; use a workspace-relative path")
    root = workspace.resolve()
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"path escapes the workspace: {raw!r}")
    return resolved


class ReadFileTool:
    spec = ToolSpec(
        name="read_file",
        description=(
            "Read a UTF-8 text file inside the workspace. The path must be relative; "
            "paths outside the workspace are rejected."
        ),
        parameters=object_schema(
            {"path": {"type": "string", "description": "Workspace-relative file path"}},
            required=["path"],
        ),
        risk=Risk.READ,
    )

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        try:
            path = resolve_in_workspace(self.workspace, str(arguments.get("path", "")))
        except ValueError as exc:
            return ToolResult.failure(str(exc))
        if not path.is_file():
            return ToolResult.failure(f"file does not exist: {arguments.get('path')}")
        size = path.stat().st_size
        if size > MAX_READ_BYTES:
            return ToolResult.failure(
                f"file is too large to read ({size} bytes, limit {MAX_READ_BYTES})"
            )
        data = path.read_bytes()
        if b"\x00" in data:
            return ToolResult.failure("file appears to be binary")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return ToolResult.failure(f"file is not valid UTF-8: {exc}")
        return ToolResult.success(text, {"path": path.relative_to(self.workspace).as_posix()})


class WriteFileTool:
    spec = ToolSpec(
        name="write_file",
        description=(
            "Write a UTF-8 text file inside the workspace, creating parent directories. "
            "The path must be relative. Existing files are overwritten."
        ),
        parameters=object_schema(
            {
                "path": {"type": "string", "description": "Workspace-relative file path"},
                "content": {"type": "string", "description": "Full file content"},
            },
            required=["path", "content"],
        ),
        risk=Risk.WRITE,
    )

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        try:
            path = resolve_in_workspace(self.workspace, str(arguments.get("path", "")))
        except ValueError as exc:
            return ToolResult.failure(str(exc))
        content = arguments.get("content")
        if not isinstance(content, str):
            return ToolResult.failure("content must be a string")
        encoded = content.encode("utf-8")
        if len(encoded) > MAX_WRITE_BYTES:
            return ToolResult.failure(
                f"content is too large ({len(encoded)} bytes, limit {MAX_WRITE_BYTES})"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.is_file()
        path.write_bytes(encoded)
        verb = "overwrote" if existed else "created"
        return ToolResult.success(
            f"{verb} {path.relative_to(self.workspace).as_posix()} ({len(encoded)} bytes)",
            {"path": path.relative_to(self.workspace).as_posix(), "bytes": len(encoded)},
        )


class ListDirTool:
    spec = ToolSpec(
        name="list_dir",
        description=(
            "List files and directories inside the workspace. Defaults to the workspace "
            "root. Directories are shown with a trailing slash."
        ),
        parameters=object_schema(
            {"path": {"type": "string", "description": "Workspace-relative directory"}}
        ),
        risk=Risk.READ,
    )

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        raw = arguments.get("path", ".")
        try:
            path = resolve_in_workspace(self.workspace, str(raw or "."))
        except ValueError as exc:
            return ToolResult.failure(str(exc))
        if not path.is_dir():
            return ToolResult.failure(f"directory does not exist: {raw}")
        entries: list[str] = []
        for child in sorted(
            path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())
        ):
            suffix = "/" if child.is_dir() else ""
            entries.append(child.name + suffix)
            if len(entries) >= MAX_LIST_ENTRIES:
                entries.append(f"... (limited to {MAX_LIST_ENTRIES} entries)")
                break
        return ToolResult.success(
            "\n".join(entries) if entries else "(empty directory)",
            {"path": path.relative_to(self.workspace).as_posix(), "count": len(entries)},
        )
