"""Filesystem tools must stay inside the workspace and report failures honestly."""

from __future__ import annotations

import asyncio

import pytest

from agentloop.config import ToolsConfig
from agentloop.sandbox.local import LocalSandbox
from agentloop.tools.filesystem import (
    MAX_READ_BYTES,
    MAX_WRITE_BYTES,
    ListDirTool,
    ReadFileTool,
    WriteFileTool,
    resolve_in_workspace,
)
from agentloop.tools.registry import build_toolbox


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return root


def test_write_then_read_roundtrip(workspace):
    writer = WriteFileTool(workspace)
    reader = ReadFileTool(workspace)
    write = run(writer.execute({"path": "notes/today.txt", "content": "bonjour\n"}))
    assert write.ok
    assert (workspace / "notes" / "today.txt").read_text(encoding="utf-8") == "bonjour\n"
    read = run(reader.execute({"path": "notes/today.txt"}))
    assert read.ok
    assert read.content == "bonjour\n"


def test_write_reports_created_then_overwrote(workspace):
    writer = WriteFileTool(workspace)
    first = run(writer.execute({"path": "x.txt", "content": "1"}))
    second = run(writer.execute({"path": "x.txt", "content": "2"}))
    assert first.content.startswith("created")
    assert second.content.startswith("overwrote")


def test_parent_traversal_rejected(workspace):
    tool = ReadFileTool(workspace)
    result = run(tool.execute({"path": "../outside.txt"}))
    assert not result.ok
    assert "escapes" in (result.error or "")


def test_absolute_path_rejected(workspace):
    tool = WriteFileTool(workspace)
    result = run(tool.execute({"path": str(workspace / "x.txt"), "content": "x"}))
    assert not result.ok
    assert "absolute" in (result.error or "")


def test_nul_byte_rejected(workspace):
    tool = WriteFileTool(workspace)
    result = run(tool.execute({"path": "x\x00.txt", "content": "x"}))
    assert not result.ok


def test_empty_path_rejected(workspace):
    assert run(ReadFileTool(workspace).execute({"path": ""})).ok is False


def test_missing_file_is_an_error_not_an_empty_string(workspace):
    result = run(ReadFileTool(workspace).execute({"path": "absent.txt"}))
    assert not result.ok
    assert "does not exist" in (result.error or "")


def test_binary_file_rejected(workspace):
    (workspace / "blob.bin").write_bytes(b"\x00\x01\x02")
    result = run(ReadFileTool(workspace).execute({"path": "blob.bin"}))
    assert not result.ok
    assert "binary" in (result.error or "")


def test_invalid_utf8_rejected(workspace):
    (workspace / "latin1.txt").write_bytes(b"\xff\xfe")
    result = run(ReadFileTool(workspace).execute({"path": "latin1.txt"}))
    assert not result.ok


def test_oversized_read_rejected(workspace):
    (workspace / "big.txt").write_bytes(b"a" * (MAX_READ_BYTES + 1))
    result = run(ReadFileTool(workspace).execute({"path": "big.txt"}))
    assert not result.ok
    assert "too large" in (result.error or "")


def test_oversized_write_rejected(workspace):
    result = run(
        WriteFileTool(workspace).execute(
            {"path": "big.txt", "content": "a" * (MAX_WRITE_BYTES + 1)}
        )
    )
    assert not result.ok
    assert "too large" in (result.error or "")


def test_non_string_content_rejected(workspace):
    result = run(WriteFileTool(workspace).execute({"path": "x.txt", "content": 3}))
    assert not result.ok


def test_list_dir_is_sorted_with_directories_first(workspace):
    (workspace / "b.txt").write_text("b", encoding="utf-8")
    (workspace / "a.txt").write_text("a", encoding="utf-8")
    (workspace / "sub").mkdir()
    result = run(ListDirTool(workspace).execute({}))
    assert result.ok
    assert result.content.splitlines() == ["sub/", "a.txt", "b.txt"]


def test_list_dir_missing_directory(workspace):
    result = run(ListDirTool(workspace).execute({"path": "nope"}))
    assert not result.ok


def test_resolve_symlink_escape_rejected(workspace, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = workspace / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")
    with pytest.raises(ValueError, match="escapes"):
        resolve_in_workspace(workspace, "link/file.txt")


def test_resolve_is_stable_for_workspace_root(workspace):
    assert resolve_in_workspace(workspace, ".") == workspace.resolve()


def test_registry_rejects_unknown_tool(workspace):
    sandbox = LocalSandbox(
        __import__("agentloop.config", fromlist=["SandboxConfig"]).SandboxConfig(
            backend="local", allow_unsafe_local=True
        ),
        workspace,
    )
    with pytest.raises(Exception, match="unknown tool"):
        build_toolbox(ToolsConfig(enabled=("nope",)), workspace, sandbox)


def test_registry_always_adds_finish(workspace):
    sandbox = LocalSandbox(
        __import__("agentloop.config", fromlist=["SandboxConfig"]).SandboxConfig(
            backend="local", allow_unsafe_local=True
        ),
        workspace,
    )
    toolbox = build_toolbox(ToolsConfig(enabled=("read_file",)), workspace, sandbox)
    assert "finish" in toolbox.names
    assert "read_file" in toolbox.names
