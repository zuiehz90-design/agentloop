"""Tool registry and construction from configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx

from agentloop.config import ToolsConfig
from agentloop.errors import ConfigError
from agentloop.sandbox.base import Sandbox
from agentloop.storage import MemoryStore
from agentloop.tools.base import Tool, ToolSpec
from agentloop.tools.fetch import FetchUrlTool
from agentloop.tools.filesystem import ListDirTool, ReadFileTool, WriteFileTool
from agentloop.tools.finish import FinishTool
from agentloop.tools.human import AskHumanTool
from agentloop.tools.memory import RecallTool, RememberTool
from agentloop.tools.plan import UpdatePlanTool
from agentloop.tools.sandbox_tools import RunPythonTool, RunShellTool
from agentloop.tools.search import WebSearchTool

OPTIONAL_TOOLS = (
    "list_dir",
    "read_file",
    "write_file",
    "run_shell",
    "run_python",
    "fetch_url",
    "web_search",
    "update_plan",
    "remember",
    "recall",
    "ask_human",
)


class Toolbox:
    """The tools available for one run, plus the HTTP client they share."""

    def __init__(
        self,
        tools: Sequence[Tool],
        *,
        client: httpx.AsyncClient | None = None,
        owns_client: bool = False,
    ) -> None:
        self._tools = {tool.spec.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ConfigError("tool names must be unique")
        self._client = client
        self._owns_client = owns_client

    @property
    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()


def build_toolbox(
    config: ToolsConfig,
    workspace: Path,
    sandbox: Sandbox,
    *,
    fetch_client: httpx.AsyncClient | None = None,
    memory: MemoryStore | None = None,
    run_id: str | None = None,
    task: str | None = None,
) -> Toolbox:
    unknown = sorted(set(config.enabled) - set(OPTIONAL_TOOLS) - {"finish"})
    if unknown:
        raise ConfigError(
            f"unknown tool(s) in tools.enabled: {', '.join(unknown)}; "
            f"available: {', '.join(OPTIONAL_TOOLS)}"
        )

    enabled = set(config.enabled)
    tools: list[Tool] = []
    client = fetch_client
    owns_client = False
    if "list_dir" in enabled:
        tools.append(ListDirTool(workspace))
    if "read_file" in enabled:
        tools.append(ReadFileTool(workspace))
    if "write_file" in enabled:
        tools.append(WriteFileTool(workspace))
    if "run_shell" in enabled:
        tools.append(RunShellTool(sandbox))
    if "run_python" in enabled:
        tools.append(RunPythonTool(sandbox))
    if ("fetch_url" in enabled or "web_search" in enabled) and client is None:
        client = httpx.AsyncClient()
        owns_client = True
    if "fetch_url" in enabled:
        tools.append(FetchUrlTool(client, timeout_s=config.tool_timeout_s))
    if "web_search" in enabled:
        tools.append(WebSearchTool(client, timeout_s=config.tool_timeout_s))
    if "update_plan" in enabled:
        tools.append(UpdatePlanTool())
    if "remember" in enabled:
        tools.append(RememberTool(memory, run_id=run_id, task=task))
    if "recall" in enabled:
        tools.append(RecallTool(memory))
    if "ask_human" in enabled:
        tools.append(AskHumanTool())
    # finish is not optional: a run without it has no honest completion path.
    tools.append(FinishTool())
    return Toolbox(tools, client=client, owns_client=owns_client)


def describe_tools(tools: Sequence[ToolSpec]) -> list[Mapping[str, object]]:
    return [
        {"name": spec.name, "risk": spec.risk.value, "description": spec.description}
        for spec in tools
    ]
