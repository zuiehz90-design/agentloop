"""Sandbox registry."""

from __future__ import annotations

from pathlib import Path

from agentloop.config import SandboxConfig
from agentloop.errors import ConfigError
from agentloop.sandbox.base import Sandbox, SandboxResult
from agentloop.sandbox.docker import DockerSandbox
from agentloop.sandbox.local import LocalSandbox


def build_sandbox(config: SandboxConfig, workspace: Path) -> Sandbox:
    if config.backend == "docker":
        return DockerSandbox(config, workspace)
    if config.backend == "local":
        return LocalSandbox(config, workspace)
    raise ConfigError(f"unknown sandbox backend: {config.backend}")


__all__ = ["DockerSandbox", "LocalSandbox", "Sandbox", "SandboxResult", "build_sandbox"]
