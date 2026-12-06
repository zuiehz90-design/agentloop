"""Exception types used across the agent."""

from __future__ import annotations


class AgentloopError(Exception):
    """Base class for errors the agent raises deliberately."""


class ConfigError(AgentloopError):
    """A configuration file or environment variable is invalid."""


class LLMError(AgentloopError):
    """A model call failed."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.status = status


class ToolError(AgentloopError):
    """A tool could not be executed."""


class SandboxError(AgentloopError):
    """The execution sandbox is unavailable or failed."""


class JournalError(AgentloopError):
    """A run journal is missing or inconsistent."""
