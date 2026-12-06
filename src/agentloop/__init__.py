"""A budgeted, tool-using agent loop with an auditable journal."""

__version__ = "0.1.0"

from agentloop.agent import Agent, ApprovalCallback, Event, RunResult
from agentloop.config import RunConfig, load_config
from agentloop.errors import AgentloopError, ConfigError, JournalError, LLMError, SandboxError
from agentloop.evaluation import EvaluationReport, EvaluationTask, evaluate_suite
from agentloop.journal import JournalState, read_journal
from agentloop.llm import build_llm
from agentloop.replay import replay_journal
from agentloop.runner import RunArtifacts, resume_task, run_task
from agentloop.tools.base import Risk, ToolResult, ToolSpec
from agentloop.tools.registry import Toolbox, build_toolbox

__all__ = [
    "Agent",
    "AgentloopError",
    "ApprovalCallback",
    "ConfigError",
    "EvaluationReport",
    "EvaluationTask",
    "Event",
    "JournalError",
    "JournalState",
    "LLMError",
    "Risk",
    "RunArtifacts",
    "RunConfig",
    "RunResult",
    "SandboxError",
    "ToolResult",
    "ToolSpec",
    "Toolbox",
    "__version__",
    "build_llm",
    "build_toolbox",
    "evaluate_suite",
    "load_config",
    "read_journal",
    "replay_journal",
    "resume_task",
    "run_task",
]
