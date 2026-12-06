"""Wire a configuration into a run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentloop.agent import Agent, ApprovalCallback, RunResult
from agentloop.config import RunConfig
from agentloop.errors import ConfigError, JournalError
from agentloop.journal import read_journal
from agentloop.llm import build_llm
from agentloop.llm.base import LLM
from agentloop.sandbox import build_sandbox
from agentloop.storage import MemoryStore
from agentloop.tools.registry import build_toolbox
from agentloop.utils import new_run_id


@dataclass(frozen=True, slots=True)
class RunArtifacts:
    run_id: str
    journal_path: Path
    workspace: Path
    result: RunResult


def resolve_path(value: Path, base_dir: Path | None = None) -> Path:
    path = value if value.is_absolute() else (base_dir or Path.cwd()) / value
    return path.resolve()


async def run_task(
    task: str,
    config: RunConfig,
    *,
    base_dir: Path | None = None,
    run_id: str | None = None,
    approval_callback: ApprovalCallback | None = None,
) -> RunArtifacts:
    workspace = resolve_path(config.run.workspace, base_dir)
    workdir = resolve_path(config.run.workdir, base_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id()
    journal_path = workdir / f"{run_id}.jsonl"
    if journal_path.exists():
        raise ConfigError(
            f"journal already exists: {journal_path}; choose another --run-id or use resume"
        )
    return await _execute(
        task=task,
        config=config,
        workspace=workspace,
        journal_path=journal_path,
        run_id=run_id,
        resume=False,
        approval_callback=approval_callback,
    )


async def resume_task(
    journal_path: Path,
    config: RunConfig,
    *,
    approval_callback: ApprovalCallback | None = None,
) -> RunArtifacts:
    state = read_journal(journal_path)
    task = state.meta.get("task")
    run_id = state.meta.get("run_id")
    workspace_value = state.meta.get("workspace")
    if not isinstance(task, str) or not isinstance(run_id, str):
        raise JournalError(f"journal {journal_path} has no task or run id")
    workspace = Path(workspace_value) if isinstance(workspace_value, str) else config.run.workspace
    return await _execute(
        task=task,
        config=config,
        workspace=workspace.resolve(),
        journal_path=journal_path,
        run_id=run_id,
        resume=True,
        approval_callback=approval_callback,
    )


async def _execute(
    *,
    task: str,
    config: RunConfig,
    workspace: Path,
    journal_path: Path,
    run_id: str,
    resume: bool,
    approval_callback: ApprovalCallback | None,
) -> RunArtifacts:
    provider: LLM | None = None
    toolbox = None
    sandbox = None
    store: MemoryStore | None = None
    try:
        provider = build_llm(config.model, config.generation)
        sandbox = build_sandbox(config.sandbox, workspace)
        store = MemoryStore(journal_path.parent / "agentloop.db")
        toolbox = build_toolbox(
            config.tools,
            workspace,
            sandbox,
            memory=store,
            run_id=run_id,
            task=task,
        )
        agent = Agent(
            task=task,
            provider=provider,
            toolbox=toolbox,
            config=config,
            workspace=workspace,
            journal_path=journal_path,
            resume=resume,
            run_id=run_id,
            approval_callback=approval_callback,
            memory=store,
        )
        result = await agent.run()
        started_at = None
        finished_at = None
        try:
            state = read_journal(journal_path)
            started_at = state.meta.get("started_at")
            if state.result is not None:
                finished_at = state.result.get("finished_at")
        except JournalError:
            pass
        store.record_run(
            run_id=run_id,
            task=task,
            status=result.status,
            summary=result.summary,
            journal_path=journal_path,
            answer=result.answer,
            model=provider.display_name,
            started_at=started_at if isinstance(started_at, str) else None,
            finished_at=finished_at if isinstance(finished_at, str) else None,
        )
        return RunArtifacts(
            run_id=run_id,
            journal_path=journal_path,
            workspace=workspace,
            result=result,
        )
    finally:
        if toolbox is not None:
            await toolbox.aclose()
        if provider is not None:
            await provider.aclose()
        if sandbox is not None:
            await sandbox.aclose()
        if store is not None:
            store.close()
