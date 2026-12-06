"""A small evaluation suite with explicit, checkable outcomes.

Oracle mode runs reference trajectories through the real harness. That measures
the harness end to end (tools, sandbox, evidence, budgets); it is not a model
benchmark. Real model runs use the same tasks and checks with ``--config``.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from agentloop.config import RunConfig
from agentloop.errors import ConfigError
from agentloop.runner import RunArtifacts, run_task
from agentloop.utils import new_run_id, utc_now_iso

_CHECK_KEYS = {"kind", "path", "text", "pattern"}


@dataclass(frozen=True, slots=True)
class EvaluationTask:
    id: str
    prompt: str
    checks: tuple[dict[str, Any], ...] = ()
    setup: dict[str, str] = field(default_factory=dict)
    oracle: tuple[dict[str, Any], ...] = ()
    requires_network: bool = False


@dataclass(frozen=True, slots=True)
class TaskResult:
    task_id: str
    status: str
    passed: bool
    checks: tuple[dict[str, Any], ...]
    steps: int
    cost_usd: float | None
    journal: str
    answer: str | None
    skip_reason: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    suite: str
    mode: str
    started_at: str
    tasks: tuple[TaskResult, ...]

    @property
    def passed(self) -> int:
        return sum(1 for task in self.tasks if task.passed)

    @property
    def scored(self) -> int:
        return sum(1 for task in self.tasks if task.skip_reason is None)

    @property
    def skipped(self) -> int:
        return sum(1 for task in self.tasks if task.skip_reason is not None)

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "mode": self.mode,
            "started_at": self.started_at,
            "passed": self.passed,
            "scored": self.scored,
            "skipped": self.skipped,
            "success_rate": (self.passed / self.scored) if self.scored else None,
            "tasks": [
                {
                    "id": task.task_id,
                    "status": task.status,
                    "passed": task.passed,
                    "checks": list(task.checks),
                    "steps": task.steps,
                    "cost_usd": task.cost_usd,
                    "journal": task.journal,
                    "answer": task.answer,
                    "skip_reason": task.skip_reason,
                }
                for task in self.tasks
            ],
        }

    def render(self) -> str:
        lines = [
            "# Evaluation",
            "",
            f"- Suite: `{self.suite}`",
            f"- Mode: {self.mode}",
            f"- Started: {self.started_at}",
            f"- Passed: **{self.passed}/{self.scored}**"
            + (f" ({self.skipped} skipped)" if self.skipped else ""),
            "",
            "| Task | Status | Checks | Steps | Cost |",
            "| --- | --- | --- | --- | --- |",
        ]
        for task in self.tasks:
            if task.skip_reason:
                status = f"skipped ({task.skip_reason})"
                checks = "-"
            else:
                status = "pass" if task.passed else "FAIL"
                checks = f"{sum(1 for check in task.checks if check['ok'])}/{len(task.checks)}"
            cost = f"${task.cost_usd:.4f}" if task.cost_usd is not None else "n/a"
            lines.append(f"| {task.task_id} | {status} | {checks} | {task.steps} | {cost} |")
        return "\n".join(lines) + "\n"


def load_suite(path: Path) -> list[EvaluationTask]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read evaluation suite {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ConfigError(f"evaluation suite {path} must be a non-empty list")
    tasks: list[EvaluationTask] = []
    seen: set[str] = set()
    for index, raw in enumerate(data, start=1):
        if not isinstance(raw, dict):
            raise ConfigError(f"task {index} must be a mapping")
        task_id = raw.get("id")
        prompt = raw.get("task")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ConfigError(f"task {index} needs a non-empty id")
        if task_id in seen:
            raise ConfigError(f"duplicate evaluation task id: {task_id}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigError(f"task {task_id} needs a non-empty task prompt")
        checks = raw.get("checks", [])
        if not isinstance(checks, list):
            raise ConfigError(f"task {task_id}: checks must be a list")
        parsed_checks: list[dict[str, Any]] = []
        for check in checks:
            if not isinstance(check, dict) or check.get("kind") not in {
                "answer_contains",
                "answer_regex",
                "file_contains",
                "file_exists",
            }:
                raise ConfigError(f"task {task_id}: invalid check {check!r}")
            extra = set(check) - _CHECK_KEYS
            if extra:
                raise ConfigError(f"task {task_id}: unknown check key(s): {sorted(extra)}")
            if check["kind"] in {"file_contains", "file_exists"} and not isinstance(
                check.get("path"), str
            ):
                raise ConfigError(f"task {task_id}: file checks need a path")
            if check["kind"] in {"answer_contains", "file_contains"} and not isinstance(
                check.get("text"), str
            ):
                raise ConfigError(f"task {task_id}: contains checks need text")
            if check["kind"] == "answer_regex" and not isinstance(check.get("pattern"), str):
                raise ConfigError(f"task {task_id}: regex checks need a pattern")
            parsed_checks.append(dict(check))
        setup = raw.get("setup", {})
        if not isinstance(setup, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in setup.items()
        ):
            raise ConfigError(f"task {task_id}: setup must map relative paths to text")
        oracle = raw.get("oracle", [])
        if not isinstance(oracle, list):
            raise ConfigError(f"task {task_id}: oracle must be a list of responses")
        tasks.append(
            EvaluationTask(
                id=task_id,
                prompt=prompt,
                checks=tuple(parsed_checks),
                setup=dict(setup),
                oracle=tuple(oracle),
                requires_network=bool(raw.get("requires_network", False)),
            )
        )
        seen.add(task_id)
    return tasks


def _run_checks(task: EvaluationTask, artifacts: RunArtifacts) -> tuple[dict[str, Any], ...]:
    outcomes: list[dict[str, Any]] = []
    answer = artifacts.result.answer or ""
    for check in task.checks:
        kind = check["kind"]
        ok = False
        detail = ""
        if kind == "answer_contains":
            ok = check["text"] in answer
            detail = f"answer contains {check['text']!r}"
        elif kind == "answer_regex":
            ok = re.search(check["pattern"], answer) is not None
            detail = f"answer matches {check['pattern']!r}"
        elif kind in {"file_contains", "file_exists"}:
            path = artifacts.workspace / check["path"]
            if not path.is_file():
                detail = f"{check['path']} is missing"
            elif kind == "file_exists":
                ok = True
                detail = f"{check['path']} exists"
            else:
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    detail = f"{check['path']} is unreadable: {exc}"
                else:
                    ok = check["text"] in text
                    detail = f"{check['path']} contains {check['text']!r}"
        outcomes.append({"kind": kind, "ok": ok, "detail": detail, "spec": dict(check)})
    return tuple(outcomes)


def _write_setup(workspace: Path, files: dict[str, str]) -> None:
    for raw_path, content in files.items():
        path = (workspace / raw_path).resolve()
        if not path.is_relative_to(workspace.resolve()):
            raise ConfigError(f"setup path escapes the workspace: {raw_path!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


async def evaluate_suite(
    suite_path: Path,
    *,
    config: RunConfig,
    oracle: bool = False,
    out_dir: Path | None = None,
    include_network: bool = False,
    repeats: int = 1,
) -> EvaluationReport:
    if repeats < 1:
        raise ConfigError("repeats must be at least 1")
    tasks = load_suite(suite_path)
    started = utc_now_iso()
    out_dir = (out_dir or suite_path.parent / "results").resolve()
    results: list[TaskResult] = []
    for task in tasks:
        if task.requires_network and not include_network:
            results.append(
                TaskResult(
                    task_id=task.id,
                    status="skipped",
                    passed=False,
                    checks=(),
                    steps=0,
                    cost_usd=None,
                    journal="",
                    answer=None,
                    skip_reason="requires network",
                )
            )
            continue
        if oracle and not task.oracle:
            raise ConfigError(f"task {task.id} has no oracle trajectory")
        for repeat in range(repeats):
            task_config = config
            if oracle:
                task_config = replace(
                    config,
                    model=replace(
                        config.model,
                        type="scripted",
                        name=f"oracle-{task.id}",
                        label=f"oracle:{task.id}",
                        params={"responses": list(task.oracle)},
                    ),
                )
            workspace = out_dir / "workspaces" / task.id
            if workspace.exists():
                shutil.rmtree(workspace)
            workspace.mkdir(parents=True, exist_ok=True)
            _write_setup(workspace, task.setup)
            task_config = replace(
                task_config,
                run=replace(
                    task_config.run,
                    workspace=workspace,
                    workdir=out_dir / "runs",
                ),
            )
            artifacts = await run_task(
                task.prompt,
                task_config,
                run_id=new_run_id() + f"-{repeat}",
                base_dir=out_dir,
            )
            checks = _run_checks(task, artifacts)
            passed = artifacts.result.status == "success" and all(check["ok"] for check in checks)
            try:
                journal = artifacts.journal_path.relative_to(out_dir).as_posix()
            except ValueError:
                journal = artifacts.journal_path.as_posix()
            results.append(
                TaskResult(
                    task_id=task.id if repeats == 1 else f"{task.id}#{repeat + 1}",
                    status=artifacts.result.status,
                    passed=passed,
                    checks=checks,
                    steps=int(artifacts.result.summary.get("steps", 0)),
                    cost_usd=artifacts.result.summary.get("cost_usd"),
                    journal=journal,
                    answer=artifacts.result.answer,
                )
            )
    return EvaluationReport(
        suite=suite_path.as_posix(),
        mode="oracle" if oracle else "model",
        started_at=started,
        tasks=tuple(results),
    )


def write_report(report: EvaluationReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evaluation.json"
    md_path = out_dir / "evaluation.md"
    json_path.write_text(
        json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(report.render(), encoding="utf-8")
    return json_path, md_path
