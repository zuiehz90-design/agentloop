"""Command line interface: run, resume, replay, demo, doctor."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

from agentloop import __version__
from agentloop.agent import ApprovalCallback
from agentloop.config import load_config
from agentloop.errors import AgentloopError
from agentloop.journal import journal_summary, read_journal
from agentloop.replay import replay_journal
from agentloop.runner import RunArtifacts, resume_task, run_task
from agentloop.storage import MemoryStore
from agentloop.utils import load_dotenv

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NEEDS_HUMAN = 3
EXIT_BLOCKED = 4
EXIT_BUDGET = 5


def _exit_code(status: str) -> int:
    return {
        "success": EXIT_OK,
        "error": EXIT_ERROR,
        "needs_human": EXIT_NEEDS_HUMAN,
        "blocked": EXIT_BLOCKED,
        "budget": EXIT_BUDGET,
    }.get(status, EXIT_ERROR)


def _approval_callback(assume_yes: bool) -> ApprovalCallback:
    async def approve(tool: str, arguments: dict[str, object]) -> bool:
        # Approval output goes to stderr so `--json` stays machine-readable.
        print(f"\nApproval required for {tool}:", file=sys.stderr)
        print(json.dumps(arguments, ensure_ascii=False, indent=2), file=sys.stderr)
        if assume_yes:
            print("Approved by --yes.", file=sys.stderr)
            return True
        if not sys.stdin.isatty():
            print(
                "Denied: no interactive terminal (use --yes to approve explicitly).",
                file=sys.stderr,
            )
            return False
        answer = await asyncio.to_thread(input, "Approve this action? [y/N] ")
        return answer.strip().lower() in {"y", "yes"}

    return approve


def _cost(summary: dict[str, object]) -> str:
    value = summary.get("cost_usd")
    if not isinstance(value, (int, float)):
        return "cost n/a"
    return f"${value:.4f}"


def _print_result(artifacts: RunArtifacts, *, as_json: bool) -> None:
    result = artifacts.result
    summary = dict(result.summary)
    if as_json:
        print(
            json.dumps(
                {
                    "run_id": artifacts.run_id,
                    "journal": str(artifacts.journal_path),
                    "workspace": str(artifacts.workspace),
                    "status": result.status,
                    "stop_reason": result.stop_reason,
                    "answer": result.answer,
                    "summary": summary,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    print(
        f"run {artifacts.run_id}: {result.status} in {summary.get('steps', '?')} steps "
        f"({_cost(summary)})"
    )
    if result.stop_reason:
        print(f"reason: {result.stop_reason}")
    if result.answer:
        print()
        print(result.answer)
    if summary.get("human_question"):
        print()
        print(f"question for you: {summary['human_question']}")
    print()
    print(f"journal: {artifacts.journal_path}")


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    run = config.run
    if args.workspace:
        run = replace(run, workspace=Path(args.workspace))
    if args.workdir:
        run = replace(run, workdir=Path(args.workdir))
    if args.max_steps is not None:
        if args.max_steps < 1:
            print("error: --max-steps must be at least 1", file=sys.stderr)
            return EXIT_ERROR
        run = replace(run, max_steps=args.max_steps)
    config = replace(config, run=run)
    task = " ".join(args.task).strip()
    if not task:
        print("error: task is empty", file=sys.stderr)
        return EXIT_ERROR
    artifacts = asyncio.run(
        run_task(
            task,
            config,
            base_dir=Path.cwd(),
            run_id=args.run_id,
            approval_callback=_approval_callback(args.yes),
        )
    )
    _print_result(artifacts, as_json=args.json)
    return _exit_code(artifacts.result.status)


def _cmd_resume(args: argparse.Namespace) -> int:
    path = Path(args.journal)
    state = read_journal(path)
    if state.result is not None:
        stored = state.result
        print(f"journal already finished: {stored.get('status')}")
        if stored.get("answer"):
            print(stored["answer"])
        return _exit_code(str(stored.get("status") or "error"))
    config = load_config(Path(args.config))
    artifacts = asyncio.run(
        resume_task(
            path,
            config,
            approval_callback=_approval_callback(args.yes),
        )
    )
    _print_result(artifacts, as_json=args.json)
    return _exit_code(artifacts.result.status)


def _cmd_replay(args: argparse.Namespace) -> int:
    path = Path(args.journal)
    if args.json:
        print(json.dumps(journal_summary(path), ensure_ascii=False, indent=2))
        return EXIT_OK
    print(replay_journal(path).render(timeline=args.timeline))
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    from agentloop.demo import run_demo

    print(
        "Offline demo: the 'model' is a script, the sandbox is local (unsafe for "
        "untrusted code), and no API key is used.",
        file=sys.stderr if args.json else sys.stdout,
    )
    artifacts = asyncio.run(run_demo(approval_callback=_approval_callback(args.yes)))
    _print_result(artifacts, as_json=args.json)
    return _exit_code(artifacts.result.status)


def _cmd_eval(args: argparse.Namespace) -> int:
    from agentloop.demo import demo_config
    from agentloop.evaluation import evaluate_suite, write_report

    if args.oracle:
        config = demo_config()
    else:
        if not args.config:
            print("error: --config is required for a model evaluation", file=sys.stderr)
            return EXIT_ERROR
        config = load_config(Path(args.config))
    report = asyncio.run(
        evaluate_suite(
            Path(args.suite),
            config=config,
            oracle=args.oracle,
            out_dir=Path(args.out),
            include_network=args.include_network,
            repeats=args.repeats,
        )
    )
    json_path, md_path = write_report(report, Path(args.out))
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.render())
        print(f"json: {json_path}")
        print(f"markdown: {md_path}")
    return EXIT_OK if report.passed == report.scored else EXIT_ERROR


def _cmd_history(args: argparse.Namespace) -> int:
    path = Path(args.db)
    if not path.is_file():
        print(f"no history database at {path}")
        return EXIT_OK
    with MemoryStore(path) as store:
        runs = store.recent_runs(args.limit)
        if args.json:
            print(json.dumps([asdict(run) for run in runs], ensure_ascii=False, indent=2))
            return EXIT_OK
        if not runs:
            print("no runs recorded")
            return EXIT_OK
        print(f"{len(runs)} most recent run(s):")
        for run in runs:
            cost = f"${run.cost_usd:.4f}" if run.cost_usd is not None else "cost n/a"
            print(
                f"- {run.run_id}  {run.status:<12} {run.steps or 0:>3} steps  "
                f"{cost}  {run.task[:60]}"
            )
            if run.journal_path:
                print(f"  {run.journal_path}")
    return EXIT_OK


def _cmd_doctor(args: argparse.Namespace) -> int:
    print(f"agentloop {__version__}")
    print(f"python {sys.version.split()[0]}")
    docker = shutil.which("docker")
    print(f"docker: {docker or 'not found'}")
    if not args.config:
        print("config: not checked (pass --config PATH)")
        return EXIT_OK
    try:
        config = load_config(Path(args.config))
    except AgentloopError as exc:
        print(f"config: invalid ({exc})")
        return EXIT_ERROR
    print(f"config: valid (fingerprint {config.fingerprint[:12]})")
    print(f"model: {config.model.type} / {config.model.display_name}")
    print(f"sandbox: {config.sandbox.backend} (network={config.sandbox.network})")
    print(f"autonomy: {config.autonomy}; dangerous={config.approvals.dangerous}")
    api_key_env = config.model.params.get("api_key_env")
    if isinstance(api_key_env, str):
        import os

        status = "set" if os.environ.get(api_key_env) else "missing"
        print(f"{api_key_env}: {status}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentloop",
        description="Budgeted tool-using agent with an auditable journal.",
    )
    parser.add_argument("--version", action="version", version=f"agentloop {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run a task")
    run_parser.add_argument("task", nargs="+", help="task description")
    run_parser.add_argument("-c", "--config", default="agentloop.yaml")
    run_parser.add_argument("--workspace", help="override run.workspace")
    run_parser.add_argument("--workdir", help="override run.workdir")
    run_parser.add_argument("--run-id", help="explicit run id")
    run_parser.add_argument("--max-steps", type=int, help="override run.max_steps")
    run_parser.add_argument("--yes", action="store_true", help="approve dangerous actions")
    run_parser.add_argument("--json", action="store_true", help="machine-readable output")
    run_parser.set_defaults(func=_cmd_run)

    resume_parser = sub.add_parser("resume", help="resume an interrupted journal")
    resume_parser.add_argument("journal")
    resume_parser.add_argument("-c", "--config", default="agentloop.yaml")
    resume_parser.add_argument("--yes", action="store_true", help="approve dangerous actions")
    resume_parser.add_argument("--json", action="store_true", help="machine-readable output")
    resume_parser.set_defaults(func=_cmd_resume)

    replay_parser = sub.add_parser("replay", help="render a journal without a model")
    replay_parser.add_argument("journal")
    replay_parser.add_argument("--timeline", action="store_true", help="include every event")
    replay_parser.add_argument("--json", action="store_true", help="summary as JSON")
    replay_parser.set_defaults(func=_cmd_replay)

    demo_parser = sub.add_parser("demo", help="run the offline scripted demo")
    demo_parser.add_argument("--yes", action="store_true", help="approve dangerous actions")
    demo_parser.add_argument("--json", action="store_true", help="machine-readable output")
    demo_parser.set_defaults(func=_cmd_demo)

    eval_parser = sub.add_parser("eval", help="run the evaluation suite")
    eval_parser.add_argument("--suite", default="eval/suite.yaml")
    eval_parser.add_argument("--out", default="eval/results")
    eval_parser.add_argument("--config", help="model configuration for a real evaluation")
    eval_parser.add_argument(
        "--oracle", action="store_true", help="run reference trajectories, not a model"
    )
    eval_parser.add_argument(
        "--include-network", action="store_true", help="run tasks that need the network"
    )
    eval_parser.add_argument("--repeats", type=int, default=1)
    eval_parser.add_argument("--json", action="store_true")
    eval_parser.set_defaults(func=_cmd_eval)

    history_parser = sub.add_parser("history", help="list runs from the SQLite index")
    history_parser.add_argument("--db", default="runs/agentloop.db")
    history_parser.add_argument("--limit", type=int, default=20)
    history_parser.add_argument("--json", action="store_true")
    history_parser.set_defaults(func=_cmd_history)

    doctor_parser = sub.add_parser("doctor", help="check the environment and a config")
    doctor_parser.add_argument("-c", "--config", help="configuration to validate")
    doctor_parser.set_defaults(func=_cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path(".env"))
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except AgentloopError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
