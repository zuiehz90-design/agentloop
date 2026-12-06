"""Oracle evaluation must pass through the same loop a model uses."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from agentloop.demo import demo_config
from agentloop.errors import ConfigError
from agentloop.evaluation import evaluate_suite, load_suite, write_report


def run(coro):
    return asyncio.run(coro)


SUITE = Path(__file__).resolve().parents[1] / "eval" / "suite.yaml"


def test_suite_loads_with_checkable_checks():
    tasks = load_suite(SUITE)
    assert [task.id for task in tasks] == [
        "math-multistep",
        "csv-analysis",
        "debug-project",
        "source-research",
    ]
    math = tasks[0]
    assert math.oracle
    assert math.checks
    assert tasks[3].requires_network
    assert "sales.csv" in tasks[1].setup


def test_oracle_evaluation_passes_offline_tasks(tmp_path):
    report = run(
        evaluate_suite(
            SUITE,
            config=demo_config(),
            oracle=True,
            out_dir=tmp_path / "results",
        )
    )
    assert report.scored == 3
    assert report.skipped == 1
    assert report.passed == 3
    assert report.tasks[0].passed
    assert report.tasks[1].passed
    assert report.tasks[2].passed
    assert report.tasks[3].skip_reason == "requires network"
    assert (tmp_path / "results" / "workspaces" / "math-multistep" / "result.txt").read_text(
        encoding="utf-8"
    ) == "82\n"
    summary = json.loads(
        (tmp_path / "results" / "workspaces" / "csv-analysis" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary == {"total": 94}

    json_path, md_path = write_report(report, tmp_path / "results")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["passed"] == 3
    assert payload["success_rate"] == 1.0
    assert "math-multistep" in md_path.read_text(encoding="utf-8")


def test_repeats_are_reported_per_run(tmp_path):
    report = run(
        evaluate_suite(
            SUITE,
            config=demo_config(),
            oracle=True,
            out_dir=tmp_path / "results",
            repeats=2,
        )
    )
    assert report.scored == 6
    assert report.passed == 6
    assert report.tasks[0].task_id.endswith("#1")
    assert report.tasks[1].task_id.endswith("#2")


def test_network_tasks_can_be_included(tmp_path):
    # The oracle suite has no trajectory for the network task. Asking for it
    # must fail loudly rather than pretend the task ran.
    with pytest.raises(ConfigError, match="no oracle"):
        run(
            evaluate_suite(
                SUITE,
                config=demo_config(),
                oracle=True,
                out_dir=tmp_path / "results",
                include_network=True,
            )
        )


def test_invalid_suite_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump([{"id": "x"}]), encoding="utf-8")
    with pytest.raises(ConfigError, match="task prompt"):
        load_suite(path)

    path.write_text(
        yaml.safe_dump([{"id": "x", "task": "t", "checks": [{"kind": "nope"}]}]),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="invalid check"):
        load_suite(path)


def test_setup_path_cannot_escape_the_workspace(tmp_path):
    suite = [
        {
            "id": "escape",
            "task": "t",
            "setup": {"../outside.txt": "bad"},
            "oracle": [
                {
                    "tool_calls": [
                        {
                            "id": "f",
                            "name": "finish",
                            "arguments": {"answer": "x", "evidence": ["f"]},
                        }
                    ]
                }
            ],
        }
    ]
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite), encoding="utf-8")
    with pytest.raises(ConfigError, match="escapes"):
        run(
            evaluate_suite(
                path,
                config=demo_config(),
                oracle=True,
                out_dir=tmp_path / "results",
            )
        )
