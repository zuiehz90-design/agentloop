"""End-to-end checks through the same interface a user uses."""

from __future__ import annotations

import asyncio
import json

import pytest
import yaml

from agentloop.cli import build_parser, main
from agentloop.config import RunConfig
from agentloop.demo import demo_config, run_demo
from agentloop.runner import run_task


def run(coro):
    return asyncio.run(coro)


def test_demo_is_valid_configuration():
    config = demo_config()
    assert config.sandbox.backend == "local"
    assert config.approvals.dangerous == "allow"
    assert config.model.type == "scripted"


def test_demo_runs_end_to_end_and_leaves_a_journal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    artifacts = run(run_demo())
    assert artifacts.result.status == "success"
    assert "391" in (artifacts.result.answer or "")
    assert (artifacts.workspace / "answer.txt").read_text(encoding="utf-8") == "391\n"
    assert artifacts.journal_path.is_file()
    assert (tmp_path / "runs" / "demo-workspace").is_dir()


def test_cli_demo_exit_code_and_output(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = main(["demo"])
    captured = capsys.readouterr()
    assert code == 0
    assert "success" in captured.out
    assert "391" in captured.out


def test_cli_demo_json_is_machine_readable(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = main(["demo", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["status"] == "success"
    assert "Offline demo" in captured.err


def test_cli_run_with_yaml_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    config = {
        "run": {"workspace": "ws", "workdir": "runs", "max_steps": 5, "max_cost_usd": 0.01},
        "model": {
            "type": "scripted",
            "name": "cli-script",
            "params": {
                "responses": [
                    {
                        "content": "list",
                        "tool_calls": [{"id": "call_dir", "name": "list_dir", "arguments": {}}],
                    },
                    {
                        "content": "done",
                        "tool_calls": [
                            {
                                "id": "call_done",
                                "name": "finish",
                                "arguments": {"answer": "listed", "evidence": ["call_dir"]},
                            }
                        ],
                    },
                ]
            },
        },
        "sandbox": {"backend": "local", "allow_unsafe_local": True},
        "tools": {"enabled": ["list_dir"]},
        "autonomy": "supervised",
        "approvals": {"dangerous": "deny"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    code = main(["run", "list files", "-c", str(path)])
    captured = capsys.readouterr()
    assert code == 0
    assert "listed" in captured.out
    assert list((tmp_path / "runs").glob("*.jsonl"))


def test_cli_run_json_output(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    config = {
        "run": {"workspace": "ws", "workdir": "runs", "max_steps": 1},
        "model": {
            "type": "scripted",
            "name": "cli-script",
            "params": {
                "responses": [
                    {
                        "tool_calls": [
                            {
                                "id": "call_finish",
                                "name": "finish",
                                "arguments": {"answer": "ok", "evidence": []},
                            }
                        ]
                    }
                ]
            },
        },
        "sandbox": {"backend": "local", "allow_unsafe_local": True},
        "tools": {"enabled": []},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    code = main(["run", "do it", "-c", str(path), "--json"])
    captured = capsys.readouterr()
    assert code == 5  # finish with no evidence is rejected, then step budget
    payload = json.loads(captured.out)
    assert payload["status"] == "budget"
    assert payload["summary"]["steps"] == 1


def test_cli_replay_reads_the_journal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    artifacts = run(run_demo())
    capsys.readouterr()
    code = main(["replay", str(artifacts.journal_path)])
    captured = capsys.readouterr()
    assert code == 0
    assert "Outcome: **success**" in captured.out
    assert "17*23 = 391" in captured.out


def test_cli_doctor_without_config():
    assert main(["doctor"]) == 0


def test_cli_doctor_rejects_bad_config(tmp_path, capsys):
    path = tmp_path / "bad.yaml"
    path.write_text("model: {}\n", encoding="utf-8")
    code = main(["doctor", "-c", str(path)])
    assert code == 1
    assert "invalid" in capsys.readouterr().out


def test_cli_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_run_task_refuses_to_overwrite_a_journal(tmp_path):
    config = RunConfig.parse(
        {
            "run": {"workspace": str(tmp_path / "ws"), "workdir": str(tmp_path / "runs")},
            "model": {
                "type": "scripted",
                "name": "s",
                "params": {"responses": [{"content": "x"}]},
            },
            "sandbox": {"backend": "local", "allow_unsafe_local": True},
        }
    )
    journal = tmp_path / "runs" / "same.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text("", encoding="utf-8")
    with pytest.raises(Exception, match="journal already exists"):
        run(run_task("task", config, run_id="same"))
