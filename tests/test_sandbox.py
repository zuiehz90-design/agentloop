"""Sandbox tests: isolation flags are part of the command, not documentation."""

from __future__ import annotations

import asyncio
import sys

import pytest

from agentloop.config import SandboxConfig
from agentloop.errors import SandboxError
from agentloop.sandbox.base import SandboxResult
from agentloop.sandbox.docker import DockerSandbox
from agentloop.sandbox.local import LocalSandbox


def run(coro):
    return asyncio.run(coro)


def result(*, exit_code=0, stdout="", stderr="", timed_out=False):
    return SandboxResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        duration_ms=1.0,
    )


def test_docker_command_has_isolation_flags(tmp_path):
    captured = []

    async def runner(command, timeout):
        captured.append((command, timeout))
        return result(stdout="ok")

    config = SandboxConfig(image="img:test", memory="256m", cpus=0.5, pids_limit=32)
    sandbox = DockerSandbox(config, tmp_path, runner=runner)
    result_value = run(sandbox.run_shell("echo hi"))
    assert result_value.stdout == "ok"
    command, timeout = captured[0]
    assert command[:3] == ["docker", "run", "--rm"]
    assert command[command.index("--network") + 1] == "none"
    if sys.platform != "win32":
        assert command[command.index("--user") + 1].count(":") == 1
    assert "--read-only" in command
    assert "--memory" in command and "256m" in command
    assert "--cpus" in command and "0.5" in command
    assert "--pids-limit" in command and "32" in command
    assert str(tmp_path.resolve()) in " ".join(command)
    assert command[-4] == "img:test"
    assert command[-3:-1] == ["sh", "-lc"]
    assert command[-1] == "echo hi"
    assert timeout == config.timeout_s


def test_docker_network_can_be_enabled_explicitly(tmp_path):
    captured = []

    async def runner(command, timeout):
        captured.append(command)
        return result()

    config = SandboxConfig(network=True)
    run(DockerSandbox(config, tmp_path, runner=runner).run_python("print(1)"))
    command = captured[0]
    assert command[command.index("--network") + 1] == "bridge"
    assert "python" in command


def test_docker_run_python_passes_code_as_one_argument(tmp_path):
    captured = []

    async def runner(command, timeout):
        captured.append(command)
        return result()

    run(DockerSandbox(SandboxConfig(), tmp_path, runner=runner).run_python("print('hello world')"))
    assert captured[0][-3:] == ["python", "-c", "print('hello world')"]


def test_docker_rejects_non_positive_timeout(tmp_path):
    async def runner(command, timeout):  # pragma: no cover
        raise AssertionError

    sandbox = DockerSandbox(SandboxConfig(), tmp_path, runner=runner)
    with pytest.raises(SandboxError, match="positive"):
        run(sandbox.run_shell("true", timeout_s=0))


def test_docker_reports_missing_binary(monkeypatch, tmp_path):
    async def fake_exec(*command, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(SandboxError, match="not installed"):
        run(DockerSandbox(SandboxConfig(), tmp_path).run_shell("true"))


def test_sandbox_result_ok_semantics():
    assert result().ok
    assert not result(exit_code=1).ok
    assert not result(timed_out=True).ok


def test_local_sandbox_requires_opt_in(tmp_path):
    with pytest.raises(ValueError, match="allow_unsafe_local"):
        LocalSandbox(SandboxConfig(backend="local"), tmp_path)
    with pytest.raises(ValueError, match="backend"):
        LocalSandbox(SandboxConfig(allow_unsafe_local=True), tmp_path)


def test_local_sandbox_runs_python_in_workspace(tmp_path):
    config = SandboxConfig(backend="local", allow_unsafe_local=True, timeout_s=10)
    sandbox = LocalSandbox(config, tmp_path)
    output = run(sandbox.run_python("print(6 * 7)"))
    assert output.ok
    assert output.stdout.strip() == "42"


def test_local_sandbox_reports_nonzero_exit(tmp_path):
    config = SandboxConfig(backend="local", allow_unsafe_local=True, timeout_s=10)
    output = run(LocalSandbox(config, tmp_path).run_python("raise SystemExit(4)"))
    assert output.exit_code == 4
    assert not output.ok


def test_local_sandbox_times_out(tmp_path):
    config = SandboxConfig(backend="local", allow_unsafe_local=True, timeout_s=10)
    output = run(
        LocalSandbox(config, tmp_path).run_python("import time; time.sleep(2)", timeout_s=0.1)
    )
    assert output.timed_out
    assert not output.ok


def test_local_sandbox_does_not_leak_the_host_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_TOKEN", "do-not-leak")
    config = SandboxConfig(backend="local", allow_unsafe_local=True, timeout_s=10)
    output = run(
        LocalSandbox(config, tmp_path).run_python(
            "import os; print(os.environ.get('SECRET_TOKEN'))"
        )
    )
    assert output.ok
    assert output.stdout.strip() == "None"


def test_local_shell_works_on_the_host(tmp_path):
    config = SandboxConfig(backend="local", allow_unsafe_local=True, timeout_s=10)
    command = "echo hello" if sys.platform == "win32" else "printf hello"
    output = run(LocalSandbox(config, tmp_path).run_shell(command))
    assert output.ok
    assert "hello" in output.stdout
