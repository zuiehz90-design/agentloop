"""Configuration is strict: a typo must fail loudly, not be ignored."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agentloop.config import RunConfig, load_config
from agentloop.errors import ConfigError


def minimal(**overrides):
    payload = {
        "model": {
            "type": "scripted",
            "name": "s",
            "params": {"responses": [{"content": "hi"}]},
        },
    }
    payload.update(overrides)
    return payload


def test_minimal_config_defaults():
    config = RunConfig.parse(minimal())
    assert config.run.max_steps == 12
    assert config.run.max_tokens == 100_000
    assert config.sandbox.backend == "docker"
    assert config.sandbox.network is False
    assert config.generation.temperature == 0.0
    assert config.autonomy == "supervised"
    assert "finish" in config.tools.enabled


def test_model_is_required():
    with pytest.raises(ConfigError, match="missing required section: model"):
        RunConfig.parse({})


def test_unknown_top_level_key_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        RunConfig.parse(minimal(extra=True))


def test_unknown_run_key_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        RunConfig.parse(minimal(run={"max_step": 3}))


def test_unknown_tools_key_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        RunConfig.parse(minimal(tools={"toolz": []}))


def test_local_sandbox_requires_explicit_opt_in():
    with pytest.raises(ConfigError, match="allow_unsafe_local"):
        RunConfig.parse(minimal(sandbox={"backend": "local"}))


def test_invalid_autonomy_rejected():
    with pytest.raises(ConfigError, match="autonomy"):
        RunConfig.parse(minimal(autonomy="yolo"))


def test_invalid_approval_policy_rejected():
    with pytest.raises(ConfigError, match=r"approvals\.dangerous"):
        RunConfig.parse(minimal(approvals={"dangerous": "maybe"}))


def test_boolean_budget_is_not_an_integer():
    with pytest.raises(ConfigError, match="max_steps"):
        RunConfig.parse(minimal(run={"max_steps": True}))


def test_zero_steps_rejected():
    with pytest.raises(ConfigError, match="at least 1"):
        RunConfig.parse(minimal(run={"max_steps": 0}))


def test_zero_seconds_rejected():
    with pytest.raises(ConfigError, match="greater than 0"):
        RunConfig.parse(minimal(run={"max_seconds": 0}))


def test_duplicate_tools_rejected():
    with pytest.raises(ConfigError, match="duplicate"):
        RunConfig.parse(minimal(tools={"enabled": ["read_file", "read_file"]}))


def test_fingerprint_ignores_workspace_and_workdir(tmp_path: Path):
    first = RunConfig.parse(
        minimal(run={"workspace": str(tmp_path / "a"), "workdir": str(tmp_path / "runs-a")})
    )
    second = RunConfig.parse(
        minimal(run={"workspace": str(tmp_path / "b"), "workdir": str(tmp_path / "runs-b")})
    )
    assert first.fingerprint == second.fingerprint


def test_fingerprint_changes_with_budget():
    first = RunConfig.parse(minimal())
    second = RunConfig.parse(minimal(run={"max_steps": 99}))
    assert first.fingerprint != second.fingerprint


def test_fingerprint_changes_with_local_sandbox_opt_in():
    first = RunConfig.parse(minimal(sandbox={"backend": "docker"}))
    second = RunConfig.parse(minimal(sandbox={"backend": "docker", "allow_unsafe_local": True}))
    assert first.fingerprint != second.fingerprint


def test_fingerprint_changes_with_autonomy():
    first = RunConfig.parse(minimal())
    second = RunConfig.parse(minimal(autonomy="read_only"))
    assert first.fingerprint != second.fingerprint


def test_as_dict_roundtrips_through_parser(tmp_path: Path):
    config = RunConfig.parse(
        minimal(
            run={"workspace": str(tmp_path / "ws")},
            sandbox={"backend": "local", "allow_unsafe_local": True},
        )
    )
    assert RunConfig.parse(config.as_dict()).fingerprint == config.fingerprint


def test_yaml_file_loads(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(minimal()), encoding="utf-8")
    assert load_config(path).model.name == "s"


def test_empty_yaml_rejected(tmp_path: Path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_config(path)


def test_invalid_yaml_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("model: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)


def test_missing_file_rejected(tmp_path: Path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")


def test_model_params_must_be_mapping():
    with pytest.raises(ConfigError, match=r"model\.params"):
        RunConfig.parse({"model": {"type": "scripted", "name": "s", "params": ["not", "a", "map"]}})
