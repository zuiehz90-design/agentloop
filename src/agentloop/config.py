"""Configuration and run fingerprint.

Budgets, autonomy and sandbox settings all change what the agent can do, so they
are part of the fingerprint stored with every run. Workspace and journal paths
are excluded: moving a run must not change its identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agentloop.errors import ConfigError
from agentloop.utils import canonical_json, sha256_text

_TOP = {"run", "model", "generation", "sandbox", "tools", "autonomy", "approvals"}
_RUN = {
    "workspace",
    "workdir",
    "max_steps",
    "max_tokens",
    "max_cost_usd",
    "max_seconds",
    "max_identical_actions",
    "max_context_chars",
}
_MODEL = {"type", "name", "label", "params"}
_GENERATION = {"temperature", "max_tokens", "seed"}
_SANDBOX = {
    "backend",
    "image",
    "network",
    "memory",
    "cpus",
    "pids_limit",
    "timeout_s",
    "allow_unsafe_local",
}
_TOOLS = {"enabled", "max_output_chars", "tool_timeout_s"}
_APPROVALS = {"dangerous"}
_AUTONOMY = {"read_only", "supervised", "autonomous"}
_DANGEROUS = {"ask", "deny", "allow"}
_BACKENDS = {"docker", "local"}

DEFAULT_TOOLS = (
    "list_dir",
    "read_file",
    "write_file",
    "run_shell",
    "run_python",
    "fetch_url",
    "web_search",
    "update_plan",
    "remember",
    "recall",
    "finish",
    "ask_human",
)


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _unknown(keys: set[str], allowed: set[str], where: str) -> None:
    extra = sorted(keys - allowed)
    if extra:
        raise ConfigError(f"unknown key(s) in {where}: {', '.join(extra)}")


def _integer(value: Any, where: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ConfigError(f"{where} must be at least {minimum}, got {value}")
    return value


def _number(value: Any, where: str, *, minimum: float | None = None, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, got {type(value).__name__}")
    if minimum is not None:
        if strict and value <= minimum:
            raise ConfigError(f"{where} must be greater than {minimum}, got {value}")
        if not strict and value < minimum:
            raise ConfigError(f"{where} must be at least {minimum}, got {value}")
    return float(value)


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True, slots=True)
class RunSettings:
    workspace: Path = Path("workspace")
    workdir: Path = Path("runs")
    max_steps: int = 12
    max_tokens: int = 100_000
    max_cost_usd: float = 1.0
    max_seconds: float = 300.0
    max_identical_actions: int = 3
    max_context_chars: int = 60_000

    @classmethod
    def parse(cls, data: Any) -> RunSettings:
        payload = _mapping(data, "run")
        _unknown(set(payload), _RUN, "run")
        workspace = _text(payload.get("workspace", "workspace"), "run.workspace")
        workdir = _text(payload.get("workdir", "runs"), "run.workdir")
        return cls(
            workspace=Path(workspace),
            workdir=Path(workdir),
            max_steps=_integer(payload.get("max_steps", 12), "run.max_steps", minimum=1),
            max_tokens=_integer(payload.get("max_tokens", 100_000), "run.max_tokens", minimum=1),
            max_cost_usd=_number(payload.get("max_cost_usd", 1.0), "run.max_cost_usd", minimum=0),
            max_seconds=_number(
                payload.get("max_seconds", 300.0), "run.max_seconds", minimum=0, strict=True
            ),
            max_identical_actions=_integer(
                payload.get("max_identical_actions", 3),
                "run.max_identical_actions",
                minimum=1,
            ),
            max_context_chars=_integer(
                payload.get("max_context_chars", 60_000),
                "run.max_context_chars",
                minimum=1000,
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelConfig:
    type: str
    name: str
    label: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, data: Any) -> ModelConfig:
        payload = _mapping(data, "model")
        _unknown(set(payload), _MODEL, "model")
        model_type = _text(payload.get("type"), "model.type")
        name = _text(payload.get("name"), "model.name")
        label = payload.get("label")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ConfigError("model.label must be a non-empty string when set")
        params = payload.get("params", {})
        return cls(
            type=model_type,
            name=name,
            label=label.strip() if isinstance(label, str) else None,
            params=dict(_mapping(params, "model.params")),
        )

    @property
    def display_name(self) -> str:
        return self.label or self.name


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = 0

    @classmethod
    def parse(cls, data: Any) -> GenerationConfig:
        payload = _mapping(data, "generation")
        _unknown(set(payload), _GENERATION, "generation")
        temperature = _number(payload.get("temperature", 0.0), "generation.temperature", minimum=0)
        if temperature > 2:
            raise ConfigError("generation.temperature must not exceed 2")
        seed = payload.get("seed", 0)
        if seed is not None:
            seed = _integer(seed, "generation.seed", minimum=0)
        return cls(
            temperature=temperature,
            max_tokens=_integer(
                payload.get("max_tokens", 1024), "generation.max_tokens", minimum=1
            ),
            seed=seed,
        )


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    backend: str = "docker"
    image: str = "agentloop-sandbox:latest"
    network: bool = False
    memory: str = "512m"
    cpus: float = 1.0
    pids_limit: int = 128
    timeout_s: float = 30.0
    allow_unsafe_local: bool = False

    @classmethod
    def parse(cls, data: Any) -> SandboxConfig:
        payload = _mapping(data, "sandbox")
        _unknown(set(payload), _SANDBOX, "sandbox")
        backend = payload.get("backend", "docker")
        if backend not in _BACKENDS:
            raise ConfigError(f"sandbox.backend must be one of {sorted(_BACKENDS)}")
        network = payload.get("network", False)
        if not isinstance(network, bool):
            raise ConfigError("sandbox.network must be a boolean")
        allow_local = payload.get("allow_unsafe_local", False)
        if not isinstance(allow_local, bool):
            raise ConfigError("sandbox.allow_unsafe_local must be a boolean")
        if backend == "local" and not allow_local:
            raise ConfigError(
                "sandbox.backend 'local' runs without isolation; set "
                "sandbox.allow_unsafe_local to true only on a machine you control"
            )
        return cls(
            backend=str(backend),
            image=_text(payload.get("image", "agentloop-sandbox:latest"), "sandbox.image"),
            network=network,
            memory=_text(payload.get("memory", "512m"), "sandbox.memory"),
            cpus=_number(payload.get("cpus", 1.0), "sandbox.cpus", minimum=0, strict=True),
            pids_limit=_integer(payload.get("pids_limit", 128), "sandbox.pids_limit", minimum=1),
            timeout_s=_number(
                payload.get("timeout_s", 30.0), "sandbox.timeout_s", minimum=0, strict=True
            ),
            allow_unsafe_local=allow_local,
        )


@dataclass(frozen=True, slots=True)
class ToolsConfig:
    enabled: tuple[str, ...] = DEFAULT_TOOLS
    max_output_chars: int = 8_000
    tool_timeout_s: float = 30.0

    @classmethod
    def parse(cls, data: Any) -> ToolsConfig:
        payload = _mapping(data, "tools")
        _unknown(set(payload), _TOOLS, "tools")
        enabled = payload.get("enabled", DEFAULT_TOOLS)
        if not isinstance(enabled, (list, tuple)) or not all(
            isinstance(name, str) and name.strip() for name in enabled
        ):
            raise ConfigError("tools.enabled must be a list of non-empty tool names")
        names = tuple(name.strip() for name in enabled)
        if len(set(names)) != len(names):
            raise ConfigError("tools.enabled contains duplicate tool names")
        return cls(
            enabled=names,
            max_output_chars=_integer(
                payload.get("max_output_chars", 8_000),
                "tools.max_output_chars",
                minimum=100,
            ),
            tool_timeout_s=_number(
                payload.get("tool_timeout_s", 30.0),
                "tools.tool_timeout_s",
                minimum=0,
                strict=True,
            ),
        )


@dataclass(frozen=True, slots=True)
class ApprovalsConfig:
    dangerous: str = "ask"

    @classmethod
    def parse(cls, data: Any) -> ApprovalsConfig:
        payload = _mapping(data, "approvals")
        _unknown(set(payload), _APPROVALS, "approvals")
        dangerous = payload.get("dangerous", "ask")
        if dangerous not in _DANGEROUS:
            raise ConfigError(f"approvals.dangerous must be one of {sorted(_DANGEROUS)}")
        return cls(dangerous=str(dangerous))


@dataclass(frozen=True, slots=True)
class RunConfig:
    run: RunSettings
    model: ModelConfig
    generation: GenerationConfig
    sandbox: SandboxConfig
    tools: ToolsConfig
    autonomy: str = "supervised"
    approvals: ApprovalsConfig = field(default_factory=ApprovalsConfig)

    @classmethod
    def parse(cls, data: Any) -> RunConfig:
        payload = _mapping(data, "configuration")
        _unknown(set(payload), _TOP, "configuration")
        if "model" not in payload:
            raise ConfigError("missing required section: model")
        autonomy = payload.get("autonomy", "supervised")
        if autonomy not in _AUTONOMY:
            raise ConfigError(f"autonomy must be one of {sorted(_AUTONOMY)}")
        return cls(
            run=RunSettings.parse(payload.get("run", {})),
            model=ModelConfig.parse(payload["model"]),
            generation=GenerationConfig.parse(payload.get("generation", {})),
            sandbox=SandboxConfig.parse(payload.get("sandbox", {})),
            tools=ToolsConfig.parse(payload.get("tools", {})),
            autonomy=str(autonomy),
            approvals=ApprovalsConfig.parse(payload.get("approvals", {})),
        )

    @property
    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "model": {
                "type": self.model.type,
                "name": self.model.name,
                "params": self.model.params,
            },
            "generation": {
                "temperature": self.generation.temperature,
                "max_tokens": self.generation.max_tokens,
                "seed": self.generation.seed,
            },
            "sandbox": {
                "backend": self.sandbox.backend,
                "image": self.sandbox.image,
                "network": self.sandbox.network,
                "memory": self.sandbox.memory,
                "cpus": self.sandbox.cpus,
                "pids_limit": self.sandbox.pids_limit,
                "timeout_s": self.sandbox.timeout_s,
                "allow_unsafe_local": self.sandbox.allow_unsafe_local,
            },
            "tools": {
                "enabled": list(self.tools.enabled),
                "max_output_chars": self.tools.max_output_chars,
                "tool_timeout_s": self.tools.tool_timeout_s,
            },
            "autonomy": self.autonomy,
            "approvals": {"dangerous": self.approvals.dangerous},
            "budgets": {
                "max_steps": self.run.max_steps,
                "max_tokens": self.run.max_tokens,
                "max_cost_usd": self.run.max_cost_usd,
                "max_seconds": self.run.max_seconds,
                "max_identical_actions": self.run.max_identical_actions,
                "max_context_chars": self.run.max_context_chars,
            },
        }

    @property
    def fingerprint(self) -> str:
        return sha256_text(canonical_json(self.fingerprint_payload))

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": {
                "workspace": str(self.run.workspace),
                "workdir": str(self.run.workdir),
                "max_steps": self.run.max_steps,
                "max_tokens": self.run.max_tokens,
                "max_cost_usd": self.run.max_cost_usd,
                "max_seconds": self.run.max_seconds,
                "max_identical_actions": self.run.max_identical_actions,
                "max_context_chars": self.run.max_context_chars,
            },
            "model": {
                "type": self.model.type,
                "name": self.model.name,
                "label": self.model.label,
                "params": dict(self.model.params),
            },
            "generation": {
                "temperature": self.generation.temperature,
                "max_tokens": self.generation.max_tokens,
                "seed": self.generation.seed,
            },
            "sandbox": {
                "backend": self.sandbox.backend,
                "image": self.sandbox.image,
                "network": self.sandbox.network,
                "memory": self.sandbox.memory,
                "cpus": self.sandbox.cpus,
                "pids_limit": self.sandbox.pids_limit,
                "timeout_s": self.sandbox.timeout_s,
                "allow_unsafe_local": self.sandbox.allow_unsafe_local,
            },
            "tools": {
                "enabled": list(self.tools.enabled),
                "max_output_chars": self.tools.max_output_chars,
                "tool_timeout_s": self.tools.tool_timeout_s,
            },
            "autonomy": self.autonomy,
            "approvals": {"dangerous": self.approvals.dangerous},
        }


def load_config(path: Path) -> RunConfig:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration {path}: {exc}") from exc
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        raise ConfigError(f"configuration {path} is empty")
    return RunConfig.parse(data)
