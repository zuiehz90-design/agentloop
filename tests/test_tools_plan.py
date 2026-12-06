"""Plan, human and finish tools have small contracts worth testing directly."""

from __future__ import annotations

import asyncio

from agentloop.config import SandboxConfig, ToolsConfig
from agentloop.sandbox.local import LocalSandbox
from agentloop.tools.base import Risk
from agentloop.tools.finish import FinishTool
from agentloop.tools.human import AskHumanTool
from agentloop.tools.plan import UpdatePlanTool
from agentloop.tools.registry import build_toolbox


def run(coro):
    return asyncio.run(coro)


def test_plan_is_rendered_and_returned_as_data():
    tool = UpdatePlanTool()
    steps = [
        {"id": "one", "description": "do the first thing", "status": "done"},
        {"id": "two", "description": "verify it", "status": "in_progress"},
    ]
    result = run(tool.execute({"steps": steps}))
    assert result.ok
    assert "[done] one" in result.content
    assert result.data["plan"] == steps


def test_plan_rejects_duplicate_ids():
    result = run(
        UpdatePlanTool().execute(
            {
                "steps": [
                    {"id": "a", "description": "one", "status": "pending"},
                    {"id": "a", "description": "two", "status": "pending"},
                ]
            }
        )
    )
    assert not result.ok
    assert "duplicate" in (result.error or "")


def test_plan_rejects_invalid_status():
    result = run(
        UpdatePlanTool().execute({"steps": [{"id": "a", "description": "one", "status": "almost"}]})
    )
    assert not result.ok


def test_plan_rejects_empty_list():
    result = run(UpdatePlanTool().execute({"steps": []}))
    assert not result.ok


def test_plan_rejects_non_mapping_step():
    result = run(UpdatePlanTool().execute({"steps": ["do it"]}))
    assert not result.ok


def test_plan_requires_description():
    result = run(UpdatePlanTool().execute({"steps": [{"id": "a", "status": "pending"}]}))
    assert not result.ok


def test_ask_human_requires_question():
    assert run(AskHumanTool().execute({"question": ""})).ok is False


def test_ask_human_returns_question_data():
    result = run(AskHumanTool().execute({"question": "Which account?"}))
    assert result.ok
    assert "human" in result.content


def test_finish_tool_contract_accepts_answer_and_evidence():
    result = run(FinishTool().execute({"answer": "42", "evidence": ["call_1"]}))
    assert result.ok
    assert result.data["answer"] == "42"


def test_finish_tool_rejects_empty_answer():
    assert run(FinishTool().execute({"answer": "", "evidence": ["x"]})).ok is False


def test_every_tool_schema_is_an_object_with_required_lists(tmp_path):
    sandbox = LocalSandbox(SandboxConfig(backend="local", allow_unsafe_local=True), tmp_path)
    toolbox = build_toolbox(ToolsConfig(), tmp_path, sandbox)
    for spec in toolbox.specs:
        assert spec.parameters["type"] == "object"
        assert isinstance(spec.parameters.get("required"), list)
        assert spec.parameters.get("additionalProperties") is False
        assert isinstance(spec.risk, Risk)
        assert spec.description


def test_tool_risk_levels_are_explicit(tmp_path):
    sandbox = LocalSandbox(SandboxConfig(backend="local", allow_unsafe_local=True), tmp_path)
    toolbox = build_toolbox(ToolsConfig(), tmp_path, sandbox)
    assert toolbox.get("read_file").spec.risk is Risk.READ
    assert toolbox.get("write_file").spec.risk is Risk.WRITE
    assert toolbox.get("run_python").spec.risk is Risk.DANGER
