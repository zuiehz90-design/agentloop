"""A plan the agent maintains explicitly.

The plan is not decoration: it is stored in the journal, survives context
compaction, and gives the loop a place to notice that it is repeating a step
without progress.
"""

from __future__ import annotations

from collections.abc import Mapping

from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema

_STATUSES = {"pending", "in_progress", "done", "blocked"}


class UpdatePlanTool:
    spec = ToolSpec(
        name="update_plan",
        description=(
            "Create or replace the task plan. Steps have a stable id, a verifiable "
            "description and a status. Call this at the start and after any failure "
            "that changes the approach."
        ),
        parameters=object_schema(
            {
                "steps": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "minLength": 1},
                            "description": {"type": "string", "minLength": 1},
                            "status": {"type": "string", "enum": sorted(_STATUSES)},
                        },
                        "required": ["id", "description", "status"],
                        "additionalProperties": False,
                    },
                }
            },
            required=["steps"],
        ),
        risk=Risk.READ,
    )

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        raw_steps = arguments.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            return ToolResult.failure("steps must be a non-empty list")
        steps: list[dict[str, str]] = []
        seen: set[str] = set()
        for index, raw in enumerate(raw_steps, start=1):
            if not isinstance(raw, Mapping):
                return ToolResult.failure(f"step {index} must be an object")
            step_id = raw.get("id")
            description = raw.get("description")
            status = raw.get("status")
            if not isinstance(step_id, str) or not step_id.strip():
                return ToolResult.failure(f"step {index} needs a non-empty id")
            if step_id in seen:
                return ToolResult.failure(f"duplicate step id: {step_id}")
            if not isinstance(description, str) or not description.strip():
                return ToolResult.failure(f"step {step_id} needs a non-empty description")
            if status not in _STATUSES:
                return ToolResult.failure(f"step {step_id} has invalid status {status!r}")
            seen.add(step_id)
            steps.append(
                {"id": step_id.strip(), "description": description.strip(), "status": str(status)}
            )
        rendered = "Plan:\n" + "\n".join(
            f"- [{step['status']}] {step['id']}: {step['description']}" for step in steps
        )
        return ToolResult.success(rendered, {"plan": steps})
