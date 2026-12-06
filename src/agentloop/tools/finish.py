"""The only way a run can declare success.

``evidence`` must cite successful tool calls from this run. The agent validates
that before accepting the completion, so a model cannot claim a result it never
observed.
"""

from __future__ import annotations

from collections.abc import Mapping

from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema


class FinishTool:
    spec = ToolSpec(
        name="finish",
        description=(
            "Declare the task complete. The answer must be supported by evidence: a "
            "list of tool_call_id values from successful tool calls in this run. "
            "This is the only accepted way to finish."
        ),
        parameters=object_schema(
            {
                "answer": {"type": "string", "minLength": 1},
                "evidence": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "minLength": 1},
                },
            },
            required=["answer", "evidence"],
        ),
        risk=Risk.READ,
    )

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        answer = arguments.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return ToolResult.failure("answer must be a non-empty string")
        return ToolResult.success("finish accepted", {"answer": answer})
