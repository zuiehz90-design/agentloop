"""Asking a human instead of guessing."""

from __future__ import annotations

from collections.abc import Mapping

from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema


class AskHumanTool:
    spec = ToolSpec(
        name="ask_human",
        description=(
            "Ask the human a question when a decision is genuinely theirs: missing "
            "credentials, ambiguous requirements, or an action you should not take "
            "alone. Do not use it to avoid work you can verify yourself."
        ),
        parameters=object_schema(
            {
                "question": {"type": "string", "minLength": 1},
                "context": {"type": "string", "description": "Optional short context"},
            },
            required=["question"],
        ),
        risk=Risk.READ,
    )

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip():
            return ToolResult.failure("question must be a non-empty string")
        return ToolResult.success("question forwarded to the human", {"question": question})
