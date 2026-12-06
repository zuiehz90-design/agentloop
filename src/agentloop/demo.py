"""A deterministic, offline end-to-end demo.

The model is a script, not an LLM: the demo proves the harness, tools, sandbox,
journal and evidence check work together without an API key or a network.
"""

from __future__ import annotations

from pathlib import Path

from agentloop.agent import ApprovalCallback
from agentloop.config import RunConfig, load_config

TASK = (
    "Compute 17*23 with Python, save the result to answer.txt, read the file "
    "back to verify it, then finish with evidence."
)

CONFIG: dict[str, object] = {
    "run": {
        "workspace": "runs/demo-workspace",
        "workdir": "runs",
        "max_steps": 10,
        "max_tokens": 30_000,
        "max_cost_usd": 0.01,
        "max_seconds": 60,
        "max_identical_actions": 3,
        "max_context_chars": 30_000,
    },
    "model": {
        "type": "scripted",
        "name": "demo-script",
        "label": "scripted demo model",
        "params": {
            "responses": [
                {
                    "content": "I will compute the product, write it, then verify the file.",
                    "tool_calls": [
                        {
                            "id": "call_plan",
                            "name": "update_plan",
                            "arguments": {
                                "steps": [
                                    {
                                        "id": "compute",
                                        "description": "Compute 17*23 and observe the output",
                                        "status": "in_progress",
                                    },
                                    {
                                        "id": "write",
                                        "description": "Write the value to answer.txt",
                                        "status": "pending",
                                    },
                                    {
                                        "id": "verify",
                                        "description": "Read answer.txt back and compare",
                                        "status": "pending",
                                    },
                                    {
                                        "id": "finish",
                                        "description": "Finish with the observed evidence",
                                        "status": "pending",
                                    },
                                ]
                            },
                        }
                    ],
                },
                {
                    "content": "Compute the product in the sandbox.",
                    "tool_calls": [
                        {
                            "id": "call_compute",
                            "name": "run_python",
                            "arguments": {"code": "print(17 * 23)"},
                        }
                    ],
                },
                {
                    "content": "Persist the observed value.",
                    "tool_calls": [
                        {
                            "id": "call_write",
                            "name": "write_file",
                            "arguments": {"path": "answer.txt", "content": "391\n"},
                        }
                    ],
                },
                {
                    "content": "Read the file back instead of assuming the write worked.",
                    "tool_calls": [
                        {
                            "id": "call_verify",
                            "name": "run_python",
                            "arguments": {
                                "code": (
                                    "print(open('answer.txt', encoding='utf-8').read().strip())"
                                )
                            },
                        }
                    ],
                },
                {
                    "content": "Update the plan now that every step has been observed.",
                    "tool_calls": [
                        {
                            "id": "call_plan_done",
                            "name": "update_plan",
                            "arguments": {
                                "steps": [
                                    {
                                        "id": "compute",
                                        "description": "Compute 17*23 and observe the output",
                                        "status": "done",
                                    },
                                    {
                                        "id": "write",
                                        "description": "Write the value to answer.txt",
                                        "status": "done",
                                    },
                                    {
                                        "id": "verify",
                                        "description": "Read answer.txt back and compare",
                                        "status": "done",
                                    },
                                    {
                                        "id": "finish",
                                        "description": "Finish with the observed evidence",
                                        "status": "done",
                                    },
                                ]
                            },
                        }
                    ],
                },
                {
                    "content": "The output matches, so I can finish with evidence.",
                    "tool_calls": [
                        {
                            "id": "call_finish",
                            "name": "finish",
                            "arguments": {
                                "answer": (
                                    "17*23 = 391. Python printed 391, answer.txt was written, "
                                    "and reading it back printed 391 again."
                                ),
                                "evidence": ["call_compute", "call_write", "call_verify"],
                            },
                        }
                    ],
                },
            ],
        },
    },
    "sandbox": {
        "backend": "local",
        "allow_unsafe_local": True,
        "timeout_s": 15,
    },
    "tools": {
        "enabled": [
            "list_dir",
            "read_file",
            "write_file",
            "run_python",
            "update_plan",
            "ask_human",
        ],
        "max_output_chars": 4_000,
        "tool_timeout_s": 15,
    },
    "autonomy": "supervised",
    "approvals": {"dangerous": "allow"},
}


def demo_config() -> RunConfig:
    return RunConfig.parse(CONFIG)


def demo_config_from(path: Path) -> RunConfig:
    return load_config(path)


async def run_demo(approval_callback: ApprovalCallback | None = None):
    from agentloop.runner import run_task

    return await run_task(
        TASK,
        demo_config(),
        approval_callback=approval_callback,
    )
