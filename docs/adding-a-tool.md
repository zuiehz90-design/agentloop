# Adding a tool

A tool has four things: a name, a description, a JSON Schema for its arguments,
and a risk level. The loop validates arguments against the schema before it
calls your code, so the tool can trust the shape it receives.

## 1. Implement the tool

```python
# src/agentloop/tools/text.py
from collections.abc import Mapping

from agentloop.tools.base import Risk, ToolResult, ToolSpec, object_schema


class WordCountTool:
    spec = ToolSpec(
        name="word_count",
        description="Count words in a workspace text file.",
        parameters=object_schema(
            {"path": {"type": "string", "minLength": 1}},
            required=["path"],
        ),
        risk=Risk.READ,
    )

    def __init__(self, workspace):
        self.workspace = workspace

    async def execute(self, arguments: Mapping[str, object]) -> ToolResult:
        # Reuse the same workspace jail as the filesystem tools.
        from agentloop.tools.filesystem import resolve_in_workspace

        try:
            path = resolve_in_workspace(self.workspace, str(arguments["path"]))
        except ValueError as exc:
            return ToolResult.failure(str(exc))
        if not path.is_file():
            return ToolResult.failure(f"file does not exist: {arguments['path']}")
        try:
            words = path.read_text(encoding="utf-8").split()
        except (OSError, UnicodeDecodeError) as exc:
            return ToolResult.failure(f"cannot read file: {exc}")
        return ToolResult.success(
            f"{len(words)} words",
            {"path": arguments["path"], "count": len(words)},
        )
```

Rules of thumb:

- Return `ToolResult.failure(...)` for expected failures. Do not raise for a
  missing file or a bad argument; the model sees the error and can replan.
- Keep the output small. The harness truncates at `tools.max_output_chars`, but
  a tool that prints 10 MB still pays for it in the sandbox pipe.
- Put machine-readable facts in `data`; put human/model-readable text in
  `content`.
- Never read outside the workspace, never read host secrets, and do not make
  network calls unless the tool is explicitly a network tool.
- Set the lowest risk that is true. `Risk.DANGER` triggers the approval policy.

## 2. Register it

Add the name to `OPTIONAL_TOOLS` in `src/agentloop/tools/registry.py` and build
it in `build_toolbox`:

```python
if "word_count" in enabled:
    tools.append(WordCountTool(workspace))
```

Add it to `DEFAULT_TOOLS` in `src/agentloop/config.py` only if it is safe to
enable for every new configuration. Existing configs keep working because the
fingerprint is intentionally strict: enabling a new default changes the
fingerprint of new runs, which is the point.

## 3. Test it

```python
# tests/test_word_count.py
import asyncio

from agentloop.tools.text import WordCountTool


def test_counts_words(tmp_path):
    (tmp_path / "a.txt").write_text("one two three", encoding="utf-8")
    result = asyncio.run(WordCountTool(tmp_path).execute({"path": "a.txt"}))
    assert result.ok
    assert result.data["count"] == 3
    assert result.content == "3 words"


def test_rejects_escape(tmp_path):
    result = asyncio.run(WordCountTool(tmp_path).execute({"path": "../x"}))
    assert not result.ok
```

Also add at least one loop-level test when the tool affects control flow: does
a failure let the model continue, does an approval gate apply, is evidence from
this tool accepted by `finish`?

## 4. Check the contract

```bash
pytest -q
ruff check src tests
ruff format --check src tests
```

The registry test asserts every tool schema is an object with `required` and
`additionalProperties: false`; your tool should satisfy it without special
cases.

## 5. Document it

Add a row to the tool table in `README.md` and mention the risk level. If the
tool can change the world (send, delete, deploy, pay), document the approval
path and add a test that a denied action never reaches your `execute`.
