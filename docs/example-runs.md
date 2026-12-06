# Example runs

Two real journals are committed in `examples/journals/`. Both were produced by
the scripted model so they are deterministic and contain no API key or private
data. Replay them with:

```bash
agentloop replay examples/journals/demo-success.jsonl
agentloop replay examples/journals/blocked-loop.jsonl
```

## Success: `demo-success.jsonl`

Task: compute `17*23`, write the value to `answer.txt`, read it back, finish
with evidence.

| Step | Tool | Observation |
| --- | --- | --- |
| 1 | `update_plan` | four steps with verifiable descriptions |
| 2 | `run_python` | `391` |
| 3 | `write_file` | `created answer.txt (4 bytes)` |
| 4 | `run_python` | reads the file and prints `391` |
| 5 | `update_plan` | all steps marked `done` |
| 6 | `finish` | evidence: compute, write and verify call ids |

Outcome: `success`, 6 steps, $0.0000 (scripted model).

Why it is a useful example:

- The final answer is not accepted on the model's word: `finish` is checked
  against the three successful calls.
- The agent did not assume the write worked; step 4 reads the file from disk.
- The plan is updated after the work, not only at the start.
- The journal records both the tool result and the model's text, so the claim
  "reading it back printed 391 again" can be checked against the recorded
  output.

Token/cost accounting is scripted in this run; it is not a real provider bill.

## Failure: `blocked-loop.jsonl`

Task: demonstrate the repeated-action stop.

| Step | Tool | Observation |
| --- | --- | --- |
| 1 | `run_python` | `print(1)` -> `1` |
| 2 | `run_python` | same call -> `1` |
| 3 | `run_python` | same call refused before execution |

Outcome: `blocked`, reason
`repeated identical action 3 times: run_python`, 3 steps.

Why it failed:

- The scripted model had no strategy change. It repeated the exact same tool
  and arguments.
- `max_identical_actions: 2` in this demo configuration allows two executions;
  the third is a hard stop. Without it, the agent would burn the step and token
  budget producing identical output.

What the harness did right:

- It stopped rather than letting the loop continue to the budget.
- The refused call is recorded as a failed tool result, so the journal shows
  exactly where progress stopped.
- It did not fabricate a `finish` or claim success.

What a real model should do instead: use the failed result to replan (for
example, inspect the environment, change the command, or ask the human). The
harness cannot make a model creative; it can only make the lack of progress
visible and bounded.

## Reading a journal

Each line is one JSON object. The important event kinds are:

- `assistant`: the model message, its usage and latency;
- `tool_call`: name, arguments, risk and id, written before execution;
- `tool_result`: success/failure, output, duration and error;
- `plan`: the current plan after `update_plan`;
- `approval`: policy, decision and, for `ask`, the reason;
- `finish`: the accepted answer and evidence ids;
- `stopped`: the terminal status and reason.

`replay` is read-only. It does not re-execute tools, so replaying an old
journal cannot repeat a side effect.
