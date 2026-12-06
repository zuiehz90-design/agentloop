# Configuration

AgentLoop reads one YAML file. Unknown keys are rejected: a typo must not
silently change a budget or a safety setting. Paths in the file are resolved
relative to the current directory unless they are absolute.

```yaml
run: { ... }
model: { ... }
generation: { ... }   # optional
sandbox: { ... }      # optional
tools: { ... }        # optional
autonomy: supervised  # optional
approvals: { ... }    # optional
```

Only `model` is required. The defaults below are what you get when a section is
omitted.

## `run`

| Key | Default | Meaning |
| --- | --- | --- |
| `workspace` | `workspace` | the only directory the agent may read/write |
| `workdir` | `runs` | journals, SQLite index and evaluation artefacts |
| `max_steps` | `12` | model decisions; one decision is one loop iteration |
| `max_tokens` | `100000` | prompt + completion tokens reported by the provider |
| `max_cost_usd` | `1.0` | requires `model.params.pricing` to be enforced |
| `max_seconds` | `300` | wall-clock budget, checked before every model call |
| `max_identical_actions` | `3` | same tool + same canonical arguments; the next one is `blocked` |
| `max_context_chars` | `60000` | above this, old messages are summarised |

The workspace and workdir are not part of the run fingerprint: moving a run must
not change its identity. Everything else that affects behaviour is.

Token accounting uses provider usage when available and a `chars / 4`
estimate otherwise. The summary records `token_estimated`. A missing cost is
reported as `null`; it is never invented.

## `model`

```yaml
model:
  type: openai_compatible | anthropic | scripted
  name: provider-model-name
  label: optional display name
  params: { ... }
```

### `openai_compatible`

Works with OpenAI, Mistral, OpenRouter, Ollama, vLLM and llama.cpp.

| Param | Default | Meaning |
| --- | --- | --- |
| `base_url` | `https://api.openai.com/v1` | API root, without `/chat/completions` |
| `api_key_env` | `OPENAI_API_KEY` | env var name; `null` for keyless local servers |
| `pricing` | none | `input_per_mtok`, `output_per_mtok` |
| `extra_headers` | `{}` | string-to-string headers |
| `timeout_s` | `120` | per HTTP attempt |
| `retry_attempts` | `3` | total attempts for 429/5xx/timeouts |
| `retry_backoff_s` | `0.5` | exponential base; `Retry-After` wins |

### `anthropic`

Same params plus `api_version` (default `2023-06-01`). The key is read from
`ANTHROPIC_API_KEY` by default. `pricing` works the same way.

### `scripted`

A deterministic model for tests and the offline demo.

```yaml
model:
  type: scripted
  name: my-script
  params:
    responses:            # or script: path/to/responses.yaml
      - content: "plan"
        tool_calls:
          - id: call_1
            name: update_plan
            arguments: { steps: [ ... ] }
      - content: "done"
        tool_calls:
          - id: call_2
            name: finish
            arguments: { answer: "...", evidence: [call_1] }
```

`usage` per response is optional; defaults are 40 prompt / 20 completion / $0.
Exactly one of `responses` or `script` is required.

## `generation`

| Key | Default |
| --- | --- |
| `temperature` | `0.0` |
| `max_tokens` | `1024` |
| `seed` | `0` |

`seed` is sent to OpenAI-compatible APIs; Anthropic does not accept it, so the
adapter ignores it in the request while the fingerprint still records it.

## `sandbox`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `docker` | `docker` or `local` |
| `image` | `agentloop-sandbox:latest` | built from `sandbox/Dockerfile` |
| `network` | `false` | Docker network; keep false for untrusted work |
| `memory` | `512m` | container memory cap |
| `cpus` | `1.0` | CPU cap |
| `pids_limit` | `128` | fork-bomb / process cap |
| `timeout_s` | `30` | per command timeout |
| `allow_unsafe_local` | `false` | required for `backend: local` |

`local` runs code as your user without isolation. It is only for the offline
demo and development on a machine you control. It scrubs the environment to an
allowlist, but it is still not a security boundary.

## `tools`

| Key | Default |
| --- | --- |
| `enabled` | all read/write tools + plan/memory/human/finish |
| `max_output_chars` | `8000` |
| `tool_timeout_s` | `30` |

Available names: `list_dir`, `read_file`, `write_file`, `run_shell`,
`run_python`, `fetch_url`, `web_search`, `update_plan`, `remember`, `recall`,
`ask_human`, `finish`.

`finish` is always installed even if omitted: a run without it would have no
honest completion path. `remember`/`recall` need a SQLite memory store; the
runner always provides one at `<workdir>/agentloop.db`.

## `autonomy` and `approvals`

`autonomy` is one of `read_only`, `supervised` (default), `autonomous`.

| Autonomy | Read tools | Write tools | Dangerous tools | `ask_human` |
| --- | --- | --- | --- | --- |
| `read_only` | allowed | denied | denied | allowed |
| `supervised` | allowed | allowed | `approvals.dangerous` | allowed |
| `autonomous` | allowed | allowed | `approvals.dangerous` | allowed |

`approvals.dangerous` is `ask` (default), `deny` or `allow`.

- `ask` uses an interactive prompt, or the callback supplied by the API. With
  no human available it denies, it does not assume yes.
- `--yes` on the CLI approves dangerous actions for that invocation.
- Denied actions are returned to the model as failed tool results, so it can
  replan or ask.

Risk is attached to the tool, not guessed from the command string. `run_python`
and `run_shell` are dangerous because generated code is arbitrary.

## Fingerprint and resume

The fingerprint is a SHA-256 over model type/name/params, generation settings,
sandbox settings, tools, autonomy, approvals and every budget. It is written in
the journal header.

`agentloop resume` refuses when the task text or fingerprint differs from the
journal. That prevents resuming with a different model, a larger budget or a
different tool set and pretending it is the same run.

## Memory

`<workdir>/agentloop.db` stores:

- `runs`: one row per run, queryable with `agentloop history`;
- `notes`: lessons saved by `remember`, searched by `recall`.

Search uses SQLite FTS5 when available and falls back to `LIKE`. It is lexical,
not embedding-based. Memory content is returned inside
`<untrusted-memory-notes>` and must be treated as data.
