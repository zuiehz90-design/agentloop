# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-06

First milestone: a complete, auditable loop with a small evaluation suite.

### Added

- ReAct-style loop with one tool call per model turn and explicit stops for
  success, step/token/time/cost budgets, repeated actions, human questions and
  errors.
- Strict YAML configuration with unknown-key rejection and a SHA-256 run
  fingerprint covering model, generation, sandbox, tools, autonomy, approvals
  and budgets.
- Tool contract with JSON Schema validation, structured `ToolResult`, risk
  levels (`read`, `write`, `danger`), per-tool timeout and output truncation.
- Tools: workspace-only `list_dir`/`read_file`/`write_file`, sandboxed
  `run_python`/`run_shell`, SSRF-checked `fetch_url`, DuckDuckGo Lite
  `web_search`, `update_plan`,
  `remember`, `recall`, `ask_human` and evidence-checked `finish`.
- Docker sandbox: no network by default, read-only root, writable workspace
  mount, non-root user, memory/CPU/PID caps and tmpfs. Explicitly unsafe local
  backend for the offline demo, with host environment allowlisting.
- Model adapters: deterministic scripted model, OpenAI-compatible chat
  completions (OpenAI, Mistral, OpenRouter, Ollama, vLLM, llama.cpp) and
  Anthropic Messages. Native tool use, token usage, optional pricing, retries
  with exponential backoff and `Retry-After`.
- System prompt with evidence rules, plan discipline, budget awareness and an
  explicit untrusted-content rule for web pages and memory.
- Context compaction that keeps the objective, plan and notes, and never splits
  an assistant tool call from its results.
- Append-only JSONL journal, crash-safe resume with fingerprint checks,
  read-only replay, and a SQLite run index with FTS5 notes search.
- Evaluation suite with maths, CSV analysis, debugging and a skipped
  network task; oracle mode validates the harness offline.
- CLI: `run`, `resume`, `replay`, `history`, `eval`, `demo`, `doctor`.
- 200 tests, ruff lint/format and CI on Python 3.11-3.13.
- Example configs for OpenAI, Anthropic, Ollama and scripted runs, sandbox
  Dockerfile, committed success and blocked journals with analysis.

### Verified

- `pytest`: 200 passed; `ruff check` and `ruff format --check` clean.
- Offline demo: success in 6 steps, computes 391, writes `answer.txt`, reads it
  back and accepts only matching evidence.
- Oracle evaluation: 3/3 offline tasks pass (maths, CSV, debugging); the
  network task is skipped without network.
- Resume rejects a changed task or fingerprint; a completed journal is not
  re-run; a partial trailing journal line is truncated (or completed) before
  appending; replay reconstructs calls and answer without a model.
- SSRF tests refuse loopback/private addresses, redirects and non-text content.
- Docker command tests assert `--network none`, `--read-only`, memory/CPU/PID
  caps and the workspace mount.
- The local sandbox does not expose `SECRET_TOKEN` from the host environment.

### Notes

- Real-model evaluation was not run: no provider key was used. The oracle
  number measures the harness, not model capability.
- Memory retrieval is SQLite FTS5 (lexical), not embeddings.
- Tool calls are sequential; there is no sub-agent orchestration or dashboard
  yet.
- `local` sandbox is development-only and unsafe for untrusted models.
