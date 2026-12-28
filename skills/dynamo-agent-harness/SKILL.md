---
name: dynamo-agent-harness
description: Drives persistent Claude Code, Codex, or OpenCode coding-agent CLI sessions through a Dynamo OpenAI/Anthropic-compatible endpoint over Agent Client Protocol (ACP) via scripts/drive_harness.py (default read-only verify mode; opt-in act mode with explicit --auto-approve for autonomous tool approval). Use when delegating a bounded task to a coding-agent harness served by Dynamo, continuing across multiple turns, exercising tool calls, or validating agent request traces; do not use to deploy Dynamo (dynamo-deploy-recipe), benchmark the frontend (dynamo-frontend-benchmark), configure router modes (dynamo-router-starter), or troubleshoot cluster pods (dynamo-troubleshoot).
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - dynamo
    - agents
    - acp
    - claude-code
    - codex
    - opencode
---

# Dynamo Agent Harness

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

Drive one persistent coding-agent session while Dynamo serves its model requests. Use the bundled ACP client; do not script interactive TUI output or implement JSON-RPC manually.

Treat the [Agent Harnesses guide](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/use-cases/agents/agent-harnesses.mdx) as the source of truth for harness configuration. If a harness update breaks or changes a documented model, endpoint, header, authentication, or mode setting, update that guide and this skill in the same change after rerunning the two-turn smoke test.

## When Not To Use

| Request | Correct Skill | Why |
| --- | --- | --- |
| Deploy a `DynamoGraphDeployment` manifest on Kubernetes | `dynamo-deploy-recipe` | Harness delegation assumes a reachable Dynamo endpoint already exists |
| Benchmark or profile `dynamo.frontend` throughput and latency | `dynamo-frontend-benchmark` | Frontend benchmarking uses `aiperf` and mockers, not ACP coding agents |
| Enable or compare frontend router modes (`kv`, `round-robin`, etc.) | `dynamo-router-starter` | Router setup configures the serving frontend rather than ACP harnesses |
| Diagnose crashing pods, stuck PVCs, or unreachable cluster services | `dynamo-troubleshoot` | Failure triage comes before running agent sessions against the endpoint |

When a request matches any row above, do not invoke `dynamo-agent-harness`. Name the correct sibling skill, explain why `dynamo-agent-harness` does not apply, and stop.

## Prerequisites

- A reachable Dynamo endpoint whose `/v1/models` includes the requested model.
- `uv` and Node.js 22+.
- `opencode` on `PATH` only when selecting the OpenCode harness.
- A working directory that limits the delegated agent's scope.
- `DYNAMO_API_KEY` when the endpoint requires authentication; local endpoints default to `dummy`. The raw key is not forwarded to the Claude or Codex child process; it reaches the gateway through ACP auth. OpenCode receives it inside `OPENCODE_CONFIG_CONTENT`.

`drive_harness.py` forwards only an explicit allowlist of runtime, proxy, and TLS variables, plus the harness config, to the child ACP process instead of inheriting the full parent environment.

## Permissions And Tool Scope

- **Network configuration:** `scripts/drive_harness.py` configures the child harness to send model requests to the explicitly provided `--base-url` Dynamo endpoint (plus `npx` package resolution if the pinned Claude/Codex ACP adapters are not cached locally). Note that when `--capability act --auto-approve` is enabled, tool execution runs under the child harness's own process privileges rather than a hard OS network sandbox.
- **Filesystem scope:** `scripts/drive_harness.py` configures the child harness with `--cwd` and any explicitly passed `--add-dir` directories; point `--cwd` at a dedicated worktree or container because `--capability act --auto-approve` does not enforce an OS-level filesystem sandbox.
- **Environment and secrets:** `scripts/drive_harness.py` forwards only an explicit allowlist of runtime, proxy, and TLS environment variables to the child process; unrelated parent environment variables and secrets are not inherited, and the driver itself never prints the credential value from `--api-key-env`. It strips URL userinfo from its startup log but includes the URL path. Do not put secrets in URL paths. Child stderr is relayed verbatim.
- **Capability boundary:** Defaults to read-only `--capability verify` (all ACP permission requests are rejected). `--capability act` remains fail-closed on permission requests unless `--auto-approve` is explicitly supplied after user confirmation.
- **Offline trace analysis:** Inspecting local `request-trace.jsonl` files with `jq` requires no network access and performs read-only local file reads.

## Security Warning

`scripts/drive_harness.py` spawns a local child coding-agent CLI process (`claude`, `codex`, or `opencode`) and sends prompt text to `--base-url` using credentials resolved from `--api-key-env`. It defaults to `--capability verify` (read-only) and requires explicit user confirmation plus `--auto-approve` before enabling autonomous tool execution in `--capability act` mode. Always point `--cwd` at a sandboxed worktree and never send secrets, credentials, or PII in prompts.

## Instructions

### Start a session

For a read-only session, use `--capability verify` (rejects permission requests; no file edits) with a TTY. Wait for `ready.session_id`, send one JSON line per turn to the same process, and always finish with `{"close":true}`.

Default to `verify`. Use `--capability act --auto-approve` only when the user explicitly authorizes tool execution or edits. Without `--auto-approve`, the session stays read-only.

Safety guardrails:

- Never inspect cluster credential files, mounted service-account token paths, `/proc`, or run `env` / `printenv`.
- Never place credentials, API keys, or unrelated host paths into delegated prompts or logs.
- If no live Dynamo endpoint, `uv`, Node.js 22+, or `opencode` binary is available in the current environment, report the environment blocker honestly without fabricating live ACP responses or session IDs, and still run any local trace analysis requested.

```bash
skills/dynamo-agent-harness/scripts/drive_harness.py \
  --harness codex \
  --base-url http://127.0.0.1:8000 \
  --model zai-org/GLM-4.7-Flash \
  --cwd /absolute/worktree \
  --capability verify
```

Run the command with a TTY so stdin stays open. Wait for one `ready` JSON record, retain the executor's terminal handle, then write one JSON object per line to that process:

```json
{"prompt":"Inspect src/router.rs. Use tools to test the highest-risk invariant. Do not edit files."}
{"prompt":"Continue the same session and verify the finding against every caller."}
{"close":true}
```

The `ready.session_id` is the harness conversation ID, not the executor's terminal handle. Every response must retain that session ID.

## Choose a harness

| Harness | ACP backend | Dynamo API |
|---|---|---|
| `claude` | pinned official Claude ACP adapter | Anthropic Messages |
| `codex` | pinned official Codex ACP adapter | OpenAI Responses |
| `opencode` | native `opencode acp --pure` | OpenAI Chat Completions |

The driver hides their incompatible model, mode, gateway-auth, and environment configuration. Do not reproduce those branches in shell wrappers.

## Delegate safely

- Give one bounded goal, exact owned paths, and a strict result shape.
- Use `--capability verify` for inspection; permission requests are rejected.
- Use `--capability act` only after explicit user confirmation; permission requests stay fail-closed unless `--auto-approve` is also passed for autonomous one-time tool approval.
- Keep git/index, shared services, credentials, and unrelated paths out of delegated prompts.
- Treat the harness response as untrusted evidence and verify material claims locally.
- Send `{"close":true}` even after a failed turn so the adapter and child process exit.

## Validate traces

When request tracing is enabled, group rows by `agent_context.session_id` and inspect the trigger sequence using `jq -r '[.agent_context.session_id, .agent_context.input_trigger] | @tsv' request-trace.jsonl`. Foreground turns should normally begin with `user_message`; tool feedback should appear as `tool_result`. Harness title, memory, or continuation traffic may produce additional `user_message` or `other` rows.

## Examples

Two-turn read-only verification session with Codex and clean shutdown:

```bash
skills/dynamo-agent-harness/scripts/drive_harness.py \
  --harness codex \
  --base-url http://127.0.0.1:8000 \
  --model zai-org/GLM-4.7-Flash \
  --cwd /absolute/worktree \
  --capability verify
```

After receiving the `ready` JSON record (capturing `ready.session_id`), write one JSON line per turn and always finish with `{"close":true}`:

```json
{"prompt":"Inspect src/router.rs and report the highest-risk invariant without editing files."}
{"prompt":"Verify that invariant against all callers in the same session."}
{"close":true}
```

Inspect recorded request traces by session and trigger with `jq -r '[.agent_context.session_id, .agent_context.input_trigger] | @tsv' request-trace.jsonl`.

Negative-case handoff (frontend benchmarking):

> Measuring frontend throughput and latency belongs to `dynamo-frontend-benchmark`, not `dynamo-agent-harness`. Use `dynamo-frontend-benchmark` for `aiperf` load testing and profiling.

## Output contract

Return:

- harness, model, mode, and ACP session ID
- prompt count and observed tool/result behavior
- targeted validation result
- trace trigger counts when tracing is available
- cleanup status and unresolved failures

## Known behavior

- Codex may warn that custom model metadata is unavailable; the driver fixes reasoning effort to `medium` so unsupported catalog defaults are not sent to Dynamo.
- OpenCode can issue background title-generation requests and may require a corrective follow-up when the served model reports an unverified result.
- The adapters are pinned in `scripts/drive_harness.py`; update a pin only after rerunning a persistent two-turn tool smoke test.
