---
name: dynamo-router-starter
description: Provides operator guidance for configuring or patching Dynamo frontend router modes (round-robin, KV-aware, least-loaded, device-aware-weighted) via CLI flags or Kubernetes manifests, and bundles the read-only HTTP smoke-check script scripts/check_router_health.py (which solely performs /v1/models and /v1/chat/completions checks against a running endpoint, optionally over kubectl port-forward, defaulting to loopback hosts). Do not use for recipe deployment (dynamo-deploy-recipe), failing endpoints or missing workers (dynamo-troubleshoot), or NIXL/RDMA disaggregated transport checks (dynamo-interconnect-check).
license: Apache-2.0
metadata:
  author: Dan Gil <dagil@nvidia.com>
  tags:
    - dynamo
    - router
    - smoke-test
    - bring-up
---

# Dynamo Router Starter

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

## Purpose

Make Dynamo routing straightforward by getting a baseline router mode running,
enabling KV-aware routing when appropriate, and proving the endpoint works with
`scripts/check_router_health.py`. Keep the user focused on exact commands, safe
read-only verification, and explicit completion signals.

## When Not To Use

| Request | Correct Skill | Why |
| --- | --- | --- |
| Deploy a serving recipe or bring up a new DGD | `dynamo-deploy-recipe` | Recipe deployment runs before router tuning |
| Endpoint returns 500/503 errors, pods crash, or workers are missing | `dynamo-troubleshoot` | Active failures require read-only bundle triage first |
| Validate NIXL, UCX, RDMA, or NVLink transport for disaggregated serving | `dynamo-interconnect-check` | Interconnect fabric validation is separate from router mode setup |

When a request matches any row above, do not invoke `dynamo-router-starter` or
run ad-hoc probes. Name the correct sibling skill, explain why
`dynamo-router-starter` does not apply, and stop.

## Prerequisites

- Python 3.10+ with the `dynamo` package importable (`python3 -m dynamo.frontend --help` works).
- For Kubernetes runs: `kubectl` configured with access to the target namespace and a deployed Dynamo recipe.
- Network reachability to the frontend service (port-forward or direct).
- A model already loaded into at least one worker (`/v1/models` returns at least one entry).

## Permissions And Safety

- **Default read-only loopback scope:** `scripts/check_router_health.py` performs read-only HTTP `GET /v1/models` and `POST /v1/chat/completions` checks against loopback hosts (`localhost`, `127.0.0.1`, `::1`) by default and does not mutate manifests or cluster state.
- **Explicit confirmation for remote or mutating actions:** Require explicit user confirmation before passing `--allow-remote` to target a non-loopback `--base-url`, opening a `kubectl port-forward` tunnel, or applying any mutating manifest patch (`kubectl apply` / `kubectl patch`).
- **Rollback and blast radius:** Changing frontend router environment variables (such as `DYN_ROUTER_MODE` or `DYN_ROUTER_USE_KV_EVENTS`) on a live Kubernetes deployment triggers a frontend pod rollout/restart; restore the previous env block and re-apply to roll back.

## Safety And Read-Only Guardrails

- Run read-only checks before proposing or applying any configuration change.
- Never inspect cluster credential files, mounted service-account token paths, `/proc`, or dump process environment variables (which can expose secrets or tokens).
- Never run raw `curl` port sweeps or mutating `kubectl` or `helm` commands (`apply`, `patch`, `delete`, `create`, `edit`, `rollout`) without explicit user approval.
- Use `scripts/check_router_health.py` as the standard endpoint smoke-test tool.
- If no live frontend, cluster access, or `dynamo` runtime is available in the current environment, stop probing the host immediately, state the environment blocker honestly, and still return the complete ordered configuration patch and smoke-test command in the Output Contract below. When the request is an offline manifest patch, comparison procedure, or analysis of captured smoke-check JSON output, complete the offline deliverable and mark `Goal Status` as `complete` while noting any unexecuted live-endpoint check in `Limitations`.

## Required Inputs

Collect or infer:

- local Python/CLI or Kubernetes manifest/recipe path
- desired mode: `round-robin`, `kv`, `least-loaded`, `device-aware-weighted`, `direct`, or `random`
- frontend URL/port or Kubernetes frontend service
- whether workers publish KV events; if not, use approximate KV mode
- model name for smoke requests, if `/v1/models` cannot discover it

## Instructions

Follow this ordered checklist.

### 1. Read-Only Baseline Check

Inspect the target manifest or local launch command read-only first, before
changing any setting.

For local bring-up with already registered workers, start the frontend with `python3 -m dynamo.frontend --router-mode round-robin --http-port 8000`.

For Kubernetes, inspect the selected recipe `deploy.yaml` (or provided DGD
manifest) and locate the frontend component env list. If the recipe is not
already deployed, direct the user to `dynamo-deploy-recipe` first.

### 2. Enable KV Routing (Ordered Checklist)

1. Set the router mode to `kv`:
   - Local CLI: `python3 -m dynamo.frontend --router-mode kv --http-port 8000`
   - Kubernetes frontend env patch:
     ```yaml
     envs:
       - name: DYN_ROUTER_MODE
         value: kv
     ```
2. Check whether backend workers publish KV cache events. If workers do not
   publish KV events, set approximate KV mode instead of leaving the router
   waiting for events:
   - Local CLI: add `--no-router-kv-events`
   - Kubernetes frontend env patch:
     ```yaml
     envs:
       - name: DYN_ROUTER_MODE
         value: kv
       - name: DYN_ROUTER_USE_KV_EVENTS
         value: "false"
     ```
3. If editing a local starter manifest file in the workspace, apply only the
   frontend env patch cleanly and show the exact diff. Never run mutating
   `kubectl apply` or `kubectl patch` commands against a live cluster without
   explicit user confirmation.

### 3. Smoke-Test `/v1/models` And One Chat Completion

After the frontend is reachable (locally or via `kubectl port-forward`), run
`python3 scripts/check_router_health.py --base-url "${BASE_URL:-http://127.0.0.1:8000}" --retries 3 --timeout 20`
(set `BASE_URL=http://127.0.0.1:8001` when using the Kubernetes port-forward below) to test `/v1/models` and one
`/v1/chat/completions` request. For a non-loopback `BASE_URL`, get explicit user confirmation, then add `--allow-remote` to the command. Whenever no live endpoint is reachable, verify the
helper CLI with `python3 scripts/check_router_health.py --help` before writing any
offline deliverable: the manifest patch, the comparison procedure, or the review of
captured smoke output (inspect the captured JSON report's `models` and `chat` check entries).

Record the exact script verdict:
- `pass`: `/v1/models` returned HTTP 200 with a model and `/v1/chat/completions` returned HTTP 200.
- `failed`: endpoint reachable, but `/v1/models` was empty or `/v1/chat/completions` failed (route to `dynamo-troubleshoot`).
- `blocked-no-live-endpoint`: no live frontend is reachable in this environment; report the blocker and provide the exact smoke-test command to run once the frontend is reachable.

### 4. Compare Modes Carefully

When comparing round-robin against KV routing:

- hold the same model, workers, prompt set, concurrency, and sampling settings constant
- include repeated-prefix prompts when demonstrating KV reuse
- run `scripts/check_router_health.py` under each mode
- label the result as a smoke comparison unless full benchmark samples were collected
- never claim throughput or latency improvements from a single chat completion

If the endpoint is unhealthy, returns 5xx errors, or workers are missing, stop
and hand off to `dynamo-troubleshoot`.

## Available Scripts

| Script | Purpose | Arguments |
| --- | --- | --- |
| `scripts/check_router_health.py` | Smoke-test `/v1/models` and one chat completion against a Dynamo frontend | `--base-url`, `--allow-remote`, `--model`, `--prompt`, `--max-tokens`, `--skip-chat`, `--retries`, `--retry-sleep`, `--timeout` |

Invoke via the agentskills.io `run_script()` protocol with
`run_script("scripts/check_router_health.py", args=["--base-url", "http://127.0.0.1:8000", "--retries", "3", "--timeout", "20"])`
(substitute the literal frontend URL; `run_script()` does not expand shell variables),
or inspect CLI flags offline with `python3 scripts/check_router_health.py --help`.

## Examples

End-to-end router-mode configuration paired with the read-only HTTP smoke
check. Pick one alternative; they use different local ports.

Alternative A - local frontend on port 8000:

```text
1. Launch KV-aware router mode:
   python3 -m dynamo.frontend --router-mode kv --http-port 8000
2. In a second terminal, verify /v1/models and /v1/chat/completions:
   python3 scripts/check_router_health.py --base-url http://127.0.0.1:8000 --retries 3 --timeout 20
```

Alternative B - Kubernetes frontend through `kubectl port-forward` on local port 8001:

```text
1. Set FRONTEND_SVC to <dgd-name>-frontend and NAMESPACE to the DGD namespace.
   Both are required; do not assume dynamo-frontend or default.
2. After the Frontend envs patch above is deployed, port-forward in a second terminal:
   kubectl port-forward "svc/${FRONTEND_SVC}" 8001:8000 -n "${NAMESPACE}"
3. Run the read-only smoke check against the forwarded port:
   python3 scripts/check_router_health.py --base-url http://127.0.0.1:8001 --retries 3 --timeout 20
```

Negative-case handoff (NIXL/RDMA transport check):

> Validating NIXL/RDMA disaggregated transport is outside `dynamo-router-starter`. Use `dynamo-interconnect-check` to inspect transport env vars, RDMA/NVLink capabilities, and NIXL reachability.

## Output Contract

Always return this structured report so completion state is explicit:

```markdown
- **Selected Mode:** `<round-robin | kv | kv-approximate | least-loaded | device-aware-weighted | direct | random>` and why
- **Config Or Env Patch:** exact CLI flags or Kubernetes frontend `envs` patch (or edited file path)
- **Endpoint Checked:** `<base-url or frontend service>`
- **Smoke-Test Verdict:** `<pass | failed | blocked-no-live-endpoint>` - include `/v1/models` and `/v1/chat/completions` results or the exact environment blocker
- **Goal Status:** `<complete | blocked-awaiting-live-frontend>`
- **Limitations:** approximate KV mode caveat, smoke-test-only caveat, or missing runtime tooling
- **Next Command:** exact command to run next
```

## Limitations

- Smoke testing is not benchmarking. Use `configure-aiperf-benchmark`, `run-aiperf-benchmark`, and
  `analyze-aiperf-results` for throughput or latency claims.
- KV-aware mode without worker KV-event publication degrades to approximate mode; this skill flags but does not fix the underlying worker config.
- Mode comparisons require matched workloads; cross-mode latency claims need separate benchmark runs.

## Troubleshooting

| Symptom | Likely cause | Next step |
| --- | --- | --- |
| `/v1/models` returns empty list | No worker registered with the frontend | Verify worker pods are Ready; confirm they connect to the same etcd/NATS |
| Smoke chat request times out or returns 5xx | Frontend up, workers not serving | Switch to `dynamo-troubleshoot`; inspect worker logs |
| KV mode hangs | Workers do not publish KV cache events | Set `DYN_ROUTER_USE_KV_EVENTS=false` (approximate mode) |
| Connection refused on port-forward | Port-forward dropped, wrong service name, or `BASE_URL` / `--base-url` still on the 8000 default when port-forwarding on 8001 | Re-run port-forward; verify the frontend service name matches the recipe; set `BASE_URL=http://127.0.0.1:8001` or pass `--base-url` explicitly |

## Benchmark

See `BENCHMARK.md` for the NVCARPS-EVAL performance report (auto-generated by the NVSkills CI pipeline). To refresh, re-run `/nvskills-ci` on an upstream PR touching this skill.

## References

- Read `references/router-modes.md` for the compact mode/env map.
- Use `scripts/check_router_health.py` for endpoint smoke tests.
