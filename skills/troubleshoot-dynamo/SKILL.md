---
name: troubleshoot-dynamo
description: Diagnose failed or unhealthy Dynamo deployments using read-only evidence collection. Use when pods, model-cache jobs, PVCs, workers, frontend/router health, endpoints, or benchmark jobs fail; do not use for normal recipe bring-up (deploy-dynamo-recipe), feature or router-mode configuration such as KV routing setup (dynamo-router-starter), or proactive interconnect checks on healthy deployments (dynamo-interconnect-check).
license: Apache-2.0
metadata:
  author: Dan Gil <dagil@nvidia.com>
  tags:
    - dynamo
    - kubernetes
    - troubleshooting
    - day-2
---

# Troubleshoot Dynamo

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

## Purpose

Turn a Dynamo failure into a clear failure class, strongest signal, likely cause,
smallest reversible fix, and next command. Start with strictly read-only
evidence through `scripts/collect_dynamo_debug_bundle.py`, never inspect secrets,
and propose fixes one layer at a time without mutating the cluster.

## When Not To Use

| Request | Correct Skill | Why |
| --- | --- | --- |
| Deploy a new serving recipe or perform normal bring-up | `deploy-dynamo-recipe` | Normal deployment comes before failure triage |
| Enable or change router modes (such as KV-aware routing) on a healthy frontend | `dynamo-router-starter` | Feature and router-mode configuration is not failure troubleshooting |
| Proactively verify NIXL, UCX, RDMA, or NVLink readiness on a healthy disaggregated deployment | `dynamo-interconnect-check` | Healthy-deployment fabric verification belongs to interconnect validation |

When a request matches any row above, do not invoke `troubleshoot-dynamo` or
run cluster probes. Name the correct sibling skill, explain why
`troubleshoot-dynamo` does not apply, and stop.

## Prerequisites

- Python 3.10+ on the operator machine.
- `kubectl` configured with read access to the target namespace.
- Permission to read pods, events, jobs, PVCs, and `DynamoGraphDeployment` resources (never Kubernetes secrets).
- Network reachability to the cluster API server.

## Safety And Read-Only Guardrails

- Strictly read-only: NEVER execute mutating `kubectl` or `helm` commands (`apply`, `patch`, `delete`, `create`, `edit`, `scale`, `rollout restart`, `helm install`, `helm upgrade`, or `helm uninstall`). Propose remediation commands in the report for the user to review and run.
- Use `scripts/collect_dynamo_debug_bundle.py` as the only Kubernetes cluster collection path. Do not run ad-hoc secret-risky shell sweeps; bounded read-only endpoint checks (`/v1/models` and one bounded test request in steps 5 through 7) remain permitted when diagnosing running-pod API failures.
- Never inspect Kubernetes `Secret` objects, cluster credential files, mounted service-account token paths, `/proc`, or run `env` or `printenv`. Never print Hugging Face tokens or credentials.
- If `kubectl` or cluster access is unavailable in this environment, stop probing the host immediately, state the access blocker honestly, classify the failure from the user's symptoms using `references/failure-decision-tree.md`, give the exact `collect_dynamo_debug_bundle.py` command to run on the operator machine, and fill out every field of the Mandatory Output Template below.

## Instructions

### 1. Collect A Read-Only Bundle

Use `scripts/collect_dynamo_debug_bundle.py` as the Kubernetes cluster collection path:

```bash
python3 scripts/collect_dynamo_debug_bundle.py \
  --namespace "${NAMESPACE}"
```

If the user names a deployment, scope the bundle to it:

```bash
python3 scripts/collect_dynamo_debug_bundle.py \
  --namespace "${NAMESPACE}" \
  --deployment-name <deployment-name>
```

Do not collect Kubernetes secrets. Do not print Hugging Face tokens.

### 2. Classify The Failure

Use `references/failure-decision-tree.md` and classify into one primary bucket:

- cluster/platform
- namespace/secret
- model cache/PVC/download
- image pull/runtime image
- GPU scheduling/resources
- operator/DynamoGraphDeployment reconciliation
- frontend/router
- worker/backend
- endpoint/API
- benchmark/perf job

### 3. Debug Top Down

Work through layers in this strict order so lower-layer failures are caught
before chasing higher-layer symptoms:

1. namespace, storage class, GPU nodes, and HF secret existence (check existence only, never read secret data)
2. PVC and model-download job
3. `DynamoGraphDeployment` status and events
4. pod status, `describe pod`, and container logs (including `--previous` for CrashLoopBackOff)
5. frontend service and port-forward
6. `/v1/models`
7. `/v1/chat/completions`
8. benchmark job only after endpoint smoke test passes

### 4. Propose One Reversible Fix At A Time (Never Execute Mutations)

Recommend (do not execute) the smallest reversible change for the diagnosed
layer:

- create missing namespace or HF secret (user-run, never embed token values in manifests)
- patch `storageClassName` on the model-cache PVC manifest
- patch image tag or image pull secret
- reduce GPU request only if the recipe remains valid
- switch KV router to approximate mode (`DYN_ROUTER_USE_KV_EVENTS=false`) only if workers do not publish KV events
- restart failed jobs only after fixing the underlying config

After the user applies one fix, advise rerunning the read-only bundle or
readiness check before moving deeper.

## Available Scripts

| Script | Purpose | Arguments |
| --- | --- | --- |
| `scripts/collect_dynamo_debug_bundle.py` | Collect a read-only, secret-redacted debug bundle (pods, events, jobs, PVCs, DGD status, pod logs) | `--namespace`, `--deployment-name`, `--selector`, `--outdir`, `--tail`, `--timeout` |

Invoke via the agentskills.io `run_script()` protocol:

```python
run_script("scripts/collect_dynamo_debug_bundle.py", args=["--namespace", "dynamo-demo"])
```

## Examples

Collect everything in a namespace for triage:

```bash
python3 scripts/collect_dynamo_debug_bundle.py --namespace dynamo-demo
```

Scope to a single failing deployment:

```bash
python3 scripts/collect_dynamo_debug_bundle.py \
  --namespace dynamo-demo \
  --deployment-name qwen-vllm-disagg \
  --outdir ./dynamo-debug-out
```

Negative-case handoff examples (when `troubleshoot-dynamo` does not apply):

- **KV routing enablement request:** "`troubleshoot-dynamo` is for diagnosing active failures, not configuring router features. Use `dynamo-router-starter` to enable KV-aware routing (`DYN_ROUTER_MODE=kv`) and smoke-test the endpoint."
- **Normal recipe deployment request:** "`troubleshoot-dynamo` diagnoses failed deployments, not normal bring-up. Use `deploy-dynamo-recipe` to deploy the selected recipe."
- **Proactive NIXL readiness check on a healthy deployment:** "`troubleshoot-dynamo` handles broken or unhealthy deployments. Because your deployment is running and healthy, use `dynamo-interconnect-check` to validate RDMA/NVLink and NIXL transport readiness."

## Output Contract

Always return this mandatory template (even when cluster access is blocked in
the current environment; note the missing live bundle clearly in Strongest
Signal and provide the exact bundle command in Next Command):

```markdown
- **Failure Class:** `<one bucket from references/failure-decision-tree.md>`
- **Strongest Signal:** `<observed event/log/status from the bundle, or user-reported symptom + note that live cluster access was unavailable>`
- **Likely Cause:** `<most probable root cause; never fabricate live pod logs if uncollected>`
- **Smallest Reversible Fix:** `<single proposed reversible change - do not execute mutating commands>`
- **Next Command:** `<exact read-only collect_dynamo_debug_bundle.py or verification command>`
- **What Was Ruled Out:** `<layers ruled out, or "none yet - awaiting read-only bundle">`
- **Safe To Continue?:** `<yes | no - explain what must pass before deployment or benchmarking>`
```

## Limitations

- Read-only. Never mutates the cluster; remediation commands are proposed for user review, not executed.
- Never collects Kubernetes secrets or prints Hugging Face tokens; auth failures may need user-side verification of secret existence and key names.
- Bundle size grows with deployment size; on very large namespaces, scope with `--deployment-name`.
- Does not validate disaggregated transport on healthy deployments - use `dynamo-interconnect-check` for that.

## Troubleshooting

| Symptom | Likely cause | Next step |
| --- | --- | --- |
| `kubectl` returns Forbidden on events/pods | Service account lacks read RBAC | Ask operator for read-only role binding on the namespace |
| Bundle missing `DynamoGraphDeployment` status | Operator not installed or different namespace | Verify `dynamo-platform` operator is installed and watching the namespace |
| Model-download job in `Pending` | PVC unbound or HF secret missing | Check `storageclass` and PVC events first, then verify HF secret existence |
| Worker pods `CrashLoopBackOff` | Image/runtime mismatch or GPU not available | Inspect container logs (`--previous`) in the bundle; check `nvidia.com/gpu` allocatable on nodes |

## References

- Read `references/failure-decision-tree.md` for bucket-specific checks.
- Use `scripts/collect_dynamo_debug_bundle.py` as the sole read-only bundle collection path.
