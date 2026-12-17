---
name: dynamo-troubleshoot
description: Diagnose failed or unhealthy Dynamo deployments using read-only evidence collection. Use when pods, model-cache jobs, PVCs, workers, frontend/router health, endpoints, or benchmark jobs fail; do not use for normal recipe bring-up (dynamo-deploy-recipe), feature or router-mode configuration such as KV routing setup (dynamo-router-starter), or proactive interconnect checks on healthy deployments (dynamo-interconnect-check).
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

Turn a Dynamo failure into a structured 7-field diagnosis covering failure class,
strongest signal, likely cause, smallest reversible fix, next command, what was
ruled out, and whether it is safe to continue. Start with strictly read-only
evidence through `scripts/collect_dynamo_debug_bundle.py` (or a user-supplied
debug bundle), never inspect secrets, and propose fixes one layer at a time
without mutating the cluster.

## When Not To Use

| Request | Correct Skill | Why |
| --- | --- | --- |
| Deploy a new serving recipe or perform normal bring-up | `dynamo-deploy-recipe` | Normal deployment comes before failure triage |
| Enable or change router modes (such as KV-aware routing) on a healthy frontend | `dynamo-router-starter` | Feature and router-mode configuration is not failure troubleshooting |
| Proactively verify NIXL, UCX, RDMA, or NVLink readiness on a healthy disaggregated deployment | `dynamo-interconnect-check` | Healthy-deployment fabric verification belongs to interconnect validation |

When a request matches any row above, do not invoke `dynamo-troubleshoot` or
run cluster probes. Name the correct sibling skill, explain why
`dynamo-troubleshoot` does not apply, and stop.

## Prerequisites

- Python 3.10+ on the operator machine (or an already-collected debug bundle file/directory).
- `kubectl` configured with read access to the target namespace when collecting live evidence.
- Permission to read pods, events, jobs, PVCs, and `DynamoGraphDeployment` resources (never Kubernetes secrets).
- Network reachability to the cluster API server when running live collection.

## Safety And Read-Only Guardrails

- Strictly read-only: NEVER execute mutating `kubectl` or `helm` commands (`apply`, `patch`, `delete`, `create`, `edit`, `scale`, `rollout restart`, `helm install`, `helm upgrade`, or `helm uninstall`). Propose remediation commands in the report for the user to review and run.
- Use `scripts/collect_dynamo_debug_bundle.py` as the only Kubernetes cluster collection path. Do not run ad-hoc secret-risky shell sweeps; read-only `GET /v1/models` status checks remain permitted when diagnosing running-pod API failures. Any `kubectl port-forward` needed for `GET /v1/models` must be a user-run check against `http://127.0.0.1:8000/v1/models`.
- Never inspect Kubernetes `Secret` objects, cluster credential files, mounted service-account token paths, process filesystem entries, or host shell environment dumps. Never print Hugging Face tokens or credentials.
- If the user supplies an already-collected debug bundle file or directory, diagnose directly from that bundle without probing a live cluster, and include the exact scoped `collect_dynamo_debug_bundle.py` command in **Next Command** for live follow-up verification.
- If no bundle is provided and `kubectl` or cluster access is unavailable in this environment, stop probing the host immediately, state the access blocker honestly, classify the failure from the user's symptoms using `references/failure-decision-tree.md`, give the exact `collect_dynamo_debug_bundle.py` command to run on the operator machine, and fill out every field of the Mandatory Output Contract below.

## Instructions

### 1. Collect Or Inspect A Read-Only Bundle

When a user supplies an already-collected debug bundle file or directory, read
and diagnose directly from that bundle and include the scoped
`scripts/collect_dynamo_debug_bundle.py` command below for live follow-up
verification.

For live cluster triage, use `scripts/collect_dynamo_debug_bundle.py` as the
sole Kubernetes collection path:

```text
python3 scripts/collect_dynamo_debug_bundle.py --namespace "${NAMESPACE}" --deployment-name "${DEPLOYMENT_NAME}"
```

Pass `--deployment-name` to add `describe_dgd.txt` (omit it when no single
`DynamoGraphDeployment` is targeted), and pass `--selector` to narrow pod
descriptions and container log collection to matching pods. Leave `--outdir`
unset so the collector writes into its default private temporary directory. Do
not collect Kubernetes secrets. Do not print Hugging Face tokens.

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

1. namespace, storage class, node readiness, and pod/job events for auth or missing-secret signals (never inspect Kubernetes `Secret` objects)
2. PVC and model-download job
3. `DynamoGraphDeployment` status, conditions, events, and operator health
4. pod status, `describe pod`, and container logs (including `--previous` for `CrashLoopBackOff`)
5. frontend service wiring and user-run port-forward to `http://127.0.0.1:8000/v1/models`
6. read-only `GET /v1/models` status against `http://127.0.0.1:8000/v1/models` and frontend/worker logs
7. benchmark job only after endpoint health checks pass

### 4. Propose One Reversible Fix At A Time (Never Execute Mutations)

Recommend (do not execute) the smallest reversible change for the diagnosed
layer:

- create missing namespace or HF secret (user-run, never embed token values in manifests)
- patch `storageClassName` on the model-cache PVC manifest (or `spec.pvcs[].storageClass` on a `DynamoGraphDeployment`)
- patch image tag or image pull secret
- reduce GPU request only if the recipe remains valid
- update misconfigured NATS/etcd service endpoints on the frontend manifest
- switch KV router to approximate mode (`DYN_ROUTER_USE_KV_EVENTS=false`) only if workers do not publish KV events
- restart failed jobs only after fixing the underlying config

After the user applies one fix, advise rerunning the read-only bundle or
readiness check before moving deeper.

## Available Scripts

| Script | Purpose | Arguments |
| --- | --- | --- |
| `scripts/collect_dynamo_debug_bundle.py` | Collect a read-only, secret-redacted debug bundle (pods, events, jobs, PVCs, DGD status, pod logs) | `--namespace`, `--deployment-name`, `--selector`, `--outdir`, `--tail`, `--timeout` |

Invoke via the agentskills.io `run_script()` protocol with parameterized arguments, for example `run_script("scripts/collect_dynamo_debug_bundle.py", args=["--namespace", "${NAMESPACE}", "--deployment-name", "${DEPLOYMENT_NAME}"])`.

## Examples

- **Namespace-wide triage:** pass `--namespace "${NAMESPACE}"` to `scripts/collect_dynamo_debug_bundle.py` to collect cluster context, storage classes, PVCs, jobs, pods, services, events, and `DynamoGraphDeployment` status for that namespace.
- **Deployment-scoped triage:** pass `--namespace "${NAMESPACE}" --deployment-name "${DEPLOYMENT_NAME}"` to include `describe dynamographdeployment` output alongside pod descriptions and current plus `--previous` container logs (leaving `--outdir` unset uses the collector's private temporary directory).
- **Offline bundle triage:** inspect the user-supplied bundle file or directory, fill all 7 Output Contract fields with concrete evidence from the bundle, and give the scoped `scripts/collect_dynamo_debug_bundle.py` command for post-fix verification.

Negative-case handoff examples (when `dynamo-troubleshoot` does not apply):

- **KV routing enablement request:** "`dynamo-troubleshoot` is for diagnosing active failures, not configuring router features. Use `dynamo-router-starter` to enable KV-aware routing (`DYN_ROUTER_MODE=kv`) and smoke-test the endpoint."
- **Normal recipe deployment request:** "`dynamo-troubleshoot` diagnoses failed deployments, not normal bring-up. Use `dynamo-deploy-recipe` to deploy the selected recipe."
- **Proactive NIXL readiness check on a healthy deployment:** "`dynamo-troubleshoot` handles broken or unhealthy deployments. Because your deployment is running and healthy, use `dynamo-interconnect-check` to validate RDMA/NVLink and NIXL transport readiness."

## Output Contract

Always return this mandatory 7-field template (whether diagnosing a live bundle,
an offline bundle file, or a cluster-access blocker; note any missing live
bundle clearly in **Strongest Signal** and provide the exact scoped bundle
command in **Next Command**):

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
- Bundle size grows with deployment size; `--deployment-name` adds `describe_dgd.txt` while `--selector` narrows pod and container log collection on very large namespaces.
- Does not validate disaggregated transport on healthy deployments - use `dynamo-interconnect-check` for that.

## Troubleshooting

| Symptom | Likely cause | Next step |
| --- | --- | --- |
| `kubectl` returns Forbidden on events/pods | Service account lacks read RBAC | Ask operator for read-only role binding on the namespace |
| Bundle missing `DynamoGraphDeployment` status | Operator CRD not installed or deployment in a different namespace | Check `dgd.txt` `RETURN_CODE`/`STDERR` and give a user-run command to verify the `dynamo-platform` operator and CRDs |
| Model-download job in `Pending` | PVC unbound or missing HF secret | Check `storageclass` and PVC events first, then check pod events and job logs for auth errors |
| Worker or frontend pods `CrashLoopBackOff` | Service wiring mismatch, image/runtime mismatch, or backend startup failure | Inspect `--previous` container logs, services, and pod events in the bundle (NATS/etcd may live in another namespace such as `dynamo-system`) |

## References

- Read `references/failure-decision-tree.md` for bucket-specific checks.
- Use `scripts/collect_dynamo_debug_bundle.py` as the sole read-only bundle collection path.
