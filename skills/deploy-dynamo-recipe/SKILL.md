---
name: deploy-dynamo-recipe
description: Deploy one DynamoGraphDeployment (DGD) manifest on Kubernetes and prove it with a gated OpenAI-compatible smoke test. Supports standalone deployment from a DGD YAML or recipe path as well as optimization-loop handoffs from user-interviewer or hypothesis-challenger; do not use to search or select recipes (find-serving-recipe), configure router modes (dynamo-router-starter), validate NIXL/RDMA transport (dynamo-interconnect-check), or diagnose already-failed clusters (troubleshoot-dynamo).
license: Apache-2.0
metadata:
  author: NVIDIA Dynamo Team <dynamo@nvidia.com>
  tags:
    - dynamo
    - kubernetes
    - recipes
    - deployment
---

# Deploy Dynamo Recipe

<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## Purpose

Deploy exactly one assigned Dynamo Kubernetes `DynamoGraphDeployment` (DGD) and prove it with a gated OpenAI-compatible
smoke test. This skill does not search the recipe catalog, choose or substitute a DGD, tune knobs, benchmark
performance, or create new recipes.

## Execution Modes

- **Standalone Mode (direct user invocation):** The user supplies a DGD YAML or recipe directory, Kubernetes context
  (`KUBE_CONTEXT`), and target namespace (`NAMESPACE`) with no experiment root. Compute the source DGD SHA256, create
  `./deploy-runs/<dgd-name>-<UTC-timestamp>/` as `DEPLOY_ROOT`, run steps 1 through 7 (skipping step 3 and the checks
  marked **optimization-loop mode only**), and write `smoke_test_artifact.json` and `deployment_ledger.json`. Ask
  before mutating a live cluster if the user only asked for a plan or dry-run.
- **Optimization-Loop Mode (loop handoff):**
  - First optimization iteration (`0`): `user-interviewer` provides the canonical user-provided DGD path and SHA256.
  - Subsequent optimization iterations (`> 0`): `hypothesis-challenger` provides the candidate `deploy.yaml` or DGD.
  - `<EXP_ROOT>/user_workload.yaml` supplies the Kubernetes context, namespace, optional storage class, pinned knobs,
    GPU ceiling, and baseline DGD path-and-hash record. `DEPLOY_ROOT` is `<EXP_ROOT>/artifacts/deploy-iter-<NNN>/`.

## When Not To Use

| Request | Correct Skill | Why |
| --- | --- | --- |
| Search catalogs or choose the best serving recipe for a model and GPU budget | `find-serving-recipe` | Recipe discovery happens before deployment |
| Change or compare router modes (`round-robin`, `kv`, `least-loaded`) on a running frontend | `dynamo-router-starter` | Router tuning runs on an existing deployment |
| Confirm NIXL/UCX/RDMA/NVLink transport health after a disaggregated deploy | `dynamo-interconnect-check` | Fabric validation runs after pods are up |
| Diagnose an already-broken deployment, CrashLoopBackOff, or stuck PVC | `troubleshoot-dynamo` | Failure bundle triage comes before redeploy |

When a request matches any row above, do not invoke `deploy-dynamo-recipe`. Name the correct sibling skill, explain why
`deploy-dynamo-recipe` does not apply, and stop.

## Inputs

Standalone mode required:

- DGD YAML path or recipe directory (`recipes/<model>/<framework>/<mode>`)
- target `kubectl` context (`KUBE_CONTEXT`) and namespace (`NAMESPACE`)

When the standalone input is a recipe directory such as `recipes/qwen3-32b-fp8/vllm/disagg`, the DGD is that
directory's `deploy.yaml`, and the recipe's documented prerequisite manifests (for example the sibling
`recipes/qwen3-32b-fp8/model-cache/` cache and download manifests named in the recipe README) are part of the
deployment. If the directory or its README offers more than one DGD or prerequisite variant and the choice is
ambiguous, ask the user for the explicit file instead of guessing.

Optimization-loop mode required:

- assigned DGD manifest path and SHA256
- handoff provenance: `user-interviewer` for iteration 0 or `hypothesis-challenger` for iteration > 0
- exact `<EXP_ROOT>/user_workload.yaml` path and SHA256
- target namespace and `kubectl` context from `user_workload.yaml`
- experiment root created by `user-interviewer`
- zero-based optimization iteration
- previous deployment root for iteration > 0

Optional:

- storage class, only when model-cache PVCs need one
- smoke prompt; default to `Simply output the phrase: NVIDIA Dynamo`

Secrets and safety guardrails:

- Never ask the user to paste token values into the agent conversation.
- Never inspect cluster credential files, mounted service-account token paths, `/proc`, or run `env` or `printenv`.
- Treat Kubernetes secrets referenced by the selected manifests as pre-existing cluster prerequisites.
- Check referenced secrets only by name. If one is missing, record a blocker; do not ask for its value or create it.
- Current recipes commonly expect `hf-token-secret` with key `HF_TOKEN` for gated Hugging Face model access.
- If `kubectl` or cluster access is unavailable in the current environment, stop probing the host immediately, state
  the environment blocker honestly, compute the local manifest SHA256 and preflight inventory from the provided YAML,
  and output the exact preflight, dry-run, apply, and gated smoke-test commands without fabricating live cluster state.

## Instructions

In optimization-loop mode, recompute the supplied `user_workload.yaml` SHA256 before using its Kubernetes and workload
context, recompute the assigned DGD SHA256 and require it to match the handoff before creating run-scoped copies, and
at iteration 0 require the assigned path and SHA256 to equal `deployment.dgd_path` and `deployment.dgd_sha256` in
`user_workload.yaml`. In standalone mode, compute and record the source DGD SHA256 directly.

### 1. Create The Deployment Directory

Create exactly one directory for the deployment:

```text
# Standalone mode:
./deploy-runs/<dgd-name>-<UTC-timestamp>/

# Optimization-loop mode:
<EXP_ROOT>/artifacts/deploy-iter-<NNN>/
```

Create `applied_manifests/` beneath it. Copy the assigned DGD and every explicitly handed-off support manifest used by
the deployment into that directory with stable names such as `deploy.yaml`, `model-cache.yaml`,
`model-download.yaml`, and `model-validate.yaml` — normalizing the filename at copy time. A recipe may ship
variant-specific manifests (`recipes/deepseek-v4/*` ship `model-download-fp8.yaml` and `model-download-nvfp4.yaml`):
select the one matching the assigned DGD's precision and copy it as `model-download.yaml`. Few recipes ship a
validation job at all. Copy what the handoff actually contains. Never modify the handed-off source files.

In standalone recipe-directory mode, follow the recipe's documented prerequisites: stage copies of the prerequisite
manifests it names (such as sibling `model-cache/model-cache.yaml` and `model-cache/model-download.yaml`) into
`applied_manifests/` under the stable names above before step 2 evaluates missing PVCs, so a PVC the recipe itself
creates is not reported as a missing prerequisite. Optimization-loop handoffs are unchanged: copy only what the
handoff contains.

Update these run-scoped copies in place when a compatibility fix is required, then reapply them. Record every change
and reason in `deployment_ledger.json`; do not retain numbered intermediate copies. After a successful smoke test,
`applied_manifests/` must contain exactly one final file per manifest type used, and those files must be the exact set
that produced the successful deployment. If the deployment is blocked, retain only the latest attempted copies and mark
the ledger blocked. Create `logs/` only when a targeted failure log must be retained.

### 2. Validate The Assigned DGD

The cluster preflight, server dry-run, and ledger recording in this step apply in both modes. Checks against the
workload contract (`resources.pinned`, `resources.gpu_ceiling`) are **optimization-loop mode only**; standalone mode
has no contract.

Run read-only checks first:

```bash
set -euo pipefail
kubectl --context "${KUBE_CONTEXT}" get namespace "${NAMESPACE}"
# CRD presence gate: a Forbidden here is tolerated because the server dry-run below
# re-checks it authoritatively; a confirmed absence stops before any mutation.
crds="$(kubectl --context "${KUBE_CONTEXT}" get crd 2>&1 || true)"
case "${crds}" in
  *Forbidden*) echo "WARN: cluster-scope CRD list forbidden for this identity; deferring to server dry-run" ;;
  *dynamographdeployment*) : ;;
  *) echo "Dynamo CRDs missing"; exit 1 ;;
esac
# Advisory reads: storage classes and node inventory inform sizing but a namespace-scoped
# identity may lack cluster-scope list rights. Record a Forbidden as a run limitation; do not fail.
kubectl --context "${KUBE_CONTEXT}" get storageclass || echo "WARN: storageclass list forbidden; record as limitation"
kubectl --context "${KUBE_CONTEXT}" get nodes -o wide || echo "WARN: node list forbidden; record as limitation"
```

Every kubectl call in this skill pins `--context "${KUBE_CONTEXT}"` (the contract's `kube_context`); never rely on
the ambient current-context.

Validate the selected path without mutating the cluster:

```bash
kubectl --context "${KUBE_CONTEXT}" apply --dry-run=server -n "${NAMESPACE}" \
  -f <assigned-dgd-yaml>
```

Review the assigned DGD and any support manifests explicitly included in the handoff. Check:

- DGD name and frontend service name
- model-cache PVCs and storage class needs
- model download or validation jobs
- secrets referenced by `secretKeyRef`, `envFromSecret`, or `imagePullSecrets`
- GPU requests, node selectors, tolerations, and GPU SKU expectations

Stop before mutation if required namespace, CRDs, PVC prerequisites, secret names, storage class, images, or GPU
capacity are missing. **Optimization-loop mode only:** also verify before mutation that the assigned manifest changes
no knob listed in the contract's `resources.pinned` and that total concurrent GPU holdings stay within
`resources.gpu_ceiling`.

When checking GPU capacity, count every pod that is bound to a node (`spec.nodeName` set) and not in a terminal phase
(`Succeeded`/`Failed`) as holding its full GPU request. Do not filter on `phase == Running`: pods in
`ImagePullBackOff`, `ContainerCreating`, or init hold their reservations. Exclude nodes whose taints the
assigned manifest does not already tolerate, and never add new tolerations for other tenants' reservation taints.
Evaluate fit by expanding the DGD into its full multiset of pod demands (every component, every replica) and placing
them against per-node free blocks while decrementing remaining capacity — two pods cannot count the same free GPUs.
Honor each pod's node selectors, required affinity/anti-affinity, and tolerations during placement. If the DGD cannot
be faithfully expanded into pod demands, report capacity as unknown, not sufficient. **Optimization-loop mode only:**
when `resources.gpu_ceiling` is set in the workload contract, also verify the run's total concurrent GPU holdings stay within it.

If a manifest must change only to work with the target cluster, such as resolving a storage class placeholder or adding
a required node-taint toleration, update only the copy under `applied_manifests/`. Preserve the handed-off source
and record the exact change and reason in `deployment_ledger.json`. Do not change performance knobs.

### 3. Retire The Previous Iteration

For iteration > 0, read the previous deployment ledger and delete only its DGD by exact name, namespace, and context.
Wait for the DGD and its operator-owned workloads to terminate before applying the new candidate. Record the deletion
in the new deployment ledger, and write `torn_down_at` into the RETIRED iteration's `deployment_ledger.json` (the
sole permitted modification of a previous iteration directory).

```bash
set -euo pipefail
kubectl --context "${PREVIOUS_KUBE_CONTEXT}" delete dynamographdeployment "${PREVIOUS_DGD}" \
  -n "${PREVIOUS_NAMESPACE}" --wait=true --timeout=10m
kubectl --context "${PREVIOUS_KUBE_CONTEXT}" wait --for=delete pod \
  -l nvidia.com/dynamo-graph-deployment-name="${PREVIOUS_DGD}" \
  -n "${PREVIOUS_NAMESPACE}" --timeout=10m
```

Do not delete or modify the previous deployment directory or its successful YAML, except for writing `torn_down_at` into its `deployment_ledger.json` at teardown time. Create new run-scoped copies in the
new iteration directory. Preserve shared PVCs, model-cache jobs, namespaces, and secrets.

### 4. Apply Support Manifests

Follow user-provided deployment instructions when they give a specific sequence. Otherwise:

**Optimization-loop mode only:** if the effective cluster context differs from what `<EXP_ROOT>/manifest.yaml`
records, update the manifest's cluster-context entry before mutating anything. Standalone mode has no `EXP_ROOT`;
record the effective context in `deployment_ledger.json` instead.

Read each support manifest's `kind` and `metadata.name`; never infer a Kubernetes resource name from its filename. Set
`DOWNLOAD_JOB` and `VALIDATE_JOB` from the corresponding Job manifests. The run-scoped copies are already normalized to
the stable filenames above, so the applies below reference those names directly; skip a block when the recipe ships no
such manifest.

```bash
set -euo pipefail
kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/model-cache.yaml" -n "${NAMESPACE}"
kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/model-download.yaml" -n "${NAMESPACE}"
job_state=""
for _ in $(seq 1 200); do  # 200 x 30s = 100 min bound
  # NOTE: match by substring - a successful Job on Kubernetes 1.31+ carries BOTH
  # SuccessCriteriaMet and Complete conditions, so the jsonpath returns them space-separated.
  job_state="$(kubectl --context "${KUBE_CONTEXT}" get "job/${DOWNLOAD_JOB}" -n "${NAMESPACE}" \
    -o jsonpath='{.status.conditions[?(@.status=="True")].type}')"
  case "${job_state}" in *Failed*) echo "download job failed"; exit 1;; *Complete*) break;; esac
  sleep 30
done
case "${job_state}" in *Complete*) : ;; *) echo "download job timed out"; exit 1;; esac
```

If a validation job exists, run it after download and before the DGD:

```bash
set -euo pipefail
kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/model-validate.yaml" -n "${NAMESPACE}"
job_state=""
for _ in $(seq 1 120); do  # 120 x 30s = 60 min bound
  job_state="$(kubectl --context "${KUBE_CONTEXT}" get "job/${VALIDATE_JOB}" -n "${NAMESPACE}" \
    -o jsonpath='{.status.conditions[?(@.status=="True")].type}')"
  case "${job_state}" in *Failed*) echo "validate job failed"; exit 1;; *Complete*) break;; esac
  sleep 30
done
case "${job_state}" in *Complete*) : ;; *) echo "validate job timed out"; exit 1;; esac
```

### 5. Apply The Assigned DGD

Apply only the run-scoped copy of the assigned manifest:

```bash
set -euo pipefail
kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/deploy.yaml" -n "${NAMESPACE}"
kubectl --context "${KUBE_CONTEXT}" get dynamographdeployment -n "${NAMESPACE}"
kubectl --context "${KUBE_CONTEXT}" get pods -n "${NAMESPACE}" -o wide
kubectl --context "${KUBE_CONTEXT}" get svc -n "${NAMESPACE}"
```

Do not apply sibling variants. Do not change engine arguments, GPU counts, replica topology, routing, or other
performance settings unless the parent supplied them as part of the assigned candidate. Kubernetes-only compatibility
patches are allowed when required and recorded.

### 6. Wait For Readiness

Healthy signals:

- model-cache PVC is `Bound`
- required model download/validation jobs are `Complete`
- DGD exists without unresolved reconciliation errors
- every component and replica declared by the selected DGD is `Running` and ready
- frontend service exists

**Pending-pod triage (mandatory before any waiting):** a pod `Pending` beyond one readiness-poll interval
requires reading its scheduler events (`kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" describe pod <pod>`), not the cluster's free-GPU count, and triaging
by category — each category has a different correct action:

- **Untolerated taint / node-affinity or selector mismatch**: the manifest can NEVER schedule as written. This
  is a FAILED DEPLOY, not a wait state: append it to the ledger's `failed_attempts` BEFORE redeploying (that is
  how it counts against the failed-deploy budget), fix the manifest (restore
  the recipe's scheduling MECHANISMS with values retargeted to the contract's hardware; a baseline expresses
  requirements like GPU type and count, never observed cluster state such as a specific node name), and redeploy.
- **Insufficient GPU/CPU/memory on otherwise-eligible nodes**: genuine capacity contention. Waiting is
  legitimate; record the evidence line and an explicit next-check interval in the ledger. Note: `allocated_at`
  starts only when a GPU pod schedules, so contention waits cost wall clock but not GPU-hours.
- **PVC unbound / quota / admission errors**: fix the dependency; neither waiting nor a manifest rewrite helps.

Never report taint- or affinity-blocking as "capacity contention"; the events distinguish them explicitly.

On failure, inspect the DGD status, events, and logs for the affected component before making a minimal run-scoped
compatibility patch. Record the readiness state, diagnosis, relevant error excerpt, and patch in `deployment_ledger.json`.
Do not generate broad Kubernetes snapshots, endpoint-response copies, successful pod logs, or other evidence files.
Persist additional logs under `logs/` only when failure output is needed beyond the ledger excerpt. If no
diagnosis-backed patch remains, stop or hand off to troubleshooting; do not loop blindly.

### 7. Smoke Test

Identify the OpenAI endpoint first: standard recipes expose a frontend Service; gateway-integrated (gaie)
variants have NO frontend Service — the frontend runs as a sidecar in each worker pod, so port-forward a worker
pod's port 8000 instead. Direct-routing sidecars additionally require the worker instance id the gateway
would inject: pass `-H "x-dynamo-worker-instance-id: <decimal instance id>"` on completion requests (the id
appears in the sidecar's registration logs; convert from hex). A 400 naming "Direct routing mode" means this
header is missing, not that the deployment is broken.

Run the port-forward and the smoke test in ONE shell session (the trap, `PF_PID`, and the captured bodies do not
survive across separate command invocations). Capture HTTP status and response body separately; do not treat JSON
parsing alone as success:

```bash
set -euo pipefail
SERVED_MODEL="<served-model-name>"
SMOKE_DIR="${DEPLOY_ROOT}/smoke"
mkdir -p "${SMOKE_DIR}"

kubectl --context "${KUBE_CONTEXT}" port-forward svc/<frontend-service> 8000:8000 -n "${NAMESPACE}" &
PF_PID=$!
trap 'kill "${PF_PID}" 2>/dev/null' EXIT

ready=0
for _ in $(seq 1 30); do
  code="$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/v1/models || true)"
  [ "${code}" -ge 100 ] && { ready=1; break; }  # any HTTP response = port forwards; smoke gates judge health
  sleep 2
done
[ "${ready}" = "1" ] || { echo "port-forward never became reachable"; exit 1; }

# Worker registration lags pod readiness (the frontend lists a model only after the
# worker's generate endpoint registers with discovery); wait bounded, don't fail on the first poll.
listed=0
for _ in $(seq 1 30); do  # 5 min bound
  models_code="$(curl -sS -o "${SMOKE_DIR}/models_body.json" -w '%{http_code}' http://127.0.0.1:8000/v1/models || true)"
  if [ "${models_code}" -ge 200 ] && [ "${models_code}" -lt 300 ] && \
     jq -e --arg model "${SERVED_MODEL}" 'any(.data[]?; .id == $model)' "${SMOKE_DIR}/models_body.json" >/dev/null; then
    listed=1; break
  fi
  sleep 10
done
[ "${listed}" = "1" ] || { echo "served model never listed (last code ${models_code})"; exit 1; }

api_request="$(jq -nc --arg model "${SERVED_MODEL}" '{
  model: $model,
  messages: [{role: "user", content: "Simply output the phrase: NVIDIA Dynamo"}],
  max_tokens: 100,
  temperature: 0
}')"
api_code="$(curl -sS -o "${SMOKE_DIR}/api_body.json" -w '%{http_code}' http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "${api_request}")"
[ "${api_code}" -ge 200 ] && [ "${api_code}" -lt 300 ] || { echo "chat endpoint ${api_code}"; exit 1; }
jq -e '.object == "chat.completion" and (.choices | type == "array" and length > 0) and (.error | not)' \
  "${SMOKE_DIR}/api_body.json" >/dev/null || { echo "chat response failed structural check"; exit 1; }

echo "smoke_success=1 models_code=${models_code} api_code=${api_code}"
```

The script exits non-zero on ANY failed gate, so `success: 1` in `smoke_test_artifact.json` may be written only
when it printed `smoke_success=1`. The response bodies live under `${DEPLOY_ROOT}/smoke/`, never a shared /tmp
path, so a stale body from a previous run can never satisfy the checks.

Set `success` to `1` only when both captured HTTP codes are 2xx AND both structural checks pass; record both codes in `smoke_test_artifact.json`.

After a successful smoke test, record durable config-engagement evidence in `deployment_ledger.json` per
`references/config-engagement.md`: the Kubernetes pod-spec fields or startup-log lines proving
the candidate's changed knob is live (applied YAML plus a passing smoke request are not sufficient by themselves). Preserve the full chat
response before validation and write it unchanged to `api_response`; on failure, preserve the full API error body.

## Examples

Standalone preflight, dry-run, and deploy of the `recipes/qwen3-32b-fp8/vllm/disagg` recipe (vLLM backend,
disaggregated topology: 2x TP2 prefill + 1x TP4 decode on 8 GPUs) in namespace `dynamo-demo`. The recipe README
names the sibling `model-cache/` manifests as prerequisites, so stage them too and resolve the
`storageClassName` placeholder in the run-scoped copy:

```bash
export KUBE_CONTEXT="prod-gpu"
export NAMESPACE="dynamo-demo"
export DEPLOY_ROOT="./deploy-runs/qwen3-32b-fp8-vllm-disagg-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "${DEPLOY_ROOT}/applied_manifests"
cp recipes/qwen3-32b-fp8/vllm/disagg/deploy.yaml "${DEPLOY_ROOT}/applied_manifests/deploy.yaml"
cp recipes/qwen3-32b-fp8/model-cache/model-cache.yaml "${DEPLOY_ROOT}/applied_manifests/model-cache.yaml"
cp recipes/qwen3-32b-fp8/model-cache/model-download.yaml "${DEPLOY_ROOT}/applied_manifests/model-download.yaml"
for f in model-cache model-download deploy; do
  kubectl --context "${KUBE_CONTEXT}" apply --dry-run=server -n "${NAMESPACE}" \
    -f "${DEPLOY_ROOT}/applied_manifests/${f}.yaml"
done
# Run step 4 (model-cache.yaml, then the model-download Job to Complete) before applying the DGD.
kubectl --context "${KUBE_CONTEXT}" apply -n "${NAMESPACE}" \
  -f "${DEPLOY_ROOT}/applied_manifests/deploy.yaml"
```

Negative-case handoff (recipe search):

> Choosing a serving recipe belongs to `find-serving-recipe`, not `deploy-dynamo-recipe`. Run `find-serving-recipe` first to produce a verified recipe dossier, then pass the selected DGD to `deploy-dynamo-recipe`.

## Required Output

Write `${DEPLOY_ROOT}/smoke_test_artifact.json`:

```json
{
  "api_request": {},
  "api_response": {},
  "success": 0
}
```

- `api_request`: full OpenAI-compatible request body sent to the endpoint.
- `api_response`: full parsed response body, or error body if the smoke test fails.
- `success`: `1` when the smoke test passes, otherwise `0`.

Also write `deployment_ledger.json`, including the DGD name, Kubernetes context and namespace, assigned source DGD
path and SHA256, final applied-manifest paths, compatibility patches and their reasons, readiness state, `endpoint`
(the frontend Service or worker pod and port the smoke test reached), `smoke_test_result` (success flag, both HTTP
status codes, and the `smoke_test_artifact.json` path), concise
diagnostics, blockers, cleanup commands, and the budget-accounting fields per `references/run-artifacts.md`:
`gpus_requested`, `allocated_at` (first GPU pod scheduled), `torn_down_at` (write into the RETIRED iteration's
ledger at teardown time; null while live), and `failed_attempts` (one entry per scheduling-impossible or crashed
attempt, recorded BEFORE the fix-and-redeploy - these count against the failed-deploy budget even when the
iteration eventually succeeds).

## Out Of Scope

- catalog search, DGD selection, or DGD substitution (`find-serving-recipe`)
- router mode setup or comparisons (`dynamo-router-starter`)
- disaggregated NIXL/RDMA transport verification (`dynamo-interconnect-check`)
- active failure bundle diagnosis (`troubleshoot-dynamo`)
- benchmark execution or AIPerf result parsing
- optimization hypotheses or challenger reviews
- authoring new recipes from scratch
- cluster setup
- reading or storing secret values

## References

- `references/kubernetes-recipe-workflow.md`
- `references/run-artifacts.md`
- `references/config-engagement.md`
