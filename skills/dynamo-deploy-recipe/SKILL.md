---
name: dynamo-deploy-recipe
description: Deploy one DynamoGraphDeployment (DGD) manifest on Kubernetes and prove it with a gated OpenAI-compatible smoke test. Supports standalone deployment from a DGD YAML or recipe path as well as optimization-loop handoffs from user-interviewer or hypothesis-challenger; do not use to search or select recipes (dynamo-find-serving-recipe), configure router modes (dynamo-router-starter), validate NIXL/RDMA transport (dynamo-interconnect-check), or diagnose already-failed clusters (dynamo-troubleshoot).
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
| Search catalogs or choose the best serving recipe for a model and GPU budget | `dynamo-find-serving-recipe` | Recipe discovery happens before deployment |
| Change or compare router modes (`round-robin`, `kv`, `least-loaded`) on a running frontend | `dynamo-router-starter` | Router tuning runs on an existing deployment |
| Confirm NIXL/UCX/RDMA/NVLink transport health after a disaggregated deploy | `dynamo-interconnect-check` | Fabric validation runs after pods are up |
| Diagnose an already-broken deployment, CrashLoopBackOff, or stuck PVC | `dynamo-troubleshoot` | Failure bundle triage comes before redeploy |

When a request matches any row above, do not invoke `dynamo-deploy-recipe`. Name the correct sibling skill, explain why
`dynamo-deploy-recipe` does not apply, and stop.

## Inputs

Standalone mode required:

- DGD YAML path or recipe directory (`recipes/<model>/<framework>/<mode>`)
- target `kubectl` context (`KUBE_CONTEXT`) and namespace (`NAMESPACE`)

When the standalone input is a recipe directory such as `recipes/qwen3-32b-fp8/vllm/disagg`, the DGD is that
directory's `deploy.yaml`, and the recipe's documented prerequisite manifests (for example the
`model-cache/model-cache.yaml` cache and download manifests named in the nearest README at or above the recipe directory) are part of the
deployment. If the directory or nearest README at or above the recipe directory offers more than one DGD or prerequisite variant and the choice is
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
manifests named in the nearest README at or above the recipe directory (for example `model-cache/model-cache.yaml` or
`cache.yaml`) into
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

- **Namespace:** `kubectl --context "${KUBE_CONTEXT}" get namespace "${NAMESPACE}"` must succeed.
- **CRD presence gate:** run `kubectl --context "${KUBE_CONTEXT}" get crd`. Continue when the output lists
  `dynamographdeployment`. A `Forbidden` response is tolerated: record that the cluster-scope CRD list is forbidden
  for this identity and defer to the server dry-run below, which re-checks it authoritatively. Any other result is a
  confirmed absence: record `Dynamo CRDs missing` and stop before any mutation.
- **Advisory reads:** `kubectl --context "${KUBE_CONTEXT}" get storageclass` and
  `kubectl --context "${KUBE_CONTEXT}" get nodes -o wide` inform sizing, but a namespace-scoped identity may lack
  cluster-scope list rights. Record a `Forbidden` as a run limitation; do not fail.

Every kubectl call in this skill pins `--context "${KUBE_CONTEXT}"` (the contract's `kube_context`); never rely on
the ambient current-context.

Validate every staged manifest under `applied_manifests/` (the DGD and each support manifest copied in step 1) without
mutating the cluster, one file at a time:
`kubectl --context "${KUBE_CONTEXT}" apply --dry-run=server -n "${NAMESPACE}" -f "${DEPLOY_ROOT}/applied_manifests/<file>.yaml"`.
Stop before mutation if any staged manifest fails the server dry-run.

Review the assigned DGD and any support manifests explicitly included in the handoff. Check:

- DGD name and frontend service name
- model-cache PVCs and storage class needs
- model download or validation jobs
- secrets referenced by `secretKeyRef`, `envFromSecret`, or `imagePullSecrets`
- GPU requests, node selectors, tolerations, and GPU SKU expectations
- ModelExpress server, when a worker selects the ModelExpress loader (`--load-format modelexpress` or `mx` for vLLM,
  `--remote-instance-weight-loader-backend modelexpress` for SGLang) without `MX_METADATA_BACKEND=k8s-service`:
  confirm read-only that the Service named by the worker's `MODEL_EXPRESS_URL` or `MX_SERVER_ADDRESS` exists
  (`MODEL_EXPRESS_URL` takes precedence, and the operator can inject it). Setup belongs to the ModelExpress
  `modelexpress-p2p` skill, not this one.

Stop before mutation if required namespace, CRDs, PVC prerequisites, secret names, storage class, images, a required
ModelExpress server, or GPU capacity are missing. **Optimization-loop mode only:** also verify before mutation that the assigned manifest changes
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

This step applies to optimization-loop iteration > 0 only; standalone mode never deletes a DGD. **Warning:** deleting
a DGD is destructive and irreversible. It terminates every pod of that deployment and releases its GPUs. Delete only
the previous iteration's DGD by exact name, namespace, and context, and only after every check below passes:

1. **Read the previous ledger.** If the previous iteration's `deployment_ledger.json` already has a non-null
   `torn_down_at`, skip teardown. Otherwise, take the DGD name, namespace, context, and `dgd_uid` from that ledger
   as `PREVIOUS_DGD`, `PREVIOUS_NAMESPACE`, `PREVIOUS_KUBE_CONTEXT`, and `PREVIOUS_UID`. If the `dgd_uid` field is
   missing, record a blocker and do not delete. A null `dgd_uid` means no DGD was applied; carry it forward to the
   live lookup below instead of blocking.
2. **Match the active scope.** Refuse deletion and record a blocker if `PREVIOUS_KUBE_CONTEXT` or
   `PREVIOUS_NAMESPACE` differs from the context or namespace in the active `user_workload.yaml` contract and handoff.
3. **Verify the target.** Run
   `kubectl --context "${PREVIOUS_KUBE_CONTEXT}" get dynamographdeployment "${PREVIOUS_DGD}" -n "${PREVIOUS_NAMESPACE}" -o jsonpath='{.metadata.name} {.metadata.namespace} {.metadata.uid}'`.
   - If the DGD is `NotFound`, it is already retired or was never applied: record the `NotFound` result in the new
     ledger, write `torn_down_at` into the previous ledger if it is still null, and skip the delete.
   - If the DGD exists and `PREVIOUS_UID` is null, record a blocker and do not delete; never delete an unrecorded DGD.
   - Otherwise, confirm the returned name, namespace, and live `metadata.uid` exactly match the previous ledger. If
     any field differs, refuse deletion and record a blocker.
4. **Confirm retirement authorization.** Require operator-sourced authorization for this exact context, namespace,
   and target: either an interactive user yes that echoes the context, namespace, and live DGD name, or, for an
   unattended optimization loop, an explicit operator retirement statement in the contract `notes` or the loop launch
   instruction. That statement must be scoped to the target context, namespace, and `DGDs whose UID this experiment's
   own ledger recorded`; do not require it to name a future DGD unknown when the contract was written. Quote the
   statement verbatim in the new ledger with its source (contract `notes` or loop launch instruction), who authorized
   it, and the verified scope. A general instruction to continue the loop is not approval. Keep interactive explicit
   confirmation for non-loop deletions and for any loop deletion not covered by that scoped statement. If neither
   authorization is present, or the context, namespace, or UID check fails, refuse deletion and record a blocker.
5. **Delete and wait.** Run
   `kubectl --context "${PREVIOUS_KUBE_CONTEXT}" delete dynamographdeployment "${PREVIOUS_DGD}" -n "${PREVIOUS_NAMESPACE}" --wait=true --timeout=10m`,
   then
   `kubectl --context "${PREVIOUS_KUBE_CONTEXT}" wait --for=delete pod -l nvidia.com/dynamo-graph-deployment-name="${PREVIOUS_DGD}" -n "${PREVIOUS_NAMESPACE}" --timeout=10m`.
   Wait for the DGD and its operator-owned workloads to terminate before applying the new candidate.
6. **Record the retirement.** Record the deletion, the verified metadata, and the approval in the new deployment
   ledger, and write `torn_down_at` into the RETIRED iteration's `deployment_ledger.json` (the sole permitted
   modification of a previous iteration directory).

Do not delete or modify the previous deployment directory or its successful YAML, except for writing `torn_down_at` into its `deployment_ledger.json` at teardown time. Create new run-scoped copies in the
new iteration directory. Preserve shared PVCs, model-cache jobs, namespaces, and secrets.

### 4. Apply Support Manifests

Follow user-provided deployment instructions when they give a specific sequence. Otherwise:

**Optimization-loop mode only:** if the effective cluster context differs from what `<EXP_ROOT>/manifest.yaml`
records, update the manifest's cluster-context entry before mutating anything. Standalone mode has no `EXP_ROOT`;
record the effective context in `deployment_ledger.json` instead.

Read each support manifest's `kind` and `metadata.name`; never infer a Kubernetes resource name from its filename. Set
`DOWNLOAD_JOB` and `VALIDATE_JOB` from the corresponding Job manifests. The run-scoped copies are already normalized to
the stable filenames above, so the applies below reference those names directly; skip an item when the recipe ships
no such manifest.

- **Model cache:** `kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/model-cache.yaml" -n "${NAMESPACE}"`.
- **Model download:** `kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/model-download.yaml" -n "${NAMESPACE}"`,
  then poll the Job in one bounded shell loop every 30 seconds for at most 100 minutes (200 polls) with
  `kubectl --context "${KUBE_CONTEXT}" get "job/${DOWNLOAD_JOB}" -n "${NAMESPACE}" -o jsonpath='{.status.conditions[?(@.status=="True")].type}'`.
- **Model validation:** if a validation job exists, run it after download and before the DGD:
  `kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/model-validate.yaml" -n "${NAMESPACE}"`,
  then poll `job/${VALIDATE_JOB}` the same way in one bounded shell loop every 30 seconds for at most 60 minutes (120 polls).

Judge each Job poll by substring, because a successful Job on Kubernetes 1.31+ carries both `SuccessCriteriaMet` and
`Complete`, which the jsonpath returns space-separated:

- output contains `Failed`: stop at once and record that the Job failed
- output contains `Complete`: proceed to the next item
- poll bound exhausted without `Complete`: stop and record that the Job timed out

### 5. Apply The Assigned DGD

Read `DGD_NAME` from the staged DGD manifest's `metadata.name`. Apply only the run-scoped copy of the assigned manifest with
`kubectl --context "${KUBE_CONTEXT}" apply -f "${DEPLOY_ROOT}/applied_manifests/deploy.yaml" -n "${NAMESPACE}"`, then
inspect the result with `kubectl --context "${KUBE_CONTEXT}" get dynamographdeployment -n "${NAMESPACE}"`,
`kubectl --context "${KUBE_CONTEXT}" get pods -n "${NAMESPACE}" -o wide`, and
`kubectl --context "${KUBE_CONTEXT}" get svc -n "${NAMESPACE}"`. Read
`kubectl --context "${KUBE_CONTEXT}" get dynamographdeployment "${DGD_NAME}" -n "${NAMESPACE}" -o jsonpath='{.metadata.uid}'`
and record the applied DGD's `metadata.uid` as `dgd_uid` in `deployment_ledger.json`. Re-read `metadata.uid` after
the final apply - including after any step 6 fix-and-redeploy - immediately before writing the final ledger, so the
ledger carries the live object's final UID.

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
parsing alone as success. Run these gates in order and stop at the first one that fails:

1. **Smoke directory:** set `SERVED_MODEL` to the served model name and `SMOKE_DIR="${DEPLOY_ROOT}/smoke"`, then run
   `mkdir -p "${SMOKE_DIR}"`.
2. **Port-forward:** start
   `kubectl --context "${KUBE_CONTEXT}" port-forward svc/<frontend-service> 8000:8000 -n "${NAMESPACE}" &`, save
   `PF_PID=$!`, and set `trap 'kill "${PF_PID}" 2>/dev/null' EXIT` so the forward always stops.
3. **Reachability gate:** poll `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/v1/models` every
   2 seconds, at most 30 times. Any HTTP code of 100 or higher means the forward works (the later gates judge
   health); no response means the port-forward never became reachable.
4. **Model listing gate:** worker registration lags pod readiness, so poll every 10 seconds for at most 5 minutes
   (30 polls) with `curl -sS -o "${SMOKE_DIR}/models_body.json" -w '%{http_code}' http://127.0.0.1:8000/v1/models`.
   Pass only when the code is 2xx and
   `jq -e --arg model "${SERVED_MODEL}" 'any(.data[]?; .id == $model)' "${SMOKE_DIR}/models_body.json"` succeeds;
   otherwise record the last code and that the served model never listed.
5. **Request body:** build `api_request` with
   `jq -nc --arg model "${SERVED_MODEL}" '{model: $model, messages: [{role: "user", content: "Simply output the phrase: NVIDIA Dynamo"}], max_tokens: 100, temperature: 0}'`.
6. **Chat gate:** send it with
   `curl -sS -o "${SMOKE_DIR}/api_body.json" -w '%{http_code}' http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d "${api_request}"`.
   Pass only when the code is 2xx and
   `jq -e '.object == "chat.completion" and (.choices | type == "array" and length > 0) and (.error | not)' "${SMOKE_DIR}/api_body.json"`
   succeeds.

Write `success: 1` in `smoke_test_artifact.json` only when every gate above passed in that one session. The response
bodies live under `${DEPLOY_ROOT}/smoke/`, never a shared /tmp path, so a stale body from a previous run can never
satisfy the checks.

Set `success` to `1` only when both captured HTTP codes are 2xx AND both structural checks pass; record both codes in `smoke_test_artifact.json`.

After a successful smoke test, record durable config-engagement evidence in `deployment_ledger.json` per
`references/config-engagement.md`: the Kubernetes pod-spec fields or startup-log lines proving
the candidate's changed knob is live (applied YAML plus a passing smoke request are not sufficient by themselves). Preserve the full chat
response before validation and write it unchanged to `api_response`; on failure, preserve the full API error body.

When the changed knob enables ModelExpress P2P over NIXL, the default transport, the evidence is an
`RDMA transfer complete` line in the main-container log of a worker replica. The first worker to load reads from
storage, so if no worker logs that line, record that P2P is configured but was not exercised. SGLang's
`transfer_engine` transport logs no line that confirms a P2P transfer, so this evidence is unavailable for it; record
that P2P could not be verified from logs.

## Examples

Standalone preflight, dry-run, and deploy of the `recipes/qwen3-32b-fp8/vllm/disagg` recipe (vLLM backend,
disaggregated topology: 2x TP2 prefill + 1x TP4 decode on 8 GPUs) in namespace `dynamo-demo` on context `prod-gpu`.
The nearest README at or above the recipe directory names the prerequisite manifests, so stage them too. Resolve the
`storageClassName` placeholder in the staged `model-cache.yaml` copy before the server dry-run step:

1. **Run root:** set `KUBE_CONTEXT=prod-gpu`, `NAMESPACE=dynamo-demo`, and
   `DEPLOY_ROOT=./deploy-runs/qwen3-32b-fp8-vllm-disagg-<UTC-timestamp>`, then run
   `mkdir -p "${DEPLOY_ROOT}/applied_manifests"`.
2. **Staged copies:** copy `recipes/qwen3-32b-fp8/vllm/disagg/deploy.yaml`,
   `recipes/qwen3-32b-fp8/model-cache/model-cache.yaml`, and `recipes/qwen3-32b-fp8/model-cache/model-download.yaml`
   into `${DEPLOY_ROOT}/applied_manifests/` as `deploy.yaml`, `model-cache.yaml`, and `model-download.yaml`.
3. **Resolve storage class:** replace the `storageClassName` placeholder in the staged `model-cache.yaml` with the
   selected storage class.
4. **Server dry-run:** for each of `model-cache`, `model-download`, and `deploy`, run
   `kubectl --context "${KUBE_CONTEXT}" apply --dry-run=server -n "${NAMESPACE}" -f "${DEPLOY_ROOT}/applied_manifests/<file>.yaml"`.
5. **Support manifests:** run step 4 (`model-cache.yaml`, then the model-download Job to `Complete`).
6. **DGD apply:** run
   `kubectl --context "${KUBE_CONTEXT}" apply -n "${NAMESPACE}" -f "${DEPLOY_ROOT}/applied_manifests/deploy.yaml"`.

Negative-case handoff (recipe search):

> Choosing a serving recipe belongs to `dynamo-find-serving-recipe`, not `dynamo-deploy-recipe`. Run `dynamo-find-serving-recipe` first to produce a verified recipe dossier, then pass the selected DGD to `dynamo-deploy-recipe`.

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
path and SHA256, `dgd_uid` (`metadata.uid` of the applied `DynamoGraphDeployment`, or `null` when no DGD was
applied), final applied-manifest paths,
compatibility patches and their reasons, readiness state, `endpoint`
(the frontend Service or worker pod and port the smoke test reached), `smoke_test_result` (success flag, both HTTP
status codes, and the `smoke_test_artifact.json` path; `endpoint` and `smoke_test_result` are `null` when the run
blocks before step 7), concise
diagnostics, blockers, cleanup commands, and the budget-accounting fields per `references/run-artifacts.md`:
`gpus_requested`, `allocated_at` (first GPU pod scheduled), `torn_down_at` (write into the RETIRED iteration's
ledger at teardown time; null while live), and `failed_attempts` (one entry per scheduling-impossible or crashed
attempt, recorded BEFORE the fix-and-redeploy - these count against the failed-deploy budget even when the
iteration eventually succeeds).

## Out Of Scope

- catalog search, DGD selection, or DGD substitution (`dynamo-find-serving-recipe`)
- router mode setup or comparisons (`dynamo-router-starter`)
- disaggregated NIXL/RDMA transport verification (`dynamo-interconnect-check`)
- active failure bundle diagnosis (`dynamo-troubleshoot`)
- benchmark execution or AIPerf result parsing
- optimization hypotheses or challenger reviews
- authoring new recipes from scratch
- cluster setup
- reading or storing secret values

## References

- `references/kubernetes-recipe-workflow.md`
- `references/run-artifacts.md`
- `references/config-engagement.md`
- [ModelExpress `modelexpress-p2p` skill](https://github.com/ai-dynamo/modelexpress/tree/main/.agents/skills/modelexpress-p2p)
