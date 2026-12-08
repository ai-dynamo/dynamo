<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Kubernetes Recipe Deployment Workflow

Reference sequence after a Dynamo `deploy.yaml` or `DynamoGraphDeployment` (DGD) manifest has been selected.

## Artifact Setup

Create `<DEPLOY_ROOT>/applied_manifests/` (`./deploy-runs/<dgd-name>-<timestamp>/` in standalone mode, or
`<EXP_ROOT>/artifacts/deploy-iter-<NNN>/` in optimization-loop mode). Copy every manifest used into `applied_manifests/`
with stable names (`deploy.yaml`, `model-cache.yaml`, `model-download.yaml`, `model-validate.yaml`) and apply only
those run-scoped copies. Never modify the source manifest.

## Read-Only Preflight

- **Namespace:** `kubectl --context "${KUBE_CONTEXT}" get namespace "${NAMESPACE}"` must succeed.
- **CRD presence gate:** `kubectl --context "${KUBE_CONTEXT}" get crd` must list `dynamographdeployment`. A
  `Forbidden` response is tolerated and deferred to the server dry-run, which re-checks it authoritatively; any other
  result means the Dynamo CRDs are missing, so stop before mutation.
- **Advisory reads:** `kubectl --context "${KUBE_CONTEXT}" get storageclass` and
  `kubectl --context "${KUBE_CONTEXT}" get nodes -o wide`; record a `Forbidden` as a run limitation, not a failure.
- **Server dry-run:** run `kubectl --context "${KUBE_CONTEXT}" apply --dry-run=server -n "${NAMESPACE}" -f <file>`
  for every staged manifest under `applied_manifests/`.

Check referenced secrets by name only (`kubectl --context "${KUBE_CONTEXT}" get secret <name> -n "${NAMESPACE}"`).
Never print, decode, or persist secret values, and never inspect cluster credential files or mounted service-account token paths.

## Apply Sequence

1. In optimization-loop mode for iteration `> 0`, retire only the previous DGD by exact name, namespace, and context.
   Deletion is destructive and irreversible: skip teardown when the previous ledger already has non-null `torn_down_at`.
   Otherwise follow the Step 3 checks in `SKILL.md`: a null `dgd_uid` falls through to the live lookup, `NotFound` means
   nothing remains to retire, an existing DGD with a null ledger UID is a blocker, and a live DGD may be deleted only
   when its name, namespace, context, and `metadata.uid` match the ledger and active contract. Require operator-sourced
   authorization for the exact context, namespace, and target, either an interactive user yes echoing those values or
   a scoped unattended-loop retirement statement quoted from the contract `notes` or loop launch instruction. If
   authorization is absent or any scope/UID check fails, refuse deletion. Otherwise delete it, then wait for its pods
   to terminate while preserving shared PVCs, namespaces, and secrets.
2. Apply `model-cache.yaml` if the recipe uses one and verify the PVC exists. Do not wait for `Bound` here: a storage
   class with `volumeBindingMode: WaitForFirstConsumer` keeps the PVC `Pending` until a pod mounts it, so waiting
   would deadlock.
3. Apply `model-download.yaml` (and `model-validate.yaml` if shipped), reading each Job's `metadata.name` from the
   manifest (never infer from filename) and polling in one bounded shell loop that exits immediately on `Failed` and
   proceeds on `Complete`. The download Job is the PVC's first consumer; confirm the PVC reaches `Bound` while the Job runs.
   With no download Job, the workload pods in step 4 are the first consumer.
4. Apply `applied_manifests/deploy.yaml`, record its `metadata.uid` as `dgd_uid` in the ledger, and verify
   `DynamoGraphDeployment`, pod, service, and PVC `Bound` readiness.

## Readiness Signals

- Model-cache PVCs are `Bound` (checked after their first consumer pod is created, never as a precondition for it).
- Required model download and validation jobs are `Complete`.
- DGD reports no unresolved reconciliation errors.
- Every component and replica declared by the DGD is `Running` and Ready.
- Frontend service exists (or worker pods are Ready for gateway-integrated `gaie` sidecar variants).

## Common Blockers

- Missing namespace, Dynamo CRD, storage class, PVC, or referenced secret.
- Unaccepted gated model access on Hugging Face or image pull authentication failure.
- Insufficient GPUs or untolerated node taints / selector mismatch (triage via `kubectl describe pod` events; never
  label an untolerated taint as capacity contention).
- Missing `x-dynamo-worker-instance-id` header on direct-routing `gaie` sidecar smoke requests (returns HTTP 400).
