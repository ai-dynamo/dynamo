# Dynamo Failure Decision Tree

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

Use this decision tree with the read-only bundle collected by
`scripts/collect_dynamo_debug_bundle.py` (or a user-supplied bundle excerpt).
Never run mutating cluster commands and never inspect Kubernetes `Secret`
objects.

Each section heading below is the exact **Failure Class** bucket name used in
`SKILL.md` and the 7-field Output Contract.

## cluster/platform

Signals:

- current Kubernetes context fails or API server is unreachable
- nodes are `NotReady` or no worker nodes appear in `nodes.txt`
- bundle `STDERR` reports RBAC `Forbidden` errors on cluster reads

Diagnostic checks:

- Inspect `context.txt` (`kubectl config current-context`) to confirm cluster reachability and active context.
- Inspect `nodes.txt` (`kubectl get nodes -o wide`) to verify node `STATUS` (`Ready` vs `NotReady`). The collector does not run `kubectl describe nodes` and does not capture per-node GPU allocatable counts or node taints in `nodes.txt`.
- Inspect `RETURN_CODE` and `STDERR` across bundle files for API connectivity or RBAC errors.

Next action: switch context, restore API server reachability or read-only RBAC, or wait for `NotReady` nodes to recover. When node conditions or per-node capacity are needed, include a user-run read-only **Next Command** such as `kubectl describe nodes`.

## namespace/secret

Signals:

- target namespace does not exist (`namespace.txt` reports `NotFound`)
- model-download job or pod exits quickly with authentication errors, HTTP 401/403, gated model rejection, or missing token
- pod events report missing secret or key references for `HF_TOKEN`

Diagnostic checks:

- Inspect `namespace.txt` (`kubectl get namespace <namespace> -o yaml`) to verify the target namespace exists and is `Active`.
- Inspect pod and namespace events (`describe_pod_*.txt`, `events.txt`) for `FailedMount`, `CreateContainerConfigError`, or missing secret/key references without reading Kubernetes `Secret` objects.
- Inspect model-download job container logs (`logs_*model-download*.txt` and `logs_previous_*model-download*.txt`) for HTTP 401/403, gated-model access errors, or missing token messages.

Next action: have the operator create the missing namespace or verify secret existence and key names on their side and create or fix the HF secret. Never read secret values or paste tokens into manifests.

## model cache/PVC/download

Signals:

- PVC stays in `Pending` status
- pod stays `Pending` waiting on an unbound volume claim
- model-download pod cannot mount, write to, or complete populating the model cache

Diagnostic checks:

- Inspect `storageclass.txt` (`kubectl get storageclass`) to list available storage classes and identify the cluster default.
- Inspect `pvc.txt`, `jobs.txt`, and `events.txt` (`kubectl get pvc`, `kubectl get jobs`, `kubectl get events`) for `ProvisioningFailed`, missing `storageClassName`, or `FailedScheduling` unbound-PVC events.
- Inspect `describe_pod_*.txt` and `logs_*model-download*.txt` for mount errors, disk-full errors, or download failures.

Next action: patch `storageClassName` in the recipe model-cache PVC manifest (or `spec.pvcs[].storageClass` when the PVC is declared in a `DynamoGraphDeployment`) to an available storage class and recreate the unbound PVC/job if needed.

## image pull/runtime image

Signals:

- `ImagePullBackOff` or `ErrImagePull`
- authentication errors against a private container registry
- backend binary or entrypoint missing at container start

Diagnostic checks:

- Inspect `pods.txt` and `describe_pod_*.txt` for image pull errors, container exit codes, and entrypoint errors.
- Inspect `events.txt` sorted by timestamp for registry authentication or image manifest errors.

Next action: patch the image tag, configure an image pull secret, or select a recipe image that includes the requested backend.

## GPU scheduling/resources

Signals:

- pod stays `Pending`
- scheduler events report `FailedScheduling` with `Insufficient nvidia.com/gpu`
- scheduler events report node selector, taint, or toleration mismatch

Diagnostic checks:

- Inspect `events.txt` and `describe_pod_*.txt` for `FailedScheduling` messages naming `Insufficient nvidia.com/gpu`, insufficient CPU/memory, node selector mismatches, or untolerated taints.
- Inspect `nodes.txt` (`kubectl get nodes -o wide`) for node readiness only; do not expect per-node allocatable GPU counts or taints in `nodes.txt`.

Next action: select a recipe sized for the available GPU SKU and count, or adjust scheduling constraints only if the recipe remains valid. If per-node allocatable GPUs or taints need direct verification, include a user-run read-only **Next Command** such as `kubectl describe nodes`.

## operator/DynamoGraphDeployment reconciliation

Signals:

- manifest applied but zero pods appear in `pods.txt`
- `dgd.txt` reports `READY=False` (columns `NAME`, `READY`, `BACKEND`, `AGE`) or `describe_dgd.txt` reports `Status.State: failed` / `Ready=False` with a snake_case condition reason (for example, `failed_to_reconcile_the_resources`, `some_resources_are_not_ready`, `insufficient_capacity`, or `pods_not_ready`)
- `dgd.txt` returns a non-zero `RETURN_CODE` with `STDERR` reporting that the `dynamographdeployment` resource type / CRD is missing

Diagnostic checks:

- Inspect `dgd.txt` (`RETURN_CODE`, `STDOUT`, and `STDERR`) to check whether the `DynamoGraphDeployment` CRD exists and inspect its print columns (`NAME`, `READY`, `BACKEND`, `AGE`).
- Inspect `describe_dgd.txt` (collected when `--deployment-name` is supplied) and `events.txt` for `Status.State`, `Status.Conditions` (`Ready=False` with snake_case `Reason` such as `failed_to_reconcile_the_resources` or `some_resources_are_not_ready`), and the condition `Message` (for example, a legacy top-level PVC with `create: false` whose referenced PVC does not exist in the namespace).
- Note that the collector only reads the target namespace and does not collect `dynamo-system` operator pods or cluster-wide CRDs. When `dgd.txt` indicates a missing CRD or zero status updates with no operator events, give a user-run read-only **Next Command** to check operator health and CRDs (for example, `kubectl get pods -n dynamo-system` and `kubectl get crd dynamographdeployments.nvidia.com`).

Next action: fix the failing `DynamoGraphDeployment` reference or prerequisite reported in the `Ready=False` condition message (for example, point a legacy `spec.pvcs[]` entry with `create: false` to an existing `Bound` PVC in the namespace, or create the referenced PVC / enable `create: true` with `size`, `storageClass`, and `volumeAccessMode`), or have the user install or restore the Dynamo Kubernetes Platform operator if the CRD or controller is missing.

For restart operations, including a restart that remains in `Restarting`, see [Restart a DGD](../../../docs/fern/pages/kubernetes/operations/restart-a-dgd.md).

## frontend/router

Signals:

- frontend pod is in `CrashLoopBackOff` or cannot connect to NATS/etcd services
- frontend pod is ready but `/v1/models` is empty or returns 503
- logs show no registered workers, or KV mode is enabled while workers do not publish KV events

Diagnostic checks:

- Inspect `pods.txt`, `describe_pod_*.txt` (including container `Environment:` variables such as `NATS_SERVER`, `ETCD_ENDPOINTS`, and `DYN_ROUTER_MODE`), current container logs (`logs_*frontend*.txt`), and previous crash logs (`logs_previous_*frontend*.txt`) for exit codes, DNS lookup or connection errors to NATS/etcd, or worker registration failures.
- Inspect `services.txt` (`kubectl get svc -n <namespace> -o wide`) to check service names and ports in the target namespace, comparing against the exact host and namespace in the frontend's configured address. NATS or etcd may live in another namespace (for example, `dynamo-system`), so absence from target-namespace `services.txt` is not automatically a fault unless the frontend targets an unqualified same-namespace hostname that does not exist there. For cross-namespace NATS/etcd endpoints, provide a user-run read-only **Next Command** (for example, `kubectl get svc,pods -n dynamo-system`).

Next action: fix the misconfigured NATS/etcd service address in the frontend manifest, verify workers are ready and registered, or set `DYN_ROUTER_USE_KV_EVENTS=false` when workers do not publish KV events.

## worker/backend

Signals:

- worker pod (aggregated, prefill, or decode) is in `CrashLoopBackOff`, `OOMKilled`, or fails readiness probes
- worker logs show CUDA/OOM errors, model-load failures, invalid engine flags, or backend initialization errors

Diagnostic checks:

- Inspect `pods.txt` and `describe_pod_*.txt` for worker status, restart counts, `OOMKilled` or non-zero exit codes, and readiness probe failures.
- Inspect current (`logs_*worker*.txt`, `logs_*prefill*.txt`, `logs_*decode*.txt`) and previous (`logs_previous_*.txt`) container logs for model path, GPU memory, engine flag, or registration errors.

Next action: fix the failing worker flag, model path, memory budget, or runtime image one reversible change at a time, then re-collect the read-only bundle.

## endpoint/API

Signals:

- frontend and worker pods are ready, but read-only `GET /v1/models` fails or returns no models
- request failures occur after models appear in `GET /v1/models`

Diagnostic checks:

- Have the user run `kubectl port-forward` to the frontend service and verify model registration with a read-only `GET /v1/models` check against `http://127.0.0.1:8000/v1/models`.
- Inspect frontend and worker container logs (`logs_*.txt`) in the debug bundle for request-time routing, tokenization, or backend execution errors.

Next action: resolve frontend and worker request-time errors before running any workload or benchmark.

## benchmark/perf job

Signals:

- endpoint health check passes but the `perf.yaml` job fails
- benchmark pod cannot reach the frontend service
- benchmark uses the wrong model name or target URL

Diagnostic checks:

- Inspect `jobs.txt` and `describe_pod_*.txt` for job failure reasons and pod exit codes.
- Inspect benchmark job logs (`logs_*.txt`) for connection errors, HTTP error codes, or model-name mismatches.

Next action: fix the benchmark URL, model name, or concurrency only after endpoint health checks pass.
