# Dynamo Failure Decision Tree

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

Use this decision tree with the read-only bundle collected by
`scripts/collect_dynamo_debug_bundle.py` (or a user-supplied bundle excerpt).
Never run mutating cluster commands and never inspect Kubernetes `Secret`
objects.

## Cluster Or Namespace

Signals:

- current Kubernetes context fails or API server is unreachable
- target namespace does not exist
- no GPU nodes are visible or nodes are `NotReady`

Diagnostic checks:

- Inspect `context.txt` and `namespace.txt` in the debug bundle (`kubectl config current-context` and `kubectl get namespace`) to confirm cluster reachability and namespace status.
- Inspect `nodes.txt` (`kubectl get nodes -o wide`) to verify node readiness and `nvidia.com/gpu` capacity and allocatable counts.

Next action: create the namespace, switch context, or target a GPU-capable cluster.

## Secret Or Model Access

Signals:

- model-download job exits quickly
- logs show authentication errors, HTTP 401/403, gated model rejection, or missing token
- pod events report missing secret or key references for `HF_TOKEN`

Diagnostic checks:

- Inspect pod and namespace events (`describe_pod_*.txt`, `events.txt`) for `FailedMount`, `CreateContainerConfigError`, or missing secret/key references without reading Kubernetes `Secret` objects.
- Inspect model-download job container logs (`logs_*model-download*.txt`, including previous logs) for HTTP 401/403, gated-model access errors, or missing token messages.

Next action: have the operator verify secret existence and key names on their side and create or fix the HF secret. Never read secret values or paste tokens into manifests.

## PVC Or Storage Class

Signals:

- PVC stays in `Pending` status
- pod stays `Pending` waiting on an unbound volume claim
- model-download pod cannot mount or write to the model cache

Diagnostic checks:

- Inspect `storageclass.txt` (`kubectl get storageclass`) to list available storage classes and identify the cluster default.
- Inspect `pvc.txt` and `events.txt` (`kubectl get pvc`, `kubectl get events`) for `ProvisioningFailed`, missing `storageClassName`, or `FailedScheduling` unbound-PVC events.

Next action: patch `storageClassName` in the recipe model-cache manifest to an available storage class and recreate the unbound PVC/job if needed.

## Image Pull Or Runtime Image

Signals:

- `ImagePullBackOff` or `ErrImagePull`
- authentication errors against a private container registry
- backend binary or entrypoint missing at container start

Diagnostic checks:

- Inspect `pods.txt` and `describe_pod_*.txt` for image pull errors, container exit codes, and entrypoint errors.
- Inspect `events.txt` sorted by timestamp for registry authentication or image manifest errors.

Next action: patch the image tag, configure an image pull secret, or select a recipe image that includes the requested backend.

## GPU Scheduling

Signals:

- pod stays `Pending`
- scheduler events report insufficient `nvidia.com/gpu`
- node selector, taint, or toleration mismatch

Diagnostic checks:

- Inspect `describe_pod_*.txt` and `events.txt` for `FailedScheduling` messages naming GPU shortages, node selectors, or taints.
- Compare pod GPU requests against `nvidia.com/gpu` allocatable counts, labels, and taints in `nodes.txt`.

Next action: select a recipe sized for the available GPU SKU and count, or adjust scheduling constraints only if the recipe remains valid.

## DynamoGraphDeployment Or Operator

Signals:

- manifest applied but zero pods appear
- `DynamoGraphDeployment` reports `Ready=False` or reconcile errors
- Dynamo CRD or `dynamo-operator` controller pod is missing

Diagnostic checks:

- Inspect `dgd.txt` and `describe_dgd.txt` (`kubectl get dynamographdeployment`, `kubectl describe dynamographdeployment`) for status conditions (`Ready=False`), validation errors, and reconcile events.
- Inspect `events.txt` and platform controller health for missing `DynamoGraphDeployment` CRDs or an absent `dynamo-operator` controller pod in `dynamo-system`.

Next action: install or restore the Dynamo Kubernetes Platform operator, or fix the invalid `DynamoGraphDeployment` spec.

## Frontend Or Router

Signals:

- frontend pod is in `CrashLoopBackOff` or cannot connect to NATS/etcd services
- frontend pod is ready but `/v1/models` is empty or returns 503
- logs show no registered workers, or KV mode is enabled while workers do not publish KV events

Diagnostic checks:

- Inspect `pods.txt`, `describe_pod_*.txt`, current container logs (`logs_*frontend*.txt`), and previous crash logs (`logs_previous_*frontend*.txt`) for exit codes, NATS/etcd connection refusals, or worker registration failures.
- Inspect `services.txt` (`kubectl get svc`) to verify NATS, etcd, and frontend service names and ports match the frontend configuration.

Next action: fix misnamed or missing NATS/etcd service configuration, verify workers are ready and registered, or set `DYN_ROUTER_USE_KV_EVENTS=false` when workers do not publish KV events.

## Endpoint/API

Signals:

- port-forward succeeds but read-only `GET /v1/models` fails or returns no models
- request failures occur after models appear in `GET /v1/models`

Diagnostic checks:

- Verify model registration with a read-only `GET /v1/models` status check against the forwarded frontend endpoint.
- Inspect frontend and worker container logs (`logs_*.txt`) in the debug bundle for request-time routing, tokenization, or backend execution errors.

Next action: resolve frontend and worker request-time errors before running any workload or benchmark.

## Benchmark/Perf Job

Signals:

- endpoint health check passes but the `perf.yaml` job fails
- benchmark pod cannot reach the frontend service
- benchmark uses the wrong model name or target URL

Diagnostic checks:

- Inspect `jobs.txt` and `describe_pod_*.txt` for job failure reasons and pod exit codes.
- Inspect benchmark job logs (`logs_*.txt`) for connection errors, HTTP error codes, or model-name mismatches.

Next action: fix the benchmark URL, model name, or concurrency only after endpoint health checks pass.
