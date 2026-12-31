<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron 3.5 Lightning on two GB300 GPUs

Use this [vLLM deployment](deploy.yaml) for a 262,144-token context. One TP1
worker runs prefill and the other runs decode. Each uses the BF16 target,
the NVFP4 DSpark draft, seven speculative tokens, draft top-k 512 and normal
acceptance. Start at **200 concurrent requests** for the [agentic replay](../../perf/README.md#gb300-1p1d).

## Prerequisites

- Two ARM64 GB300 nodes in one multi-node NVLink domain. Reserve one GPU,
  16 CPU cores, 160 GiB of host memory and a 40 GiB shared-memory volume per
  worker. Allow 6 cores and 24 GiB for the frontend.
- Dynamo 1.8.0 with the `nvidia.com/v1beta1` operator, NVIDIA DRA driver,
  ComputeDomain controller and IMEX support. Verify that both nodes can
  join the same ComputeDomain. The graph requests one channel per worker.
- A `shared-model-cache` ReadWriteMany PVC. The [example](../../model-cache/model-cache.yaml)
  requests 140 GiB. Allow UID and GID 1000 to create the cache and results
  directories. Workers need read access. Allow the download Job to reach
  Hugging Face. If authentication is required, provide `hf-token-secret`
  with key `HF_TOKEN` in the namespace.
- Bash, gzip, Git LFS and kubectl with embedded Kustomize v5.8.1. Verify
  with `kubectl version --client -o yaml`. Run from the repository root.
  The AIPerf Job requests 4 CPU cores and 32 GiB and can use 32 cores and
  64 GiB. Allow it and the frontend to reach the worker metrics on port
  9090. Allow the client to reach the frontend on port 8000.

## Stage the checkpoints

Set `NAMESPACE` to an existing namespace. If the PVC already exists, skip
the first `kubectl apply`. Otherwise set `storageClassName` in the PVC
manifest to your RWX storage class first.

```bash
export NAMESPACE=your-namespace
RECIPE=recipes/nemotron-3.5-lightning
kubectl apply -n "$NAMESPACE" -f "$RECIPE/model-cache/model-cache.yaml"
bash "$RECIPE/gb300-1p1d.sh" download
```

The [download Job](../../model-cache/model-download-gb300-1p1d.yaml) pins both
revisions in `lightning-gb300-1p1d/` on the PVC and checks offline lookup by
model ID. Reuse this directory on subsequent deployments. The other BF16
download Job stages a different draft.

## Deploy

Use a [cluster Kustomization](../../../templates/kustomize/README.md) to
place the workers on separate nodes, add tolerations and configure registry
access as needed. This minimal example uses the two hostname label values
you supply. Keep site-specific files outside the repository.

```bash
: "${PREFILL_HOST:?Set the prefill kubernetes.io/hostname label value}"
: "${DECODE_HOST:?Set the decode kubernetes.io/hostname label value}"
SITE=$(mktemp -d)
cp "$RECIPE/vllm/disagg-gb300-dspark-bf16/deploy.yaml" "$SITE/"
cat > "$SITE/kustomization.yaml" <<EOF
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources: [deploy.yaml]
patches:
  - target:
      group: nvidia.com
      version: v1beta1
      kind: DynamoGraphDeployment
    patch: |-
      - {op: test, path: /spec/components/1/type, value: prefill}
      - {op: test, path: /spec/components/2/type, value: decode}
      - op: add
        path: /spec/components/1/podTemplate/spec/nodeSelector
        value: {kubernetes.io/hostname: "$PREFILL_HOST"}
      - op: add
        path: /spec/components/2/podTemplate/spec/nodeSelector
        value: {kubernetes.io/hostname: "$DECODE_HOST"}
EOF
kubectl apply -n "$NAMESPACE" --dry-run=server -k "$SITE"
kubectl apply -n "$NAMESPACE" -k "$SITE"
```

## Smoke test

```bash
bash "$RECIPE/gb300-1p1d.sh" smoke
```

The helper waits for graph readiness, checks placement and runs three
chat requests with a repeated prefix from the frontend Pod. Look for positive
`published` and `applied` store counts, prefill cache hits, decode NIXL
transfers and draft activity. The prefill worker publishes KV events over
ZMQ. The frontend consumes them to index prefill prefixes. Decode receives
the KV blocks through NIXL. With a single prefill worker, there is no
choice between prefill replicas.

Both workers need matching speculative settings, `FLASH_ATTN` for the target,
`TRITON_ATTN` for the draft, Triton Mamba and the `LBNHC` cache layout.
Changing just one role can break NIXL block compatibility. The frontend
discovers the effective hybrid cache block size from the workers. NIXL
uses the cuMem allocator and UCX CUDA IPC for cross-node transfers. Check
the decode logs for a remote GPU memory read using `zero-copy` and
`cuda_ipc/cuda`. A list of enabled transports alone cannot confirm
which path handled the data. Look for the data path after sending traffic.

```bash
kubectl logs -n "$NAMESPACE" -c main --tail=-1 \
  -l nvidia.com/dynamo-graph-deployment-name=vllm-disagg-gb300-dspark-bf16,nvidia.com/dynamo-component-type=decode \
  | grep -A7 -E 'remote memory read.*cuda'
```

## Benchmark

Start with fresh workers and no other traffic. Fetch the Git LFS object
behind the trace symlink. The helper packages the compressed trace and
[runner](../../perf/gb300_1p1d.py) in a ConfigMap and starts the
[AIPerf Job](../../perf/benchmark-gb300-1p1d.yaml) inside the namespace.

```bash
git lfs pull --include="recipes/kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"
CONCURRENCY=200 bash "$RECIPE/gb300-1p1d.sh" benchmark
```

The helper prints the Job name, waits for completion or failure, then
prints its logs. Each benchmark repeats the smoke test before two warm-up
bursts and a full replay. A missed target exits nonzero. Read `summary.json`
and the raw exports in `lightning-gb300-1p1d/results/` on the PVC.
The helper checks the expected request split and requires AIPerf effective
concurrency p50 to reach at least 98% of the requested load. The original
runs also used an independent sampler for frontend requests in flight.
For another point, redeploy the workers to clear in-memory prefix caches and
keep the on-disk checkpoints. Review the [measurements and error counts](../../perf/README.md#gb300-1p1d).

## Cleanup

After the Job finishes, release the workers before removing the ComputeDomain.
These commands leave the PVC and model weights in place.

```bash
kubectl delete -n "$NAMESPACE" dgd/vllm-disagg-gb300-dspark-bf16 --cascade=foreground --wait=true --timeout=10m &&
  kubectl delete -n "$NAMESPACE" computedomain/lightning-gb300-1p1d --timeout=10m
```

Delete the completed Jobs and their input ConfigMaps by the names printed
by the helper when you no longer need them.
