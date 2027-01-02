<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## GLM-5.3-Flash on 8 GB300 GPUs with vLLM

Use this [disaggregated deployment](deploy.yaml) for agentic text serving.
One TP4 worker runs prefill and one TP4 worker runs decode. Dynamo 1.8.0 and vLLM 0.35.0 serve the FP8 checkpoint with FP8 KV cache, prefix caching and no speculative decoding. The specialized decoder requires FP8 KV. Both workers use the BLHNC KV layout and the DS convolution state layout. The frontend rejects media and both workers run in language-model-only mode.
See the [configuration comparison](../../README.md#vllm) for the other targets.

### Prerequisites

- Reserve 2 ARM64 nodes with four free GB300 GPUs each in one NVLink domain.
  Use the Dynamo operator with `nvidia.com/v1beta1`, its discovery and event
  services, NVIDIA DRA driver, ComputeDomain controller and IMEX.
- Allow 32 CPU cores and 384 GiB per worker. Each worker uses a 64 GiB
  shared-memory volume. The frontend requests 8 cores and 32 GiB.
- Use an isolated namespace with a ReadWriteMany PVC named `shared-model-cache`.
  Set the storage class in the [500 GiB example](../../sglang/model-cache/model-cache.yaml) for the pinned checkpoint, tokenizer, trace and results.
  The download Job writes the Hugging Face cache. Workers mount it read-only
  and run offline. The frontend obtains model metadata from the workers.
- The [checkpoint](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c)
  is pinned to `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`. The download Job can use `HF_TOKEN` from
  `hf-token-secret` if your environment requires authentication.

### Deploy

Start at the repository root. If the PVC already contains
the complete pinned snapshot and its `refs/main` points to the pinned revision,
skip the download. The [download Job](model-download.yaml) checks offline lookup
and rejects a conflicting revision without overwriting it. Adapt scheduling and registry
access with the [cluster Kustomize scaffold](../../../templates/kustomize/README.md).
Use the scheduling and placement components to select ARM64 nodes labeled
`nvidia.com/gpu.product=NVIDIA-GB300` with a shared `nvidia.com/gpu.clique` value.
Place each worker on a distinct hostname. Add any GPU and ARM64 tolerations
required by your cluster for the downloader, frontend, workers and helper Pods.
The commands below assume a pool with this placement
already enforced. For a mixed cluster, substitute your rendered manifest.
The manifest creates a dedicated
ComputeDomain and requests a channel for each worker.

```bash
export NAMESPACE=your-namespace
PROFILE=recipes/glm-5.3-flash/vllm/disagg-gb300-agentic
bash "$PROFILE/run.sh" download &&
  kubectl create -n "$NAMESPACE" -f "$PROFILE/deploy.yaml"
```

The helper waits for completion or failure and prints the download logs.
Before retrying a failed download, inspect its logs and remove only that failed
Job with `kubectl delete -n "$NAMESPACE" -f "$PROFILE/model-download.yaml"`.
Use a separate PVC for a different checkpoint revision.

### Smoke Test

```bash
bash "$PROFILE/run.sh" smoke
```

The script waits for the deployment, checks worker placement, waits for
model discovery and sends the
same long text prompt twice. It prints usage for each completion. This checks
the serving path. To verify cache reuse, compare the prefill and frontend
`/metrics` endpoints before and after the requests.

- On port 9090 of the prefill worker, inspect `dynamo_component_kv_publisher_zmq_events_total`
  for accepted stores (`event_type="stored"`, `stage="accepted"`).
- On frontend port 8000, check that `dynamo_component_kv_cache_events_applied`
  increases for `event_type="stored"` and `status="ok"`. The router uses these events
  to track prefixes. Check that `dynamo_component_router_kv_event_source_mismatch_workers` stays at zero.
- Check for prefill prefix hits and increases in `vllm:nixl_bytes_transferred_sum` on decode. UCX can fall back to TCP. Check the remote memory read protocol for `cuda_ipc/cuda`. A device appearing in the endpoint configuration alone does not establish the transfer path. For a separate NIXL test, allocate buffers with the same CuMem allocator used for the KV cache.

### Benchmark and Cleanup

Use the [agentic replay at concurrency 56](../../perf/README.md#gb300-vllm-disaggregated).
After copying the results and cleaning up the benchmark, remove the serving
resources. The commands keep the model cache.

```bash
kubectl delete -n "$NAMESPACE" dgd/glm53-flash-vllm-disagg-gb300 --cascade=foreground --wait=true --timeout=900s &&
  kubectl delete -n "$NAMESPACE" computedomain/glm53-flash-vllm-disagg-gb300
```
