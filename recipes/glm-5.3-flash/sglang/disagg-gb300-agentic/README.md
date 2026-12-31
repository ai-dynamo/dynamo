<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## GLM-5.3-Flash on 12 GB300 GPUs with SGLang

Use this [disaggregated deployment](deploy.yaml) for agentic text serving.
Two TP4/EP4 prefill workers use 100 GB of host HiCache per rank. One TP4 decode worker uses EAGLE with ReplaySSM, three steps, top-k 1 and four draft tokens. Only the decode worker speculates. All workers use NVFP4 weights and FP8 E4M3 KV cache.
See the [configuration comparison](../../README.md#sglang) for the other targets.

### Prerequisites

- Reserve 3 ARM64 nodes with four free GB300 GPUs each in one NVLink domain.
  Use the Dynamo operator with `nvidia.com/v1beta1`, its discovery and event
  services, NVIDIA DRA driver, ComputeDomain controller and IMEX.
- Allow 16 CPU cores per worker, 448 GiB per prefill worker and 256 GiB for decode. Each worker uses a 64 GiB
  shared-memory volume. The frontend requests 8 cores and 32 GiB.
- Use an isolated namespace with a ReadWriteMany PVC named `shared-model-cache`.
  Set the storage class in the [500 GiB example](../../sglang/model-cache/model-cache.yaml) for the pinned checkpoint, tokenizer, trace and results.
  The download Job writes the Hugging Face cache. Workers mount it read-only
  and run offline. The frontend obtains model metadata from the workers.
- The [checkpoint](https://huggingface.co/RadixArk/GLM-5.3-Flash-NVFP4/tree/f46cf340d35a22d0d83d0c1dac8957cf2b1bcd35)
  is pinned to `f46cf340d35a22d0d83d0c1dac8957cf2b1bcd35`. The download Job can use `HF_TOKEN` from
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
PROFILE=recipes/glm-5.3-flash/sglang/disagg-gb300-agentic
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

- On port 9090 of each prefill worker, inspect `dynamo_component_kv_publisher_zmq_events_total`
  for accepted stores (`event_type="stored"`, `stage="accepted"`). A single prompt can use only one of the two prefill workers.
- On frontend port 8000, check that `dynamo_component_kv_cache_events_applied`
  increases for `event_type="stored"` and `status="ok"`. The router uses these events
  to track prefixes. Check that `dynamo_component_router_kv_event_source_mismatch_workers` stays at zero.
- Check for cached tokens on the repeat request. Inspect the worker logs for Mooncake transfers over multi-node NVLink and verify the worker page size and router block size are both 64.

### Benchmark and Cleanup

Use the [agentic replay at concurrency 128](../../perf/README.md#gb300-sglang-disaggregated).
After copying the results and cleaning up the benchmark, remove the serving
resources. The commands keep the model cache.

```bash
kubectl delete -n "$NAMESPACE" dgd/glm53-flash-sglang-disagg-gb300 --cascade=foreground --wait=true --timeout=900s &&
  kubectl delete -n "$NAMESPACE" computedomain/glm53-flash-sglang-disagg-gb300
```
