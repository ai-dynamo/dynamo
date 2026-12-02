<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron 3.5 Super VL Certified Recipe

Deploy `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` with vLLM on B200 GPUs, using the
Dynamo 1.7.1 enterprise images `dynamo-frontend-enterprise` and `vllm-runtime-enterprise`. The
recipes are tuned for agentic coding traffic like the SWE-bench Pro trace: long, multi-turn
prompts with high prefix reuse.

See the [recipe page](https://docs.nvidia.com/dynamo/dev/recipes/nemotron-3-5-super-vl) and pick
**B200 Certified** for certification results.

The open-source recipes for this model, including other GPUs and TensorRT-LLM, are in
[`recipes/nemotron-3.5-super-vl-120b-a12b`](https://github.com/ai-dynamo/dynamo/tree/main/recipes/nemotron-3.5-super-vl-120b-a12b).

## Targets

| Manifest | GPUs | Topology | Parallelism | Speculative decoding | Context length |
|----------|-----:|----------|-------------|----------------------|---------------:|
| [`vllm/agg-b200-swebenchpro`](vllm/agg-b200-swebenchpro/deploy.yaml) | 4 | 4 aggregated workers | TP1 per worker | MTP, 5 draft tokens | 1M |
| [`vllm/disagg-b200-swebenchpro`](vllm/disagg-b200-swebenchpro/deploy.yaml) | 5 | 3 prefill and 2 decode workers | TP1 per worker | MTP, 5 draft tokens | 1M |

Both targets use NVFP4 weights, an FP8 KV cache, Mamba prefix caching, 200 GB of CPU KV cache
offload on each aggregated and prefill worker, and the KV router with session affinity. The
disaggregated target transfers KV cache between workers with NIXL over UCX on RDMA.

## Prerequisites

- A Kubernetes cluster with the Dynamo platform installed from the enterprise Helm chart, release
  1.7.1. See
  [Dynamo Enterprise Certified Recipes](../README.md#prerequisites).
- 4 B200 GPUs for the aggregated target, or 5 for the disaggregated target.
- Nodes with room for 16 CPUs, 328 GiB of memory, and 128 GiB of ephemeral storage per worker
  pod. The checkpoint downloads into the ephemeral storage.
- Room for 16 CPUs and 16 GiB of memory for the frontend pod.
- For the disaggregated target, an RDMA device plugin that exposes `rdma/shared_hca`.
- A Hugging Face token with access to the checkpoint.

Create the namespace and token secret:

```bash
export NAMESPACE=your-namespace
kubectl create namespace ${NAMESPACE}
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN="your-token" \
  -n ${NAMESPACE}
```

## Deploy

Each worker downloads the checkpoint into its own `emptyDir` volume at startup, so no model-cache
PVC is needed. Allow time for the download on first start; the startup probe waits up to 4 hours.

To deploy the aggregated target:

```bash
export DGD=super-3-5-vllm-b200-agg-swebenchpro
kubectl apply -f recipes/certified/nemotron-3.5-super-vl-120b-a12b/vllm/agg-b200-swebenchpro/deploy.yaml -n ${NAMESPACE}
```

To deploy the disaggregated target:

```bash
export DGD=super-3-5-vllm-b200-disagg-swebenchpro
kubectl apply -f recipes/certified/nemotron-3.5-super-vl-120b-a12b/vllm/disagg-b200-swebenchpro/deploy.yaml -n ${NAMESPACE}
```

Wait for every pod to become ready:

```bash
kubectl get pods -n ${NAMESPACE} -w
```

### Shared Model Cache

With `emptyDir`, every worker pod downloads the checkpoint again each time it starts, including on
scale-up and rescheduling. To download it once and reuse it, keep the checkpoint on the
`shared-model-cache` PVC instead. This needs a ReadWriteMany storage class whose filesystem
supports file locking, such as NFSv4.

Create the PVC from the open-source recipe's
[`model-cache.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/recipes/nemotron-3.5-super-vl-120b-a12b/model-cache/model-cache.yaml),
after setting `storageClassName` to that class:

```bash
kubectl apply -f recipes/nemotron-3.5-super-vl-120b-a12b/model-cache/model-cache.yaml -n ${NAMESPACE}
```

Then, in every worker, replace the `hf-cache` `emptyDir` with the PVC and mount its `hub`
directory:

```yaml
volumeMounts:
- name: hf-cache
  mountPath: /hf-cache
  subPath: hub
# ...
volumes:
- name: hf-cache
  persistentVolumeClaim:
    claimName: shared-model-cache
```

The first workers to start download the checkpoint into the PVC. They lock each file as they
download it, so the others wait instead of downloading it again. Later pods find the checkpoint in
the cache and skip the download, but still contact Hugging Face at startup, so keep the token. The
weights no longer use ephemeral storage, so the workers' ephemeral-storage requests can come down.
The same PVC also serves the [benchmark](#benchmark) Job.

## Smoke Test

Forward the frontend port:

```bash
kubectl port-forward svc/${DGD}-frontend 8000:8000 -n ${NAMESPACE}
```

Send a request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/nemotron-3.5-super-vl-120b-a12b","messages":[{"role":"user","content":"Write a one-sentence readiness check."}],"max_tokens":64}'
```

The model reasons before it answers. The deployment parses reasoning with `nemotron_v3` and tool
calls with `qwen3_coder`.

## Multimodal Workloads

The manifests serve text, image, and video requests. They set these multimodal options, which
NIM Factory image and video accuracy testing used:

- `--mm-ipc-gpu-memory-gb 10` on every worker reserves GPU memory for passing multimodal inputs
  between vLLM processes.
- `DYN_TCP_MAX_MESSAGE_SIZE=2147483648` and `DYN_MM_MAX_DATA_URL_MB=1024` on the frontend and
  every worker, and `DYN_HTTP_BODY_LIMIT_MB=1024` on the frontend, raise the request size limits
  for large images and videos.
- `DYN_MM_VIDEO_NUM_FRAMES=256` on every worker samples up to 256 frames from each video, in
  place of the default 32. If you add `--frontend-decoding`, set it on the frontend too.
- The disaggregated manifest also sets `DYN_TCP_REQUEST_TIMEOUT=120` on the frontend and every
  worker, and `"kv_lease_duration":2400` in the `NixlConnector` settings of `KV_TRANSFER_CONFIG`
  on the prefill and decode workers. A large inline video can take longer than the default 5 s
  request timeout to reach a prefill worker, and the decode worker reloads each video before it
  pulls KV from prefill, which can take minutes under load. Prefill releases unread KV blocks
  after 30 s by default, and decode then generates from stale KV.

The 2400 s lease covers the longest KV pull wait seen in Video-MME testing, about 1,180 s; raise
it if your decode queue runs longer. Prefill holds the KV blocks of abandoned requests for the
whole lease. See [#16155](https://github.com/ai-dynamo/dynamo/issues/16155) and
[vllm-project/vllm#61229](https://github.com/vllm-project/vllm/issues/61229).

### Reproducing the Benchmark Results

The reported performance results come from a text-only workload and were measured without these
multimodal options. These steps restore the text-only settings but not the measured release: the
results come from the 1.7.0 images, and these manifests use 1.7.1. To restore the text-only
settings, remove these settings from the manifest before you deploy:

- On every worker, the `--mm-ipc-gpu-memory-gb` argument and its `"10"` value.
- On the frontend and every worker, `DYN_TCP_MAX_MESSAGE_SIZE`, `DYN_MM_MAX_DATA_URL_MB`, and, on
  the frontend, `DYN_HTTP_BODY_LIMIT_MB`.
- On every worker, `DYN_MM_VIDEO_NUM_FRAMES`.
- On the disaggregated target, `DYN_TCP_REQUEST_TIMEOUT` on the frontend and every worker, and
  `"kv_lease_duration":2400` from both `NixlConnector` settings.

Dropping `--mm-ipc-gpu-memory-gb` returns the GPU memory it reserves, which the benchmark runs
left to the KV cache. There are no performance results for image and video requests.

## Benchmark

Use the SWE-bench Pro trace-replay workflow in
[`perf/README.md`](https://github.com/ai-dynamo/dynamo/blob/main/recipes/nemotron-3.5-super-vl-120b-a12b/perf/README.md).
Set `ENDPOINT` in `perf.yaml` to `http://${DGD}-frontend:8000`. The benchmark Job reads the trace
and tokenizer from the `shared-model-cache` PVC, which these recipes do not create. Create it from
the open-source recipe's
[`model-cache`](https://github.com/ai-dynamo/dynamo/tree/main/recipes/nemotron-3.5-super-vl-120b-a12b/model-cache)
manifests before running the Job.

For synthetic throughput tests, each manifest carries a commented `--speculative-config` value that
fixes the MTP acceptance length at 4.06. The default value uses natural acceptance; use it for
accuracy and production traffic.

## Notes

- The disaggregated workers set `VLLM_SSM_CONV_STATE_LAYOUT=DS`. NIXL needs this layout to transfer
  the Mamba convolution state between prefill and decode.
- In the disaggregated target, only the prefill workers offload KV cache to CPU. Their capacity is
  set by `cpu_bytes_to_use` inside the `MultiConnector` configuration in `KV_TRANSFER_CONFIG`. Don't
  add `--kv-offloading-size` to those workers; it replaces the `MultiConnector` configuration. The
  decode workers use `NixlConnector` alone.
