<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron 3.5 Super VL Certified Recipe

Deploy `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` with vLLM on B200 or H200 GPUs, using
the Dynamo 1.8.0 enterprise images `dynamo-frontend-enterprise` and `vllm-runtime-enterprise`. The
recipes are tuned for agentic coding traffic like the SWE-bench Pro trace: long, multi-turn
prompts with high prefix reuse.

Each worker pod runs vLLM's native gRPC server (`vllm-rs serve`) as its main container and the
Dynamo vLLM sidecar as a native sidecar, an init container named `runtime` with
`restartPolicy: Always`. The sidecar registers the engine with Dynamo and forwards requests to it
over gRPC.

See the [recipe page](https://docs.nvidia.com/dynamo/dev/recipes/nemotron-3-5-super-vl) and pick
**B200 Certified** or **H200 Certified** for certification results.

The open-source recipes for this model, including other GPUs and TensorRT-LLM, are in
[`recipes/nemotron-3.5-super-vl-120b-a12b`](https://github.com/ai-dynamo/dynamo/tree/main/recipes/nemotron-3.5-super-vl-120b-a12b).

## Targets

| Manifest | GPUs | Topology | Parallelism | Speculative decoding | Context length |
|----------|-----:|----------|-------------|----------------------|---------------:|
| [`vllm/agg-b200-swebenchpro`](vllm/agg-b200-swebenchpro/deploy.yaml) | 4 | 4 aggregated workers | TP1 per worker | MTP, 5 draft tokens | 1M |
| [`vllm/disagg-b200-swebenchpro`](vllm/disagg-b200-swebenchpro/deploy.yaml) | 5 | 3 prefill and 2 decode workers | TP1 per worker | MTP, 5 draft tokens | 1M |
| [`vllm/disagg-h200-swebenchpro`](vllm/disagg-h200-swebenchpro/deploy.yaml) | 2 | 1 prefill and 1 decode worker | TP1 per worker | MTP, 5 draft tokens | 1M |

All targets use NVFP4 weights, an FP8 KV cache, Mamba prefix caching, CPU KV cache offload on
each aggregated and prefill worker (200 GiB on B200, 400 GiB on H200), and the KV router with
session affinity. H200 has no native NVFP4, so its MoE runs on Marlin. The disaggregated targets
transfer KV cache between workers with NIXL over UCX on RDMA.

## Prerequisites

- A Kubernetes cluster with the Dynamo platform installed from the enterprise Helm chart, release
  1.8.0. See
  [Dynamo Enterprise Certified Recipes](../README.md#prerequisites).
- 4 B200 GPUs for the aggregated target, 5 B200 GPUs for the B200 disaggregated target, or 2 H200
  GPUs for the H200 disaggregated target.
- Nodes with room for each worker pod: on B200, 20 CPUs, 336 GiB of memory, and 100 GiB of
  ephemeral storage; on H200, 20 CPUs, 128 GiB of ephemeral storage, and 440 GiB of memory for
  the prefill worker or 336 GiB for the decode worker. These totals include the sidecar's 4 CPUs
  and 8 GiB. The checkpoint downloads into the ephemeral storage.
- Room for 16 CPUs and 16 GiB of memory for the frontend pod.
- For the disaggregated targets, an RDMA device plugin that exposes `rdma/shared_hca`.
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
PVC is needed. Allow time for the download on first start; the startup probe waits up to 1 hour on
B200 and 4 hours on H200.

To deploy the aggregated target:

```bash
export DGD=super-3-5-vllm-b200-agg-swebenchpro
kubectl apply -f recipes/certified/nemotron-3.5-super-vl-120b-a12b/vllm/agg-b200-swebenchpro/deploy.yaml -n ${NAMESPACE}
```

To deploy the B200 disaggregated target:

```bash
export DGD=super-3-5-vllm-b200-disagg-swebenchpro
kubectl apply -f recipes/certified/nemotron-3.5-super-vl-120b-a12b/vllm/disagg-b200-swebenchpro/deploy.yaml -n ${NAMESPACE}
```

To deploy the H200 disaggregated target:

```bash
export DGD=super-3-5-vllm-h200-disagg-certified
kubectl apply -f recipes/certified/nemotron-3.5-super-vl-120b-a12b/vllm/disagg-h200-swebenchpro/deploy.yaml -n ${NAMESPACE}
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
directory in both the `main` and `runtime` containers:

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

The manifests serve text and image requests. Video input is disabled on every worker with
`--limit-mm-per-prompt '{"video": {"count": 0, "allow_embeds": false}}'`. They set these
options for large image requests:

- `DYN_TCP_MAX_MESSAGE_SIZE=2147483648`, `DYN_MM_MAX_DATA_URL_MB=1024`, and
  `DYN_HTTP_BODY_LIMIT_MB=1024` on the frontend, and `DYN_TCP_MAX_MESSAGE_SIZE` and
  `DYN_MM_MAX_DATA_URL_MB` on every sidecar, raise the request size limits.
- `VLLM_HTTP_MAX_REQUEST_BODY_SIZE=268435456` on every engine raises vLLM's request body limit
  to 256 MiB.
- The H200 manifest also sets `DYN_TCP_REQUEST_TIMEOUT=120` on the frontend and every sidecar,
  and `"kv_lease_duration":2400` in the `NixlConnector` settings of `KV_TRANSFER_CONFIG` on the
  prefill and decode workers. Prefill otherwise releases unread KV blocks after 30 s, and a
  decode worker that is slow to pull them then generates from stale KV. The longer lease reduces
  this risk but does not eliminate it. Prefill holds the KV
  blocks of abandoned requests for the whole lease. See
  [#16155](https://github.com/ai-dynamo/dynamo/issues/16155) and
  [vllm-project/vllm#61229](https://github.com/vllm-project/vllm/issues/61229).

The performance results were measured on the NIM LLM 2.2.0 release candidate image, which carries
the same vLLM runtime as `vllm-runtime-enterprise:1.8.0`, with the manifests as given apart from the
synthetic `--speculative-config` value described under [Benchmark](#benchmark). There are no performance
results for image requests.

## Benchmark

Use the SWE-bench Pro trace-replay workflow in
[`perf/README.md`](https://github.com/ai-dynamo/dynamo/blob/main/recipes/nemotron-3.5-super-vl-120b-a12b/perf/README.md).
Set `ENDPOINT` in `perf.yaml` to `http://${DGD}-frontend:8000`. The benchmark Job reads the trace
and tokenizer from the `shared-model-cache` PVC, which these recipes do not create. Create it from
the open-source recipe's
[`model-cache`](https://github.com/ai-dynamo/dynamo/tree/main/recipes/nemotron-3.5-super-vl-120b-a12b/model-cache)
manifests before running the Job.

For synthetic throughput tests, each manifest carries a commented `--speculative-config` value that
fixes the MTP acceptance length at 4.06 (4.063 on H200). The default value uses natural
acceptance; use it for accuracy and production traffic.

## Notes

- The disaggregated workers set `VLLM_SSM_CONV_STATE_LAYOUT=DS`. NIXL needs this layout to transfer
  the Mamba convolution state between prefill and decode.
- In the disaggregated targets, only the prefill workers offload KV cache to CPU. Their capacity is
  set by `cpu_bytes_to_use` inside the `MultiConnector` KV transfer configuration. Don't add
  `--kv-offloading-size` to those workers; it replaces the `MultiConnector` configuration. The
  decode workers use `NixlConnector` alone.
