<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

This recipe references an upstream third-party vLLM container image. NVIDIA does not publish or distribute this image. Users should review the upstream image’s open-source license and codec terms before use or redistribution.

# Qwen3.8-Flash-Next Recipes

Recipes for [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) on Dynamo + vLLM.

Qwen3.8-Flash-Next is a multimodal, ultra-sparse Mixture-of-Experts model with 125B total parameters
(including an additional 51B N-gram embedding table) and 6B active parameters per token. The
checkpoint used here is the [Inferact NVFP4 quantization](https://huggingface.co/Inferact/Qwen3.8-Flash-Next-NVFP4)
(~130 GB VRAM minimum). The architecture combines four ideas:

- **GDN + QSA**: three of every four layers use Gated DeltaNet (linear attention with a compact
  recurrent state); the fourth uses Qwen Sparse Attention for precise long-range retrieval.
- **Gated Residual**: four residual branches dynamically control cross-layer reads and writes.
- **N-gram Embedding**: a 51B lookup memory that can be asynchronously offloaded to host RAM,
  adding capacity with little per-token compute.
- **MTP**: built-in Multi-Token Prediction module for speculative decoding.

The checkpoint natively supports 262,144 tokens (extensible to 1M with YaRN). Weights are NVFP4.

## Configurations

For two ARM64 nodes, use the [GB300 agentic deployment](#gb300-agentic-deployment).
For B200, choose a profile below and follow the [quick start](#quick-start).

Dynamo + vLLM deployment profiles for the B200 agentic workload (Mooncake trace: 64K median ISL / 400 median OSL, constructed for ~90% prefix reuse):

|                          | B200 Aggregated (4-GPU)                      | B200 Aggregated (8-GPU)                         | B200 Aggregated (12-GPU)                        | B200 Disaggregated (1P1D)                       | B200 Disaggregated (2P1D)                       |
| ------------------------ | -------------------------------------------- | ------------------------------------------------ | ------------------------------------------------ | ------------------------------------------------ | ------------------------------------------------ |
| **GPU** (per worker)     | 4x B200                                      | 4x B200 (×2 workers)                             | 4x B200 (×3 workers)                             | 4x B200 prefill + 4x B200 decode                | 8x B200 prefill + 4x B200 decode                |
| **Total GPUs**           | 4                                            | 8                                                | 12                                               | 8 (1P1D)                                        | 12 (2P1D)                                        |
| **Nodes**                | 1                                            | 1                                                | 1                                                | 1 (colocation preferred)                         | 1–3 (preferred affinity)                          |
| **Mode**                 | Aggregated                                   | Aggregated (2 replicas)                           | Aggregated (3 replicas)                           | Prefill/decode disaggregated                    | Prefill/decode disaggregated                    |
| **Framework**            | vLLM                                         | vLLM                                            | vLLM                                            | vLLM                                            | vLLM                                            |
| **Precision**            | NVFP4 weights                               | NVFP4 weights                                  | NVFP4 weights                                  | NVFP4 weights                                  | NVFP4 weights                                  |
| **Parallelism**          | TP4 + expert parallel                        | TP4 + expert parallel (×2)                       | TP4 + expert parallel (×3)                       | TP4 + expert parallel, both roles              | TP4 + expert parallel, both roles              |
| **Routing**              | KV-aware                                     | KV-aware                                        | KV-aware                                        | KV-aware                                        | KV-aware                                        |
| **Speculative decoding** | MTP3                                         | MTP3                                            | MTP3                                            | MTP3                                            | MTP3                                            |
| **Context length**       | 262,144                                      | 262,144                                          | 262,144                                          | 262,144                                          | 262,144                                          |
| **N-gram embedding**     | Offloaded to host RAM                        | Offloaded to host RAM                           | Offloaded to host RAM                           | Offloaded to host RAM                           | Offloaded to host RAM                           |
| **KV transfer**          | —                                            | —                                                | —                                                | NIXL over UCX (rc_x + rc + cuda_copy + cuda_ipc) via InfiniBand RDMA | NIXL over UCX (rc_x + rc + cuda_copy + cuda_ipc) via InfiniBand RDMA |
| **Prefix caching**       | Enabled                                      | Enabled                                          | Enabled                                          | Enabled                                          | Enabled                                          |
| **RDMA devices**         | —                                            | —                                                | —                                                | `rdma/rdma_shared_device_a: 4` per worker      | `rdma/rdma_shared_device_a: 4` per worker      |
| **hostIPC**              | —                                            | —                                                | —                                                | Not required (RDMA handles cross-pod transfer)  | Not required (RDMA handles cross-pod transfer)  |
| **Prefill `--max-num-seqs`** | —                                         | —                                                | —                                                | 32 (reduced from 256 to avoid prefill OOM)      | 32 (reduced from 256 to avoid prefill OOM)      |

## Supported features

- Modalities: **Text + Image + Video** (multimodal)
- Reasoning (`qwen3` reasoning parser)
- Tool calling (`qwen3_coder` tool-call parser)
- MTP3 speculative decoding
- N-gram embedding offload to host memory
- Expert parallelism
- KV-aware routing and prefix caching
- PD disaggregation

## Prerequisites

The following prerequisites and quick start apply to B200. For GB300, use the
[separate prerequisites](#gb300-prerequisites) and pinned download Job.

1. **Dynamo Platform installed** — see [Kubernetes Deployment Guide](../../docs/fern/pages/kubernetes/getting-started/quickstart.mdx).
2. **vLLM image**: `vllm/vllm-openai:qwen38-flash-next` — a model-specific vLLM build with GDN/QSA
   kernels. `ai-dynamo` is pip-installed at pod startup.
3. **Hugging Face access** to `Inferact/Qwen3.8-Flash-Next-NVFP4`.
4. **Host memory**: ≥ 51 GB per worker for N-gram embedding offload (`VLLM_PLE_CPU_OFFLOAD=1`).
5. **RDMA device plugin** (disaggregated only): The disagg manifests request
   `rdma/rdma_shared_device_a` resources. Install an RDMA device plugin on your
   cluster and adjust the resource name to match (e.g. `rdma/ib` on other setups).
   See the [Dynamo RDMA Setup](../../docs/fern/pages/kubernetes/installation/rdma-setup/overview.md)
   guide. Without it, disagg pods will remain Pending.

## Quick Start

### 1. Create namespace and secret

```bash
export NAMESPACE=your-namespace
kubectl create namespace ${NAMESPACE}
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN="your-token" \
  -n ${NAMESPACE}
```

### 2. Create storage

> [!NOTE]
> Edit `model-cache/model-cache.yaml` and set `storageClassName` to a ReadWriteMany storage class
> available on the target cluster — `kubectl get storageclass` lists the candidates. The default
> value is `"your-storage-class-name"` (a placeholder) and must be replaced before applying.

```bash
kubectl apply -f model-cache/model-cache.yaml -n ${NAMESPACE}
```

The PVC must be `Bound` before proceeding to the model download step:

```bash
kubectl wait --for=jsonpath='{.status.phase}'=Bound pvc/model-cache -n ${NAMESPACE} --timeout=300s
```

### 3. Download the model

> [!IMPORTANT]
> The model-download Job mounts the `model-cache` PVC. Ensure the PVC is `Bound` (step 2) before
> applying the Job — if the PVC is still `Pending`, the Job will fail.

```bash
kubectl apply -f model-cache/model-download.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Complete job/model-download -n ${NAMESPACE} --timeout=7200s
```

The Job sets `HF_HOME=/model-cache`, so the checkpoint lands in the PVC's Hugging Face cache; each
worker passes the repo id (`Inferact/Qwen3.8-Flash-Next-NVFP4`) to `--model` and resolves the weights
from there.

> [!NOTE]
> The containers run as `runAsUser: 0` because the cached weight files are root-owned while the image
> defaults to a non-root uid.
>
> [!WARNING]
> The NVFP4 checkpoint is ~130 GiB. First-load time is bounded by the storage backend, not the GPUs.
> The startup probe budgets 60 minutes per worker; raise it if your storage is slower.

### 4. Deploy

```bash
# 4-GPU aggregated (1 worker × TP4)
kubectl apply -f vllm/agg-b200-agentic/deploy.yaml -n ${NAMESPACE}

# 8-GPU aggregated (2 workers × TP4)
kubectl apply -f vllm/agg-b200-agentic-8gpu/deploy.yaml -n ${NAMESPACE}

# 12-GPU aggregated (3 workers × TP4)
kubectl apply -f vllm/agg-b200-agentic-12gpu/deploy.yaml -n ${NAMESPACE}

# 8-GPU disaggregated (1P1D, InfiniBand RDMA)
kubectl apply -f vllm/disagg-b200-agentic/deploy.yaml -n ${NAMESPACE}
```

### 5. Smoke test

```bash
kubectl port-forward svc/qwen38fn-agg-b200-agentic-frontend 8000:8000 -n ${NAMESPACE} &
```

#### Text

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Inferact/Qwen3.8-Flash-Next-NVFP4",
    "messages": [{"role": "user", "content": "Explain how Gated DeltaNet and Qwen Sparse Attention complement each other."}],
    "max_tokens": 256
  }'
```

A correct response should explain that GDN maintains a compact recurrent summary, while QSA
selectively retrieves important regions from the full token history.

#### Tool calling

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Inferact/Qwen3.8-Flash-Next-NVFP4",
    "messages": [{"role": "user", "content": "What is the weather in San Francisco?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string", "description": "City name"}},
          "required": ["location"]
        }
      }
    }],
    "max_tokens": 300
  }' | python3 -m json.tool
```

Expected: `choices[0].message.tool_calls[0].function.name` is `get_weather` and `finish_reason` is `tool_calls`.

#### Image input

```bash
# Download a sample image
curl -s -o /tmp/test.png https://upload.wikimedia.org/wikipedia/commons/thumb/2/2f/Google_2015_logo.svg/250px-Google_2015_logo.svg.png
IMAGE_B64=$(base64 -w0 /tmp/test.png)

# Send multimodal request
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"Inferact/Qwen3.8-Flash-Next-NVFP4\", \"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMAGE_B64}\"}}, {\"type\": \"text\", \"text\": \"Describe this image in one sentence.\"}]}], \"max_tokens\": 128}"
```

#### Video input

```python
from openai import OpenAI
import base64

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")

with open("sample.mp4", "rb") as f:
    video_b64 = base64.b64encode(f.read()).decode("utf-8")

response = client.chat.completions.create(
    model="Inferact/Qwen3.8-Flash-Next-NVFP4",
    messages=[{
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{video_b64}"}},
            {"type": "text", "text": "What do you see in this video? Describe briefly."}
        ]
    }],
    max_tokens=256,
)
print(response.choices[0].message.content)
```

A correct response should describe the visual content of the video frames.

## GB300 Agentic Deployment

The [eight-GPU deployment](vllm/agg-gb300-agentic-8gpu/deploy.yaml) runs two independent workers.
Each worker keeps tensor parallelism within one node. The frontend routes text requests using KV events
from both workers. This target covers aggregated text serving only.

| Setting | GB300 agentic |
| --- | --- |
| Nodes and GPUs | 2 ARM64 nodes, each with 4 NVLink-connected GB300 GPUs |
| Runtime | Dynamo 1.4.2, model-specific vLLM `0.1.dev20073+g8e685d198` |
| Checkpoint | [Inferact NVFP4 at `103a7608`](https://huggingface.co/Inferact/Qwen3.8-Flash-Next-NVFP4/tree/103a7608316173ca6edd49929544244de7ffda70), host N-gram offload |
| Parallelism | 2 × TP4 with expert parallelism |
| Speculative decoding | Built-in MTP, 3 draft tokens, normal acceptance |
| KV cache | Prefix caching, hybrid cache manager, ZMQ publication and event-driven routing |
| Context | 262,144 tokens per request |
| Per-worker limits | 128 sequences, 8,192 batched tokens, GPU memory utilization 0.74 |

The lower memory and batch limits leave room for long prefill activations. The B200 settings ran
out of memory on GB300 during the initial replay.

### GB300 Prerequisites

- Install the [Dynamo platform](../../docs/fern/pages/kubernetes/getting-started/quickstart.mdx) with the `nvidia.com/v1beta1` operator.
  Use nodes labeled `kubernetes.io/arch=arm64` and `nvidia.com/gpu.product=NVIDIA-GB300`.
  The pods tolerate the `nvidia.com/gpu` and `kubernetes.io/arch` NoSchedule taints.
- Reserve 32 CPU cores, 750 GiB of host memory and 20 GiB of ephemeral storage per worker.
  Allow for the operator's 64 GiB shared memory volume and up to 48 GiB of memory-backed `/tmp`
  within each worker's memory budget. The frontend needs 12 cores and 48 GiB. Reserve another
  12 cores and 24 GiB on its node for AIPerf. The download Job requests 4 cores and 8 GiB.
- Allow access to the public checkpoint, Docker Hub, PyPI and Debian package repositories.
  The pinned ARM64 image includes the Qwen kernels. Each serving container installs `ai-dynamo==1.4.2`
  at startup and reads the checkpoint offline. No Hugging Face secret is required.
- Use Bash, Python 3, `kubectl`, Git LFS and gzip. Allow the client to reach the frontend on port 8000
  and both worker metrics endpoints on port 9090.

### Deploy and check prefix reuse

Run from `recipes/qwen3.8-flash-next`. Set `storageClassName` in [model-cache-gb300.yaml](model-cache/model-cache-gb300.yaml)
to a writable ReadWriteMany storage class. Skip namespace or claim creation if they already exist.
An existing `shared-model-cache` claim needs at least 225 GiB free for a new snapshot and results.

```bash
export NAMESPACE=qwen38fn-gb300
kubectl create namespace "$NAMESPACE"
kubectl apply -n "$NAMESPACE" -f model-cache/model-cache-gb300.yaml
bash gb300.sh download
```

The [GB300 download Job](model-cache/model-download-gb300.yaml) checks file sizes and LFS hashes
and verifies offline lookup under `qwen38fn-gb300/hub` on the PVC. Reuse this directory on subsequent
deployments. The B200 Job uses a different claim. The frontend mounts the verified snapshot read-only for offline tokenizer lookup with Dynamo 1.4.2.

```bash
kubectl apply -n "$NAMESPACE" -f vllm/agg-gb300-agentic-8gpu/deploy.yaml
kubectl wait -n "$NAMESPACE" --for=condition=Ready dgd/qwen38fn-gb300-agg --timeout=90m
bash gb300.sh smoke
```

The smoke test waits for the model ID and streams two long prompts concurrently.
It repeats each prompt until it reuses at least one cached token. The test allows up to six
repeats per prompt and waits two seconds between attempts.
Each response must contain generated text or reasoning and report four completion tokens.
The measured repeats reused 49,600 of 51,262 prompt tokens each.

Continue with the [GB300 replay and KV event checks](perf/README.md#gb300-agentic-replay).
To release the serving GPUs after collecting results, delete only this deployment and its two Services.
The PVC retains the weights and results.

```bash
kubectl delete -n "$NAMESPACE" -f vllm/agg-gb300-agentic-8gpu/deploy.yaml
```

## Optimization targets

| Workload | Median ISL | Median OSL | Trace prefix reuse | User output tok/s |
| -------- | ---------- | ---------- | ----------------- | ----------------- |
| Agentic  | 64k        | 400        | 90%               | 50              |

## Performance results

All profiles use the 3,541-request Mooncake agentic trace (15% subset) and three-token MTP with
normal acceptance. The trace targets 90% prefix reuse. The table shows measured cache hits.
B200 was measured at concurrency 24. GB300 used a different concurrency and node layout, so these
results compare serving configurations rather than isolated GPU performance.

| Recipe               | SKU  | Workers | GPUs | Concurrency | System output tok/s | Per-GPU tok/s | User output tok/s (P50) | TTFT P50 (ms) | TTFT P90 (ms) | ITL P50 (ms) | ITL P90 (ms) | Prefix cache hit |
|----------------------|------|---------|------|-------------|---------------------|---------------|-------------------------|---------------|---------------|--------------|--------------|-----------------|
| Aggregated (15% subset) | B200 | 1 (TP4)  | 4  | 24 | 1,830  | 457.4 | 102.8 | 329 | 1,851 | 9.7 | 15.1 | 67.9% |
| Aggregated (15% subset) | B200 | 2 (TP4×2) | 8  | 24 | 2,474  | 309.3 | 127.6 | 339 | 1,306 | 7.8 | 12.8 | 73.1% |
| Aggregated (15% subset) | B200 | 3 (TP4×3) | 12 | 24 | 2,857  | 238.1 | 144.5 | 325 | 1,110 | 6.9 | 11.3 | 74.5% |
| Disaggregated (15% subset) | B200 | 1P+1D (TP4×2) | 8  | 24 | 2,641  | 330.2 | 132.8 | 452 | 3,467 | 7.5 | 9.1 | 73.4% |
| Disaggregated 2P1D (15% subset) | B200 | 2P+1D (TP4×3) | 12 | 24 | 2,735  | 227.9 | 133.4 | 407 | 1,165 | 7.5 | 8.9 | 77.2% |
| Aggregated (15% subset) | GB300 | 2 (TP4×2) | 8 | 98 | 3,784.22 | 473.03 | 50.97 | 714.12 | 3,291.03 | 19.62 | 49.08 | 75.01% |

At concurrency 98, 3,411 requests succeeded and 130 exceeded the context limit. There were no other errors.
See the [GB300 performance and request breakdown](perf/README.md#measured-gb300-performance).

> **Note:** The 8-GPU B200 aggregated recipe uses 2 workers (2×TP4) on a single node. Per-GPU throughput is lower (309 vs 458 tok/s/GPU) because the ultra-sparse model (6B active) is already compute-light — adding more workers improves aggregate throughput (+35%) and prefix cache hit rate (+5pp) but doesn't scale linearly due to shared memory bandwidth. ITL improves from 9.7 to 7.8 ms with more GPU resources per request.
>
> **Disaggregated** uses 1 prefill (TP4) + 1 decode (TP4) on a single node with InfiniBand RDMA for KV transfer (~18 GB/s avg). Prefill `--max-num-seqs` is reduced to 32 (from 256) to avoid OOM on large 260K-token prompts with only 4 GPUs. Disagg 1P1D throughput (2,641 tok/s) is 7% faster than 8-GPU agg (2,474 tok/s) for this short-output agentic workload.
>
> **12-GPU comparison**: At 12 GPUs, aggregated (3×TP4, 2,857 tok/s) beats disaggregated 2P1D (2,735 tok/s) by 4.5% on throughput and 20% on TTFT p50. The crossover happens because 3 independent agg workers have no KV transfer overhead, while 2P1D pays RDMA transfer cost on every request. Disagg wins on ITL p90 (8.9ms vs 11.3ms, -21%) and cache hit (77.2% vs 74.5%, +2.7pp).

## Configuration notes

Non-obvious knobs, all already set in the manifest:

- **N-gram embedding offload.** `VLLM_PLE_CPU_OFFLOAD=1` keeps the 51B N-gram lookup memory in host
  RAM and asynchronously prefetches the required rows. Requires ≥ 51 GB host memory per worker.
- **GDN state layout.** `VLLM_SSM_CONV_STATE_LAYOUT=DS` sets the Gated DeltaNet state layout. This
  MUST match across all workers (prefill and decode) in disaggregated mode.
- **Hybrid KV cache manager.** `--no-disable-hybrid-kv-cache-manager` is required because the model
  mixes GDN (linear attention) and QSA (full attention) layers with different KV layouts.
- **Multimodal.** `--enable-multimodal` enables the vision encoder for image inputs. The model
  supports text + image; omit this flag only for text-only workloads to save VRAM.
- **Context length.** `--max-model-len 262144` is the checkpoint's native context. vLLM uses this
  value by default when `--max-model-len` is omitted. To extend to 1M tokens, enable static YaRN:
  add `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and
  `--hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144}}'`
  with `--max-model-len 1000000`. Evaluate shorter-context quality before using YaRN as the default.
- **Expert parallelism.** `--enable-expert-parallel` distributes MoE experts across TP ranks to
  improve throughput on the 6B-active / 125B-total sparse model.
- **MTP3 speculative decoding.** `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`
  uses the built-in Multi-Token Prediction module for 3 draft tokens per step.
- **Event-driven KV routing.** Workers publish KV events (`--kv-events-config` over ZMQ), and the
  frontend uses `--router-mode kv --router-kv-events` for prefix-cache-aware routing.
- **Image.** `vllm/vllm-openai:qwen38-flash-next` is a model-specific vLLM build with GDN/QSA kernels.
  `ai-dynamo==1.4.2` is pip-installed at pod startup because the upstream image does not ship dynamo.
  The B200 image digest starts with `0aea30240f3e` and the ARM64 GB300 digest starts with `3b0e188ffceb`.
- **Runtime version override.** `runtimeVersionOverride: "1.4.2"` is required on each component
  when using a non-semver image tag (e.g. `qwen38-flash-next`). The DGD operator uses this to
  determine API compatibility.
- **SYS_RESOURCE capability.** `capabilities.add: ["IPC_LOCK", "SYS_RESOURCE"]` is required for
  `ulimit -l unlimited` to work inside the container (needed for large pinned memory allocations).
- **Disaggregated KV transfer over InfiniBand RDMA.** The disagg recipe uses
  `UCX_TLS=rc_x,rc,cuda_copy,cuda_ipc` with `rdma/rdma_shared_device_a: 4` resource requests
  on both worker pods. The RDMA resource name (`rdma/rdma_shared_device_a`) is
  cluster-specific — adjust to match your device plugin (e.g. `rdma/ib` on other
  clusters). See the [Dynamo RDMA Setup](../../docs/fern/pages/kubernetes/installation/rdma-setup/overview.md)
  guide for configuration details. This achieves ~18 GB/s avg KV transfer throughput
  (peak 42 GB/s) without `hostIPC`.
  NCCL is configured with `NCCL_IB_DISABLE=0`, `NCCL_IB_HCA=mlx5`, `NCCL_NET_GDR_LEVEL=5`
  to enable InfiniBand for intra-pod TP communication as well.
  **No `hostIPC`** is needed — Kubernetes pod isolation prevents cross-pod CUDA IPC (NVLink),
  so `cuda_ipc` in `UCX_TLS` is only used for intra-pod transfers; cross-pod KV transfer
  uses InfiniBand RDMA (`rc_x,rc`).
- **Async scheduling (disagg).** Async scheduling is enabled (default vLLM behavior). The GDN
  hybrid model race with NIXL RDMA writes (vLLM #42182, #37285, fixed in vLLM 0.26.0) was not
  observed with `--max-num-seqs 32` on prefill. If 500 errors appear, add
  `--no-async-scheduling` to both workers as a workaround. See the Qwen3.5-122B recipe for
  details on the race condition.
- **Prefill `--max-num-seqs 32` (disagg only).** Reduced from 256 (B200 aggregated mode) to
  avoid OOM on the prefill worker. In disagg mode, the prefill worker has only 4 GPUs (vs 4 GPUs
  per worker in agg, but agg can use multiple workers for a total of 8 or 12) and must hold large prefill activations for 260K-token prompts. With `--gpu-memory-utilization
  0.90` and ~133 GB KV cache, there is limited headroom for large GDN prefill activations.
  The decode worker keeps `--max-num-seqs 256` since decode is memory-light per request.
- **kv_role.** Prefill uses `kv_producer`, decode uses `kv_consumer` (not `kv_both`). This is more
  precise than `kv_both` on both workers and matches the GLM-5.3-Flash pattern.
- **Parser compatibility.** `--dyn-tool-call-parser qwen3_coder` is used instead of `qwen3_xml`
  because `qwen3_xml` is not available in `ai-dynamo==1.4.2`. `--reasoning-parser` (vLLM engine)
  is omitted; only `--dyn-reasoning-parser qwen3` (Dynamo frontend) is used, matching the
  Qwen3.8-2.4T pattern.
- **No `--enable-auto-tool-choice`.** This vLLM arg is not recognized by the `dynamo.vllm` wrapper
  and causes a startup error. Tool calling works via `--dyn-tool-call-parser` only.

## Checkpoint variants

This recipe uses the [Inferact NVFP4 quantization](https://huggingface.co/Inferact/Qwen3.8-Flash-Next-NVFP4)
(~130 GB VRAM minimum), which is the default variant in the upstream [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next).
NVFP4 exploits B200's native FP4 tensor cores for ~2× weight compression vs FP8.

Alternative checkpoints (not covered by this recipe):

| Variant | Checkpoint | VRAM min | Notes |
| ------- | ---------- | -------- | ----- |
| **NVFP4** (default) | `Inferact/Qwen3.8-Flash-Next-NVFP4` | 130 GB | Inferact quantized, per-layer embeddings in NVFP4 |
| FP8 | `Qwen/Qwen3.8-Flash-Next-FP8` | 250 GB | Official dynamic FP8, blockwise weight quantization |
| BF16 | `Qwen/Qwen3.8-Flash-Next` | 423 GB | Official BF16 checkpoint |

To switch the B200 deployment to FP8, change `--model` and `model-download.yaml` to `Qwen/Qwen3.8-Flash-Next-FP8`.
No `--quantization` flag is needed — vLLM auto-detects from the checkpoint config.

## Limitations

- **B200 disaggregated throughput** — the disagg recipe (2,641 tok/s) is ~7% faster than 8-GPU
  agg (2,474 tok/s) for this short-output agentic workload (400 OSL, 90% cache reuse). Disagg
  wins more on decode-heavy workloads with longer outputs and lower cache reuse.
- **Node layout.** The B200 aggregated profiles target one node. B200 disaggregated profiles use
  preferred pod affinity. The 2P1D profile can place its two prefill workers and one decode worker
  on one to three nodes. GB300 runs one TP4 worker on each of two nodes.
- **N-gram offload on NVIDIA only** — the asynchronous host-memory offload currently runs on
  NVIDIA devices only.
- **B200 vLLM version** — the `qwen38-flash-next` image is built from a vLLM 0.29.0+ development
  branch; it is not aligned with the vLLM release shipped in dynamo's standard container build.
- **Upstream images.** Both B200 and GB300 serving containers install `ai-dynamo==1.4.2` with pip
  at startup. On B200, this adds about 30 seconds to a cold start.
- **No persistent compile cache.** Both deployments store the vLLM compile cache in `emptyDir`.
  Replacing a worker pod discards its cache. On B200, compilation and CUDA graph capture take
  about five minutes on a cold start. A persistent cache can reduce B200 restart time to about
  30 seconds, but the B200 recipe omits it because of stability issues.
