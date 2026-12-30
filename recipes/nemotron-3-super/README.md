<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron-3-Super Recipes

Recipes for **nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4** (B200 and GB300) and **nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8** (H200) — a ~120B hybrid Mamba/Attention/MoE model (~12B active).

Choose chat or agentic on B200, H200 or GB300. Both [GB300 profiles](#gb300-deployment) run on two ARM64 nodes with four GPUs each.

## Configurations

|                          | B200 chat                    | H200 chat                     | B200 agentic                 | H200 agentic                 | GB300 agentic                     | GB300 chat                            |
|--------------------------|------------------------------|-------------------------------|------------------------------|------------------------------|-----------------------------------|---------------------------------------|
| **GPU** (per worker)     | 4× B200                      | 4× H200                       | 4× B200                      | 4× H200                      | 4× GB300                          | 4× GB300                              |
| **Mode**                 | aggregated                   | aggregated                    | aggregated                   | aggregated                   | aggregated                        | aggregated                            |
| **Framework**            | vLLM 0.21.0                  | vLLM 0.21.0                   | vLLM 0.21.0                  | vLLM 0.21.0                  | vLLM 0.35.0                       | vLLM 0.35.0                           |
| **Precision**            | NVFP4 + FP8 KV               | FP8 + FP8 KV                  | NVFP4 + FP8 KV               | FP8 + FP8 KV                 | NVFP4 + FP8 KV                    | NVFP4 + FP8 KV                        |
| **Context (tokens)**     | 131,072                      | 131,072                       | 131,072                      | 131,072                      | 262,144                           | 262,144                               |
| **Parallelism**          | TP4 + EP                     | TP4 + EP                      | TP4 + EP                     | TP4 + EP                     | TP4 + EP                          | TP4 + EP                              |
| **MoE backend**          | FLASHINFER_TRTLLM            | FLASHINFER_CUTLASS (default)  | FLASHINFER_TRTLLM            | FLASHINFER_CUTLASS (default) | FLASHINFER_TRTLLM                 | FLASHINFER_TRTLLM                     |
| **Attention backend**    | FLASH_ATTN                   | FLASH_ATTN (default)          | FLASH_ATTN                   | FLASH_ATTN (default)         | FlashInfer TRT-LLM                | FlashInfer TRT-LLM                    |
| **AllReduce backend**    | FlashInfer TRTLLM            | FlashInfer TRTLLM (default)   | FlashInfer TRTLLM            | FlashInfer TRTLLM (default)  | FlashInfer TRT-LLM                | FlashInfer TRT-LLM                    |
| **All2All backend**      | DeepEP high-throughput       | FlashInfer NVLink one-sided   | DeepEP low-latency           | DeepEP high-throughput       | DeepEP low-latency (configured)   | DeepEP high-throughput (configured)   |
| **Routing**              | KV-aware                     | KV-aware                      | KV-aware                     | KV-aware                     | KV-aware (worker events)          | KV-aware (worker events)              |
| **Speculative decoding** | MTP (DL=3)                   | MTP (DL=3)                    | MTP (DL=3)                   | MTP (DL=3)                   | BF16 MTPv2 (DL=3)                 | BF16 MTPv2 (DL=3)                     |

## Supported features

- Text-only chat
- Reasoning (`enable_thinking: true|false` via `chat_template_kwargs`)
- Tool calling
- Function calling with JSON arguments

## GB300 Deployment

The [chat](vllm/agg-gb300-chat/deploy.yaml) and [agentic](vllm/agg-gb300-agentic/deploy.yaml) deployments run Dynamo 1.8.0 with vLLM 0.35.0. Each of the two workers uses tensor parallelism across four GPUs (TP4) and expert parallelism. Chat requests `deepep_high_throughput` for all-to-all communication and agentic requests `deepep_low_latency`. With one data-parallel rank per worker, the engine can use a local path. These runs do not establish a DeepEP speedup. The NVFP4 target verifies up to three speculative tokens from the separate [BF16 MTPv2 head](https://huggingface.co/nvidia/Nemotron-3-Super-120B-A12B-BF16-MTPv2). Workers use FP8 KV cache and a 262,144-token context.

Each GB300 worker caches prefixes locally and publishes attention KV events over ZeroMQ. The frontend consumes events from both workers with `DYN_ROUTER_MODE=kv` and `DYN_ROUTER_USE_KV_EVENTS=true` to route requests by prefix overlap and load.

### Prerequisites

- Install the Dynamo Kubernetes Platform with the `nvidia.com/v1beta1` DynamoGraphDeployment (DGD) API.
- Reserve two ARM64 nodes labeled `nvidia.com/gpu.product=NVIDIA-GB300`. Each worker needs four free NVLink-connected GPUs, 24 CPU cores and 256 GiB of host memory including 16 GiB of shared memory. The operator manages `/dev/shm`.
- Allow 8 cores and 8 GiB for the frontend, plus 12 cores and 24 GiB on the same host for AIPerf. The download Job requests 4 cores and 8 GiB. All components tolerate the `nvidia.com/gpu` and `kubernetes.io/arch` NoSchedule taints.
- Provide access to the image registries, PyPI, Debian package repositories and the two public Hugging Face repositories. No token is required. Install Bash, Python 3, kubectl 1.30 or later, curl, gzip and Git LFS locally.

### Deployment and Smoke Test

Run these commands from the repository root. Start in a dedicated namespace. If your cluster uses KAI, also run `kubectl label namespace "$NAMESPACE" kai.scheduler/enabled=true` before creating pods.

```bash
export NAMESPACE=nemotron-super-gb300
export BASE=recipes/nemotron-3-super
kubectl create namespace "$NAMESPACE"
```

Set `storageClassName` in [model-cache.yaml](model-cache/model-cache.yaml) to a class supporting a 200 GiB ReadWriteMany volume across both nodes. The [download Job](model-cache/model-download-gb300.yaml) verifies both pinned snapshots, records their offline references and isolates them under `gb300-mtpv2/` on the `model-cache` claim. Reuse this directory on subsequent deployments.

```bash
kubectl apply -n "$NAMESPACE" -f "$BASE/model-cache/model-cache.yaml"
bash "$BASE/gb300.sh" download
```

Deploy one workload at a time. If you are switching workloads, wait for the running benchmark Job to finish. Set `PREVIOUS_PROFILE` to the workload that is still deployed and delete only its DGD. Keep the populated `model-cache` claim. Skip this step on the first deployment.

```bash
PREVIOUS_PROFILE=agentic  # Use chat if the chat DGD is running.
kubectl delete -n "$NAMESPACE" "dgd/nemotron-3-super-gb300-$PREVIOUS_PROFILE" --cascade=foreground --wait=true --timeout=15m
```

Set `PROFILE` to the workload to deploy, either `chat` or `agentic`.

```bash
export PROFILE=chat
kubectl apply -n "$NAMESPACE" -f "$BASE/vllm/agg-gb300-$PROFILE/deploy.yaml"
kubectl wait -n "$NAMESPACE" --for=condition=Ready "dgd/nemotron-3-super-gb300-$PROFILE" --timeout=110m
bash "$BASE/gb300.sh" smoke "$PROFILE"
```

The smoke test forwards the operator's frontend Service to a free local port, waits up to 600 seconds for the expected model ID in `/v1/models` and requests a chat completion. Confirm the response contains an answer before running the [selected replay](perf/README.md#gb300-replays). Allow time for cold compilation and graph capture on both workers. The deployment disables the vLLM Omni Quack FP8 override to avoid tuning each new prompt shape during requests.

## B200 and H200 Prerequisites

1. **Dynamo Platform installed** on the target cluster (DGD CRDs registered with `nvidia.com/v1beta1` served).
2. **Namespace labeled for KAI**:
   ```bash
   export NAMESPACE=your-namespace
   kubectl create namespace ${NAMESPACE}
   kubectl label namespace ${NAMESPACE} kai.scheduler/enabled=true
   ```
   Without this label, pods sit `SchedulingGated` indefinitely because KAI's `pod-grouper` filters by namespace label.
3. **HuggingFace token secret** with access to `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` (B200) and/or `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` (H200):
   ```bash
   kubectl create secret generic hf-token-secret \
     --from-literal=HF_TOKEN="$HF_TOKEN" \
     -n ${NAMESPACE}
   ```

## B200 and H200 Quick Start

### 1. Create storage

> **Note:** edit `model-cache/model-cache.yaml` first and set `storageClassName` to match your cluster (`kubectl get storageclass`).

```bash
kubectl apply -f model-cache/model-cache.yaml -n ${NAMESPACE}
```

### 2. Download model

Two Jobs share the same PVC. Each pulls into the default HF cache layout (`HF_HOME=/model-cache`, files end up at `/model-cache/hub/models--nvidia--<repo>/snapshots/<sha>/`). Apply only the one your target SKU needs (or both — note PVC sizing).

```bash
# B200 — NVFP4 checkpoint (~80 GB, ~80 s on Vast)
kubectl apply -f model-cache/model-download.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Complete job/model-download -n ${NAMESPACE} --timeout=1800s

# H200 — FP8 checkpoint (~120 GB)
kubectl apply -f model-cache/model-download-fp8.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Complete job/model-download-fp8 -n ${NAMESPACE} --timeout=3600s
```

> **Note:** running both Jobs lands ~200 GB on the PVC, which is the default size in `model-cache.yaml`. Bump `storage:` in that file before downloading both.

### 3. Deploy the DGD

Pick the use-case variant and apply:

```bash
SKU=b200       # or h200
USECASE=chat   # or agentic

kubectl apply -f vllm/agg-${SKU}-${USECASE}/deploy.yaml -n ${NAMESPACE}
kubectl get dgd nemotron-3-super-${SKU}-${USECASE} -n ${NAMESPACE} -w
```

Two worker replicas, 4× B200/H200 each (half a node). First-time boot per worker ≈ 6–9 min (image pull + vLLM engine init + Inductor + CUDA graph capture up to size 512).

### 4. Smoke test

```bash
kubectl port-forward svc/nemotron-3-super-${SKU}-${USECASE}-frontend 8000:8000 -n ${NAMESPACE}

# B200 uses the NVFP4 model id; H200 uses the FP8 model id
MODEL_ID=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4   # or -FP8 for H200

curl http://localhost:8000/v1/models
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${MODEL_ID}\",
       \"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],
       \"max_tokens\":64,
       \"chat_template_kwargs\":{\"enable_thinking\":false}}"
```

### 5. Benchmark

See [`perf/README.md`](perf/README.md) for the full benchmark workflow — staging Mooncake-format traces on the PVC, running the AIPerf trace-replay Job ([`perf/perf.yaml`](perf/perf.yaml)), running a concurrency sweep, and fetching artifacts.

## Performance results

| Recipe               | SKU  | # of worker replicas | Concurrency | User output tok/s | System output tok/s/gpu |
|----------------------|------|----------------------|-------------|-------------------|-------------------------|
| Chat (15% subset)    | B200 | 2                    | 128         | 61.25             | 844.5                   |
| Agentic (15% subset) | B200 | 2                    | 192         | 63.16             | 1388.4                  |
| Chat (15% subset)    | H200 | 2                    | 64          | 56.07             | 404.6                   |
| Agentic (15% subset) | H200 | 2                    | 128         | 62.94             | 851.0                   |
| Agentic (15% subset) | GB300 | 2                   | 192         | 70.72             | 1743.35                 |
| Chat (15% subset)    | GB300 | 2                   | 128         | 60.39             | 901.12                  |

Agentic at concurrency 192 recorded 256.67 ms median time to first token across 3,411 successful requests, with 130 context rejections. Chat at concurrency 128 recorded 308.78 ms median time to first token across 1,767 successful requests, with 38 context rejections. See [GB300 benchmark details](perf/README.md#gb300-replays) for measurement conditions and error counts.

## Spec-dec toggle (B200)

B200 chat and agentic ship with **MTP spec-dec ON by default** — DL=3, `moe_backend=triton`, stripped `compilation-config`, and `MAX_NUM_BATCHED_TOKENS=65536`.

To turn MTP off, remove the `- --speculative-config=$(SPECULATIVE_CONFIG)` line from worker args. With the extra memory headroom freed up, you can optionally bump `MAX_NUM_BATCHED_TOKENS` to `"131072"` and switch the `COMPILATION_CONFIG` env to the `compilation-config-fused` ConfigMap key (which enables `use_inductor_graph_partition` + `fuse_allreduce_rms` + `fuse_attn_quant`) for better throughput.

## Known issues

1. Some 400 HTTP errors raised by the workers on invalid inputs are surfaced as **500** errors through the Dynamo frontend (the proxy does not always preserve the worker's original status code).

## File layout

```text
recipes/nemotron-3-super/
  README.md
  gb300.sh                    # GB300 download, smoke test and replay
  model-cache/
    model-cache.yaml          # PVC (RWX, 200Gi on storageClass vast)
    model-download.yaml       # Job: hf download NVFP4 checkpoint (B200)
    model-download-fp8.yaml   # Job: hf download FP8 checkpoint (H200)
    model-download-gb300.yaml  # NVFP4 target and BF16 MTPv2 head
  vllm/
    agg-gb300-agentic/deploy.yaml  # Agentic TP4 workers and benchmark Service
    agg-gb300-chat/deploy.yaml     # Chat TP4 workers and benchmark Service
    agg-b200-chat/deploy.yaml      # DGD: B200×4, NVFP4, DeepEP high-throughput
    agg-b200-agentic/deploy.yaml   # DGD: B200×4, NVFP4, DeepEP low-latency
    agg-h200-chat/deploy.yaml      # DGD: H200×4, FP8, FlashInfer NVLink one-sided, MTP spec-dec
    agg-h200-agentic/deploy.yaml   # DGD: H200×4, FP8, DeepEP high-throughput, MTP spec-dec
  perf/
    README.md                 # benchmark workflow
    perf.yaml                 # B200 and H200 replay
    gb300-agentic.yaml        # GB300 agentic replay
    gb300-chat.yaml           # GB300 chat replay
```
