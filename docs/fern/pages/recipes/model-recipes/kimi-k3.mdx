---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Kimi-K3"
subtitle: "Serve Kimi-K3 with Dynamo on H200, GB200, or GB300, including a certified GB300 SGLang disaggregated target."
---

import { RecipeStyles } from "@/components/RecipeStyles";

<RecipeStyles />

<style>{`
body:has(#recipe-framework-vllm:checked):has(#recipe-sku-h200:checked):has(#recipe-variant-disagg:checked) .dynamo-kimi-k3-content,
body:has(#recipe-framework-vllm:checked):has(#recipe-sku-gb200:checked):has(#recipe-variant-disagg:checked) .dynamo-kimi-k3-content,
body:has(#recipe-framework-sglang:checked):has(#recipe-sku-h200:checked) .dynamo-kimi-k3-content,
body:has(#recipe-framework-vllm:checked):has(#recipe-sku-gb300-certified:checked) .dynamo-kimi-k3-content,
body:has(#recipe-sku-gb300-certified:checked):has(#recipe-variant-agg:checked) .dynamo-kimi-k3-content {
  display: none;
}
`}</style>

Each target below is a Dynamo + vLLM or SGLang deployment of Moonshot AI's Kimi-K3, a multimodal MoE model serving up to 1M-token context, on H200, GB200, or GB300. The **GB300 Certified** target is SGLang disaggregated serving with only [Dynamo Enterprise Support](../../enterprise/overview.mdx) images pinned to release 1.8.0, certified by NIM Factory for text and image input. Pick your framework, GPU architecture, and serving topology; every command on this page updates to match.

<div className="dynamo-target-picker">
<p className="dynamo-target-picker-title">Choose your deployment target</p>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">Framework</span>
<input type="radio" id="recipe-framework-sglang" name="recipe-framework" value="sglang" />
<label htmlFor="recipe-framework-sglang">SGLang</label>
<input type="radio" id="recipe-framework-vllm" name="recipe-framework" value="vllm" defaultChecked />
<label htmlFor="recipe-framework-vllm">vLLM</label>
</div>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">GPU</span>
<input type="radio" id="recipe-sku-h200" name="recipe-sku" value="h200" />
<label htmlFor="recipe-sku-h200">H200</label>
<input type="radio" id="recipe-sku-gb200" name="recipe-sku" value="gb200" defaultChecked />
<label htmlFor="recipe-sku-gb200">GB200</label>
<input type="radio" id="recipe-sku-gb300" name="recipe-sku" value="gb300" />
<label htmlFor="recipe-sku-gb300">GB300</label>
<input type="radio" id="recipe-sku-gb300-certified" name="recipe-sku" value="gb300-certified" />
<label htmlFor="recipe-sku-gb300-certified">GB300 <span className="dynamo-target-picker-hint">Certified</span></label>
</div>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">Topology</span>
<input type="radio" id="recipe-variant-agg" name="recipe-variant" value="agg" defaultChecked />
<label htmlFor="recipe-variant-agg">Aggregated</label>
<input type="radio" id="recipe-variant-disagg" name="recipe-variant" value="disagg" />
<label htmlFor="recipe-variant-disagg">Disaggregated</label>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="h200" data-variant="agg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, BF16 KV</span>
<span><b>GPUs</b> 32x H200 (1 replica)</span>
<span><b>Parallelism</b> TP8, PP4</span>
<span><b>Routing</b> KV-aware</span>
<span><b>Speculative decoding</b> None</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="h200" data-variant="disagg">
<span><b>Status</b> No recipe available for this combination</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb200" data-variant="agg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 16x GB200 (1 replica)</span>
<span><b>Parallelism</b> TP16</span>
<span><b>Routing</b> KV-aware</span>
<span><b>Speculative decoding</b> None</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb200" data-variant="disagg">
<span><b>Status</b> No recipe available for this combination</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb300" data-variant="agg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 16x GB300 (1 replica)</span>
<span><b>Parallelism</b> DCP16 attention, TEP16 MoE</span>
<span><b>Routing</b> KV-aware</span>
<span><b>Speculative decoding</b> DSPARK</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb300" data-variant="disagg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 16x GB300 (1P1D)</span>
<span><b>Parallelism</b> TP8 per role</span>
<span><b>Routing</b> KV-aware</span>
<span><b>Speculative decoding</b> DSPARK</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb300" data-variant="agg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 16x GB300 (2 replicas)</span>
<span><b>Parallelism</b> DCP8 attention, TP8/EP1 MoE</span>
<span><b>Routing</b> Load-aware</span>
<span><b>Speculative decoding</b> DSPARK</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb200" data-variant="agg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 32x GB200 (2 replicas)</span>
<span><b>Parallelism</b> DCP16 attention, TEP16 MoE</span>
<span><b>Routing</b> Load-aware</span>
<span><b>Speculative decoding</b> DSPARK</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb200" data-variant="disagg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 48x GB200 (2P1D)</span>
<span><b>Parallelism</b> Prefill TEP16; decode DCP16 attention, TEP16 MoE</span>
<span><b>Routing</b> Load-aware</span>
<span><b>Speculative decoding</b> DSPARK</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="h200" data-variant="agg">
<span><b>Status</b> No recipe available for this combination</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="h200" data-variant="disagg">
<span><b>Status</b> No recipe available for this combination</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb300" data-variant="disagg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 16x GB300 (1P1D)</span>
<span><b>Parallelism</b> Prefill TEP8; decode DCP8 attention, TEP8 MoE</span>
<span><b>Routing</b> Load-aware</span>
<span><b>Speculative decoding</b> DSPARK</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb300-certified" data-variant="disagg">
<span><b>Checkpoint</b> moonshotai/Kimi-K3</span>
<span><b>Precision</b> MXFP4 experts, FP8 KV</span>
<span><b>GPUs</b> 16x GB300 (1P1D)</span>
<span><b>Parallelism</b> Prefill TEP8; decode DCP8 attention, TEP8 MoE</span>
<span><b>Speculative decoding</b> DSPARK</span>
<span><b>Input</b> Text, images</span>
<span><b>Image</b> sglang-runtime-enterprise:1.8.0</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb300-certified" data-variant="agg">
<span>There is no certified aggregated target. Select Disaggregated, or select GB300 for the open-source aggregated recipe.</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb300-certified">
<span>The certified target uses SGLang. Select SGLang and Disaggregated.</span>
</div>
</div>

<div className="dynamo-kimi-k3-content">

## Prerequisites

<div data-recipe-framework="vllm" data-sku="h200" data-variant="agg">

- A Kubernetes cluster with the Dynamo platform installed and 32 H200 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3`.

</div>

<div data-recipe-framework="vllm" data-sku="gb200" data-variant="agg">

- A Kubernetes cluster with the Dynamo platform installed and 16 GB200 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- The NVIDIA DRA driver with ComputeDomain support installed (required for multi-node NVLink).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3`.

</div>

<div data-recipe-framework="vllm" data-sku="gb300" data-variant="agg">

- A Kubernetes cluster with the Dynamo platform installed and 16 GB300 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- The NVIDIA DRA driver with ComputeDomain support installed (required for multi-node NVLink).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3` and draft model `Inferact/Kimi-K3-DSpark`.

</div>

<div data-recipe-framework="vllm" data-sku="gb300" data-variant="disagg">

- A Kubernetes cluster with the Dynamo platform installed and 16 GB300 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- The NVIDIA DRA driver with ComputeDomain support installed (required for multi-node NVLink).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3` and draft model `Inferact/Kimi-K3-DSpark`.

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="agg">

- A Kubernetes cluster with the Dynamo platform installed and 32 GB200 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- The NVIDIA DRA driver with ComputeDomain support installed (required for multi-node NVLink).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3` and draft model `RadixArk/Kimi-K3-DSpark`.

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="disagg">

- A Kubernetes cluster with the Dynamo platform installed and 48 GB200 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- The NVIDIA DRA driver with ComputeDomain support installed (required for multi-node NVLink).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3` and draft model `RadixArk/Kimi-K3-DSpark`.

</div>

<div data-recipe-framework="sglang" data-sku="gb300" data-variant="agg">

- A Kubernetes cluster with the Dynamo platform installed and 16 GB300 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- The NVIDIA DRA driver with ComputeDomain support installed (required for multi-node NVLink).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3` and draft model `RadixArk/Kimi-K3-DSpark`.

</div>

<div data-recipe-framework="sglang" data-sku="gb300" data-variant="disagg">

- A Kubernetes cluster with the Dynamo platform installed and 16 GB300 GPUs available. See the [Kubernetes Deployment Guide](../../kubernetes/getting-started/quickstart.mdx).
- The NVIDIA DRA driver with ComputeDomain support installed (required for multi-node NVLink).
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3` and draft model `RadixArk/Kimi-K3-DSpark`.

</div>

<div data-recipe-framework="sglang" data-sku="gb300-certified" data-variant="disagg">

- A Kubernetes cluster with the Dynamo platform 1.8.0 installed from the enterprise Helm chart and 16 GB300 GPUs on four arm64 nodes in one NVLink clique. See [Install](../../enterprise/install.mdx) and set `RELEASE_VERSION=1.8.0` before running the Helm install.
- The NVIDIA DRA driver and `resource.nvidia.com/v1beta1` ComputeDomain CRD, and GB300 nodes labeled with `nvidia.com/gpu.clique` and `nvidia.com/gpu.product=NVIDIA-GB300`. GPU Feature Discovery sets both; if your cluster uses a different `gpu.product` value, change the worker `nodeSelector` to match.
- A Hugging Face token with access to the checkpoint `moonshotai/Kimi-K3` and draft model `RadixArk/Kimi-K3-DSpark`.
- Room for 16 CPUs and 128 GiB of memory for the frontend pod, and 16 CPUs, 512 GiB of memory, and 2 TiB of ephemeral storage per worker pod.
- An arm64 node for the frontend pod. It tolerates `kubernetes.io/arch=arm64:NoSchedule` but not the `nvidia.com/gpu` taint, so if every arm64 node carries that taint, add the GPU toleration to the frontend.

</div>

Create the namespace and token secret:

```bash
export NAMESPACE=your-namespace
kubectl create namespace ${NAMESPACE}
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN="your-token" \
  -n ${NAMESPACE}
```

<Warning>
The open-source recipes require the `shared-model-cache` PVC. Edit `storageClassName` in `model-cache/model-cache.yaml` to a ReadWriteMany storage class on your cluster (`kubectl get storageclass`) before applying it. Review namespace, image tags, and resource claims in the manifests as well.
</Warning>

## Deploy

<div data-sku="h200 gb200 gb300">

Create the `shared-model-cache` PVC and download the Kimi-K3 checkpoint and both DSPARK draft models. The download can take several hours on a cold cache:

```bash
# Edit storageClassName in model-cache/model-cache.yaml first.
kubectl apply -f recipes/kimi-k3/model-cache/model-cache.yaml -n ${NAMESPACE}
kubectl apply -f recipes/kimi-k3/model-cache/model-download.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Complete job/model-download -n ${NAMESPACE} --timeout=14400s
```

The workers mount the PVC at `/shared-model-cache` and resolve the checkpoint and any configured DSPARK draft model from the local Hugging Face cache with `HF_HUB_OFFLINE=1`.

</div>

Deploy the selected DynamoGraphDeployment (DGD):

<div data-recipe-framework="vllm">

<div data-sku="h200" data-variant="agg">

```bash
export DGD=kimi-k3-vllm-h200-agg-agentic
kubectl apply -f recipes/kimi-k3/vllm/agg-h200-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

<div data-sku="gb200" data-variant="agg">

```bash
export DGD=kimi-k3-vllm-gb200-agg-agentic
kubectl apply -f recipes/kimi-k3/vllm/agg-gb200-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

<div data-sku="gb300" data-variant="agg">

```bash
export DGD=kimi-k3-vllm-gb300-agg-agentic
kubectl apply -f recipes/kimi-k3/vllm/agg-gb300-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

<div data-sku="gb300" data-variant="disagg">

```bash
export DGD=kimi-k3-vllm-gb300-disagg-agentic
kubectl apply -f recipes/kimi-k3/vllm/disagg-gb300-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

</div>

<div data-recipe-framework="sglang">

<div data-sku="gb200" data-variant="agg">

```bash
export DGD=kimi-k3-sglang-gb200-agg-agentic
kubectl apply -f recipes/kimi-k3/sglang/agg-gb200-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

<div data-sku="gb200" data-variant="disagg">

```bash
export DGD=kimi-k3-sglang-gb200-disagg-agentic
kubectl apply -f recipes/kimi-k3/sglang/disagg-gb200-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

<div data-sku="gb300" data-variant="agg">

```bash
export DGD=kimi-k3-sglang-gb300-agg-agentic
kubectl apply -f recipes/kimi-k3/sglang/agg-gb300-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

<div data-sku="gb300" data-variant="disagg">

```bash
export DGD=kimi-k3-sglang-gb300-disagg-agentic
kubectl apply -f recipes/kimi-k3/sglang/disagg-gb300-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

<div data-sku="gb300-certified" data-variant="disagg">

The certified manifest needs no model-cache PVC: an init container in each worker Pod downloads the pinned checkpoint and DSpark draft revisions into its own `emptyDir` volume, so each of the four worker Pods downloads both. The manifest creates its ComputeDomain and keeps the four worker Pods in one NVLink clique with Pod affinity on `nvidia.com/gpu.clique`.

```bash
export DGD=kimi-k3-sglang-gb300-disagg-agentic-certified
kubectl apply -f recipes/certified/kimi-k3/sglang/disagg-gb300-agentic/deploy.yaml -n ${NAMESPACE}
```

</div>

</div>

The first worker launch loads weights and captures CUDA graphs, which can take tens of minutes.

## Smoke Test

Send a test request to verify the selected deployment serves traffic. The deploy command sets `DGD` to its resource name. Forward the frontend port:

```bash
kubectl port-forward svc/${DGD}-frontend 8000:8000 -n ${NAMESPACE}
```

All Kimi-K3 recipes serve under the same model name, `moonshotai/Kimi-K3`:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"moonshotai/Kimi-K3","messages":[{"role":"user","content":"Write a one-sentence readiness check."}],"max_tokens":64}'
```

Kimi-K3 reasons before answering, and tool calling is supported — the deployment uses the `kimi_k3` reasoning and tool-call parsers at the frontend.

## Benchmark

See [perf/README.md](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/perf/README.md) for the full benchmark workflow: staging the trace on the PVC, running the AIPerf trace-replay Job, running a concurrency sweep, and fetching artifacts.

### Optimization Targets

Recipes are optimized for the following agentic workload and target user interactivity:

| Workload | Median ISL | Median OSL | KV cache hit rate | User output tok/s | TTFT P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agentic | 64k | 400 | 90% | 50 | ≤ 5 s |

The benchmark replays the Mooncake-format agentic trace described in [perf/README.md](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/perf/README.md).

### Performance Results

Benchmarking uses a synthetic acceptance length with the SpeedBench coding AL.

| Workload | Framework | Recipe | SKU | Concurrency | System output tok/s/GPU | User output tok/s (P50) | TTFT P50 (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Agentic (15% subset) | SGLang | Aggregated (2 workers) | GB200 | 28 | 32.9 | 56.1 | 828 |
| Agentic (15% subset) | SGLang | Disaggregated (2P1D) | GB200 | 24 | 29.3 | 77.9 | 3,090 |
| Agentic (15% subset) | SGLang | Aggregated (2 workers) | GB300 | 36 | 91.3 | 55.6 | 486 |
| Agentic (15% subset) | SGLang | Disaggregated (1P1D) | GB300 | 18 | 62.0 | 77.6 | 4,793 |
| Agentic (15% subset) | vLLM | Aggregated (1 worker) | H200 | 4 | 3.54 | 39.95 | 3660 |
| Agentic (15% subset) | vLLM | Aggregated (1 worker) | GB200 | 7 | 20.1 | 56.1 | 638 |
| Agentic (15% subset) | vLLM | Aggregated (1 worker) | GB300 | 24 | 62.2 | 57.8 | 879 |
| Agentic (15% subset) | vLLM | Disaggregated (1P1D) | GB300 | 16 | 50.3 | 90.0 | 6,357 |

<div data-recipe-framework="sglang" data-sku="gb300-certified" data-variant="disagg">

The benchmark Job reads the trace from the `shared-model-cache` PVC, which the certified manifest does not create; create it from [model-cache.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/kimi-k3/model-cache/model-cache.yaml) and stage the trace first. Set `CONCURRENCY` to **18**. `perf.yaml` targets the aggregated deployment: change `INFERENCE_URL` to `http://kimi-k3-sglang-gb300-disagg-agentic-certified-frontend:8000/v1/chat/completions` and the frontend `podAffinity` value to `kimi-k3-sglang-gb300-disagg-agentic-certified`, or the Job stays Pending and targets the wrong Service.

### Certified Performance

NIM Factory measured the certified manifest with real DSpark verification, not synthetic acceptance, in release candidate `01MA1JFZ6KAGTNB9B34HCPJ447` on sglang-runtime-enterprise:1.8.0-rc.9; 2 of 3,541 requests failed. This run set the decode worker's `--mem-fraction-static` to 0.92; the manifest now sets 0.88 (see [Certified Target](#certified-target)).

| Workload | Framework | Recipe | SKU | `CONCURRENCY` | System output tok/s/GPU | User output tok/s (P50) | TTFT P50 (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Agentic (15% subset) | SGLang | Disaggregated (1P1D) | GB300 Certified | 18 | 49.1 | 62.5 | 718 |

### Certified Accuracy

NIM Factory measured accuracy on sglang-runtime-enterprise:1.8.0-rc.9 with the decode worker at 0.88, release candidate `01MA3PK5YJMXAF4N5F4S2DBFJG`:

| Benchmark | GB300 Certified |
| --- | ---: |
| GPQA Diamond, pass@1 (8 runs) | 94.07 |
| GPQA Diamond, majority@8 | 94.95 |
| OCRBench v2, pass@1 | 67.76 |
| OCRBench v2, English | 71.50 |
| OCRBench v2, Chinese | 62.14 |

Video was not certified; the certified target accepts text and image input only.

</div>

## Compare All Targets

| Framework | SKU | Recipe | Precision | Routing | Speculative decoding | Context length |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM | GB300 | Aggregated (1 worker) | MXFP4 experts, FP8 KV | KV-aware | DSPARK | 1M |
| vLLM | GB300 | Disaggregated (1P1D) | MXFP4 experts, FP8 KV | KV-aware | DSPARK | 1M |
| vLLM | GB200 | Aggregated (1 worker) | MXFP4 experts, FP8 KV | KV-aware | None | 1M |
| vLLM | H200 | Aggregated (1 worker) | MXFP4 experts, BF16 KV | KV-aware | None | 1M |
| SGLang | GB300 | Aggregated (2 workers) | MXFP4 experts, FP8 KV | Load-aware | DSPARK | 1M |
| SGLang | GB300 | Disaggregated (1P1D) | MXFP4 experts, FP8 KV | Load-aware | DSPARK | 1M |
| SGLang | GB300 Certified | Disaggregated (1P1D) | MXFP4 experts, FP8 KV | Load-aware | DSPARK | 1M |
| SGLang | GB200 | Aggregated (2 workers) | MXFP4 experts, FP8 KV | Load-aware | DSPARK | 1M |
| SGLang | GB200 | Disaggregated (2P1D) | MXFP4 experts, FP8 KV | Load-aware | DSPARK | 1M |

## Certified Target

The GB300 Certified target differs from the open-source GB300 disaggregated target as follows:

- Its decode worker sets `--mem-fraction-static` to 0.88 instead of 0.92, the value the GB200 targets use. At 0.92, the decode worker ran out of GPU memory in a DSpark softmax about 4 minutes into the OCRBench v2 run. All other engine settings match.
- It uses the 1.8.0 enterprise images, which publish on NGC with the Dynamo 1.8.0 release. NIM Factory certified it on 1.8.0-rc.9.
- It is a single manifest that declares its own ComputeDomain and pins the checkpoint and DSpark draft revisions. Its resource names end in `-certified`, so it can run beside the open-source target in one namespace.
- Each worker Pod downloads both checkpoints into an `emptyDir` volume, in place of the `shared-model-cache` PVC, so offline mode is off. The `download-model` init container writes flat `kimi-k3-serving` and `kimi-k3-dspark-serving` directories, not the standard Hugging Face cache layout, so do not point all four init containers at one shared volume. To download once and reuse the weights across pods, create the `shared-model-cache` PVC from `recipes/kimi-k3/model-cache/model-cache.yaml`, populate `kimi-k3-serving` and `kimi-k3-dspark-serving` under its `hub` directory once with the init container's `snapshot_download` commands, then in every worker replace the `hf-cache` `emptyDir` with that PVC, mounted at `/hf-cache` with `subPath: hub`, and remove the `download-model` init container.
- It accepts text and image input only; video is not supported.

## Workaround: Health Check During Long Prefill

Dynamo v0.5.1 and later run a canary health check on each worker. The check sends a small `generate` request with a timeout of 3 seconds (`DYN_HEALTH_CHECK_REQUEST_TIMEOUT`). The operator turns the check on from its runtime feature gate. During a long prefill, the check can wait for more than 3 seconds. The liveness probe then fails, and Kubernetes restarts a worker that is busy but healthy.

Before the restart, the worker log shows a `Health check timeout for` warning that names the `generate` endpoint. If you see this warning, turn off the canary check on each SGLang worker:

```yaml
- name: DYN_HEALTH_CHECK_ENABLED
  value: "false"
```

The manifest value overrides the operator default. With the canary off, Kubernetes does not restart the worker during a long prefill. The trade-off: liveness no longer checks the `generate` endpoint.

## Limitations

- With JSON structured decoding, output for non-object top-level items can appear in `reasoning_content` instead of `content`.
- Requests containing `logprobs` or `stop_token_ids` are not supported and may cause disaggregated recipes to crash or enter a bad state
- The GB300 Certified target does not support video input.

## Source

- Setup assets: [model-cache.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/kimi-k3/model-cache/model-cache.yaml) and [model-download.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/kimi-k3/model-cache/model-download.yaml)
- Benchmark instructions: [recipes/kimi-k3/perf/README.md](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/perf/README.md)

<div data-recipe-framework="vllm" data-sku="gb200" data-variant="agg">

- Selected recipe: [vLLM aggregated GB200 deploy.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/kimi-k3/vllm/agg-gb200-agentic/deploy.yaml)

</div>

<div data-recipe-framework="vllm" data-sku="gb300" data-variant="agg">

- Selected recipe: [vLLM aggregated GB300 deploy.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/kimi-k3/vllm/agg-gb300-agentic/deploy.yaml)

</div>

<div data-recipe-framework="vllm" data-sku="gb300" data-variant="disagg">

- Selected recipe: [vLLM disaggregated GB300 deploy.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/kimi-k3/vllm/disagg-gb300-agentic/deploy.yaml)

</div>

<div data-recipe-framework="vllm" data-sku="h200" data-variant="agg">

- Selected recipe: [vLLM aggregated H200 deploy.yaml](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/vllm/agg-h200-agentic/deploy.yaml)

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="agg">

- Selected recipe: [SGLang aggregated GB200 deploy.yaml](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/sglang/agg-gb200-agentic/deploy.yaml)

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="disagg">

- Selected recipe: [SGLang disaggregated GB200 deploy.yaml](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/sglang/disagg-gb200-agentic/deploy.yaml)

</div>

<div data-recipe-framework="sglang" data-sku="gb300" data-variant="agg">

- Selected recipe: [SGLang aggregated GB300 deploy.yaml](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/sglang/agg-gb300-agentic/deploy.yaml)
- Benchmark Job: [perf.yaml](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/perf/perf.yaml)

</div>

<div data-recipe-framework="sglang" data-sku="gb300" data-variant="disagg">

- Selected recipe: [SGLang disaggregated GB300 deploy.yaml](https://github.com/milesial/dynamo/blob/docs/kimi-k3-framework-selector/recipes/kimi-k3/sglang/disagg-gb300-agentic/deploy.yaml)

</div>

<div data-recipe-framework="sglang" data-sku="gb300-certified" data-variant="disagg">

- Selected recipe: [SGLang disaggregated GB300 Certified deploy.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/certified/kimi-k3/sglang/disagg-gb300-agentic/deploy.yaml)

</div>

</div>
