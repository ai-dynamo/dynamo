---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "DeepSeek-V4.1-Flash-1017"
subtitle: "Serve DeepSeek-V4.1-Flash-1017 with Dynamo and vLLM on H200, B200, or GB300, aggregated or disaggregated, tuned for agentic coding traffic."
---

import { RecipeStyles } from "@/components/RecipeStyles";

<RecipeStyles />

Each target below is a Dynamo + vLLM deployment of DeepSeek-V4.1-Flash-1017 with DSpark speculative decoding (5 draft tokens), KV-aware routing with soft session affinity, and the model's full 1,048,576-token context. The settings come from sweeps on the AgentX multi-turn coding-agent trace. Pick your GPU and serving topology; every command on this page updates to match.

<div className="dynamo-target-picker">
<p className="dynamo-target-picker-title">Choose your deployment target</p>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">GPU</span>
<input type="radio" id="recipe-sku-h200" name="recipe-sku" value="h200" defaultChecked />
<label htmlFor="recipe-sku-h200">H200</label>
<input type="radio" id="recipe-sku-b200" name="recipe-sku" value="b200" />
<label htmlFor="recipe-sku-b200">B200</label>
<input type="radio" id="recipe-sku-gb300" name="recipe-sku" value="gb300" />
<label htmlFor="recipe-sku-gb300">GB300</label>
</div>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">Topology</span>
<input type="radio" id="recipe-variant-agg" name="recipe-variant" value="agg" defaultChecked />
<label htmlFor="recipe-variant-agg">Aggregated</label>
<input type="radio" id="recipe-variant-disagg" name="recipe-variant" value="disagg" />
<label htmlFor="recipe-variant-disagg">Disaggregated</label>
</div>
<div className="dynamo-target-picker-summary" data-sku="h200" data-variant="agg">
<span><b>Checkpoint</b> deepseek-ai/DeepSeek-V4.1-Flash-1017</span>
<span><b>GPUs</b> 4x H200, one worker</span>
<span><b>Parallelism</b> TP4</span>
<span><b>KV cache</b> 64 GiB per GPU host tier</span>
<span><b>Speculation</b> DSpark, 5 draft tokens</span>
<span><b>Routing</b> KV-aware with KV events</span>
<span><b>Context</b> 1,048,576 tokens</span>
</div>
<div className="dynamo-target-picker-summary" data-sku="h200" data-variant="disagg">
<span><b>Checkpoint</b> deepseek-ai/DeepSeek-V4.1-Flash-1017</span>
<span><b>GPUs</b> 16x H200: 1 prefill (TP4) + 3 decode (DEP4)</span>
<span><b>KV cache</b> 32 GiB per GPU host tier on each decode worker</span>
<span><b>Speculation</b> DSpark, 5 draft tokens, on both roles</span>
<span><b>Routing</b> KV-aware with KV events, conditional disaggregation</span>
<span><b>KV transfer</b> NIXL, plus a shared Mooncake KV pool</span>
<span><b>Context</b> 1,048,576 tokens</span>
</div>
<div className="dynamo-target-picker-summary" data-sku="b200" data-variant="agg">
<span><b>Checkpoint</b> deepseek-ai/DeepSeek-V4.1-Flash-1017</span>
<span><b>GPUs</b> 4x B200, one worker</span>
<span><b>Parallelism</b> DEP4 (data + expert parallel)</span>
<span><b>KV cache</b> FP8, 128 GiB per GPU host tier</span>
<span><b>Speculation</b> DSpark, 5 draft tokens</span>
<span><b>Routing</b> KV-aware with KV events</span>
<span><b>Context</b> 1,048,576 tokens</span>
</div>
<div className="dynamo-target-picker-summary" data-sku="b200" data-variant="disagg">
<span><b>Checkpoint</b> deepseek-ai/DeepSeek-V4.1-Flash-1017</span>
<span><b>GPUs</b> 28x B200: 1 prefill (TP4) + 6 decode (DEP4)</span>
<span><b>KV cache</b> FP8, 48 GiB per GPU host tier on each decode worker</span>
<span><b>Speculation</b> DSpark, 5 draft tokens, on both roles</span>
<span><b>Routing</b> KV-aware with KV events, conditional disaggregation</span>
<span><b>KV transfer</b> NIXL</span>
<span><b>Context</b> 1,048,576 tokens</span>
</div>
<div className="dynamo-target-picker-summary" data-sku="gb300" data-variant="agg">
<span><b>Checkpoint</b> deepseek-ai/DeepSeek-V4.1-Flash-1017</span>
<span><b>GPUs</b> 4x GB300, two workers on one node</span>
<span><b>KV cache</b> FP8</span>
<span><b>Parallelism</b> DEP2 (data + expert parallel) per worker</span>
<span><b>Speculation</b> DSpark, 5 draft tokens</span>
<span><b>Routing</b> KV-aware with KV events</span>
<span><b>Context</b> 1,048,576 tokens</span>
</div>
<div className="dynamo-target-picker-summary" data-sku="gb300" data-variant="disagg">
<span><b>Checkpoint</b> deepseek-ai/DeepSeek-V4.1-Flash-1017</span>
<span><b>GPUs</b> 4x GB300: 1 prefill (DEP2) + 1 decode (DEP2)</span>
<span><b>KV cache</b> FP8, 48 GiB per GPU host tier on the prefill worker</span>
<span><b>Speculation</b> DSpark, 5 draft tokens, on both roles</span>
<span><b>Routing</b> KV-aware with KV events</span>
<span><b>KV transfer</b> NIXL over MNNVL (ComputeDomain)</span>
<span><b>Context</b> 1,048,576 tokens</span>
</div>
</div>

<Note>
`deepseek-ai/DeepSeek-V4.1-Flash-1017` is a different checkpoint from `deepseek-ai/DeepSeek-V4.1-Flash`. For that model, see the [DeepSeek-V4.1-Flash recipe](deepseek-v4-1-flash.mdx).
</Note>

## Prerequisites

- A Dynamo Platform install on your Kubernetes cluster. See the [Kubernetes quickstart](../../kubernetes/getting-started/quickstart.mdx).
- A ReadWriteMany storage class. The checkpoint is 510 GB over 48 shards; the PVC in this recipe requests 600 Gi.
- Outbound access to Hugging Face for the download Job. The repository is public; the Job reads `HF_TOKEN` from the `hf-token-secret` Secret.

<div data-sku="h200" data-variant="agg">

Four H200 GPUs on one node. The worker requests 700 GiB of host memory (limit 900 GiB): its 64 GiB per GPU host KV tier is pinned memory.

</div>

<div data-sku="h200" data-variant="disagg">

Sixteen H200 GPUs in 4-GPU slots: one prefill worker and three decode workers, each needing four GPUs on one node. The manifest also runs a Mooncake master (CPU only) and a client ConfigMap in the same namespace; each worker contributes 8 GiB per GPU to the shared KV pool, over TCP. NIXL moves KV between nodes with UCX defaults; the manifest requests no RDMA devices, so add your cluster's RDMA resources and UCX settings if KV transfer should use them. Each decode worker requests 400 GiB of host memory (limit 800 GiB): its 32 GiB per GPU host KV tier is pinned memory.

</div>

<div data-sku="b200" data-variant="agg">

Four B200 GPUs on one node. The worker requests 1,000 GiB of host memory (limit 1,200 GiB): its 128 GiB per GPU host KV tier is pinned memory.

</div>

<div data-sku="b200" data-variant="disagg">

Twenty-eight B200 GPUs in 4-GPU slots: one prefill worker and six decode workers, each needing four GPUs on one node. The frontend needs about 128 GiB of memory for its 32 GiB tokenizer cache. NIXL moves KV between nodes with UCX defaults; the manifest requests no RDMA devices, so add your cluster's RDMA resources and UCX settings if KV transfer should use them. Each decode worker requests 600 GiB of host memory (limit 800 GiB): its 48 GiB per GPU host KV tier is pinned memory.

</div>

<div data-sku="gb300" data-variant="agg">

Four GB300 GPUs on one ARM64 node, for two DEP2 workers.

</div>

<div data-sku="gb300" data-variant="disagg">

Four GB300 GPUs in one NVLink domain: one prefill worker and one decode worker, two GPUs each, plus the NVIDIA DRA driver with ComputeDomain support. The manifest creates the ComputeDomain, and its channel allows one claim per node, so each worker needs its own node: two nodes in total. KV moves over NVLink (UCX `cuda_ipc` with MNNVL). The prefill worker requests 500 GiB of host memory: its 48 GiB per GPU host KV tier is pinned memory.

</div>

## Deploy

Create the namespace and Hugging Face secret:

```bash
export NAMESPACE=your-namespace
kubectl create namespace ${NAMESPACE}
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN="your-token" \
  -n ${NAMESPACE}
```

Create the model cache and download the checkpoint. The PVC is `dsv41-flash-1017-model-cache`, separate from the DeepSeek-V4.1-Flash recipe's `shared-model-cache`, so both recipes can run in one namespace. Edit `storageClassName` in `model-cache.yaml` to a ReadWriteMany class on your cluster. The Job pins snapshot `1bae0e1088993b9b82de08f59de5be5a34e42170`, which the workers also load by revision.

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/model-cache/model-cache.yaml -n ${NAMESPACE}
kubectl apply -f recipes/deepseek-v4.1-flash-1017/model-cache/model-download.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Complete job/model-download -n ${NAMESPACE} --timeout=7200s
```

Deploy the graph:

<div data-sku="h200" data-variant="agg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/vllm/agg-h200-agentx/deploy.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dgd/dsv41-flash-h200-agg -n ${NAMESPACE} --timeout=3600s
```

</div>

<div data-sku="h200" data-variant="disagg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/vllm/disagg-h200-agentx/deploy.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dgd/dsv41-flash-h200-disagg -n ${NAMESPACE} --timeout=3600s
```

</div>

<div data-sku="b200" data-variant="agg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/vllm/agg-b200-agentx/deploy.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dgd/dsv41-flash-b200-agg -n ${NAMESPACE} --timeout=3600s
```

</div>

<div data-sku="b200" data-variant="disagg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/vllm/disagg-b200-agentx/deploy.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dgd/dsv41-flash-b200-disagg -n ${NAMESPACE} --timeout=3600s
```

</div>

<div data-sku="gb300" data-variant="agg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/vllm/agg-gb300-agentx/deploy.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dgd/dsv41-flash-gb300-agg -n ${NAMESPACE} --timeout=3600s
```

</div>

<div data-sku="gb300" data-variant="disagg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/vllm/disagg-gb300-agentx/deploy.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dgd/dsv41-flash-gb300-disagg -n ${NAMESPACE} --timeout=7200s
```

</div>

The manifests pin the nightly runtime `nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261203-9d6fc17` (Dynamo commit 9d6fc17 with vLLM 0.34.0) by digest. On AWS clusters with EFA, replace the whole image reference, digest included, with `nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261203-9d6fc17-efa@sha256:e97b8db02435c2075e650fd9ed9fef8684a3f6342b4898a611eea1997aa51085`: with a digest pin, changing only the tag keeps the non-EFA image. The manifests carry no node selectors or tolerations; add the ones your cluster needs.

## Smoke Test

Port-forward the frontend:

<div data-sku="h200" data-variant="agg">

```bash
kubectl port-forward svc/dsv41-flash-h200-agg-frontend 8000:8000 -n ${NAMESPACE}
```

</div>

<div data-sku="h200" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-h200-disagg-frontend 8000:8000 -n ${NAMESPACE}
```

</div>

<div data-sku="b200" data-variant="agg">

```bash
kubectl port-forward svc/dsv41-flash-b200-agg-frontend 8000:8000 -n ${NAMESPACE}
```

</div>

<div data-sku="b200" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-b200-disagg-frontend 8000:8000 -n ${NAMESPACE}
```

</div>

<div data-sku="gb300" data-variant="agg">

```bash
kubectl port-forward svc/dsv41-flash-gb300-agg-frontend 8000:8000 -n ${NAMESPACE}
```

</div>

<div data-sku="gb300" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-gb300-disagg-frontend 8000:8000 -n ${NAMESPACE}
```

</div>

Then send a request in a separate terminal:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "max_tokens": 4096
  }' | jq '.choices[0].message | {reasoning_content, content}'
```

This is a reasoning model. The chain of thought is returned in `reasoning_content` and the answer in `content`; the command prints both, because a small `max_tokens` can leave `content` empty when reasoning consumes the budget.

## Benchmark

[`perf/perf.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash-1017/perf/perf.yaml) is an AIPerf Job that replays the public AgentX trace (`semianalysis_cc_traces_weka_062126`, scenario `inferencex-agentx-mvp`) for a 3600 s window at one concurrency. See [`perf/README.md`](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash-1017/perf/README.md) for the render-and-apply command and the published concurrency per target.

## Expected Performance

AgentX trace replay, 3600 s window, on the nightly `20261203-9d6fc17`. A point passes when decode p50 is at least 50 tok/s/user, TTFT p50 is under 2 s, and errors are under 5%. tok/s/GPU is total output tokens per second divided by the GPU count.

<Warning>
These throughput figures force DSpark's acceptance length to the value measured on SPEED-Bench (3.19 on H200, 3.4 on B200 and GB300), because the trace carries filler text that makes real acceptance unrepresentative. That mode fabricates accepted tokens, so treat the numbers as an upper bound. The shipped manifests use real acceptance; [`perf/README.md`](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash-1017/perf/README.md) gives the setting for reproducing these runs.
</Warning>

<div data-sku="h200" data-variant="agg">

| Concurrency | GPUs | System tok/s/GPU | Decode tok/s/user (p50) | TTFT p50 |
| --- | --- | --- | --- | --- |
| 111 | 4 | 522.1 | 54.5 | 521 ms |

</div>

<div data-sku="h200" data-variant="disagg">

| Concurrency | GPUs | System tok/s/GPU | Decode tok/s/user (p50) | TTFT p50 |
| --- | --- | --- | --- | --- |
| 600 | 16 | 541.4 | 55.6 | 709 ms |

</div>

<div data-sku="b200" data-variant="agg">

| Concurrency | GPUs | System tok/s/GPU | Decode tok/s/user (p50) | TTFT p50 |
| --- | --- | --- | --- | --- |
| 890 | 4 | 3,427.4 | 59.2 | 306 ms |

</div>

<div data-sku="b200" data-variant="disagg">

| Concurrency | GPUs | System tok/s/GPU | Decode tok/s/user (p50) | TTFT p50 |
| --- | --- | --- | --- | --- |
| 6800 | 28 | 3,648.6 | 60.1 | 613 ms |

</div>

<div data-sku="gb300" data-variant="agg">

| Concurrency | GPUs | System tok/s/GPU | Decode tok/s/user (p50) | TTFT p50 |
| --- | --- | --- | --- | --- |
| 1350 (675 per worker) | 4 | 4,810.9 | 54.9 | 1,238 ms |

</div>

<div data-sku="gb300" data-variant="disagg">

| Concurrency | GPUs | System tok/s/GPU | Decode tok/s/user (p50) | TTFT p50 |
| --- | --- | --- | --- | --- |
| 1450 | 4 | 5,783.3 | 78.9 | 1,532 ms |

</div>

## Compare All Targets

| Target | GPUs | Topology | Concurrency | tok/s/GPU (synthetic acceptance) |
| --- | --- | --- | --- | --- |
| `agg-h200-agentx` | 4x H200 | Aggregated, TP4 | 111 | 522.1 |
| `disagg-h200-agentx` | 16x H200 | Conditional 1P3D + Mooncake pool + decode host KV tier | 600 | 541.4 |
| `agg-b200-agentx` | 4x B200 | Aggregated, DEP4 | 890 | 3,427.4 |
| `disagg-b200-agentx` | 28x B200 | Conditional 1P6D + decode host KV tier | 6800 | 3,648.6 |
| `agg-gb300-agentx` | 4x GB300 | Aggregated, 2x DEP2 | 1350 | 4,810.9 |
| `disagg-gb300-agentx` | 4x GB300 | 1P1D + prefill host KV tier | 1450 | 5,783.3 |

Disaggregated is ahead per GPU on all three GPUs. On GB300 it is the recommended target: 20.2% more per GPU on the same four GPUs, with decode at 79 instead of 55 tok/s/user. On H200, four aggregated replicas on the same 16 GPUs reach 483.3 tok/s/GPU at 53.6 tok/s/user (TTFT p50 582 ms, concurrency 512), so the disaggregated target is 12.0% ahead; on its own 600-session workload, those 16 aggregated GPUs drop to 45.4 tok/s/user. On B200 the disaggregated target is 6.5% ahead of one aggregated replica; on an earlier nightly, seven aggregated replicas matched one replica per GPU. The tuning is not uniform: the B200 and GB300 targets were re-tuned for concurrency on this nightly, while both H200 targets keep the concurrencies found on an earlier nightly, and their decode p50 clears the 50 tok/s/user gate by only about 4–6 tok/s/user. The single aggregated H200 replica (522.1 tok/s/GPU at concurrency 111) replays the trace's first 111 sessions, whose prompts are about 10% shorter than those of the 512- and 600-session workloads, so it is not a like-for-like bar for the 16-GPU target. The disaggregated targets need four (H200) and seven (B200) times the GPUs of one aggregated replica, so aggregated stays the simpler default when a deployment that large is hard to schedule; choose disaggregated when one deployment must carry thousands of concurrent sessions.

## Notes

- **Spec-decode settings must match across prefill and decode.** A mismatch changes KV block geometry and produces wrong output rather than an error.
- **Send a session ID.** The router keeps each session on the worker that holds its prefix cache, which is where most of the throughput comes from on multi-turn traffic. The benchmark Job sets `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1` for this; your own clients need to send a session ID for the same effect.
- **KV events.** Every target publishes KV events so the router sees exact cache contents.
- **Conditional disaggregation (H200 and B200).** The router lets a decode worker prefill a turn itself when the turn adds few uncached tokens to a mostly cached prompt, or when the prefill worker is busy, so one prefill worker can serve three (H200) or six (B200) decode workers. Keep prefix caching on the decode workers; without it this mode collapses.
- **Shared KV pool (H200 disaggregated).** Decode workers save their KV blocks to a Mooncake pool and the prefill worker loads a returning session's prefix from it, which lets the router send nearly every turn to the prefill worker. Apply the whole manifest: the workers expect the `dsv41-flash-h200-mooncake-master` Service in their namespace.
- **GB300 aggregated runs two DEP2 workers** that together fill one 4-GPU node.
- **GB300 disaggregated prefill keeps a host KV tier.** A `MultiConnector` chains a `SimpleCPUOffloadConnector` (48 GiB per GPU, lazy offload) behind the NIXL producer. Blocks the GPU prefix cache evicts stay in host memory, so a session that returns after a long pause loads its prefix instead of recomputing it. On this trace the tier served 24% of the prompt tokens the GPU cache missed and cut prefill compute per request by a quarter, which lets the single prefill worker carry concurrency 1450 inside the TTFT target. Keep the tier inside the `MultiConnector` as shipped: `--kv-offloading-size` replaces the NIXL connector instead of adding to it.
- **B200 and H200 disaggregated decode keep a host KV tier.** Each decode worker chains the same `SimpleCPUOffloadConnector` (lazy offload; 48 GiB per GPU on B200, 32 GiB on H200) behind its NIXL consumer, and on H200 behind the pool connector too. With conditional disaggregation the decode workers prefill most turns themselves, so prefixes their GPU cache evicted load from host memory instead of being recomputed. On this trace, at concurrency 6800 on B200, the tier served 7% of the prompt tokens the decode GPU cache missed and cut decode-side prefill compute by 8%; throughput rose about 3% and decode went from 57 to 60 tok/s/user. On H200, at concurrency 600, it served 8.5% of the misses and raised throughput about 1%. The gain is smaller there because H200 decode workers do a smaller share of the prefill.
- **Evaluating the model.** Give it a large token budget (65,536) because it reasons before answering. Set `reasoning_effort` to `high` if you set it; `medium` and integer values are rejected with HTTP 400. The frontend rejects an empty `stop` array, which some evaluators send, so drop that field.
- **Multimodal input is enabled** (`--enable-multimodal`) on every target.
- **Adaptive verification is off on `disagg-b200-agentx`.** With it on, vLLM 0.34 crashes the disaggregated B200 workers at startup ([vllm-project/vllm#71908](https://github.com/vllm-project/vllm/pull/71908)). Turn it back on once the image carries that fix. `disagg-gb300-agentx` also runs DSpark with adaptive verification off and the default rejection method on both roles, as measured; it has not been tested with adaptive verification on.
- **H200 workers pin `--gpu-memory-utilization 0.9`.** vLLM 0.34 defaults to 1.0 with its extensible KV cache; the H200 figures above were measured at 0.9.
- **Known issue in this image:** a tool call whose string argument contains literal DSML markup (for example `</｜DSML｜invoke>`) is truncated or fails to parse ([ai-dynamo/frontend-crates#315](https://github.com/ai-dynamo/frontend-crates/issues/315)). Ordinary tool calls are not affected.

## Source

- Recipe: [`recipes/deepseek-v4.1-flash-1017`](https://github.com/ai-dynamo/dynamo/tree/main/recipes/deepseek-v4.1-flash-1017)
- Benchmark: [`perf/`](https://github.com/ai-dynamo/dynamo/tree/main/recipes/deepseek-v4.1-flash-1017/perf)
