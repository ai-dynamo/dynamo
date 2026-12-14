---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Routing Concepts
subtitle: Cost model, worker selection, and routing primitives for the Dynamo router
---

This page explains how the Dynamo router evaluates workers, chooses a target, and fits into the request path. For CLI flags and tuning knobs, see [Configuration and Tuning](configuration-and-tuning.md).

## KV Cache Routing

KV cache routing optimizes large language model inference by directing requests using both reusable cache state and projected active load. Cache reuse reduces redundant prompt computation, while live prefill and decode accounting prevents cache-rich workers from becoming overloaded.

KV cache reuse introduces complexity to LLM serving load balancing. While it can significantly reduce computation costs, routing strategies that ignore worker-specific KV states can lead to:
- Missed cache reuse opportunities due to suboptimal worker selection
- System throughput degradation from uneven request distribution across workers

## Cost Calculation

![On the request path, the request's tokens are hashed into blocks. The slot tracker supplies each worker's active prefill and decode load, and the KV indexer supplies prefix hits per cache tier (device, host, disk, shared). The cost function adds prefill and decode cost and the router dispatches to the lowest-cost worker. On the cache event path, backend workers publish KV events (stored, removed, cleared) on the event plane, and the KV indexer applies them.](../../../../../assets/img/router-kv-routing-overview.svg)

The cost function combines three worker-specific cost terms:

- **Prefill cost**: Active prompt work already assigned to the worker plus the incoming request's uncached prompt work. Device, host, disk, and shared-cache hits reduce this cost according to their configured credits.
- **Decode cost**: Active KV blocks already assigned to the worker plus the blocks projected for the incoming request.
- **Active-request cost**: An optional block-equivalent charge for each request already active on the worker. This term can represent decode regimes where step latency follows batch size more closely than resident KV footprint.

```text
raw_prefill_blocks = active_prefill_blocks + incoming_prompt_blocks
adjusted_prefill_blocks = max(0, raw_prefill_blocks - overlap_credit_blocks)
potential_decode_blocks = active_decode_blocks + incoming_active_blocks
active_request_blocks = decode_active_request_weight * active_requests
prefix_affinity_blocks = prefix_affinity_weight * missing_prefix_blocks
cost = prefill_load_scale * adjusted_prefill_blocks + potential_decode_blocks + active_request_blocks + prefix_affinity_blocks
```

`overlap_credit_blocks` combines the configured device, host, disk, and shared-cache credits. `overlap_score_credit_decay` can reduce the device-local portion when a cache-rich worker has excess active prefill load. The adjusted prefill term is clamped at zero, so overlap credits never make it negative. `decode_active_request_weight` and `prefix_affinity_weight` default to `0`, so the active-request and prefix-affinity terms are opt-in; the latter charges each prompt block the worker does not hold on device, which keeps multi-turn sessions on their cache holder. The router selects the lowest-cost eligible worker. For exact tuning behavior, see [Configuration and Tuning](configuration-and-tuning.md#tuning-guidelines).

The experimental conditional-disaggregation path uses a decode-worker exception when prefill tracking is disabled and overlap credit remains positive: `cost = max(0, potential_decode_blocks - overlap_credit_blocks) + active_request_blocks`. This lets a cache-hot decode worker bypass the ordinary prefill path.

### Active Load Modeling

The prefill and decode projections include load from the incoming request plus active load already assigned to each worker.

#### Prefill Load Modeling

For prefill load, the router estimates each candidate worker's uncached prompt work by subtracting its cached prefix tokens from the request's input tokens.

By default, that effective prefill load remains charged at full value until the first output token marks prefill complete. With `--router-prefill-load-model ais`, the router also asks [AISimulate (AIS)](../ai-simulate-experimental/overview.md) for an expected prefill duration using the effective ISL and cached prefix length. The active load tracker uses the oldest active prefill as a time anchor and applies elapsed time to the worker's aggregate modeled prefill backlog. When the oldest request completes, the next active prefill becomes the anchor. If a modeled non-anchor request completes first, the tracker adjusts the anchor to keep the reported load continuous.

![Illustrative example with equal rates. At dispatch, a worker has two active prefills: A, modeled at 8 ms and 80 tokens, and B, modeled at 6 ms and 60 tokens, 14 ms in total. At t = 8 ms A emits its first token, is removed, and B becomes the anchor. At t = 10 ms, 10 ms of the 14 ms modeled backlog has elapsed, so 4 ms of B remain. The router's active_prefill_tokens signal falls continuously from 140 to 0 over 14 ms with the AIS model; with the default model it stays at 140 until A's first token at 8 ms, then 60 until B's at 14 ms. Steps: add the request with its effective prompt tokens and predicted prefill duration; decay from the oldest anchor, letting elapsed time spill into later modeled work; on first token, remove the prompt load and make the next active prefill the anchor.](../../../../../assets/img/router-active-prefill-timeline.svg)

This model changes router-side prompt load accounting only; it does not change backend batching or execution.

#### Decode Load Modeling

For decode load, the router tracks active KV blocks and active-request count for each worker. It captures both values in the same request-specific worker-load projection. By default, the cost covers the prompt-side blocks that are already assigned to active requests and frees them when each request finishes.

When `--router-track-output-blocks` is enabled, the router also adds placeholder output blocks as generation crosses block boundaries. If the request includes `nvext.agent_hints.osl`, those output blocks and the structurally exclusive prompt suffix receive a fractional weight based on progress toward the expected output length. Shared prompt blocks retain full weight. This expected OSL proxy lets requests near completion contribute less future decode load. Without an expected OSL, tracked output blocks count at full weight until the request finishes.

When `--router-decode-active-request-weight` is positive, every active request also adds the configured block-equivalent cost. This can improve data-parallel batch balance when decode latency is sensitive to request count, but it can reduce cache locality or over-penalize batches when KV-memory traffic remains the dominant cost. The default is `0`.

For the flags that enable these models, see [Configuration and Tuning](configuration-and-tuning.md).

## Worker Selection

The router selects the worker with the lowest cost. When `router_temperature` is set to a non-zero value, the router uses softmax sampling on the normalized cost logits to introduce randomness in the selection, which can help with load distribution.

Before scoring, the router filters candidates by request allow-lists, exact pins, DP-rank bounds, required taints, and busy-threshold overload state. For those hard eligibility rules, see [Router Filtering](worker-filtering.md).

To replace only the scoring and picking stage with statically linked Rust code, see [Write Custom Routing Strategies](custom-worker-selection.mdx).

When requests wait in policy-class queues, weighted
[Deficit Round Robin Queue Scheduling](deficit-round-robin.md) selects the
class to dispatch before worker scoring runs.

## Using the KV Cache Router

To enable KV cache-aware routing, start the frontend node like this:

```bash
python -m dynamo.frontend --router-mode kv
```

When KV blocks are created or removed, the engine notifies the Dynamo router. Those matches become cache-credit inputs to the combined cache-and-load score used for subsequent routing decisions.

To evaluate the benefits of KV-aware routing, compare your workload's performance using `--router-mode random|round-robin` against KV-aware routing.

For detailed CLI arguments and advanced configuration options, see [Configuration and Tuning](configuration-and-tuning.md).

## Basic Routing

Dynamo supports several routing strategies when sending requests from one component to another component's endpoint.

First, create a client tied to a component endpoint. Here we get a client tied to the `generate` endpoint of the `worker` component.

```python
client = await runtime.endpoint("dynamo.worker.generate").client()
```

You can then use the default routing methods exposed by the client class to send requests to the `worker` component.

- **Round-robin routing**: Default strategy, available through `client.generate()` on a standard endpoint client or explicitly through `client.round_robin()`
- **Random routing**: Selects a random worker through `client.random()`
- **Direct routing**: Explicitly targets a specific worker via `client.direct(input, component_id)`
- **Least-loaded routing**: Routes to the worker with fewest active connections via `--router-mode least-loaded`
- **Device-aware weighted routing**: Routes using CPU/non-CPU ratio budgeting plus least-loaded selection within the selected device group via `--router-mode device-aware-weighted`
KV cache routing uses direct routing with a special worker selection algorithm.

For benchmarking KV router performance, see the [KV Router A/B Benchmarking Guide](../../../../recipes/feature-benchmarks/kv-router-a-b-testing.md).
For custom routing logic and advanced patterns, see [Routing Patterns](router-examples.md#routing-patterns).

## Device-Aware Weighted Routing

`device-aware-weighted` is designed for heterogeneous fleets where CPU and non-CPU workers share the same endpoint. Instead of comparing raw in-flight counts, the router compares a capability-normalized load across the CPU and non-CPU groups, then selects the least-loaded worker within the winning group.

```text
normalized_load = total_inflight(group) / (instance_count(group) x throughput_weight)
```

The throughput weight is `1` for CPU workers and `DYN_ENCODER_CUDA_TO_CPU_RATIO` for non-CPU workers. This lets the router route proportionally to device capability instead of permanently starving slower devices.

A full multimodal embedding-cache hit bypasses the CPU-to-non-CPU ratio. The router instead selects the least-loaded worker among those that hold every distinct cache key in the request. Partial hits continue through the weighted group selection. See [Embedding Cache](../../../../use-cases/image-understanding/vlm-performance-optimization/embedding-cache.md).

When only one device class is present, the behavior degenerates to standard least-loaded routing.
