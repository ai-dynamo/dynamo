---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: KV Cache Management Overview
subtitle: Store reusable KV cache efficiently across tiers and route requests to it
---

Recomputing the same prompt prefix across requests is expensive, especially in agentic loops that resend a large context. Reuse depends on two things: keeping the right blocks after they leave GPU memory, and sending each request to a worker that holds them or can fetch them.

Dynamo tracks where cached blocks are, so it can make both decisions. This page explains how routing and cache management work together, and which cache manager to use.

## Cache Tiers

Instead of discarding KV cache when GPU memory fills up, a worker can keep it in lower tiers: host memory, local disk, or storage shared with other workers. Blocks do not have to move down one tier at a time. Depending on the cache manager, blocks can be written through to every tier as they are stored, or go from GPU memory straight to disk.

![A backend worker keeps KV cache in three tiers: GPU memory, host memory and disk. KV blocks are offloaded from GPU memory to host memory and from host memory to disk, or go directly from GPU memory to disk. Other workers reach a worker's host tier through peer or shared access. The worker publishes KV events for every tier to the router, which indexes them.](../../../../assets/img/kv-cache-tiers.svg)

The tiers work together as one cache. GPU memory serves the request. Host memory holds far more blocks and returns them quickly. Disk and shared storage hold the most but are the slowest to read back. A later request that reuses a prefix recalls its blocks from the fastest tier that has them instead of recomputing prefill. What matters is that every tier is addressable from one place: the router knows where each block is, so it can weigh all of them when it picks a worker.

### Write-Through and Write-Back

The write policy decides when a block is copied to the tier below. It changes how soon a block can be reused elsewhere and how much copying the worker does:

| Policy | When a block is copied down | Benefit | Cost |
|---|---|---|---|
| Write-through | As soon as it is stored in the higher tier | The lower tier always has a copy, so other workers can fetch it sooner and the higher tier can drop it without waiting | Copies every block, including blocks that are never reused |
| Write-back | Only when the higher tier approaches its eviction watermark | Copies only blocks that are about to be evicted | Until then the block exists only in the higher tier, and eviction waits for the copy |

The cache manager sets the policy. For example, SGLang HiCache sets it with `--hicache-write-policy`.

## Internal vs. External Cache Managers

A worker's offloaded KV cache is managed either by the engine itself or by an external manager. Dynamo works with whatever offloading the engine supports, and adds external managers on top:

- **Internal (engine-native).** The engine manages its own lower tiers, for example vLLM's `OffloadingConnector` or SGLang's HiCache. Nothing extra to deploy, but the cache serves only that worker unless another mechanism shares it.
- **External.** A separate component manages the cache and can make blocks available to other engine instances, which gives the router more freedom to balance cache reuse against load. "External" describes ownership, not deployment: the manager can run inside the engine process, beside it, or as a shared service.

You can use one or both: for example, vLLM's own CPU tier with the KV Cache Runner (KVCR), Dynamo's external cache manager, as a secondary tier behind it.

| Manager | Type | Approach | Setup |
|---|---|---|---|
| vLLM `OffloadingConnector` | Internal | Per-worker host and disk tiers | [Native KV Offloading](../modular-components/backends/kv-cache-offloading.mdx) |
| SGLang HiCache | Internal | Host tier, optional external storage such as Mooncake | [HiCache](../modular-components/backends/kv-cache-offloading.mdx) |
| Mooncake | External | Storage pool shared by workers, as a HiCache storage backend | [Tier-Aware Shared KV Cache Routing](../modular-components/backends/kv-cache-offloading.mdx#tier-aware-shared-kv-cache-routing) |
| LMCache | External | Local and remote storage options | [KV Cache Offloading](../modular-components/backends/kv-cache-offloading.mdx#lmcache) |
| FlexKV | External | Linked into the engine process | [KV Cache Offloading](../modular-components/backends/kv-cache-offloading.mdx#flexkv) |
| **KVCR** | External | Worker-to-worker transfers directed by the KV router | [KV Cache Runner (KVCR)](kvcr.md) |

> [!NOTE]
> KVBM was removed in v1.8.0. Migrate to the engine's native offloading or KVCR; see [Deprecations](../../../reference/general/releases/deprecations.mdx).

Use engine-native offloading when each worker reuses its own prefixes. Add an external cache manager, such as KVCR for vLLM and SGLang, when you need more: workers fetching each other's blocks peer to peer, a shared pool of host memory, or shared or remote storage.

## How Routing Affects Cache Management

The KV router combines cache availability, worker load, and network topology to decide where to serve a request. Workers publish KV events as blocks are stored and evicted, and the router indexes them, so it knows which worker holds which prefix and in which tier. When a remote fetch is worthwhile, it can also name a peer that supplies the cached blocks, and the serving worker's cache manager fetches them.

[Routing Concepts](../modular-components/router/routing-concepts.md) explains the cost model, [Configuration and Tuning](../modular-components/router/configuration-and-tuning.md) covers router settings, and [Topology-Aware KV Transfer](../modular-components/router/topology-aware-kv-transfer.md) covers network-aware peer selection.

## Dynamo's Approach to Distributed Cache Management

Sharing cached blocks across workers takes a decision and data movement. The decision is which worker serves the request, whether fetching is worth it, and where the blocks come from. The data movement is transferring the blocks to that worker and keeping them there. Dynamo splits the two:

- **The router coordinates.** It already holds the cluster-wide view of cache, load, and topology, so it chooses the serving worker and the source for any remote fetch.
- **The cache manager moves and keeps blocks.** It transfers blocks and applies local admission and eviction policy.

KVCR is built to take advantage of this split: it moves blocks where the router directs, instead of keeping a second cluster-wide inventory. See [KV Cache Runner (KVCR)](kvcr.md).

## What the Router Sees per Engine

Each engine reports offloaded blocks differently, which decides what the router can credit:

| Engine | Version | GPU | Host memory | Disk | Shared or peer KV |
|---|---|---|---|---|---|
| vLLM | vLLM v0.24.0+, Dynamo 1.3.0+ | Per tier | Per tier (`OffloadingConnector` events) | Per tier (experimental) | Through [KV Cache Runner (KVCR)](kvcr.md) |
| SGLang | SGLang 0.5.11+ (0.5.13+ with Mooncake), Dynamo 1.2+ | Per tier | Per tier (HiCache events) | - | HiCache + Mooncake (`--shared-cache-type hicache`) |
| TensorRT-LLM | Dynamo 1.3.0+ | Cached or not, no tier (`--publish-kv-events`) | Same as GPU | - | - |

Per-tier engines get separate credit for host and disk hits; see [Tune Routing for KVCR](kvcr-routing-tuning.md). The default router policy credits GPU and host hits only: disk and shared-pool credit needs `dynamo-linear-cost-fn` or `kvcr`, and peer credit needs `kvcr`. For setup per framework, see the [Offloading Support Matrix](../modular-components/router/offloading-support-matrix.md) in the Router section. For TensorRT-LLM the router sees that a block is cached, not where, so per-tier weights do not apply. To confirm the router receives KV events, check `dynamo_component_kv_cache_events_applied` on the frontend's `/metrics`.

## Background

Long contexts and high concurrency push KV cache past GPU memory, which is why cache managers spill to host memory and storage. For design background on the external managers in the table above, see the [Mooncake Store design](https://kvcache-ai.github.io/Mooncake/design/mooncake-store.html), [FlexKV](https://github.com/taco-project/FlexKV), and [LMCache](https://lmcache.ai/).

## Advanced: Use It Without the Rest of Dynamo

Most deployments manage KV cache as part of the whole system: the router credits cached blocks when it picks a worker, and KVCR moves blocks where the router directs. Parts of this work on their own:

- **Engine-native offloading** (vLLM `OffloadingConnector`, SGLang HiCache) and the external managers LMCache, FlexKV, and Mooncake are engine or library features. They offload and reuse KV cache without Dynamo; Dynamo adds routing that knows where the blocks are.
- **KVCR** fetches blocks from peers on the KV router's hints, so it is built for use with the Dynamo router.
- **The KV indexer** can run as its own service, so a router you already have can ask which workers hold a prefix: see [Standalone KV Indexer](../modular-components/router/standalone-indexer.md).

## Related Topics

- [KV Cache Runner (KVCR)](kvcr.md)
- [How KV Hints Work](kv-hints.md)
- [Tune Routing for KVCR](kvcr-routing-tuning.md)
- [Verify and Monitor KVCR](kvcr-testing-monitoring-vllm.md)
- [Troubleshoot KVCR](troubleshoot-kvcr.mdx)
- [Configure KVCR for vLLM](configure-kvcr-vllm.md)
- [Configure KVCR for SGLang](configure-kvcr-sglang.md)
- [KV-Aware Routing](../concepts/system-architecture/kv-aware-routing.md)
- [Topology-Aware KV Transfer](../modular-components/router/topology-aware-kv-transfer.md)
- [Offloading Support Matrix](../modular-components/router/offloading-support-matrix.md)
