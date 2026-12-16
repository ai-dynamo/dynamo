---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Engine KV Cache Offloading
subtitle: Each engine's own KV cache offloading, and how the Dynamo KV router works with it
---

Each engine can keep KV cache beyond GPU memory with its own mechanism: vLLM through its KV connector interface (its native `OffloadingConnector`, or LMCache and FlexKV), and SGLang through HiCache. This page covers those engine-side mechanisms and how Dynamo's KV router works with each; pick your engine's tab in each section.

To reuse KV cache across workers and nodes with the router directing it, Dynamo's recommended path is the KV Cache Runner (KVCR), which works with vLLM and SGLang: see [KV Cache Management](../../kv-offload/overview.md) and [KVCR](../../kv-offload/kvcr.md).

## Overview

<Tabs>
<Tab title="vLLM">

This guide shows how to run vLLM's native CPU KV cache offloading
(`OffloadingConnector`) with Dynamo's KV router. For Dynamo-side offloading
backends such as LMCache and FlexKV, see
[LMCache](#lmcache) and [FlexKV](#flexkv) below.

</Tab>
<Tab title="SGLang">

This guide covers running SGLang's Hierarchical Cache (HiCache) with Dynamo, and how the Dynamo KV router integrates with HiCache for tier-aware worker selection when workers share an external pool such as Mooncake.

SGLang HiCache extends RadixAttention with a multi-tier KV cache that transparently moves pages between GPU HBM, host memory, and an optional external storage backend (e.g. Mooncake). For a full description of HiCache itself - flag reference, storage backends, memory layouts, prefetch policies - see SGLang's own documentation:

- [SGLang HiCache Design](https://docs.sglang.io/docs/advanced_features/hicache_design)
- [SGLang HiCache Best Practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices)

What Dynamo adds on top of HiCache:

- **Tier-aware routing.** The KV router tracks which cache tier each block lives on (GPU / Host / External) and uses that when scoring candidate workers - not just device overlap.
- **Shared-pool awareness.** When an external backend such as Mooncake is configured, the router tracks Mooncake object events so it can discount prefill cost for blocks any worker can fetch, not just blocks the candidate holds locally.

If you are running a single worker with HiCache and no shared pool, no Dynamo-side configuration is required - the worker reports KV events to the router as usual.

</Tab>
</Tabs>

## Support Matrix

<Tabs>
<Tab title="vLLM">

Status legend: ✅ validated end to end · ⚠️ available but not yet validated end to end · 🚧 Dynamo integration in progress · ❌ not yet supported.

| Combination | Status | Notes |
| --- | --- | --- |
| Aggregated serving + event-driven KV routing (`--router-mode kv`) | ✅ | Requires the versions and flags below. |
| Chunked offloading (offload `block_size` larger than the GPU block size) | ✅ | Validated with 256-token offload blocks over a 16-token GPU block size. |
| Approximate KV routing (`--no-router-kv-events`) | ✅ | Validated with two workers. The router predicts GPU-tier reuse only, so lower-tier weights have no effect. |
| Disaggregated serving (`MultiConnector`: `NixlConnector` + `OffloadingConnector`) | ✅ | Dynamo selects the NIXL transfer protocol from the `NixlConnector` inside `MultiConnector`. |
| Tensor parallelism (TP > 1) | ✅ | Validated with TP=2, including GPU eviction, CPU reload, and one event stream per engine. |
| Models with sliding-window or Mamba/SSM layers | ✅ | Validated with Gemma-2 and Falcon-H1. The router sees only full-attention KV cache groups. |
| Disk and multi-tier offloading (`TieringOffloadingSpec`) | ⚠️ | vLLM main emits a unified `STORAGE` medium (FS/OBJ media removed in [vLLM #48123](https://github.com/vllm-project/vllm/pull/48123)); Dynamo maps `STORAGE` to the Disk lower tier. Cache-salted requests: see [Known Limitations](#known-limitations). |
| Shared-pool routing | 🚧 | Dynamo consumes per-event locality (`LOCAL` or absent → worker-local; `REMOTE` or unknown → dropped). A shared-pool index is still planned. |

</Tab>
</Tabs>

## Requirements

<Tabs>
<Tab title="vLLM">

<Info>
Router-visible CPU offloading requires **vLLM v0.24.0 or later** and **Dynamo 1.3.0 or later**.

- vLLM v0.24.0 adds self-describing KV events for the `OffloadingConnector`, opt-in via `"self_describing_kv_events": true`. Earlier versions publish placeholder CPU events with no token payload, which the router cannot index.
- Dynamo 1.3.0 maps vLLM's `medium=CPU` events to the router's host tier and adds `--router-host-cache-hit-weight`.
</Info>

Three settings are required, and none is on by default:

1. On every worker, enable KV event publishing with `--kv-events-config` - `--router-mode kv` on the frontend does not enable it (see [KV-Aware Routing](vllm/overview.md#feature-support-matrix)).
2. On every worker, set `"self_describing_kv_events": true` inside `kv_connector_extra_config`.
3. On the frontend, select event-driven KV routing with `--router-mode kv`.

Prefix caching must stay enabled on the workers; `python -m dynamo.vllm` enables it by default.

</Tab>
<Tab title="SGLang">

<Info>
Tier-aware shared cache routing requires SGLang 0.5.11 or later. SGLang 0.5.11 includes [sgl-project/sglang#22894](https://github.com/sgl-project/sglang/pull/22894) ("fix(hicache): emit KV events for L2 host cache insertions"), which adds the host-tier KV events used by the router. The Dynamo 1.3.0 SGLang runtime image ships with SGLang 0.5.15 and satisfies this requirement.
</Info>

Earlier SGLang versions do not emit `medium=CPU_PINNED` for Host-tier residency, so the router can only track GPU events regardless of Mooncake configuration.

You also need:

- Dynamo router started with `--shared-cache-type hicache` (see [Configuration](#configuration)).
- A Mooncake master with KV events enabled. This requires the event publisher introduced by [kvcache-ai/Mooncake#2214](https://github.com/kvcache-ai/Mooncake/pull/2214) until that change is available in a Mooncake release.
- A Mooncake KV event endpoint reachable from the Dynamo frontend host. Worker-side Mooncake config (event endpoint, page size, TP/PP layout, split-head layout, and prefetch threshold) is published automatically through each worker's registration metadata.

</Tab>
</Tabs>

## Setup

<Tabs>
<Tab title="vLLM">

**vLLM workers** - native CPU offloading with router-usable events:

```bash
export PYTHONHASHSEED=0   # deterministic block hashes across workers

CUDA_VISIBLE_DEVICES=0 python -m dynamo.vllm \
  --model Qwen/Qwen3-0.6B \
  --block-size 16 \
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":17179869184,"block_size":256,"self_describing_kv_events":true}}' \
  --kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20080","enable_kv_cache_events":true}'
```

Launch additional workers with their own `CUDA_VISIBLE_DEVICES` and a unique `--kv-events-config` endpoint port per worker on the same host (for example `tcp://*:20081`).

**Dynamo frontend** - event-driven KV routing:

```bash
python -m dynamo.frontend \
  --http-port 8000 \
  --router-mode kv \
  --router-host-cache-hit-weight 1.0 \
  --router-prefill-load-scale 10
```

The router tuning flags are optional; see [Configuration](#configuration).

<Note>
The `--kv-transfer-config` and `--kv-events-config` JSON is vLLM-native - Dynamo passes engine flags through unchanged. `cpu_bytes_to_use` (16 GiB in this example) is the total pinned host memory for the CPU tier, shared across the engine's workers rather than per rank.
</Note>

</Tab>
<Tab title="SGLang">

### Running SGLang with HiCache

Launch a worker with HiCache enabled:

```bash
python -m dynamo.sglang \
  --model-path Qwen/Qwen3-0.6B \
  --page-size 64 \
  --enable-hierarchical-cache \
  --hicache-ratio 2 \
  --hicache-write-policy write_through \
  --hicache-storage-backend nixl \
  --skip-tokenizer-init
```

Then start the frontend:

```bash
python -m dynamo.frontend --http-port 8000
```

<Note>
The HiCache flags (`--enable-hierarchical-cache`, `--hicache-ratio`, `--hicache-write-policy`, `--hicache-storage-backend`, `--hicache-mem-layout`, etc.) are SGLang-native - Dynamo passes them through unchanged. See [SGLang's best-practices doc](https://docs.sglang.io/docs/advanced_features/hicache_best_practices) for the complete flag reference and tuning guidance.
</Note>

### Setup

<Warning>
SGLang 0.5.11 through 0.5.12.x bundle Mooncake 0.3.10.post2, which is affected by an upstream `MemcpyWorkerPool` crash when both `--enable-metrics` and `--disable-piecewise-cuda-graph` are set on the worker. Upgrade to SGLang 0.5.13 or later, which bundles Mooncake 0.3.11.post1 with [the upstream fix](https://github.com/kvcache-ai/Mooncake/pull/2001), or omit both flags. The setup below omits them.
</Warning>

**SGLang worker** - HiCache with Mooncake storage:

```bash
python -m dynamo.sglang \
  --model-path Qwen/Qwen3-0.6B \
  --page-size 64 \
  --enable-hierarchical-cache \
  --hicache-ratio 2 \
  --hicache-write-policy write_through \
  --hicache-storage-backend mooncake \
  --hicache-storage-backend-extra-config '{"master_server_address": "mooncake-master.internal:50051", "enable_group_semantics": true}' \
  --skip-tokenizer-init
```

Launch additional workers on other GPUs / hosts with the same Mooncake config so they back to the same cluster.

**Dynamo frontend** - configure the Mooncake event endpoint and enable tier-aware routing:

```bash
DYN_MOONCAKE_KV_EVENTS_ENDPOINT=tcp://mooncake-master.internal:5557 \
python -m dynamo.frontend \
  --http-port 8000 \
  --router-mode kv \
  --shared-cache-type hicache \
  --shared-cache-multiplier 0.5
```

</Tab>
</Tabs>

## Configuration

<Tabs>
<Tab title="vLLM">

These are the main settings for the common CPU-offloading path. For all
connector options, see
[vLLM's KV offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/).

**Worker side (`kv_connector_extra_config` keys):**

| Key | Default | Description |
| --- | --- | --- |
| `self_describing_kv_events` | `false` | Publish CPU-tier events that the router can index. |
| `cpu_bytes_to_use` | - (required) | Total pinned host bytes for the CPU tier, shared across the engine's workers. |
| `block_size` | GPU block size | Offload granularity in tokens; must be a multiple of the GPU `--block-size`. Larger blocks reduce event volume and transfer overhead. |

**Frontend side (Dynamo router):**

| Flag | Env var | Default | Description |
| --- | --- | --- | --- |
| `--router-host-cache-hit-weight` | `DYN_ROUTER_HOST_CACHE_HIT_WEIGHT` | `0.75` | Credit for CPU-tier prefix overlap relative to GPU overlap. |
| `--router-prefill-load-scale` | `DYN_ROUTER_PREFILL_LOAD_SCALE` | `1.0` | Scales the prompt-side prefill load that remains after cache-overlap and lower-tier credits are subtracted. Deprecated: set `prefill_load_scale` in the router policy file instead. |

Tune these values for your workload only after [verifying](#verification) that
CPU-tier events reach the router. See
[Configuration and Tuning](../router/configuration-and-tuning.md)
for the full router reference.

</Tab>
<Tab title="SGLang">

| Flag                        | Env var                       | Default | Description                                                                                                                                                        |
| --------------------------- | ----------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--shared-cache-type`       | `DYN_SHARED_CACHE_TYPE`       | `none`  | `none` disables shared-pool tracking; `hicache` enables the Mooncake event-backed index.                                                                           |
| `--shared-cache-multiplier` | `DYN_SHARED_CACHE_MULTIPLIER` | `0.5` with `--shared-cache-type hicache`, otherwise `0` | Discount factor for shared-pool hits. `0.0` ignores them; `0.5` treats a shared hit as half a device hit; `1.0` treats shared and device hits equally. Deprecated: set `shared_cache_multiplier` in the router policy file instead. |
| -                           | `DYN_MOONCAKE_KV_EVENTS_ENDPOINT` | unset | Mooncake PUB endpoint consumed by the frontend. When unset, Dynamo uses one consistently advertised worker endpoint. |

Set `shared_cache_multiplier` in the [default policy parameters](../router/configuration-and-tuning.md#configure-the-default-policy). The default is `0.5` when shared cache is enabled. The legacy flag and environment variable are deprecated; per-request score overrides do not apply to the default policy.

<Warning>
During a mixed-version rollout, set `--shared-cache-multiplier 0.5` explicitly on workers that advertise HiCache routing configuration until all frontends support policy-owned defaults. Older frontends interpret an omitted multiplier as zero and give shared-cache hits no scoring credit. Use your existing value if you have tuned this multiplier.
</Warning>

Set `DYN_MOONCAKE_KV_EVENTS_ENDPOINT` on the frontend to the Mooncake PUB endpoint, such as `tcp://mooncake-master.internal:5557`. The endpoint must be reachable from the frontend. Workers can advertise the same variable as a fallback, but a missing worker value does not disable shared-cache routing.

Set `enable_group_semantics` to `true` in `--hicache-storage-backend-extra-config` to include SGLang logical group IDs in Mooncake metadata. Dynamo falls back to exact physical-key checks when group metadata is unavailable.

</Tab>
</Tabs>

## How Routing Works

<Tabs>
<Tab title="vLLM">

vLLM copies sealed GPU KV blocks to pinned CPU memory. Dynamo adds:

- **Tier-aware KV routing.** The router credits CPU-tier prefix overlap when
  choosing a worker, weighted by `--router-host-cache-hit-weight`.
- **Event relay.** Each worker relays vLLM's GPU and CPU KV events from the
  local ZMQ publisher to the Dynamo event plane.

The GPU and CPU copies then evict independently:

| Transition | Event emitted |
| --- | --- |
| Prefill seals a GPU block | `store(GPU)` |
| Async GPU → CPU copy completes | `store(CPU)` |
| GPU copy evicted (block still resident on CPU) | `remove(GPU)` |
| CPU copy evicted | `remove(CPU)` |

Without this event wiring, offloading still works inside each worker, but the
router treats CPU-resident prefixes as cache misses.

</Tab>
<Tab title="SGLang">

### Tier-Aware Shared KV Cache Routing

When you scale out to multiple SGLang workers that share an external pool such as [Mooncake](https://github.com/kvcache-ai/Mooncake), the Dynamo router can be made tier-aware. It tracks per-tier residency from worker events and consults the shared pool directly so that blocks cached anywhere in the cluster - not just on the candidate worker's GPU - contribute to worker scoring.

#### Why

By default the router's radix tree only reflects blocks resident in **GPU HBM** on each worker. HiCache silently demotes blocks to host memory and further to Mooncake as the device pool fills, but the router never sees those transitions. A worker that has the full request prefix on host + Mooncake looks identical to a cold worker. The router ends up treating "fetchable from Mooncake in milliseconds" the same as "must be recomputed from scratch."

#### Event model

SGLang's `HiRadixCache` emits `BlockStored` / `BlockRemoved` events carrying a `medium` field on every tier transition:

| Transition                                      | Event emitted        |
| ----------------------------------------------- | -------------------- |
| Fresh prefill writes blocks to GPU              | `store(GPU)`         |
| GPU → Host copy (after async DMA completes)     | `store(CPU_PINNED)`  |
| GPU evicted, block still resident on Host       | `remove(GPU)`        |
| Host evicted (block gone from all worker tiers) | `remove(CPU_PINNED)` |
| Host → GPU promotion (`load_back`)              | `store(GPU)`         |
| External → Host prefetch (L2 materialization)   | `store(CPU_PINNED)`  |

`CPU_PINNED` is the value SGLang's `HiRadixCache` actually emits for host-tier blocks (page-locked memory). The rest of this guide uses `CPU_PINNED` to match the on-the-wire string; "Host" is the conceptual tier name.

A few properties the router relies on:

- **Ordering.** `store(new_tier)` is emitted before `remove(old_tier)` so the block is never invisible to the router during a transition.
- **DMA safety.** `store(CPU_PINNED)` for a GPU→Host copy is deferred until `finish_event.synchronize()` confirms the DMA landed - events never fire before bytes are resident.
- **Per-tier tracking.** A block can be on GPU and Host simultaneously. The router records both and picks the highest-priority tier when scoring overlap.

#### How it works

![An SGLang worker with HiRadixCache sends KV events (store and remove, each with the tier medium) to the router, which keeps a per-tier radix tree. The worker also writes pages to the Mooncake shared pool. The Mooncake master sends object events (stored and removed) to the router, which keeps a shared-pool index. The router checks both indexes when it scores workers.](../../../../../assets/img/sglang-hicache-events.svg)

The router maintains two indexes:

- Its own radix tree, built from worker KV events (per-tier).
- A set of Mooncake object keys and verified logical groups, built from the Mooncake master's event stream.

Request routing checks both indexes locally. When an event includes SGLang's `group_id`, the first lookup verifies every physical object in the group and caches the result. Later requests use one group lookup per page; any event for that group invalidates the cached result. Events without `group_id` use exact object-key checks.

If the event stream starts after Mooncake already contains objects, the shared-pool index starts empty and learns about subsequent events. A sequence gap clears the shared-pool index to avoid stale hits.

#### Scoring

For each candidate worker, the router computes a **logit** (lower wins):

```text
# Without shared cache
adjusted_prefill_blocks = max(
    prefill_blocks
    - overlap_score_credit * device_overlap_blocks
    - host_cache_hit_weight * host_overlap_blocks
    - disk_cache_hit_weight * disk_overlap_blocks,
    0,
)
logit = prefill_load_scale * adjusted_prefill_blocks + decode_blocks

# With shared cache
local_blocks = device_overlap_blocks + host_overlap_blocks + disk_overlap_blocks
shared_beyond = shared_cache_hits.loadable_beyond(local_blocks)
adjusted_prefill_blocks = max(
    prefill_blocks
    - overlap_score_credit * device_overlap_blocks
    - host_cache_hit_weight * host_overlap_blocks
    - disk_cache_hit_weight * disk_overlap_blocks
    - shared_cache_multiplier * shared_beyond,
    0,
)
logit = prefill_load_scale * adjusted_prefill_blocks + decode_blocks
```

`loadable_beyond(n)` counts the shared-cache pages SGLang prefetches after the `n` pages a worker already holds on GPU, host, or disk: the unbroken run of pages that starts at position `n`. SGLang stops prefetching at the first missing page, so pages after a gap do not count, and it skips a run shorter than its `prefetch_threshold` (set in `--hicache-storage-backend-extra-config`, default 256 tokens), so such a run counts as zero. Workers publish the threshold they use; for a worker from an earlier release that does not, the router assumes the 256-token default. Pages the worker holds on host earn host credit only. Requests that use a LoRA adapter get no shared-cache credit, because SGLang stores adapter pages under different keys.

**Worked example.** Request is 4 blocks, `shared_cache_multiplier = 0.5`, `block_size = 1`, `overlap_score_credit = 1.0` (the maximum device-local overlap credit). Shared pool contains blocks 0–3, and neither worker holds blocks on host. The workers set `prefetch_threshold` to 1, so both runs clear it; the 256-token default would skip these 2- and 4-token runs.

| Worker | Device overlap | `loadable_beyond` | Device credit | Shared credit | Adjusted prefill | Logit          |
| ------ | -------------- | ----------------- | ------------- | ------------- | ---------------- | -------------- |
| W0     | 2 (A, B)       | 2 (C, D)          | 2.0           | 1.0           | 1.0              | **1.0 - wins** |
| W1     | 0              | 4 (A, B, C, D)    | 0.0           | 2.0           | 2.0              | 2.0            |

W0 wins because it combines device-local reuse with shared-pool hits beyond that device prefix. The multiplier encodes the cost ratio of a Mooncake fetch relative to a fresh GPU compute - `0.5` means "fetching from shared is half as expensive as recomputing."

</Tab>
</Tabs>

## Known Limitations

<Tabs>
<Tab title="vLLM">

- **Cache-salted requests are not routable through `STORAGE`-tier events.**
  vLLM's self-describing offload events do not yet carry `extra_keys` (the
  per-block `cache_salt` and multimodal identifiers), so Dynamo cannot recover
  the cache namespace and indexes `STORAGE` blocks under their unsalted hash. A
  salted request then computes a salted query hash that never matches those
  entries, so the `STORAGE`-tier copy is missed by routing - a lost cache-hit
  opportunity, not a correctness problem (no wrong KV is returned). Populating
  `extra_keys` on offload events is a known upstream deferral tracked in
  vLLM RFC [#49413](https://github.com/vllm-project/vllm/issues/49413).

</Tab>
</Tabs>

## Verification

<Tabs>
<Tab title="vLLM">

Check that the router applies KV events:

```bash
curl -s localhost:8000/metrics | grep kv_cache_events_applied
```

The `event_type="stored",status="ok"` counter should increase as requests run.

To confirm CPU-tier routing, run the frontend with debug logging and repeat a
long prefix after it has been offloaded:

```bash
DYN_LOG=debug python -m dynamo.frontend --http-port 8000 --router-mode kv 2>&1 | grep "lower-tier"
```

A line like this confirms that the router consulted the CPU tier:

```text
Queried lower-tier indexer storage_tier=HostPinned queried_workers=2 matched_workers=1
```

</Tab>
<Tab title="SGLang">

**Events carry a medium.** Run the worker with `--log-level debug` and grep the log:

```bash
python -m dynamo.sglang ... --log-level debug 2>&1 | grep -E 'BlockStored|BlockRemoved'
# BlockStored(block_hashes=[...], medium=CPU_PINNED)
# BlockRemoved(block_hashes=[...], medium=GPU)
```

If `medium` is missing or Host-tier transitions never report `CPU_PINNED`, confirm that the worker runs SGLang 0.5.11 or later (or a custom build that includes PR #22894).

**Router sees the shared pool.** Shared-cache metrics are exposed on the frontend's Prometheus endpoint:

| Metric                                    | Meaning                                                                                 |
| ----------------------------------------- | --------------------------------------------------------------------------------------- |
| `router_shared_cache_hit_rate`            | Fraction of request blocks found in the shared pool (0.0–1.0).                          |
| `router_shared_cache_beyond_blocks`       | Shared-pool blocks the selected worker can load past its device, host, and disk prefix. |
| `dynamo_router_shared_cache_errors_total` | Shared-cache query and Mooncake subscriber failures.                                    |

```bash
curl -s localhost:8000/metrics | grep shared_cache
```

</Tab>
</Tabs>

## Troubleshooting

<Tabs>
<Tab title="vLLM">

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `kv_cache_events_applied` stays at zero | Workers started without `--kv-events-config` | Pass it on every aggregated worker with `"enable_kv_cache_events": true`. |
| GPU events apply, but no `storage_tier=HostPinned` activity | vLLM older than v0.24.0, or `self_describing_kv_events` not set (`--kv-offloading-backend native` does not set it) | Upgrade vLLM and set the flag. Dynamo-managed vLLM workers log a warning at startup when KV event publishing is enabled and the flag is missing. |
| No CPU store events although the flag is set | No complete offload block, or `cpu_bytes_to_use` is too small | Test with a prompt longer than the offload `block_size`, then increase the CPU pool if needed. |
| Prefix matches never span workers | Non-deterministic Python block hashing | Export `PYTHONHASHSEED=0` for every worker process. |

</Tab>
<Tab title="SGLang">

| Symptom                                                  | Likely cause                                                                 | Fix                                                                                           |
| -------------------------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `shared_cache_hit_rate` is always 0                     | Event endpoint missing, unreachable, or connected after objects were stored | Set `DYN_MOONCAKE_KV_EVENTS_ENDPOINT` on the frontend and inspect `dynamo_router_shared_cache_errors_total`. |
| Events only ever carry `medium=GPU`                     | SGLang older than 0.5.11 or a custom build missing [PR #22894](https://github.com/sgl-project/sglang/pull/22894) | Upgrade to SGLang 0.5.11 or later. |
| Workers registered but router never tracks shared cache | `--shared-cache-type` left at default `none`                                | Set `--shared-cache-type hicache` on the frontend.                                        |
| Shared hits do not affect worker selection              | `--shared-cache-multiplier 0.0`                                             | Raise the multiplier - typical starting range is `0.3`–`0.7`.                             |
| Page-size mismatch warnings                              | Router `--page-size` doesn't match worker `--page-size`                      | They must agree; the router hashes pages using the worker's page size.                        |
| Mooncake page-size mismatch on a DCP worker              | DCP widens radix-event blocks but Mooncake objects retain the physical page size | DCP with Mooncake shared-cache tracking is unsupported; use `--shared-cache-type none`.     |
| Router logs "no workers have HiCache enabled"            | No worker published `sglang_hicache_mooncake` metadata                       | Confirm workers started with `--hicache-storage-backend mooncake`.                            |

</Tab>
</Tabs>

## LMCache and FlexKV

<Tabs>
<Tab title="vLLM">

Dynamo supports multiple KV cache offloading backends for vLLM, allowing you to extend effective KV cache capacity beyond GPU memory using CPU RAM and disk storage. Each backend integrates through vLLM's connector interface and works with both aggregated and disaggregated serving.


| Backend                 | Source                                           |
| ----------------------- | ------------------------------------------------ |
| **[LMCache](#lmcache)** | [GitHub](https://github.com/LMCache/LMCache)     |
| **[FlexKV](#flexkv)**   | [GitHub](https://github.com/taco-project/FlexKV) |

### LMCache

[LMCache](https://github.com/LMCache/LMCache) is an open-source KV cache engine that provides prefill-once, reuse-everywhere caching with multi-level storage backends (CPU RAM, local storage, Redis, GDS, InfiniStore/Mooncake).


| Deployment             | Launch Script                                                                                                       |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Aggregated (MP server) | [`agg_lmcache_mp.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/launch/agg_lmcache_mp.sh) |


For local setup, see [KV Cache Offloading](../../../../cli/kv-cache-offloading/overview.mdx).

For Kubernetes deployment, see [Deploy LMCache MP](../../../../kubernetes/kv-cache-offloading/lmcache.mdx).

### FlexKV

[FlexKV](https://github.com/taco-project/FlexKV) is a scalable, distributed KV cache runtime developed by Tencent Cloud's TACO team. It supports multi-level caching (GPU, CPU, SSD), distributed KV cache reuse across nodes, and high-performance I/O via io_uring and GPUDirect Storage.


| Deployment              | Launch Script                                                                         |
| ----------------------- | ------------------------------------------------------------------------------------- |
| Aggregated              | [`agg_flexkv.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/launch/agg_flexkv.sh)               |
| Aggregated + KV routing | [`agg_flexkv_router.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/launch/agg_flexkv_router.sh) |
| Disaggregated           | [`disagg_flexkv.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/launch/disagg_flexkv.sh)         |


For local setup, see [KV Cache Offloading](../../../../cli/kv-cache-offloading/overview.mdx).

</Tab>
</Tabs>

## Further Reading

<Tabs>
<Tab title="vLLM">

- [Offloading Support Matrix](../router/offloading-support-matrix.md) - cross-framework support matrix for KV routing with offloading
- [vLLM KV offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/) - connector configuration reference
- [Configuration and Tuning](../router/configuration-and-tuning.md) - full router flag reference, including lower-tier cache-hit weights
- [Router Guide](../router/router-guide.md) - routing modes and deployment topologies

### See Also

- **[Routing Concepts](../router/routing-concepts.md)**: Routing requests based on KV cache state
- **[Disaggregated Serving](../../concepts/system-architecture/disaggregated-serving.md)**: Prefill/decode separation architecture

</Tab>
<Tab title="SGLang">

- [SGLang HiCache Design](https://docs.sglang.io/docs/advanced_features/hicache_design) and [Best Practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices)
- [Mooncake](https://github.com/kvcache-ai/Mooncake) - the shared KV store used as the external tier
- [SGLang PR #22894](https://github.com/sgl-project/sglang/pull/22894) - the tier-annotated events prerequisite
- [KV Events for Custom Engines](../../../advanced-customizations/writing-custom-backends/publish-kv-events.md) - the event protocol contract for backends other than SGLang

</Tab>
</Tabs>
