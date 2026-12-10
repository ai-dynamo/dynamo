---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: KV Cache Integrations
subtitle: How external KV cache managers and storage systems plug into Dynamo
---

Many teams already have a place to keep KV cache outside GPU memory: an open-source cache layer such as LMCache, a shared store such as Mooncake, or a storage system from a vendor. This section explains how each of those plugs into a Dynamo deployment, and what the KV router can see once it does. For the tiers and cache managers Dynamo ships, start with the [KV Cache Management Overview](../overview.md).

## How a Provider Plugs In

A provider connects through one of five interfaces. The interface decides which engines it works with and whether the router can credit the blocks it holds when it picks a worker.

| Interface | Who calls the provider | Engines | Router sees the provider's blocks |
| --- | --- | --- | --- |
| **vLLM KV connector** (`--kv-transfer-config`) | vLLM, inside the worker | vLLM | Only blocks the connector reports as local to the worker. Events for shared or remote pools are dropped. |
| **SGLang HiCache storage backend** (`--hicache-storage-backend`) | SGLang HiCache | SGLang | Mooncake: yes, with `--shared-cache-type hicache` (**Experimental.**). Other backends: host tier only. |
| **NIXL storage plug-in** | A cache manager that uses NIXL for storage I/O | Through that cache manager | The same as the cache manager on top. |
| **KVCR tier** | KV Cache Runner, directed by router hints | vLLM, SGLang | Yes. |
| **Your own KV events** | The provider publishes KV events itself | Any | Yes, for blocks reported as local to the worker. |

The router credits blocks a worker can fetch from a KVCR peer when the worker-selection policy sets `shared_cache_multiplier` above `0`; see [Tune Routing for KVCR](../kvcr-routing-tuning.md). The router has no index of other shared pools yet: a block stored once for all workers in a shared tier is credited only through the SGLang HiCache path above.

## Providers

### Open Source

**Deploy it** links go to the Deployment tab.

| Provider | What it is | Interface | Status | How it works | Deploy it |
| --- | --- | --- | --- | --- | --- |
| **LMCache** | Open-source KV cache engine: CPU memory, local storage, and remote stores | vLLM KV connector (`LMCacheConnectorV1`, `LMCacheMPConnector`) | Documented | [LMCache with vLLM](../../modular-components/backends/kv-cache-offloading.mdx#lmcache) | [Kubernetes](../../../../kubernetes/kv-cache-offloading/other-integrations.mdx), [LMCache MP on Kubernetes](../../../../kubernetes/kv-cache-offloading/lmcache.mdx), [Local](../../../../local/kv-cache-offloading/other-integrations.mdx) |
| **FlexKV** | Distributed KV cache runtime from Tencent Cloud: GPU, CPU, and SSD tiers, reuse across nodes | vLLM KV connector (`FlexKVConnectorV1`) | Documented; needs a custom image | [FlexKV with vLLM](../../modular-components/backends/kv-cache-offloading.mdx#flexkv) | [Kubernetes](../../../../kubernetes/kv-cache-offloading/other-integrations.mdx), [Local](../../../../local/kv-cache-offloading/other-integrations.mdx) |
| **Mooncake** | Shared KV store used as SGLang HiCache's external tier; any worker can fetch blocks another stored | SGLang HiCache storage backend | Documented | [SGLang HiCache](../../modular-components/backends/kv-cache-offloading.mdx) | [Kubernetes](../../../../kubernetes/kv-cache-offloading/other-integrations.mdx), [Local](../../../../local/kv-cache-offloading/other-integrations.mdx) (HiCache tab) |
| **KVCR** | Dynamo's distributed KV cache manager: workers reuse blocks other workers computed, directed by the KV router | KVCR tier | Recommended; build your own image, since Dynamo release images do not include KVCR yet. SGLang support is a preview. Local disk **Experimental.** | [KV Cache Runner](../kvcr.md) | [Kubernetes](../../../../kubernetes/kv-cache-offloading/overview.mdx), [Local](../../../../local/kv-cache-offloading/overview.mdx) |

## Moving From KVBM

Much published material on storage providers and Dynamo describes KVBM, Dynamo's earlier KV block manager. KVBM was removed in v1.8.0. Its replacements are engine-native offloading, LMCache, or FlexKV; see [Deprecations](../../../../reference/general/releases/deprecations.mdx). If a provider's guide uses `DynamoConnector` or `DYN_KVBM_*` settings, ask the provider for a path on one of the interfaces above.

## Build an Integration

- To report your tier to the router, publish KV events: [Publish KV Events](../../../advanced-customizations/writing-custom-backends/publish-kv-events.md).
- To add a storage backend under NIXL, write a NIXL plug-in: [NIXL Backend Guide](https://github.com/ai-dynamo/nixl/blob/main/docs/BackendGuide.md).

## Related Topics

- [Offloading Support Matrix](../../modular-components/router/offloading-support-matrix.md)
- [NIXL](../../modular-components/nixl/overview.mdx)
- [KV Cache Offloading on Kubernetes](../../../../kubernetes/kv-cache-offloading/overview.mdx)
