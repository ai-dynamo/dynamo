---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Offload KV Cache Locally
subtitle: Extend KV cache capacity beyond GPU memory when running Dynamo from a container or Python environment
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

KV cache offloading moves reusable KV blocks from GPU memory to host memory or storage, so a later request that repeats a prefix reuses them instead of recomputing prefill. Dynamo's recommended way to do this is **KV Cache Runner (KVCR)**. Dynamo release images do not include KVCR yet, so you build your own image; KVCR with SGLang is a preview. LMCache, SGLang HiCache, and FlexKV remain available as [other integrations](#other-integrations).

## Why KVCR

KVCR is Dynamo's distributed KV cache manager. Each worker keeps a pool of KV blocks in host memory, and the KV router uses it in two ways:

- **It credits cached blocks when it picks a worker.** Workers publish KV events for their GPU cache and their KVCR pool, so the router knows which worker holds which prefix.
- **It lets a worker fetch blocks another worker already computed.** When the router sends a request to a worker that lacks part of a prefix, it attaches a hint naming a peer that has it, and the worker's KVCR fetches the blocks over NIXL.

Engine-native offloading, and connectors such as LMCache, keep a cache for one worker. KVCR shares it across workers, directed by the router. For the design, see [KV Cache Runner (KVCR)](../../developer-guide/knowledge-base/kv-offload/kvcr.md).

## Run KVCR on One Host

The local KVCR guides run the Dynamo frontend with the KV router and KVCR-enabled workers on one host with two GPUs, one GPU per peer. They need a runtime with matching Dynamo, engine, KVCR, and NIXL builds. Dynamo release images do not include the KVCR package yet, so each guide names the image to build, starting from the KVCR quick start for [vLLM](https://github.com/ai-dynamo/kvcr/blob/release/0.2.1/docs/quick-start-vllm.md) or [SGLang](https://github.com/ai-dynamo/kvcr/blob/release/0.2.1/docs/quick-start-sglang.md). The quick-start images use file-based discovery and TCP and ZeroMQ transports, so no etcd or NATS is needed on one host.

| Engine | Guide | Notes |
|---|---|---|
| vLLM | [Configure KVCR for vLLM](../../developer-guide/knowledge-base/kv-offload/configure-kvcr-vllm.md) | Guard (recommended: the pool survives a worker crash), KVCR pool, or peer-only for testing |
| SGLang | [Configure KVCR for SGLang](../../developer-guide/knowledge-base/kv-offload/configure-kvcr-sglang.md) | KVCR as a HiCache storage backend, the main SGLang mode. **Preview**: needs a custom image built from SGLang main |
| SGLang, load KV straight into GPU memory | [Configure KVCR Linker Mode for SGLang](../../developer-guide/knowledge-base/kv-offload/configure-kvcr-sglang-linker.md) | Linker mode. **Preview**: needs unmerged changes |

To confirm that a transfer happened, see [Verify and Monitor KVCR](../../developer-guide/knowledge-base/kv-offload/kvcr-testing-monitoring-vllm.md). To run KVCR on Kubernetes, see [Set up KV Cache Offloading](../../kubernetes/kv-cache-offloading/overview.mdx).

## Other Integrations

Use another cache manager when you already run it, or need a feature KVCR does not provide yet. [Offload KV Cache Locally with LMCache, HiCache, or FlexKV](./other-integrations.mdx) starts an aggregated deployment with one of them, sends requests through it, and checks that it runs:

| Integration | Engine | Cache tiers |
|---|---|---|
| **LMCache** | vLLM | Host and persistent L2 adapters |
| **HiCache** | SGLang | Host and optional external storage |
| **FlexKV** | vLLM | Host, SSD, cloud storage |

For how each one plugs into Dynamo, what the KV router can see from it, and vendor storage integrations, see [KV Cache Integrations](../../developer-guide/knowledge-base/kv-offload/integrations/overview.md).

## Next Steps

- Add [KV-aware routing](../kv-aware-routing/overview.mdx) when multiple workers can reuse cached prefixes.
- Combine KV cache offloading with [disaggregated serving](../disaggregated-serving/overview.mdx).
