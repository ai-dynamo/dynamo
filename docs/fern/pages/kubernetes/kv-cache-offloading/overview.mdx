---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Set up KV Cache Offloading
subtitle: Keep more KV cache than fits in GPU memory, and let workers reuse each other's cached prefixes.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

KV cache offloading lets a worker keep KV blocks after they leave GPU memory, so a later request that repeats a prefix reuses it instead of recomputing prefill. Dynamo's recommended way to do this on Kubernetes is **KV Cache Runner (KVCR)**. Dynamo release images do not include KVCR yet, so you build your own image; KVCR with SGLang is a preview. LMCache, FlexKV, and SGLang HiCache remain available as [other integrations](#other-integrations).

This is a how-to for a DynamoGraphDeployment (DGD). If you have not authored one yet, start with the [DGD Guide](../model-deployment/deploy-with-dgd.md).

## Why KVCR

KVCR is Dynamo's distributed KV cache manager. Each worker keeps a pool of KV blocks in host memory, and the KV router uses it in two ways:

- **It credits cached blocks when it picks a worker.** Workers publish KV events for their GPU cache and their KVCR pool, so the router knows which worker holds which prefix.
- **It lets a worker fetch blocks another worker already computed.** When the router sends a request to a worker that lacks part of a prefix, it attaches a hint naming a peer that has it, and the worker's KVCR fetches the blocks over NIXL.

Engine-native offloading, and connectors such as LMCache, keep a cache for one worker. KVCR shares it across workers and nodes, directed by the router that already sees cache, load, and topology. For the design, see [KV Cache Runner (KVCR)](../../developer-guide/knowledge-base/kv-offload/kvcr.md).

## Before You Begin

The KVCR examples need:

- GPU nodes with an RDMA resource, because KVCR moves blocks between workers over NIXL.
- The Dynamo operator with the Grove workload provider.
- A runtime image with matching Dynamo, engine, KVCR, and NIXL builds. Dynamo release images do not include the KVCR package yet; build one from the KVCR quick start for [vLLM](https://github.com/ai-dynamo/kvcr/blob/release/0.2.1/docs/quick-start-vllm.md) or [SGLang](https://github.com/ai-dynamo/kvcr/blob/release/0.2.1/docs/quick-start-sglang.md).
- The frontend's KV router (`--router-mode kv`). KVCR fetches are planned by the router.

Each deployment page lists its exact requirements.

## Deploy With KVCR

| Engine | Page | What it deploys |
|---|---|---|
| vLLM | [Deploy KVCR with vLLM](../../developer-guide/knowledge-base/kv-offload/kvcr-kubernetes-vllm.md) | A frontend with the KV router and two vLLM workers on two nodes, each with an in-process KVCR pool. Example: [`examples/backends/vllm/deploy/kvcr/agg.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/kvcr/agg.yaml) |
| vLLM, cache survives a worker crash | [Deploy KVCR Guard with vLLM](../../developer-guide/knowledge-base/kv-offload/kvcr-guard-kubernetes-vllm.md) | The same, with the pool in a Guard service beside each worker |
| SGLang | [Deploy KVCR with SGLang](../../developer-guide/knowledge-base/kv-offload/kvcr-kubernetes-sglang.md) | Two SGLang workers sharing KV cache through KVCR in HiCache mode. **Preview**: needs a custom image built from SGLang main. SGLang does not support Guard yet |

After deploying, [Verify and Monitor KVCR](../../developer-guide/knowledge-base/kv-offload/kvcr-testing-monitoring-vllm.md) shows how to confirm that a transfer happened. By default the router credits only blocks a worker already holds; to make it choose a worker that could fetch a prefix, see [Tune Routing for KVCR](../../developer-guide/knowledge-base/kv-offload/kvcr-routing-tuning.md).

## Other Integrations

Use another cache manager when you already run it, or need a feature KVCR does not provide yet:

| Integration | Engine | Page |
|---|---|---|
| **LMCache** | vLLM | [Offload KV Cache with LMCache, FlexKV, or HiCache](./other-integrations.mdx#configure-lmcache-on-a-vllm-worker) |
| **LMCache MP** | vLLM | [Deploy LMCache MP](./lmcache.mdx): a per-node LMCache MP DaemonSet shared with the workers over cross-Pod CUDA IPC |
| **FlexKV** | vLLM | [Offload KV Cache with LMCache, FlexKV, or HiCache](./other-integrations.mdx#choose-a-connector) |
| **SGLang HiCache** | SGLang | [Offload KV Cache with LMCache, FlexKV, or HiCache](./other-integrations.mdx#choose-a-connector) |

For how each one plugs into Dynamo, what the KV router can see from it, and vendor storage integrations, see [KV Cache Integrations](../../developer-guide/knowledge-base/kv-offload/integrations/overview.md).

## Related Pages

- [KV Cache Management Overview](../../developer-guide/knowledge-base/kv-offload/overview.md): cache tiers, internal and external cache managers, and how routing affects them.
- [Local KV Cache Offloading](../../cli/kv-cache-offloading/overview.mdx): the same choice when you run Dynamo outside Kubernetes.
- [KV-Aware Routing](../kv-aware-routing/overview.md)
