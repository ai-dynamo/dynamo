---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Offload KV Cache with LMCache, FlexKV, or HiCache
subtitle: Add a KV cache offloading connector to a worker in a DynamoGraphDeployment so KV blocks spill to host memory or disk.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

Dynamo's recommended path for KV cache offloading is [KVCR](./overview.mdx). Use this page when you already run LMCache, FlexKV, or SGLang HiCache, or need a feature only they provide. For how each one plugs into Dynamo and what the KV router can see, see [KV Cache Integrations](../../developer-guide/knowledge-base/kv-offload/integrations/overview.md).

KV cache offloading lets a worker keep more KV cache than fits in GPU memory by spilling blocks to host (CPU) memory or local disk. This serves longer contexts and reuses cached prefixes across requests. This page shows how to turn it on **inside a DynamoGraphDeployment (DGD)** - the engine-internals and local-CLI details live in the per-backend pages linked at the end.

This is a [how-to](../model-deployment/deploy-with-dgd.md) for an existing deployment. If you have not authored a DGD yet, start with the [DGD Guide](../model-deployment/deploy-with-dgd.md).

## The pattern

Offloading is configured **on the worker**, not the Frontend. For vLLM workers, pass a `--kv-transfer-config` JSON argument that names and configures the connector:

```yaml
spec:
  components:
  - name: worker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          command:
          - python3
          - -m
          - dynamo.vllm
          args:
          - --model
          - Qwen/Qwen3-32B
          - --kv-transfer-config
          - '{"kv_connector":"<Connector>","kv_role":"kv_both","kv_connector_extra_config":{...}}'
```

<Steps toc={true}>
<Step title="Choose a connector" id="choose-a-connector">
Each offloading backend uses the same `--kv-transfer-config` hook with a different `kv_connector`. Pick one - they are alternatives, not layers.

| Backend | `kv_connector` | Sizing | Best for |
|---|---|---|---|
| **[KVCR](./overview.mdx#deploy-with-kvcr)** (recommended) | `OffloadingConnector` with `spec_name: TieringOffloadingSpec` (vLLM); SGLang uses its own flags | `cpu_bytes_to_use` in `kv_connector_extra_config` | A cache shared across workers and nodes, directed by the KV router. Deploy it from [KV Cache Offloading](./overview.mdx#deploy-with-kvcr), not from this page |
| **[LMCache MP](./lmcache.mdx)** | `LMCacheMPConnector` | LMCache server config (`LMCacheEngine` CR) | Prefill-once / reuse-everywhere across a fleet |
| **vLLM Native Offloading** | `OffloadingConnector` | `cpu_bytes_to_use` in `kv_connector_extra_config` | Single-worker local CPU offloading with no extra server |
| **FlexKV** | `FlexKVConnectorV1` | `DYNAMO_USE_FLEXKV=1`, `FLEXKV_CPU_CACHE_GB` (env) | Distributed KV offloading runtime |
| **SGLang HiCache** | n/a - use `--enable-hierarchical-cache` on the worker and `DYN_SHARED_CACHE_TYPE` on the frontend instead | `DYN_SHARED_CACHE_MULTIPLIER` | SGLang hierarchical cache with a tier-aware router |

<Note>
SGLang HiCache does not use the `--kv-transfer-config` connector mechanism. Set `--enable-hierarchical-cache` in the SGLang worker's `args`, and set `DYN_SHARED_CACHE_TYPE` in the frontend's container `env`: the KV router reads it, not the worker. See [Using HiCache](../../developer-guide/knowledge-base/modular-components/backends/kv-cache-offloading.mdx).
</Note>

</Step>
<Step title="Configure offloading on a vLLM worker" id="configure-lmcache-on-a-vllm-worker">
For multi-worker or multi-tier LMCache offloading, deploy the per-node `LMCacheEngine` DaemonSet and connect workers with `LMCacheMPConnector` as shown in [Deploy LMCache MP](./lmcache.mdx).

For single-worker local CPU offloading with no separate server, configure vLLM's built-in `OffloadingConnector`:

```yaml
spec:
  components:
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          command:
          - python3
          - -m
          - dynamo.vllm
          args:
          - --model
          - Qwen/Qwen3-0.6B
          - --kv-transfer-config
          - '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":21474836480}}'
          envFrom:
          - secretRef:
              name: hf-token-secret
          resources:
            limits:
              nvidia.com/gpu: "1"
              memory: 40Gi
            requests:
              nvidia.com/gpu: "1"
              memory: 30Gi
```

Two things to size together:

- `cpu_bytes_to_use` sets the host-memory cache size in bytes for each worker (`21474836480` = 20 GiB).
- `resources.limits.memory` must hold the offloaded KV tier and the engine's normal host-memory footprint.

Use [LMCache MP](./lmcache.mdx) when the deployment needs shared cross-worker caching or persistent L2 storage tiers beyond host memory.

</Step>
<Step title="Verify" id="verify">
After the worker is `Running`, send repeated requests that share a long prefix and compare Time To First Token (TTFT) across them. For LMCache MP, also check the `lmcache_mp_` metrics as described in [Deploy LMCache MP](./lmcache.mdx).

</Step>
</Steps>

## Related pages

These cover engine internals, the local-CLI workflow, and tuning for each backend:

- [Deploy LMCache MP](./lmcache.mdx) - full LMCache MP deployment walkthrough (operator, `LMCacheEngine`, worker).
- [Local KV Cache Offloading](../../cli/kv-cache-offloading/overview.mdx) - compare the available backends and run their local examples.
- [Using HiCache](../../developer-guide/knowledge-base/modular-components/backends/kv-cache-offloading.mdx) - SGLang hierarchical cache.
- [Publish KV Events](../../developer-guide/advanced-customizations/writing-custom-backends/publish-kv-events.md) - publish KV events from a custom engine.
