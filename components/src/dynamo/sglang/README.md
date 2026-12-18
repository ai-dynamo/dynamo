<!-- # SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 -->

# SGLang

See [docs/backends/sglang/](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/sglang/overview.md) for documentation.

## Recurrent checkpoint events

For hybrid models (attention plus Mamba, Gated DeltaNet, KDA or short-conv layers),
`DYN_SGLANG_RECURRENT_KV_EVENTS=1` makes the worker ask SGLang to publish one
tagged `BlockStored` per cached recurrent state and a tagged `BlockRemoved` when
the state is evicted, in each storage tier that holds it
(`KVEventsConfig.publish_recurrent_checkpoints`, sgl-project/sglang#51647).
SGLang has one recurrent cache group. The worker declares it to the KV event
publisher, which publishes each state event as one `recurrent_checkpoint` event,
as it does for vLLM's groups. The router then credits the worker only up to its
deepest checkpoint in each tier instead of every cached attention page. The
default remains attention-only publication; enable the option only after all
routers, indexers, and event consumers have been upgraded to support
`kv_cache_group` events.

The option needs `--kv-events-config` with a ZMQ publisher, the radix cache, the
local indexer (`enable_local_indexer=True`, the default), and an SGLang with
`publish_recurrent_checkpoints`. A hybrid model that lacks any of them fails at
startup, as does the state-agent event source: a router would wait for
checkpoints that never arrive. A model without recurrent layers ignores the
option. SGLang keeps states on `lcm(Mamba chunk, page_size)` token boundaries,
and the router credits the checkpoint hashes the worker publishes, so no page
size is required. The runtime metadata is `{"recurrent_groups": [1]}`, the shape
vLLM publishes, and is advertised only by a worker whose KV event publisher was
set up. Dynamo's pinned SGLang does not publish checkpoints until
sgl-project/sglang#51647 is in it.

## KVCR-owned inventory

> [!IMPORTANT]
> **Dynamo 1.8.0.** The official Dynamo 1.8.0 SGLang CUDA runtime image is built on
> stock SGLang 1.0.0 (`lmsysorg/sglang:v1.0.0-cu130-runtime`). It does not install
> KVCR and does not include the KVCR HiCacheStorage or direct linker adapter.
> Stock SGLang 1.0.0 does not accept `kvcr` as a value for
> `--hicache-storage-backend` or `--unified-cache-external-linker-backend`.
> Installing the KVCR package does not change that: both paths below need an
> SGLang build that includes the KVCR adapter.
>
> - **HiCacheStorage** (`--hicache-storage-backend kvcr`): the adapter is on SGLang
>   `main` ([#51381](https://github.com/sgl-project/sglang/pull/51381)) but in no
>   SGLang release yet. The KVCR 0.2.0 quick start builds it from SGLang commit
>   `24a3a79ed3ed3ee5811f78ba2c4cbd5ceaac27d1` (`QS_MODE=hicache`).
> - **Experimental direct linker** (`--unified-cache-external-linker-backend kvcr`,
>   TP1 only): the adapter is proposed in SGLang pull request
>   [#45650](https://github.com/sgl-project/sglang/pull/45650). The KVCR 0.2.0
>   quick start builds it from SGLang commit
>   `002d6d8d1df91a58695a8868ce2c2db590809f75` (`QS_MODE=linker`).
>
> Both are previews built from pinned source revisions. The
> [quick start Dockerfile](https://github.com/ai-dynamo/kvcr/blob/v0.2.0/Dockerfile.quick-start-sglang)
> also pins its own SGLang base image and Dynamo revisions, so no Dynamo 1.8.0,
> SGLang, and KVCR version combination is recorded as qualified. See the
> [KVCR 0.2.0 SGLang Quick Start](https://github.com/ai-dynamo/kvcr/blob/v0.2.0/docs/quick-start-sglang.md).
> Its build step clones the KVCR default branch, which pins different SGLang and
> Dynamo revisions. Run `git checkout v0.2.0` in the clone before you build.
>
> **Dynamo 1.7.0.** Dynamo 1.7.0 uses [KVCR 0.1.1](https://github.com/ai-dynamo/kvcr/tree/v0.1.1)
> as its KVCR baseline. KVCR 0.1.1 does not support the SGLang HiCacheStorage or
> direct linker engine integration described in this section. KVCR 0.1.1 supports
> SGLang only for the KV hint protocol, and hint protocol support does not provide
> engine integration.
>
> Ordinary SGLang serving without KVCR is not affected.

KVCR inventory publication is opt-in for the in-process `python -m dynamo.sglang`
HiCacheStorage and direct linker paths. It requires a matching SGLang backend that
reports the `kvcr_inventory` capability and engine-lifetime cache-owner metadata.

For HiCacheStorage, configure the KVCR backend with
`"publish_inventory": true`, remote hints enabled, and an explicit reachable
`control_advertise_host`.

For the experimental direct linker, use TP1 and configure the worker with:

```bash
--tp-size 1 \
--enable-unified-cache-external-linker \
--unified-cache-external-linker-backend kvcr \
--hicache-storage-backend-extra-config '{"publish_inventory": true, "kvcr_service_socket_path": null, "advertise_host": "192.0.2.10"}'
```

Replace `192.0.2.10` with a non-loopback address reachable by peers. Set distinct
control and NIXL ports for colocated workers. Do not use HiCacheStorage options
such as `control_advertise_host` in the linker configuration. See the
[KVCR SGLang quick start](https://github.com/ai-dynamo/kvcr/blob/v0.2.0/docs/quick-start-sglang.md) for
a complete example.

For either path, enable KV events with a ZMQ publisher and `"format": "dynamo"`.
Start a state-agent host in the workers' namespace before starting the workers:

```bash
DYN_NAMESPACE=<worker-namespace> python -m dynamo.kv_state_agent
```

The worker reads the raw-event endpoint, incarnation-specific topic, cache owner,
and peer-control endpoint from SGLang startup metadata. It attaches before model
registration and uses `state_agent_v2` instead of the legacy event publisher.
The router can then distinguish framework GPU/HiCache-host residency from actual
KVCR-owned DRAM residency, even though both host caches use CPU memory.

Upgrade the Dynamo frontend, worker, and state-agent host together when enabling
this mode. Existing deployments without the capability keep the legacy path;
vLLM attachment descriptors without an ingress protocol keep their existing
default. The new attachment requires a single-host LLM engine, PP=1, and one
tokenizer worker; the direct linker additionally requires TP1 and DP1. Incomplete
source metadata is rejected at startup.

This is a live process-local inventory, not durable recovery: detaching the
engine clears its KVCR owner, and a detected raw-event sequence gap withdraws
readiness until the worker is restarted. Router hints remain advisory; storage
lookup and completed delivery still determine usable pages.
