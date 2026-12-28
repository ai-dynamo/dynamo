---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Router Operations
subtitle: Replica topology, state management, recovery, and remote indexers
---

This page covers running the router in production: several replicas, what state each one keeps, how it recovers, and sharing one indexer. For flags and tuning, see [Configuration and Tuning](configuration-and-tuning.md).

## Serving Multiple Router Replicas

Run several frontend-plus-router replicas for fault tolerance. Replicas on the same host or network namespace need different HTTP ports; in Kubernetes or on separate hosts they can share the container port. You can also run the router on its own with `python -m dynamo.router`.

## Router State Management

The KV router keeps two kinds of state, and they behave differently:

| State | What it tracks | Shared between replicas | After a restart |
|---|---|---|---|
| **Prefix cache** | Which KV prefix blocks each worker holds. Drives cache-overlap scoring. | Yes, every replica reads the same worker events | Rebuilt from the workers |
| **Active blocks** | Blocks assigned to in-flight requests. Drives load balancing. | Only with `--router-replica-sync` | Starts empty and fills as requests arrive |

The design behind both is in [Router Design](router-design.md).

### Prefix Cache State

Each router's KV indexer builds the prefix view. In event-driven mode, workers publish KV `Stored` and `Removed` events on the event plane, and every replica receives them, so replicas need no router-to-router sync for prefixes.

With `--no-router-kv-events`, the router ignores worker events and predicts cache state from its own routing decisions. The default `ttl` policy expires predictions after `--router-ttl-secs`. The experimental `--router-approximate-cache-policy lru` bounds each worker rank's view by its advertised `total_kv_blocks`, tracks request references and complete output blocks, and evicts unreferenced copies under pressure. Approximate mode suits development or backends whose events are not reliable yet. It is not the recommended production path.

#### Prefix Cache Persistence and Recovery

Workers keep their own local indexer, so prefix state survives a router restart even though events are fire-and-forget. When a router starts:

1. It queries each worker's local indexer.
2. It rebuilds its prefix view from the answers.
3. A worker that is down cannot be recovered until it returns.

Gap detection and replay are in [KV Event Replay: Dynamo vs vLLM](kv-event-replay-comparison.md).

### Active Block State

The router records a request when it assigns a worker, updates it when prefill finishes (and, optionally, as output blocks grow), and frees it when the request ends. This state is not saved. A restarted replica starts with no active-block view, which is usually fine: old requests finish and the view becomes accurate as new ones arrive.

Each replica only sees the requests it routed, unless you turn on replica sync.

#### Active Block Replica Synchronization

| Mode | How to set it | Behavior |
|---|---|---|
| **Local only** (default) | Nothing | Each replica balances on the requests it routed. Simpler; fine when traffic is already spread evenly or precise load is less important, but balancing can be worse. |
| **Replica sync** | `--router-replica-sync` on every replica | Replicas exchange request add, prefill-complete and free events through the Runtime event plane, so each sees load from the whole fleet. |

```bash
# Router replica 1
python -m dynamo.frontend --router-mode kv --http-port 8000 --router-replica-sync

# Router replica 2
python -m dynamo.frontend --router-mode kv --http-port 8001 --router-replica-sync
```

Replica sync is best effort:

- The channel is fire-and-forget, and a full outbound queue drops the newest event, so replicas can briefly disagree.
- Output-block growth is not synced; it stays on the replica that routed the request.
- A new replica still starts empty and fills from live requests and its peers' events.
- Each router reclaims quiet entries on its own, scanning every `DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS` (default `300`), about five to ten minutes after their last progress. Expiry does not publish `Free`, and a later `Free` is still safe.
- To keep long streams alive on other replicas, the owning router re-sends a request's prefill-complete event every `DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS / 2` seconds (150 by default) after prefill. A replica that missed the request's add event, or already reclaimed it, has no copy until the request ends.
- **Set the same `DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS` on every replica.** A replica whose interval is less than half of another's can reclaim that router's long streams between two refreshes.

Session-affinity bindings sync separately and start when `--router-session-affinity-ttl-secs` is set. Each replica owns its idle TTL, rejects targets outside its own workers, and keeps the first live binding it sees. The origin publishes a binding after dispatch and again when the request ends. Long requests and lost updates can put timers out of step for a while, so use ingress stickiness or an external store when affinity must be strict. Details are in [Session Affinity Synchronization](router-design.md#session-affinity-synchronization).

## Dynamo-Native Remote Indexer

One set of routers can serve the prefix index to others, so consumers do not keep their own. In Dynamo deployments this is served by `dynamo.frontend` or `dynamo.router`, not `dynamo.indexer`.

| Flag | Set on | What it does |
|---|---|---|
| `--serve-indexer` | Router or frontend replicas that hold the index | Exposes `kv_indexer_query` on the worker component. |
| `--use-remote-indexer` | Consumer routers or frontends | Queries that endpoint instead of keeping a local overlap indexer. |

```bash
# Serving replicas
python -m dynamo.frontend --router-mode kv --serve-indexer

# Consumer frontend
python -m dynamo.frontend --router-mode kv --use-remote-indexer
```

- The served index is request-plane only. Serving replicas keep their own event ingestion, gap detection and worker-query recovery; consumers only send hash-based overlap queries.
- Event-driven mode allows several serving replicas per worker component. Approximate mode (`--no-router-kv-events`) allows only one.
- `dynamo.indexer` is the standalone HTTP and ZMQ service for non-Dynamo or direct-ZMQ deployments.

![Backend workers publish KV events on the event plane. Two serving routers or frontends, started with --serve-indexer, subscribe and each keep a local KV indexer. They expose the kv_indexer_query endpoint on the worker component over the request plane. A consumer router or frontend started with --use-remote-indexer sends overlap queries to that endpoint, which any serving replica answers, instead of keeping its own indexer.](../../../../../assets/img/router-remote-indexer.svg)

## Additional Notes

### Request Plane and Event Plane

The request plane (`DYN_REQUEST_PLANE` or `--request-plane`) carries requests to workers and is independent of the event plane. ZMQ is the default event plane with every discovery backend, including etcd, so the router does not need NATS; the discovery backend decides whether etcd is needed. To use NATS Core, set `--event-plane nats` or `DYN_EVENT_PLANE=nats`. NATS then starts automatically; set `NATS_SERVER=nats://...` to override `localhost:4222`.

### When the Router Builds an Index

The policy's `WorkerInputs::CACHE` declaration decides whether the router builds an indexer. The default policy stops declaring `CACHE` when `--router-kv-overlap-score-credit` is `0`, so the router then builds no indexer for that role. The linear policy does the same unless its `parameters` set another nonzero cache weight.

| Policy asks for `CACHE` | `--no-router-kv-events` | Result |
|---|---|---|
| Yes | No | Event-driven indexer |
| Yes | Yes | Approximate indexer with no event subscriber, predicting from routing decisions |
| No | Either | No indexer and no event subscriber |

When workers publish events and the router consumes them, the event index is primary and the approximate policy is inactive. A configured predict-on-route side index stays active and is always TTL. Workers publishing events does not by itself turn approximate indexing off. The `lru` policy is local to one replica and does not sync releases. A missing or zero `total_kv_blocks` for a rank clears its LRU state and pins it to TTL until the rank re-registers.

### Turn Worker KV Events On or Off

The frontend's `--no-router-kv-events` only controls whether the router consumes events. Workers publish according to their own flags; publishing with nobody consuming wastes some work but does no harm.

| Engine | Turn on | Turn off |
|---|---|---|
| vLLM | `--kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557"}'` | `--kv-events-config '{"enable_kv_cache_events": false}'` or omit `--kv-events-config` |
| SGLang | `--kv-events-config` with a JSON config | Omit it |
| TensorRT-LLM | `--publish-kv-events` (the legacy `--publish-events-and-metrics` still works but is deprecated) | Omit it |

### Queue Threshold vs Busy Thresholds

| Setting | Effect |
|---|---|
| Busy thresholds (`--active-decode-blocks-threshold`, `--active-prefill-tokens-threshold`, `--active-prefill-tokens-threshold-frac`) | Remove a worker from the candidates while it is over the limit. Change them at runtime with the [`/busy_threshold` admin endpoint](../../../../reference/components/frontend-configuration.mdx#admin). |
| `--router-queue-threshold` (deprecated; use `prefill_busy_threshold_frac` on a policy class) | Holds the whole routing decision while every eligible worker exceeds `threshold * max_num_batched_tokens`, so the request is routed on fresh load once there is room. `nvext.agent_hints.strict_priority` picks the queue tier; `nvext.agent_hints.priority` adjusts order within it. |

See [Router Filtering](worker-filtering.md), [Request Rejection](../../../../kubernetes/fault-tolerance/request-rejection.md) and [Priority Scheduling](../../../../use-cases/agents/priority-scheduling.mdx).
