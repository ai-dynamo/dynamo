---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Router Operations
subtitle: Replica topology, state management, recovery, and remote indexers
---

This page covers day-2 operational topics for router deployments. For flags and tuning guidance, see [Configuration and Tuning](configuration-and-tuning.md).

## Serving Multiple Router Replicas

For improved fault tolerance, you can launch multiple frontend-plus-router replicas. If multiple `dynamo.frontend` processes share the same host or network namespace, give each instance a different HTTP port. In Kubernetes or on separate hosts, replicas can usually reuse the same container port. Alternatively, you can deploy the router separately as the standalone `python -m dynamo.router` service.

## Router State Management

The KV router maintains two independent state families with different synchronization, persistence, and recovery behavior:

1. **Prefix cache state**: The global view of cached KV prefix blocks on workers. This state drives cache-overlap scoring.
2. **Active block state**: The router's view of KV blocks currently assigned to in-flight requests. This state drives active-load balancing.

For the architecture behind these states, see [Router Design](router-design.md).

### Prefix Cache State

Prefix cache state is maintained by the KV indexer in each router or frontend. In event-driven mode, workers publish KV `Stored` and `Removed` events, and each router replica consumes those events to update its radix tree. Because KV events are distributed through the event plane, multiple router replicas naturally receive the same prefix-cache updates; they do not need router-to-router synchronization for prefix blocks.

When `--no-router-kv-events` is used, the router does not consume worker KV events. It instead predicts cache state from its own routing decisions. The default `ttl` policy expires predictions with `--router-ttl-secs`. Experimental `--router-approximate-cache-policy lru` bounds each local worker-rank view by that rank's advertised `total_kv_blocks`, tracks request references and complete output blocks, and evicts unreferenced copies under pressure. This approximate mode is useful for development or for backends whose KV events are not yet reliable, but it is not the recommended production path.

#### Prefix Cache Persistence and Recovery

Prefix cache recovery matters because stale or missing prefix state directly affects cache-hit routing decisions. Dynamo recovers state from worker-local indexers:

- Prefix state persists on workers. Events are fire-and-forget, but workers retain their local indexer state.
- On startup, each router queries each worker's local indexer to rebuild prefix state.
- Recovery depends on workers being available. If a worker is down, its blocks cannot be recovered until the worker returns.

For more on gap detection and replay, see [KV Event Replay — Dynamo vs vLLM](kv-event-replay-comparison.md).

### Active Block State

Active block state tracks in-flight request load. It is derived from the request lifecycle: the router records a request when it is assigned to a worker, updates prefill completion and optional output-block growth as responses arrive, and frees the request when it finishes.

This state is deliberately ephemeral. If a router replica restarts, it starts with no active-block knowledge. That is usually acceptable for fault tolerance because active requests are short lived relative to prefix cache state: old active blocks leave the system as requests complete, and the router's view becomes accurate again as it handles new requests.

The operational concern is replica synchronization. Active blocks are tracked locally by the router that routed a request, so multiple frontend or router replicas do not automatically share the same active-load view.

#### Active Block Replica Synchronization

There are two operating modes for active blocks:

- **Local-only tracking**: Leave replicas unsynchronized. Each router balances using the subset of active requests it routed itself. This is simpler and may be acceptable when traffic is already well distributed across replicas or when active-load precision is less important.
- **Replica sync**: Enable `--router-replica-sync` so replicas publish and subscribe to component-scoped active-sequence lifecycle events through the Runtime event plane. This gives each replica a more complete active-load view across the router fleet.

```bash
# Router replica 1
python -m dynamo.frontend --router-mode kv --http-port 8000 --router-replica-sync

# Router replica 2
python -m dynamo.frontend --router-mode kv --http-port 8001 --router-replica-sync
```

With replica sync enabled, a new router still starts with zero active-block knowledge, but its view improves through live request handling and active-sequence events from other replicas. The channel is fire-and-forget and its bounded outbound publisher queue drops the newest event when full, so replicas can temporarily disagree. Add, prefill-complete, and explicit free lifecycle events are synchronized; output-block growth remains local. A router-owned CLOCK reaper scans at `DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS` (default `300` seconds) and reclaims quiet entries roughly 5–10 minutes after their latest progress touch. Lease expiry is isolated to each router: it removes that router's local scheduler state and any local approximate-LRU references without publishing `Free`. A later explicit `Free` remains safe and idempotent. Without replica sync, each replica keeps an isolated active-block view, which can lead to suboptimal load balancing.

To keep long-running streams from being reclaimed on other replicas, the router that owns a request re-sends its prefill-complete event every `DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS / 2` seconds (150 by default) once the request is past prefill. Each replica counts that event as progress on its copy. The event only keeps an existing copy alive: a replica that missed the request's add event, or already reclaimed its copy, has no copy until the request ends. Set the same `DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS` on every replica: a replica whose interval is less than half of another's can reclaim its copy of that router's long-running streams between two of these events.

Session-affinity synchronization starts automatically when
`--router-session-affinity-ttl-secs` is set. That path is best effort: each replica
owns its local idle TTL, rejects targets outside its local worker membership, and
keeps the first live binding it observes. The origin publishes after dispatch for
concurrent visibility and again when the lease ends to restart peer idle timers.
Long requests and dropped completion updates can temporarily desynchronize those
timers. Use ingress stickiness or authoritative storage when affinity must be strict.

## Dynamo-Native Remote Indexer

For Dynamo-native deployments, the remote indexer is served by `dynamo.frontend` or `dynamo.router`, not by `dynamo.indexer`.

- Use `--serve-indexer` on router or frontend replicas that should expose `kv_indexer_query` from the worker component.
- Use `--use-remote-indexer` on consumer routers or frontends that should query that served endpoint instead of maintaining a local overlap indexer.
- `dynamo.indexer` remains the standalone HTTP plus ZMQ microservice for non-Dynamo or direct-ZMQ deployments.

Frontend example:

```bash
# Serving anchors
python -m dynamo.frontend --router-mode kv --serve-indexer

# Consumer frontend
python -m dynamo.frontend --router-mode kv --use-remote-indexer
```

The served service is request-plane only. Each serving router or frontend keeps its normal local KV event ingestion, gap detection, and worker-query recovery path; remote consumers only issue hash-based overlap queries.

Approximate mode (`--no-router-kv-events`) is singleton-only for remote serving: only one `--serve-indexer` replica may exist for a given worker component. Event-driven mode allows multiple serving replicas behind the same worker component.

```mermaid
graph TD
    subgraph "Workers"
        W1["Worker 1"]
        W2["Worker 2"]
    end

    subgraph "Event Plane"
        EP["KV Events"]
    end

    subgraph "Serving Routers / Frontends"
        S1["Router / Frontend A<br/>--serve-indexer"]
        S2["Router / Frontend B<br/>--serve-indexer"]
        I1["Local Indexer"]
        I2["Local Indexer"]
    end

    subgraph "Request Plane"
        RP["backend.kv_indexer_query"]
    end

    C["Consumer Router / Frontend<br/>--use-remote-indexer"]

    W1 --> EP
    W2 --> EP
    EP --> S1
    EP --> S2
    S1 --> I1
    S2 --> I2
    C --> RP
    RP --> S1
    RP --> S2
```

## Additional Notes

Request-plane transport is independent of KV event transport. The request plane (`DYN_REQUEST_PLANE` or `--request-plane`) controls how requests reach workers. ZMQ is the default event plane for every discovery backend, including etcd. Set `--event-plane nats` or `DYN_EVENT_PLANE=nats` to opt into NATS Core. With the default ZMQ event plane, the router does not require NATS; the selected discovery backend still determines whether etcd is required. When using the NATS event plane, NATS is initialized automatically; set `NATS_SERVER=nats://...` to override the default `localhost:4222`.

The worker-selection policy's `WorkerInputs::CACHE` declaration controls whether the router creates a routing indexer. Setting `--router-kv-overlap-score-credit` to 0 changes device-cache scoring but does not disable indexing. When the policy requests `CACHE` and `--no-router-kv-events` is set, the router creates an approximate indexer without an event subscriber and predicts cache state from its own routing decisions. A policy without `CACHE` starts neither an indexer nor an event subscriber.

Backend KV event publishing is independent of the frontend's `--no-router-kv-events` flag. The frontend flag controls whether the router consumes events; backend flags control whether workers publish them. If the router is not consuming events, workers that still publish will waste resources but cause no harm.

- **vLLM**: Pass `--kv-events-config '{"enable_kv_cache_events": false}'` to disable, or `'{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557"}'` to enable.
- **SGLang**: Pass `--kv-events-config` with a JSON config to enable, or omit it to keep publishing disabled.
- **TRT-LLM**: Pass `--publish-kv-events` to enable, or omit it to keep publishing disabled. The legacy `--publish-events-and-metrics` alias is accepted but deprecated.

The CLI arg `--router-ttl-secs` controls local cache prediction lifetime when the router operates without receiving events from workers and the approximate cache policy is `ttl`. The experimental `lru` policy is local to one router replica and does not synchronize releases with other replicas. A missing or zero per-rank `total_kv_blocks` value clears that rank's LRU state and pins it to TTL until the worker rank is removed and re-registered. When workers publish KV events and the router is configured to consume them, the exact event index becomes primary and the selected approximate primary policy is inactive. An explicitly configured predicted side index remains active and is always TTL-based. Worker publication alone does not disable approximate indexing.

`--router-queue-threshold` and the busy thresholds (`--active-decode-blocks-threshold`, `--active-prefill-tokens-threshold`, `--active-prefill-tokens-threshold-frac`) serve different purposes. Busy thresholds reject a worker entirely from the candidate set when it exceeds a utilization limit. In contrast, `--router-queue-threshold` defers the entire routing decision while every eligible worker exceeds `threshold * max_num_batched_tokens`, so the request is routed with the freshest load metrics once capacity is available. With `--router-mode kv` and `--router-track-prefill-tokens` on (the default), both prefill checks count the request's own prompt tokens not cached on a worker on top of the tokens already active there. `nvext.agent_hints.strict_priority` selects the primary pending-queue tier, and `nvext.agent_hints.priority` adjusts the configured policy score within that tier. The busy thresholds can be updated at runtime without restarting the frontend via the [`/busy_threshold` admin endpoint](../../../../reference/components/frontend-configuration.mdx#admin). For the eligibility and backpressure distinction, see [Router Filtering](worker-filtering.md). For rejection behavior details, see [Request Rejection](../../../../kubernetes/fault-tolerance/request-rejection.md) and [Priority Scheduling](../../../../use-cases/agents/priority-scheduling.mdx).
