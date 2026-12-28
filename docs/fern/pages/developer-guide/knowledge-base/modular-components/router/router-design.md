---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Router Design
---

This page explains how the Dynamo KV router works inside: how it scores workers, how it learns what each worker has cached, and how router replicas share state. Settings are in [Configuration and Tuning](configuration-and-tuning.md) and the [Frontend Configuration Reference](../../../../reference/components/frontend-configuration.mdx#router).

## KV Router Architecture

LLMs cache the keys and values they compute for a prompt (the [KV cache](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/#key-value_caching)) and reuse them for later tokens. A worker that already holds a prompt's prefix skips that part of prefill. The KV router sends each request to the worker where cache reuse and current load give the lowest cost.

For each worker, the router tracks:

| Signal | Meaning | Source |
|---|---|---|
| Potential prefill blocks | Prompt blocks the worker would have to compute: active prompt load plus the new request's tokens, minus cached overlap, divided by the block size | Active prompt load updates when the first output token signals prefill completion |
| Potential decode blocks | Blocks the worker would hold for decoding: its active blocks plus the new request's | Updates as requests finish and free their blocks |
| Active requests | Requests already assigned to the worker | Same worker-load snapshot as prefill and decode load |
| Cached blocks | Which prefix blocks the worker holds, on device, in host memory or on disk | The KV indexer, built from worker KV events |

The router tracks active blocks itself: it adds them when it routes a request, updates them as tokens are generated, and removes them when the request ends. Cached blocks come from the workers.

### Cost Calculation

![A request of 10 prompt blocks reaches the router, which scores three backend workers. Worker 1 has 2 blocks cached, so 8 prefill blocks plus 10 decode blocks cost 18. Worker 2 has 5 blocks cached, so 5 prefill plus 5 decode blocks cost 10. Worker 3 has 8 blocks cached, so 2 prefill plus 9 decode blocks cost 11. The router sends the request to worker 2, the lowest cost. Workers 1 and 3 are scored but not selected.](../../../../../assets/img/router-cost-example.svg)

```text
effective_device_credit = overlap_score_credit * overlap_score_credit_decay_factor
adjusted_prefill_blocks = max(0, (
    prefill_blocks
    - effective_device_credit * device_overlap_blocks
    - host_cache_hit_weight * host_overlap_blocks
    - disk_cache_hit_weight * disk_overlap_blocks
    - shared_cache_multiplier * (shared_beyond_blocks + fetchable_blocks)
))
active_request_blocks = decode_active_request_weight * active_requests
cost = (
    prefill_load_scale * adjusted_prefill_blocks
    + potential_decode_blocks
    + active_request_blocks
)
```

- Lower cost is better. Higher overlap credit favors cache reuse and TTFT; lower credit favors even load and ITL.
- `overlap_score_credit_decay_factor` is `1 / (1 + decay * normalized_excess_prefill)`. It is `1` when decay is off or the worker has no excess prefill load.
- `fetchable_blocks` are prompt blocks a worker could fetch from a peer through a [KV fetch hint](topology-aware-kv-transfer.md#kv-fetch-hints), beyond what it holds. Only the `kvcr` policy credits them.
- The combined cache credit is clamped, so adjusted prefill blocks never go below zero.
- `decode_active_request_weight` defaults to `0`. Use a positive value only when decode step latency depends on batch size.
- In experimental conditional disaggregation, a decode worker that does not track prefill tokens, with positive overlap credit, scores `max(0, potential_decode_blocks - overlap_credit_blocks) + active_request_blocks`, without the prefill term.

The router picks the lowest-cost worker. With a nonzero `router_temperature`, it samples with softmax over the normalized costs instead, which spreads load. In the example above, with `overlap_score_credit = 1.0`, worker 2 costs `5 + 5 = 10` and wins over worker 3 (`2 + 9 = 11`) and worker 1 (`8 + 10 = 18`).

## How the Router Learns Cache State

Engines such as [vLLM](https://docs.vllm.ai/en/latest/design/automatic_prefix_caching.html#design-automatic-prefix-caching) (PagedAttention), [SGLang](https://lmsys.org/blog/2024-01-17-sglang/) (RadixAttention) and [TensorRT-LLM](https://developer.nvidia.com/blog/introducing-new-kv-cache-reuse-optimizations-in-nvidia-tensorrt-llm/) split each prompt into fixed-size blocks, hash each block, and reuse a cached block when the hash matches. With a LoRA adapter, the adapter name is part of the hash, so blocks cached under different adapters stay distinct. When memory runs out, the engine evicts blocks, or offloads them to CPU memory.

A KV publisher in each worker, available through the Python bindings, reports these changes as events:

- **Stored**: the engine computed and stored new blocks.
- **Removed**: the engine evicted blocks.

The router's KV indexer keeps a prefix tree of these events, with the worker ID on each node, so one lookup (`find_matches_for_request`) returns how many blocks of a request each worker holds.

| Indexer | When | Behavior |
|---|---|---|
| Concurrent radix tree | `--router-event-threads` above `1` (default `4`) | A thread-safe compressed tree with a pool of worker threads. Each worker rank's writes go to one thread, in order; lookups (`find_matches`) run alongside writes. |
| Single-threaded radix tree | `--router-event-threads 1` | Events are processed on one dedicated thread. |

Both support TTL retention, and the experimental per-rank LRU retention, for approximate routing with `--no-router-kv-events`.

### Deterministic Event IDs

The router matches blocks by hashes it computes from token content, so engines do not have to emit deterministic block IDs. Deterministic IDs are still preferred, because they keep the indexer's lookup table smaller. Use the same engine version and configuration on every worker. If the engine uses Python's built-in `hash()` for event IDs, set `PYTHONHASHSEED=0`.

### Event Transport and Recovery

Events are fire-and-forget on the event plane, ZMQ by default or NATS Core. Each worker also keeps a local indexer of its own blocks, on by default, so a router can recover missed events and rebuild its view after a restart. State lives on the workers, so recovery needs the worker to be up.

![Three backend workers each keep a local KV indexer and publish KV events (block stored, removed, or cleared, each with an increasing event ID) on the event plane, which uses ZMQ by default or NATS. Each router replica subscribes and keeps its own KV indexer. When a router sees a gap in a worker's event IDs, or discovers a new worker, it queries that worker's local indexer and receives the missed events or a full dump.](../../../../../assets/img/router-kv-events-local-indexers.svg)

1. Each worker numbers its events from 0, and the router remembers the last ID it saw per worker.
2. If an event arrives with `event_id > last_id + 1`, the router keeps its entries for that rank and asks the worker for events from `start_event_id=last_id + 1` (`end_event_id=None`).
3. The worker replies with its buffered events, or with a full tree dump that replaces the rank if its buffer no longer holds that ID.
4. When a worker is discovered, the router loads its full local index. When a worker is removed, the router drops all its blocks.

### Predict-on-Route Side Index

`--router-predicted-ttl-secs` adds a short-lived index of the router's own decisions next to the event-driven one, so a burst of requests sharing a new prefix follows the first. The main index is not touched, because engines hash blocks with salts and digests the router cannot reproduce; router-computed hashes would key one block twice. Side entries expire once events catch up. The side index always uses TTL retention and stays local: it is never served to, or read from, another router.

A side entry never learns of an eviction, so a long TTL can hold a session on a worker that has lost its prefix. `--router-predicted-gate` lets the KV events check each predicted match that is longer than the worker's event match during the lookup. With `contested`, the prediction stands unless the events, counting host-memory tiers, place strictly more of the prefix on another worker; with `strict`, it stands only while the events show the predicted worker holding the most. Either way a prediction stands while the worker was routed a prompt sharing that prefix less than 120 seconds ago (the event lag), checked at the predicted length rounded down to a multiple of 16 blocks, so a request that shares only the head of a prompt routed a moment earlier keeps its prediction too. Predictions also stand on a worker none of whose KV events has arrived in 300 seconds, as when its events are not delivered, or when it is idle and evicts nothing; a router with a remote indexer (`--use-remote-indexer`) receives no events and treats every worker as publishing. A dropped prediction leaves that worker with its event-driven score. A prediction that raises a worker's device match, gated or not, drops the worker's lower-tier hits below the raised match, which already counts them. A worker's `Cleared` event drops its predictions. The gate checks the tiered lookups that route requests; while a worker with recurrent-checkpoint (hybrid) layers is registered, lookups merge predictions unchecked and the router logs a warning once. With the gate, a TTL of an hour keeps an agentic session's prefix on one worker between turns while the events still correct it.

For a hybrid model (attention plus recurrent state), the router credits a worker only up to a recurrent-state checkpoint the worker holds. With the side index on, a routing decision also predicts a checkpoint at the last full block of the routed prompt, for the same TTL, so a continuation or repeat of that prompt is credited before the worker's checkpoint event arrives. A repeat that ends exactly on a block boundary, or a sibling that shares only a shorter prefix, gets no predicted credit.

## Active Load Across Router Replicas

Each router tracks the requests it routed. It records a request when it routes it, when its first token arrives, and when it ends. With `--router-replica-sync`, replicas also exchange these lifecycle events through the event plane:

| Event | Sent when | Carries |
|---|---|---|
| `AddRequest` | A request is assigned | Request ID, worker ID and DP rank, token sequence, whether to track prefill tokens, expected output length, and prefill load hint |
| `MarkPrefillCompleted` | Prefill finishes | Peers stop counting the prompt tokens |
| `Free` | The request ends | Peers release its blocks |

![Client 1 sends request A to router 1, which routes it to a backend worker and sends AddRequest(A) to router 2. Client 2 sends request B to router 2, which routes it and sends AddRequest(B) to router 1. When the worker returns A's first token, router 1 sends MarkPrefillCompleted(A) to router 2 and streams the response to client 1. When A finishes, router 1 sends Free(A). Router 2 does the same for B. Sync events are best effort: each router gets a more complete view of active load, not an exact one.](../../../../../assets/img/router-replica-sync.svg)

Each event carries its router's ID, so a router ignores its own. Publishing is fire-and-forget, and a full outbound queue drops the newest event. Output-block growth stays local. Sync improves each replica's load estimate; it does not share prefix-cache state or make routing decisions identical. Cache state is recoverable from workers, and active load is best effort, so router events are never treated as authoritative storage.

### Active Request Expiry

`DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS` (default `300`) bounds how long a request with no progress stays in load tracking:

| Tracker | Expiry |
|---|---|
| Embedded `KvRouter` | One CLOCK reaper scans at this interval, and output progress gives a request a second chance, so idle cleanup happens five to ten minutes after the last progress. |
| Legacy selection service and standalone slot tracker | By absolute age, about five to six minutes after admission, whatever the progress. |

Each router expires its local and mirrored copies on its own, removing only its scheduler state and local approximate-LRU references. Expiry never publishes `Free`; an explicit finish, abort or drop still does, and is safe after a peer has expired its copy. Peer copies refresh only on synced lifecycle events, not output chunks. This is separate from approximate-cache TTL.

### Tracking Hash Derivation

With `--router-tracking-hash keyed-xxh3-v1`, the router derives block and chain XXH3 seeds from one keyed BLAKE3 digest per request scope: algorithm version, key ID, model, routing group, block size, normalized `cache_salt`, LoRA adapter and Eagle mode. Multimodal identity stays in each block's bytes. Seeded XXH3 is not a pseudorandom function or a MAC, so keep tracking hashes, and APIs that accept them, on a trusted internal plane.

| Uses keyed hashes | Unchanged |
|---|---|
| Active tracking, reservations, prompt membership and projected load | Public block hashes for indexer lookups, engine hashes, universal positional lineage hashes, KV events and standalone indexer APIs |

`--no-router-assume-kv-reuse` still uses random tracking identities. Precomputed sequence hashes passed to selection or the slot tracker remain trusted inputs; Dynamo does not attach or negotiate an algorithm or key epoch in requests, selection payloads, tracker events or replica messages.

## Worker-Set Admission

A worker set is the replicas with the same namespace, component, endpoint, model and worker type. Every replica must have the same model deployment card (MDC) checksum, after discovery normalization and tokenizer overrides, and the first valid card a frontend sees reserves the set.

| Rule | Behavior |
|---|---|
| Incumbent | Keeps its reservation while any matching worker remains, including through queued, failed and retried construction. |
| Mismatch | Forms a rejected cohort that gets no traffic and cannot change the incumbent's admissions, serving state, routing configuration or retries; size gives it no priority. The frontend logs each new rejected cohort at `ERROR`. |
| Checksum | Stricter than equal behavior: different router settings, an explicit default, or a different model `source_path` can change it. Supported legacy cards still join when normalization gives matching checksums; there is no further equivalence check. |
| Succession | When the last incumbent worker leaves, the frontend withdraws its pipeline and starts a fresh one for the oldest remaining cohort. Duplicate events keep cohort order; a cohort that leaves and returns joins the end. Old pipelines cannot route through the successor. |
| Routing hops | Applies to every discovery-managed hop, including prefill and encoder. Each hop takes its routing mode and KV block size from its committed card. Compatible replicas join without rebuilding the hop; succession replaces its configuration. |
| Rolling updates | Versioned namespaces such as `dgd-name-v1` and `dgd-name-v2` are separate sets whose cards need not match. |

Each frontend chooses on its own, so frontends that see cards in a different order can pick different incumbents; there is no shared election, which favors serving something over serving nothing. Frontend readiness reflects committed membership. The Pool Relay evaluates discovery separately and may stay conservative while a frontend serves; the shared readiness evaluator agrees only for equivalent inputs.

## Policy-Class Queue Internals

Keys are in [Policy Classes](../../../../reference/components/frontend-configuration.mdx#policy-classes).

- **Lanes.** Each class has a shared heap and one heap per lane, all in the class's queue order. A classifier can give requests a lane key; same-key requests share a lane, so ThunderAgent keys by session and a held session delays only its own turns. Without a key, a pinned request waits in its worker's lane and every other request in the shared heap. A new arrival cannot pass an existing backlog in its class.
- **Class lookup.** The router picks a class only from the requested name, never from cache state. A classifier can still decide from cache-derived inputs. Cached tokens set the default scheduling cost, and overlap still guides worker selection.
- **Limits.** The class limit is the per-worker value times the discovered endpoints, checked before the request is added: the request that crosses a limit is accepted, and the next gets HTTP 529 with the effective total. Removing a worker does not evict queued requests.
- **DRR.** DRR charges the uncached tokens captured at enqueue. See [Deficit Round Robin](deficit-round-robin.md).
- **Due times.** Classification and queue waits spend a request's budget; a capacity recheck or cache refresh does not restart it. A classifier's explicit deadline wins over `slo_ttft_ms`, earlier or later, and expires the request in every class. `fcfs` and `wspt` classes neither order nor expire on `slo_ttft_ms`.
- **Controlled delay.** An `edf` class with `controlled_delay: true` rejects a waiting request at its due time with the router's queue-deadline error, without spending the class's credit. A request whose client already disconnected is dropped uncounted. The router wakes at the earliest due time, so expiry is on time with no arrivals.
- **Busy thresholds.** The decode threshold uses active-block tracking, which covers prompts unless output blocks are tracked. A worker that does not report `total_kv_blocks` skips it. vLLM with data parallelism reports the process total divided by the rank count, so the threshold is approximate there.
- **What classes replaced.** The global admission cap for requests without an ISL is gone. Limits are now per class and scaled by workers, rejection returns the policy-class HTTP 529 instead of 429, and a full class no longer excludes the whole router.

## Session Affinity Synchronization

Settings are in [Turn On Session Affinity](configuration-and-tuning.md#session-affinity).

- **Bindings.** Concurrent requests can share a binding, and versioned updates stop an older request from replacing a newer soft rebind. Active requests prevent expiry; the idle timer restarts when a request ends for any reason. A missing hard-bound worker, or a hard-mode selection, setup, dispatch or target-validation failure other than cancellation, invalidates the binding. The session ID is also available to tracing and other configured consumers. Without an active prefill router, only the decode or aggregated binding exists.
- **Subagent groups** (**Experimental**, since v1.6). A parent group's binding commits only after a successful dispatch, is version-checked, and shares the TTL and entry limit. A request with an explicit worker target keeps its own session. In `hard` mode the group stays on its first worker until that worker becomes unusable or dispatch fails. A concurrent fan-out waits for the first sibling's dispatch; this is a known limitation.
- **Between replicas.** Routers sync bindings through the event plane, in the same component scope as active-request sync. The origin publishes after dispatch and again when the request ends, so peers restart their timers. Each replica owns its TTL and rejects targets outside its own workers. A matching update refreshes the local deadline, an expired binding can be replaced, and a conflicting live binding is ignored. Received bindings are not authoritative storage, and stronger cross-model or worker-role isolation is future work. Lost or reordered events only reduce affinity for a while: a long request can outlive a peer's TTL, and a lost end-of-request update leaves peer timers out of step until a later request republishes the binding. Agent-native session IDs are normalized inside the frontend, so an ingress hash must use the raw session header, not the internal `session_id`.

## See Also

- [Router Overview](overview.md)
- [Configuration and Tuning](configuration-and-tuning.md)
- [Router Examples](router-examples.md)
- [KV Event Publishing for Custom Engines](../../../advanced-customizations/writing-custom-backends/publish-kv-events.md)
