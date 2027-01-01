# KV Publisher Event Pipeline

This module turns engine KV-cache events into Dynamo router events. The ZMQ
source is the common production path for vLLM and SGLang, while the event
processor publishes normalized events through the configured event plane.

## Files

- `zmq_listener.rs`: receives engine ZMQ batches and converts wire events into
  placement-aware events.
- `zmq_recovery.rs`: opt-in replay recovery that catches a ZMQ source up from
  the engine's replay buffer and reports whether the local index is complete.
  A completed handshake does not prove the live subscription is active; a batch
  lost in that window is repaired at the next live gap (see `ZmqRecoveryConfig`).
- `event_processor.rs`: owns the async receive loop and preserves event ordering.
- `batching.rs`: coalesces adjacent store/remove events before publish.
- `EventDedupFilter` (`dynamo_kv_events::zmq_wire`): gates duplicate removes with
  per-rank, per-tier refcounts.
- `sinks.rs`: applies events to the local worker indexer and publishes them
  externally.
- `worker_metrics.rs`: emits worker-local runtime metrics.
- `worker_query_endpoint.rs`: serves the local worker indexer to routers for KV index recovery (client is `dynamo-state-sync`, `indexer/recovery/worker_query.rs`; shared stream item is `dynamo_state_sync::indexer::WorkerKvQueryReply`).

The KV state agent (`lib/router/kv-state-agent`, crate `dynamo-kv-state-agent`) reuses the decode step of `zmq_listener.rs`, `PlacementEventCoalescer` in `batching.rs`, `EventDedupFilter` in `dynamo_kv_events::zmq_wire`, and the local admission and event-plane sink in `sinks.rs`; it does not run `event_processor.rs`.

## Stage Notes

`zmq_listener.rs` skips ignored raw events before assigning the publisher-local
event id. This preserves the current contract that filtered ZMQ events do not
advance the core-router event id. The accepted events from one native
`KvEventBatch` are forwarded to the processor as one ordered
`Vec<PlacementEvent>`.

`event_processor.rs` checks for gaps in the raw input event id stream before
batching. That metric is about events dropped before this processor receives
them; batching and dedup do not affect it.

`batching.rs` merges compatible adjacent removes or stores. It flushes when the
event kind changes, the DP rank changes, the storage tier changes, the store
parent chain breaks, the timeout expires, or the pending block cap is reached.
The cap is checked after each complete source event, so it bounds coalescing
without splitting an individual source event. Recurrent checkpoint mutations
wait in a lane of their own: they do not split an attention run, and checkpoint
stores merge up to the cap because they have no parent chain.
A source that enables `recurrent_groups` must leave `mm_request_cache_scope`
disabled. A checkpoint carries the engine's positional block ID, while span
translation replaces attention block IDs with Dynamo routing IDs.

With `batching_timeout_ms` set to `None` or `0`, the processor flushes the
compatible tail at each native-list boundary. Compatible events inside that
native list are still coalesced. With a positive timeout, the tail may remain
pending across native lists until the deadline or another flush condition.
Attention and recurrent checkpoint mutations wait in separate lanes that share
the deadline: an output from one lane restarts the timer only when the other
lane is empty. The deadline triggers a flush; it is not a maximum wait. The
processor checks it after each native list and while it is idle, not while it
publishes an output, so a tail can wait the timeout plus one publication.

`EventDedupFilter` is applied during flush. Stores update refcounts and still pass
through. Removes only pass through when the refcount for a block reaches zero;
unknown removes pass through defensively.

Worker-domain events are not counted on any tier when the ZMQ source sets
`idempotent_stores`, as Dynamo's SGLang worker, the SGLang sidecar and
`sglang_hicache_v1` state-agent slots do. SGLang emits one remove per block
however many times it stored it: it announces a host block again when a later
auxiliary backup covers the same node, and some storage backends re-announce a
parent node after a split. A counted block would outlive its only remove. vLLM
emits a remove per store and keeps the refcount. Do not set it for an engine
that can hold two copies of a block under one published hash in one tier.
SGLang itself does when a cache salt is set: its event hash then omits the rest
of `extra_key`, so two subtrees that differ only by an `extra_key` suffix (elastic
EP, an unnamed LoRA) share a published hash. Refcounting kept such a block until
both copies were removed; with `idempotent_stores` the first remove drops it from
the index while the other copy is still held. That is a missed reuse, not a wrong
hit.

`sinks.rs` applies the emitted router event to the optional local indexer before
publishing it externally. Both side effects receive the same `RouterEvent`.

## Ordering

```mermaid
sequenceDiagram
    participant L as zmq_listener
    participant P as event_processor
    participant B as batching
    participant D as EventDedupFilter
    participant S as sinks

    L->>P: Vec<PlacementEvent> (one native batch)
    loop each source event, without returning to select!
        P->>P: record raw event-id gap metric
        P->>B: append to pending batch
        B->>B: flush at structural boundary or block cap
    end
    Note over P,B: None/0 flushes the tail here; a timeout may retain it across lists
    B->>D: filter pending removes / track stores
    D-->>B: filtered event data
    B->>S: emit RouterEvent
    S->>S: apply local indexer
    S->>S: publish external event
```
