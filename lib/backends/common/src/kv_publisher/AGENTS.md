# KV Event Publisher Invariants

The publisher is worker side and lives in `dynamo-backend-common` so that workers can stop linking the frontend. Must not import `dynamo-llm`. See [`../../AGENTS.md`](../../AGENTS.md#worker-side-services) for this crate's worker-side services and the N-2 wire compatibility rules.

The KV state agent lives in `dynamo-kv-state-agent` ([`lib/router/kv-state-agent`](../../../../router/kv-state-agent/AGENTS.md)) above this crate and reuses the public stages under `kv_publisher::{batching, metrics, sinks, zmq_listener}`. The rules below hold for both publishers.

## Shared processing

Legacy and state-agent publishers should share decoding, normalization,
coalescing, deduplication, ordinary local-index admission, event-plane
partitioning, and transport mechanics when their semantics match.

Treat the legacy publisher's actual delivery and failure guarantees as the
baseline. Do not add blocking, acknowledgements, retries, quarantine, or
fail-closed behavior to a parallel publisher path without a concrete contract
or lifecycle requirement. If the legacy behavior is unsafe, fix and share the
common stage instead of hardening only one path.

## Relaxed data-plane guarantees

KV routing events are advisory:

- ZMQ ingestion must not wait for downstream processing or publication.
- Ordinary Store/Remove events use queue-admission semantics, not completion
  acknowledgements.
- Raw sequence gaps and ordinary local/publication failures warn and continue.
- A legacy ZMQ source that explicitly configures negotiated heartbeat liveness opts into clearing its residency on sequence discontinuities or heartbeat expiry. Sources without liveness configuration, and the state-agent pipeline, retain advisory gap handling.
- Outbound IDs remain monotonic and are never reused.
- Do not add per-event or per-chunk acknowledgements or publication retries.

Sources that opt into replay recovery (`zmq_recovery.rs`) are the exception:
DEP #14897 requires a verified local index before registration, so recovery
sends one barrier before `Success` and waits until the index has finished every
earlier batch. There are no per-batch acknowledgements, and bad events are
still handled as on the live path. `KvEventPublisher::flush` is the same
barrier for push sources: a worker waits on it once, before it registers, so
that the state an engine loaded at startup is in the local index, when it has
one, that a router queries.

`Cleared` is different: it is an ordering barrier and must complete across every
affected physical tier before publication.

## Intentional state-agent differences

Keep state-agent-specific identity, protocol validation, attachment lifecycle,
ordered Worker resets, status/discovery metadata, and recovery fencing separate.
Fail closed only when an event cannot be interpreted safely, identity is
inconsistent, or a reset barrier fails.

The in-process foundation does not establish durable KVCR continuity. Do not
strengthen the ordinary event pipeline to imply that guarantee.
