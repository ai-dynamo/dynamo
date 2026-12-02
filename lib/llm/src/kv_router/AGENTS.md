# lib/llm/src/kv_router

This module is the router's host layer around the `lib/router/kv-router` selection core. Read
[`README.md`](README.md) before changing selection inputs, booking ownership, cancellation,
prefill activation, or the encode and prefill hops; it explains the layer map, per-stage roles,
and the booking lifecycle these rules protect.

## Module map

- `kv_router.rs`: `KvRouter`. Estimates how much of a request each worker already has cached,
  then asks the scheduler to choose a worker. It selects and books, but never sends a request.
- `embedded.rs`: connects discovered workers and their load to one `SelectionService` partition
  from `lib/router/kv-router`, and runs each selection through `SelectionCore`.
- `publisher/`: receives KV-cache events and worker metrics from inference engines.
- `metrics.rs`: Prometheus metrics of the request path and of the publisher.
- `managed.rs`: `ManagedKvRouter`, a `KvRouter` together with the load context that owns its
  load tasks.
- `request_lease.rs`: one request-liveness coordinator and reaper per `KvRouter`. Holds booking
  leases and releases them on completion or expiry.
- `role_routing.rs`: the routing settings each worker role runs with: how a serving set's or
  prefill pool's advertised `router_config` combines with the frontend's.
- `routing_host.rs`: `RoutingHost`, the pipeline's terminal engine. Owns selection, dispatch,
  and response cleanup for one worker set.
  - `routing_host/kv.rs`: the KV path: preview, plan, select, track, dispatch.
  - `routing_host/kv_selection.rs`: turns a request's routing inputs into a `KvRouter` call.
  - `routing_host/hosted.rs`, `routing_host/occupancy.rs`: non-KV modes (random, round-robin,
    load-based) and Direct mode.
  - `routing_host/request_guard.rs`: tracks a dispatched request's progress and releases its
    booking.
  - `routing_host/cancellation.rs`: what a client disconnect cancels, and the cleanup budget.
- `prefill_router/`: `PrefillRouter`, the optional prefill hop in front of decode.
  - `activation.rs`: target and binding lifecycle; it asks `role_routing.rs` for the prefill
    hop's routing settings.
  - `admission.rs`: consumes the prefill stream, in the foreground or as a background task.
  - `handoff.rs`: keeps prefill running while decode runs and reports prefill failures.
  - `conditional_bypass.rs`: conditional disaggregation's decision to skip remote prefill.
  - `query.rs`: `reserve_prefill_worker`, the prefill-only booking used by the Runtime EPP.
- `encoder_router.rs`: `EncoderRouter`, the optional encode hop for multimodal inputs.
  - `encoder_router/cleanup.rs`: releases unused outputs at their original encoder.
- `plugins.rs`: installs the linked router plugin registry.
- `shared_cache.rs`: the HiCache shared KV cache client (SGLang + Mooncake).

The state these stages read is kept up to date by the crate `dynamo-state-sync`
([`lib/state-sync`](../../../state-sync/AGENTS.md)), not by this module:

- `indexer/`: tracks which KV-cache blocks each worker holds; lookups run in
  `lib/router/kv-router`.
- `sequence.rs`, `sequence/`: runtime glue for active-sequence tracking and its replica sync.
- `load/`: `ActiveLoad`, the load message workers publish on the event plane (written by
  `publisher/`, read by `metrics_subscriber.rs`, `worker_monitor.rs`, and `pool_relay/`); the
  subscription to it; the worker monitor; and `routing_load.rs`, the load context shared by a
  worker set's scheduler and its load metrics.
- `membership/`, `runtime_configs.rs`: KV event-source membership and the watch of per-worker
  runtime configs.
- `metrics.rs`: Prometheus metrics of the above.

`../scheduler_load.rs` publishes the router's scheduler load for the Pool Relay.

## Guardrails

- `KvRouter` never dispatches. `RoutingHost` dispatches decode, aggregated, and prefill requests
  (the prefill hop through the prefill set's own `RoutingHost`); `EncoderRouter` dispatches
  encode requests through a round-robin `PushRouter`.
- Each booking has exactly one owner at a time (`RoutePlan`, then `RequestGuard`, or a detached
  lease) and is released exactly once.
- A preview never books capacity and never creates an affinity binding.
- Validate request-supplied worker pins only at initial selection. A pinned worker that
  disappears after a preview or at dispatch is a service failure, not a client error.
- Decode and aggregated routing own the classifier lifecycle. The prefill hop must not start
  one.
- Never drop a decode leg that carries staged KV before it reaches its worker, except when its
  cleanup budget runs out.
- Fail closed while the prefill target is `Pending`. Pass through only when `Untargeted`.
- Do not let clients request a conditional bypass.
- When you add a selection input, add it to the inputs table in `README.md` and decide whether
  the Runtime EPP (`deploy/inference-gateway/ext-proc/src/epp.rs`) must supply it too.
- The Runtime EPP builds its own decode scoring override (`decode_router_config_override` in
  `epp.rs`). Change it together with `build_decode_router_override` in
  `prefill_router/mod.rs`, or the two hosts score decode differently.
- Keep `README.md` in step with changes to the layer map, per-stage roles, booking lifecycle,
  cancellation, or prefill activation.
- `dynamo-state-sync` is below this crate and cannot import it. Pass what it needs in, as `KvRouter`
  does with the router-mode selectors of the remote indexer.

## Performance

The selection path's rules are in `lib/router/scheduler/AGENTS.md`, the index's in
`lib/router/kv-indexer/AGENTS.md`, and the ingest and sync path's in
[`lib/state-sync/AGENTS.md`](../../../state-sync/AGENTS.md#performance).

The ingest and sync rules also cover code that stays in `dynamo-llm`. Read them before you
change:

- `publisher/` (`mod.rs`, `state_agent.rs`, `state_agent_host.rs`): adding a stage to KV event
  ingest, and reacting to a discovery change.
- `embedded.rs` (`CatalogReconciler`): reacting to a discovery change.
- `../session_affinity/replica_sync.rs`: publishing per-request events to peer routers.

## Testing

- Unit tests live beside the code: `routing_host/tests.rs` and the tests in `prefill_router/`.
  On macOS run `cargo test -p dynamo-llm --no-default-features --lib kv_router::` (and
  `cargo test -p dynamo-state-sync` for the state sync).
- Some ZMQ, event-plane, and replica-sync tests bind local ports and can fail inside a sandbox
  or in a full parallel run. Rerun a failing one alone before treating it as a regression.
- End-to-end router tests are described in the
  [router testing guide](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/router-testing.md).
