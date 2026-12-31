# lib/router/host/src

This crate (`dynamo-router-host`) is the router's host layer around the `lib/router/kv-router`
selection core. Read [`README.md`](README.md) before changing selection inputs, booking
ownership, cancellation, prefill activation, or the encode and prefill hops; it explains the
layer map, per-stage roles, and the booking lifecycle these rules protect. What the crate may
depend on is in [`../AGENTS.md`](../AGENTS.md).

## Module map

- `lib.rs`: `KvRouter`. Estimates how much of a request each worker already has cached,
  then asks the scheduler to choose a worker. It selects and books, but never sends a request.
- `embedded.rs`: connects discovered workers and their load to one `SelectionService` partition
  from `lib/router/kv-router`, and runs each selection through `SelectionCore`.
- `metrics.rs`: Prometheus metrics of the request path (worker-side publisher metrics live in `dynamo-backend-common`, `kv_publisher/metrics.rs`).
- `managed.rs`: `ManagedKvRouter`, a `KvRouter` together with the load context that owns its
  load tasks.
- `request_lease.rs`: one request-liveness coordinator and reaper per `KvRouter`. Holds booking
  leases and releases them on completion or expiry.
- `role_routing.rs`: the routing settings each worker role runs with: how a serving set's or
  prefill pool's advertised `router_config` combines with the frontend's.
- `route_request.rs`: `RouteRequest`, what worker selection reads from a request. Planning takes
  it, so the Runtime EPP selects without building a `PreprocessedRequest`.
- `routing_host.rs`: `RoutingHost`, the pipeline's terminal engine. Owns selection, dispatch,
  and response cleanup for one worker set.
  - `routing_host/kv.rs`: the KV path: preview, plan, select, track, dispatch.
  - `routing_host/kv_selection.rs`: turns a request's routing inputs into a `KvRouter` call.
  - `routing_host/hosted.rs`, `routing_host/occupancy.rs`: non-KV modes (random, round-robin,
    load-based) and Direct mode. Like a KV route, a built-in route is planned (`RoutePlan`),
    then dispatched.
  - `routing_host/README.md`: how to drive the KV and built-in planes, and what they share.
    Read it before adding a `RoutingHost` entry point or routing mode.
  - `routing_host/request_guard.rs`: tracks a dispatched request's progress and releases its
    booking.
  - `routing_host/cancellation.rs`: what a client disconnect cancels, and the cleanup budget.
- `prefill_router/`: `PrefillRouter`, the optional prefill hop in front of decode.
  - `activation.rs`: target and binding lifecycle; it asks `role_routing.rs` for the prefill
    hop's routing settings.
  - `admission.rs`: consumes the prefill stream, in the foreground or as a background task.
  - `handoff.rs`: keeps prefill running while decode runs and reports prefill failures.
  - `conditional_bypass.rs`: conditional disaggregation's decision to skip remote prefill.
  - `stage.rs`: `PrefillRouter` as a `StageRouter`, which `generate` runs the prefill stage
    through, `PrefillPlan`, and the prefill leg its `schedule` and `dispatch` take.
  - `schedule_tests.rs`: `schedule` as the Runtime EPP uses it, and binding availability.
  - `provider.rs`: `PrefillEndpointProvider`, the only way the prefill hop reaches the model
    manager: one per-worker runtime-config lookup per request (`prefill_worker_info`) and the
    `KvRouter` of the prefill worker set.
- `stage_router.rs`: `StageRouter`, the `schedule` / `preview` / `dispatch` interface shared by
  single-stage routers. `PrefillRouter` implements it so far. Its `generate` calls all three;
  the Runtime EPP calls only `schedule`.
- `encoder_router.rs`: `EncoderRouter`, the optional encode hop for multimodal inputs.
  - `encoder_router/cleanup.rs`: releases unused outputs at their original encoder.
- `worker_set_target.rs`: the worker set an encode or prefill hop targets, and the id its
  binding is keyed on. Discovery chooses the target.
- `plugins.rs`: installs the linked router plugin registry.
- `session_affinity/`: `AffinityCoordinator`, which pins or prefers a session's worker, and its
  replica sync between routers.
- `migration.rs`, `migration/`: `Migration`, the pipeline operator that retries a failed
  request on another worker, and `migration/realtime/`, the replay journal of realtime sessions
  (called by the HTTP realtime service in `dynamo-llm`).
- `lora_routing.rs`: LoRA hosted candidate selection and KV admission policies.
- `lora_demand.rs`: booking-owned LoRA demand leases and the endpoint-scoped frontend feed.

Two neighbours live elsewhere: the worker-side KV event publisher lives in `dynamo-backend-common`
(`lib/backends/common/src/kv_publisher/`), and `lib/frontend/discovery/src/shared_cache.rs` in
`dynamo-discovery` is the HiCache shared KV cache client (SGLang + Mooncake), which the model
manager builds and hands `KvRouter` as a `SharedKvCache`.

The state these stages read is kept up to date by the crate `dynamo-state-sync`
([`lib/router/state-sync`](../../state-sync/AGENTS.md)), not by this crate:

- `indexer/`: tracks which KV-cache blocks each worker holds; lookups run in
  `lib/router/kv-router`.
- `sequence.rs`, `sequence/`: runtime glue for active-sequence tracking and its replica sync.
- `load/`: `ActiveLoad`, the load message workers publish on the event plane (written by
  `dynamo_backend_common::kv_publisher`, read by `metrics_subscriber.rs`, `worker_monitor.rs`, and `dynamo-pool-relay`); the
  subscription to it; the worker monitor; and `routing_load.rs`, the load context shared by a
  worker set's scheduler and its load metrics.
- `membership/`, `runtime_configs.rs`: KV event-source membership and the watch of per-worker
  runtime configs.
- `metrics.rs`: Prometheus metrics of the above.

`lib/router/host/src/scheduler_load.rs` publishes the router's scheduler load for the Pool Relay.

## Guardrails

- `KvRouter` never dispatches. `RoutingHost` dispatches decode, aggregated, and prefill requests
  (the prefill hop through the prefill set's own `RoutingHost`); `EncoderRouter` dispatches
  encode requests through a round-robin `PushRouter`.
- Each booking has exactly one owner at a time (`RoutePlan`, then `RequestGuard`, a
  `RouteBooking`, or a lease detached under its request id) and is released exactly once.
- A preview never books capacity and never creates an affinity binding.
- Validate request-supplied worker pins only at initial selection. A pinned worker that
  disappears after a preview or at dispatch is a service failure, not a client error.
- Aggregated routing owns its classifier lifecycle. In disaggregated P/D routing, a KV-routed
  prefill binding owns `RequestClassifier` + `DispatchGate`, and `PrefillRouter` owns the
  request's `RequestLifecycle` from before prefill selection to the end of the decode response
  stream: it emits `Sent(prefill_worker)` and drives `Responding` / `Completed` / `Aborted`
  from the stream decode returns. Decode starts no lifecycle there. A prefill binding without
  the classifier starts none. `PrefillRouter` resumes a lifecycle that a classified attempt
  parked on every later attempt, a pass-through included, so decode never resumes it. Only a
  binding with the classifier reports its worker to the lifecycle. Conditional disaggregation
  and a configured `request_classifier` are rejected together at startup validation.
- What the bindings of one `PrefillRouter` share, as the classifier runtime, is scoped to the
  router's cancellation token.
- Never drop a decode leg that carries staged KV before it reaches its worker, except when its
  cleanup budget runs out.
- Fail closed while the prefill target is `Pending`. Pass through only when `Untargeted`.
- Do not let clients request a conditional bypass.
- Selection reads a request only through `RouteRequest`. When you add a selection input, add a
  method to it, implement it for `SingleIn<PreprocessedRequest>`, add it to the inputs table in
  `README.md`, and decide whether the Runtime EPP
  (`deploy/inference-gateway/ext-proc/src/epp.rs`) must supply it too. Record that decision as
  a row in the EPP's routing parity table
  (`deploy/inference-gateway/ext-proc/README.md`).
- The Runtime EPP selects only through the planning interface: `PrefillRouter::schedule` for
  prefill and `RoutingHost::plan_route` on its decode host for decode. It never dispatches, so
  it keeps each booking with `RoutePlan::into_booking` (prefill) or `detach_booking` (decode,
  freed by reservation id from the response callbacks). Do not add an EPP-only selection path
  into `KvRouter`.
- The Runtime EPP builds its own decode scoring override (`decode_router_config_override` in
  `epp.rs`). Change it together with `build_decode_router_override` in
  `prefill_router/mod.rs`, or the two hosts score decode differently.
- Keep `README.md` in step with changes to the layer map, per-stage roles, booking lifecycle,
  cancellation, or prefill activation.
- `dynamo-state-sync` is below this crate and cannot import it. Pass what it needs in, as `KvRouter`
  does with the router-mode selectors of the remote indexer.
- This crate does not depend on `dynamo-discovery` or `dynamo-llm`: not on the model catalog,
  `entrypoint`, `http` or the publisher, and not on `dynamo-pool-relay`. The catalog builds the routers and passes
  in what they need from above: the model manager as `PrefillEndpointProvider`. The router starts
  its own scheduler-load publisher (`scheduler_load`).

## Performance

The selection path's rules are in `lib/router/scheduler/AGENTS.md`, the index's in
`lib/router/kv-indexer/AGENTS.md`, and the ingest and sync path's in
[`lib/router/state-sync/AGENTS.md`](../../state-sync/AGENTS.md#performance).

The ingest and sync rules also cover:

- `lib/backends/common/src/kv_publisher/` and `lib/router/kv-state-agent/src/`: adding a stage to KV event
  ingest, and reacting to a discovery change.
- `embedded.rs` (`CatalogReconciler`): reacting to a discovery change.
- `session_affinity/replica_sync.rs`: publishing per-request events to peer routers.

## Testing

- Unit tests live beside the code: `routing_host/tests.rs` and the tests in `prefill_router/`.
  Run `cargo test -p dynamo-router-host` (and `cargo test -p dynamo-state-sync` for the state sync).
- Some ZMQ, event-plane, and replica-sync tests bind local ports and can fail inside a sandbox
  or in a full parallel run. Rerun a failing one alone before treating it as a regression.
- End-to-end router tests are described in the
  [router testing guide](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/router-testing.md).
