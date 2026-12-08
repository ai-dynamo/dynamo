<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo Selection Service

The public deployment and HTTP API contract is documented in
[Standalone Selection Service](../../../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/standalone-selection.md).

The selection service chooses a worker and tracks the load reserved on it. It
never forwards a model request and never sees the response. Its caller sends
the request and reports prefill completion, output progress, and the end of
the request.

The standalone service and the Dynamo frontend run the same `SelectionCore`
([`lib/router/scheduler/src/selection/core/`](../../../../scheduler/src/selection/core/run.rs)).
The HTTP handlers in [`server.rs`](server.rs) call `SelectionService`, which
calls the core. The frontend's `EmbeddedSelection`
([`lib/router/host/src/embedded.rs`](../../../../host/src/embedded.rs)) holds an
`Arc<SelectionService>` and calls its core directly. A change to the core
affects both.

## Admission, selection, and booking

One selection can have three separate effects. Admission makes the request wait
in the scheduler queue until policy lets it proceed. Selection chooses a worker
and rank. Booking records the request's load on that worker.
`SelectionAdmission`
([`operation.rs`](../../../../scheduler/src/selection/core/operation.rs)) says
which effects a selection has and who releases the booking:

| Mode | Waits in the queue | Books load | Who releases the booking |
|---|---|---|---|
| `Advisory` | No | No | No booking. Returns the selected worker's load. |
| `Query` | Yes | No | No booking. |
| `Lease` | Yes | Yes | The caller. It receives a booking handle; dropping the handle frees the booking. |
| `Book` | Yes | Yes | The core. It keeps the booking as a reservation under `selection_id` until a lifecycle call or expiry removes it. |

- **A `Query` holds nothing after it returns.** Other work can be admitted
  before a later booking. A later booking is a separate operation.
- **`Advisory` skips only the queue.** It runs the same lookups and policy, and
  it can fail.
- **`Lease` and `Book` use the same scheduler booking.** They differ in who
  must release it. A frontend route carries the handle into its request
  cleanup. An HTTP caller gets an id, because the reservation must outlive the
  handler that created it. `Book` does not remove the caller's duty to report
  completion; expiry only recovers abandoned reservations.

The frontend's use of `Advisory`, `Query`, and `Lease`, and its request leases,
are described in the
[router host README](../../../../host/src/README.md#admission-modes).

## HTTP operations

| Operation | Effect |
|---|---|
| `POST /select` | `Query`, or `Advisory` when the body sets `advisory: true`. Books nothing. With a `selection_id`, this selector caches the inputs for a later replay. |
| `POST /select_and_reserve` | `Book`. Admits, selects, and books before it returns. Mints a `selection_id` when the body has none. |
| `POST /reservations` | Books without a new selection: on the body's `worker_id`, or by replaying the cached `/select` with the same `selection_id`. Does not wait in the admission queue. |
| `POST /reservations/{selection_id}/prefill_complete` | Clears the reservation's prefill load. The reservation stays. |
| `POST /reservations/{selection_id}/output_block` | Adds one output block to this selector's accounting. Accepts an optional `decay_fraction`. |
| `DELETE /reservations/{selection_id}` | Frees the reservation. |

The lifecycle calls resolve the id to one exact booking. An unknown or expired
id returns not found. The service cannot infer these transitions, because it
does not run the request.

`POST /select` followed by `POST /reservations` is a supported flow for a
caller that runs the request before it commits load; the public guide shows it
with Ray. The cached selection lives only in the selector that answered
`/select`, and nothing is held between the two calls. Use
`/select_and_reserve` when the caller wants the commitment before dispatch. A
`/select` does not have to be followed by a booking.

## Where each mode is used

| Caller | Mode | Booking afterwards |
|---|---|---|
| Standalone `POST /select` | `Query`, or `Advisory` on request | Optional, through `POST /reservations` |
| Standalone `POST /select_and_reserve`, and the standalone EPP | `Book` | Already booked |
| Frontend KV route that dispatches | `Lease` | Already booked; the request guard releases it |
| Frontend route preview and prefill load probe | `Advisory` | None |
| Frontend request annotated `query_instance_id` | `Query` | None; the request is not dispatched |
| Python `KvRouter.best_worker` without `request_id` | `Query` | None |
| Runtime EPP, prefill worker | `Lease` | Already booked; the EPP holds the handle |
| Runtime EPP, decode worker | `Query` | Separate `KvRouter::add_request` call |

`KvRouter` maps its arguments to a mode in one place,
`find_best_match_details_with_policy_class_inner`
([`lib/router/host/src/lib.rs`](../../../../host/src/lib.rs)): admission with
`update_states = true` is `Lease`, admission without it is `Query`, and no
admission is `Advisory`. The `query_instance_id` path is therefore a `Query`
that waits in the admission queue, although the comment on
`RoutingHost::generate` calls it an advisory selection. The runtime EPP's
split booking is explained in the
[EPP README](../../../../../../deploy/inference-gateway/ext-proc/README.md).

## Implementation invariants

This module composes the existing worker catalog, KV indexer, scheduler queue,
and active-sequence accounting. Keep these implementation invariants explicit:

- `/select` is query-only; `/select_and_reserve` books before returning.
- `/reservations` accepts `effective_prefill_tokens` as a direct
  `PrefillLoadHint` and rejects a value greater than normalized ISL.
- Mooncake overlap fields are raw matched-token observability. Effective
  prefill tokens use the scheduler's weighted cache credit and are not derived
  from `longest_matched`.
- Discovery-driven worker membership goes through `WorkerCatalogSource` and
  `CatalogReconciler` (`membership.rs`), not `upsert_worker`/`delete_worker`.
- A partition's KV index comes from `HostCache.index: KvIndexSource::Owned`. Its `KvEventIngress` builds and feeds it: `ZmqDirectIngress` here, `RuntimeIngress` in the frontend. The frontend ingress also supports Dynamo-native remote indexing. The `Indexer` type itself is shared with the frontend (`services::indexer::backend`).
- Each partition owns its `SessionAffinity` table, including versioned
  bindings, idle TTL, and lease lifecycle. A reservation owns its affinity
  lease, so every reservation removal releases both. Frontend routing hosts
  share the partition table and one coordinator for stream leases and runtime
  replication.
- Valid worker metadata updates preserve live bookings on surviving ranks and
  KV state from unchanged event sources. Catalog commits and ingress changes
  are serialized; partition policy factories can initialize independently.
- The frontend request lease manager owns expiry for embedded partitions.
  Standalone partitions use periodic request expiry.
- Selector replicas synchronize admission, prefill-complete, and free events.
- Worker publishers send their own requests' prefill-complete and free events
  on the replica topic, with `origin: Worker`. A subscribed
  selector applies them to its booking, local or replicated, and never
  republishes them. An event that arrives before the replicated booking is held
  briefly, so the late booking cannot restore finished load.
- External hosts use `WorkerSequenceEventPublisher` to encode and publish these
  events without depending on the replica wire format. Delivery is best effort.
- **NOTE:** Output-block updates remain local. They are deliberately excluded
  from replica sync because their frequency would consume disproportionate
  network bandwidth.
- Replica sync is best-effort and may delay, reorder, or drop events. Unknown
  catalog entries are dropped under `ReplicaWorkerPolicy::RequireRegistered`.
- Startup indexer recovery waits for replay submission, not a full processing
  barrier.
- Reservation IDs must be globally unique. Retry and idempotency behavior is
  the existing active-sequence behavior.
