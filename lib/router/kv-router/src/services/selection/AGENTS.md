# lib/router/kv-router/src/services/selection

This module is the standalone selection service: an HTTP adapter and state owner over
`SelectionCore`. Read [`README.md`](README.md) before changing an admission mode, a reservation
route, or lifecycle handling; it explains the four `SelectionAdmission` modes, who releases each
booking, and which caller uses which mode. The core's own rules are in
[`lib/router/scheduler/AGENTS.md`](../../../../scheduler/AGENTS.md), and this crate's dependency
and feature rules are in [`../../../AGENTS.md`](../../../AGENTS.md).

## Where things are

- `server.rs`: the HTTP routes. `service.rs`: `SelectionService` and its builder.
- `lib/router/scheduler/src/selection/core/`: `operation.rs` defines the modes, `run.rs` runs one
  selection, `reservations.rs` holds the reservation lifecycle.
- `lib/router/scheduler/src/selection/pending.rs`: caches a `/select` for a later replay.
- `lib/router/host/src/embedded.rs`: the frontend's `EmbeddedSelection`, the second caller of the
  same core.

## Guardrails

- **Changing `SelectionCore` behavior.** Trace both callers: the HTTP handlers here and
  `EmbeddedSelection`. Check the callers table in the README, including the runtime EPP.
- **Naming or documenting an operation.** Keep admission, selection, and booking distinct. `Query`
  admits without booking, `Advisory` skips the queue, and `Lease` and `Book` differ only in who
  releases the booking. Do not describe `/select` as holding capacity or as requiring a later
  reservation.
- **Adding a return, cancellation, or error path after a booking.** Name the owner of the booking
  on that path. A reservation must outlive the HTTP handler that created it; a dropped booking
  handle must free its booking.
- **Changing prefill completion or release.** Keep them separate: prefill completion clears
  prefill load and keeps the reservation. Output-block updates stay local to one selector.
- **Describing replica sync.** It is best effort. Do not describe it as atomic admission across
  selectors.
- **Changing worker membership.** Discovery-driven changes go through `WorkerCatalogSource` and
  `CatalogReconciler`, and a valid metadata update keeps live bookings on surviving ranks.
- **Changing a route or its contract.** Update this folder's README and the public
  [Standalone Selection Service](../../../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/standalone-selection.md)
  guide together.
