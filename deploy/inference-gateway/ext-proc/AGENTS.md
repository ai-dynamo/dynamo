# deploy/inference-gateway/ext-proc

This crate is the Dynamo endpoint picker (EPP): an Envoy `ext_proc` server that selects a worker
and books its load, while Envoy forwards the request. Read [`README.md`](README.md) before
changing selection, the response callbacks, or the per-stream context; it explains which bookings
a pick creates and which stream event releases each one. Build and test commands are in
[`DEVEL.md`](DEVEL.md).

## Module map

- `src/server.rs`: the `ext_proc` stream handler. Owns Envoy protocol events, the per-stream
  `RequestContext`, usage parsing, and every call into the picker.
- `src/picker.rs`: the `EndpointPicker` trait and its request and result types. This is all a
  picker receives.
- `src/epp.rs`: `Router`, the `DYN_EPP_MODE=dynamo` picker. Uses Dynamo discovery, a local
  preprocessor, a `PrefillRouter`, and a managed decode KV router.
- `src/epp_router.rs`, `src/selector.rs`: `EppRouter`, the `standalone` picker, over an in-process
  selection service.
- `src/envoy_helpers.rs`: header, body, and response construction for Envoy.

## Guardrails

- **Changing one picker.** `Router` and `EppRouter` book differently. Do not assume a gap or a
  guarantee in one applies to the other; check both `pick` implementations.
- **Changing `Router::pick`.** After the prefill reservation succeeds, every return path must
  either store it in `prefill_bookings` or drop it. The decode query books nothing, and the
  decode booking exists only after `add_request` succeeds. Do not describe a successful query as
  a booking, or the pair as one atomic reservation.
- **Keying cleanup.** Use the reservation id the picker minted and the server stored in
  `RequestContext::booking_id`. An HTTP request id can repeat across streams.
- **Adding work to a callback.** `on_prefill_complete` runs on a detached task so that it never
  delays the first response chunk. Keep callbacks idempotent: a completion can arrive without a
  prefill signal, and signals can repeat.
- **Adding a stream event branch in `src/server.rs`.** A new branch does not give the picker a
  new callback. Extend `EndpointPicker` and both pickers, and state in the README what triggers
  the call and what it carries.
- **Describing callbacks.** The first non-empty response chunk is not proof of a generated token.
  The completion callback follows any end of the stream and carries no outcome. Do not promise
  backend cancellation on a disconnect while `TODO(epp-disconnect-semantics)` is open.
- **Moving the `dynamo` picker onto a shared frontend interface.** Keep the candidate subset,
  address resolution, routing headers, token injection, and both callbacks. Check each row of the
  README's frontend comparison separately; a schedule-only path changes who owns the booking.
