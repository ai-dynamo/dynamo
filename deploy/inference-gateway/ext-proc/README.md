<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo EPP: routing and booking lifetime

The endpoint picker (EPP) chooses a worker for each request and books that request's load in the
router. It never forwards the request: Envoy does, and reports the HTTP exchange back over one
external-processing (`ext_proc`) gRPC stream per request. This page explains which bookings a
pick creates, who owns each one, and which stream event releases it.

P is a prefill worker and D is a decode worker. Build and image instructions are in
[DEVEL.md](DEVEL.md); gateway setup is in the
[Gateway API guide](../../../docs/fern/pages/kubernetes/kv-aware-routing/gateway-api.mdx).

## Two pickers

`DYN_EPP_MODE` selects the picker. Both implement `EndpointPicker` in [`src/picker.rs`](src/picker.rs),
and [`src/server.rs`](src/server.rs) drives either one the same way.

| Mode | Picker | How a pick books |
|---|---|---|
| `dynamo` (default) | `Router` in [`src/epp.rs`](src/epp.rs) | Reserves P, queries D, then registers D's load. Three separate router calls. |
| `standalone` | `EppRouter` in [`src/epp_router.rs`](src/epp_router.rs) over `Selector` in [`src/selector.rs`](src/selector.rs) | One `select_and_reserve` call on an in-process selection service. |

The rest of this page describes the `dynamo` picker unless it says otherwise. Do not infer one
picker's behavior from the other.

## Startup

`Router::from_discovery` waits for worker discovery, reads a model deployment card, and builds the
preprocessor from it. It then creates:

- a managed decode KV router on the `generate` endpoint of the active worker namespace;
- a `PrefillRouter` that stays inactive until a background task finds a prefill worker in that
  namespace and activates it;
- a pod reflector that maps worker ids to pod addresses. `pick()` fails until its first sync ends.

The served model comes from the card. The `model` field of a request body is not checked against
it. Rebinding both routers when a rolling update changes the worker namespace is not implemented
(`TODO(epp-rolling-namespace)`).

## One pick

For a request with a body, `Router::pick` runs these steps in order:

1. **Restrict candidates.** A non-empty subset hint from Envoy becomes the set of allowed worker
   ids. A hint that matches no known worker fails the pick; the EPP never routes outside it.
2. **Tokenize.** The body is parsed and tokenized locally. This also yields the cache namespace,
   queue priorities, and routing constraints. The policy class comes from the request headers.
3. **Mint a reservation id.** A fresh UUID, independent of the HTTP `x-request-id`.
4. **Reserve P.** `route_prefill` reserves a prefill worker under `epp-prefill/{reservation id}`.
   It waits in the prefill router's admission queue and returns a `PrefillReservation` that owns
   the booking: dropping it frees the booking. If prefill routing is not active or the reservation
   fails, the pick continues in aggregated mode. An unknown policy class fails the pick instead.
5. **Query D.** `route_decode` selects a decode worker through the decode router's admission
   queue with `update_states = false`. It books nothing. In disaggregated mode the query and the
   later registration carry `decode_router_config_override`: `assume_kv_reuse = false`,
   `track_prefill_tokens = false`, and `overlap_score_credit = 0`. The
   [router host README](../../../lib/router/host/src/README.md#prefill-hop) says which of these
   still affect scoring.
6. **Resolve D's address.** If the pod reflector has no address for the selected worker, the pick
   fails.
7. **Register D's load.** `add_request` books D under the reservation id, with a 5 second
   timeout. A failure is logged and the pick still succeeds, so that request runs untracked.
8. **Keep P and return.** The P reservation moves into `prefill_bookings`, keyed by the
   reservation id. The result carries D's address, the routing headers, the token ids when they
   cover the whole request, and `reservation_id`.

A pick that fails after step 4 drops the P reservation, which frees it. A request without a body
is sent to any allowed worker and books nothing.

The routing headers are `x-dynamo-worker-instance-id`, `x-dynamo-dp-rank`, and
`x-dynamo-routing-mode` (`disaggregated` or `aggregated`). A disaggregated pick adds
`x-dynamo-prefill-instance-id` and, when the reservation has a rank, `x-dynamo-prefill-dp-rank`.

Two consequences follow from the separate calls:

- **P and D are not reserved atomically.** They are admitted one after the other, so P can stay
  booked while D waits in its queue.
- **D's selection does not hold capacity.** Other work can be admitted between the query in
  step 5 and the registration in step 7. Registration does not pass through the admission queue
  again. With several EPP replicas, replica sync does not close this gap
  (`TODO(epp-multi-replica)`).

The `standalone` picker has neither gap: `select_and_reserve` admits, selects, and books in one
call, and a guard frees the reservation if the pick is dropped before it returns.

The selection core's admission modes are described in the
[selection service README](../../../lib/router/kv-router/src/services/selection/README.md). The
decode router's side of the booking is in the
[router host README](../../../lib/router/host/src/README.md#booking-lifecycle-kv).

## How response events find the booking

Envoy does not know the reservation id. The server keeps one `RequestContext` per `ext_proc`
stream and stores the id there when the pick returns (`ctx.booking_id`). Response events arrive on
the same stream, so the server reads the id from the same context. The backend does not echo it,
and two streams with the same HTTP request id still have separate contexts.

When a picker returns no reservation id, the server passes the request id to the callbacks.

## Callbacks

| Picker method | When the server calls it | `dynamo` picker effect |
|---|---|---|
| `on_prefill_complete` | On the first non-empty response body chunk, once per stream | Releases P; marks prefill complete on D's booking |
| `on_request_complete_with_usage` | After the stream's processing loop ends for any reason | Releases P if still held; frees D's booking |

Both are called only for a stream whose body was routed. A request without a body gets neither.

- **Prefill completion is inferred.** Response headers do not trigger it. The server does not
  check that the first chunk holds a generated token: an error body or a metadata event also
  triggers it. The call runs on a detached task so that it never delays forwarding the chunk.
- **Marking prefill complete keeps D booked.** It clears D's prefill load and leaves the decode
  booking in place. Releasing P is a separate action in the same callback.
- **Completion does not carry an outcome.** The callback follows end of stream, a stream error,
  and Envoy closing the stream alike. It receives the reservation id and the parsed token usage,
  if any. It does not receive the HTTP status or a reason.
- **Usage is logged only.** The server parses `usage` from a JSON body or from server-sent
  events. Every field is optional. The `dynamo` picker does not turn it into output-block
  accounting (`TODO(epp-output-tracking)`).

`on_request_complete` is the default target of `on_request_complete_with_usage`, for pickers that
do not need usage. The server calls only the usage-aware method.

## Cleanup boundaries

| Situation | What releases the bookings |
|---|---|
| Envoy closes the stream while `pick()` is waiting | The server drops the pick. A queued admission is retracted and a held P reservation is freed. No callback runs. |
| The pick fails after P was reserved | Dropping the P reservation frees it. D was never booked. |
| The stream ends after a successful pick | The completion callback releases P and frees D. |
| A callback fails or times out | The failure is logged. D's booking is then reclaimed by request expiry in the decode router. |

P is removed from `prefill_bookings` before it is released, so a repeated or late signal cannot
release the same reservation twice. Request expiry is described in the
[router host README](../../../lib/router/host/src/README.md#booking-lifecycle-kv); the interval is
`DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS`.

A closed stream does not prove that the backend stopped working. How Envoy retries and backend
work that continues after a disconnect affect booking ownership is not defined
(`TODO(epp-disconnect-semantics)`). Do not describe the callbacks as backend cancellation.

## Envoy configuration the server requires

The server requires `FULL_DUPLEX_STREAMED` for both the request body and the response body, and
fails the stream otherwise. It needs the whole request body before it can answer the request
headers, and it needs response body chunks to signal prefill completion and parse usage.
`validate_protocol_config` in [`src/server.rs`](src/server.rs) gives the full reasoning. Envoy
versions that do not send their protocol configuration are not checked.

## Differences from the integrated frontend

The `dynamo` picker shares the selection core with the Dynamo frontend, but it composes the calls
itself and sees only HTTP events. These differences are read from the source:

| Area | `dynamo` picker behavior |
|---|---|
| Model resolution | Uses the discovered card; does not check the request's `model` |
| Selection inputs | Passes tokens, cache namespace, priorities, policy class, allowed workers, and routing constraints. Passes no session context, expected output length, LoRA name, or multimodal block information |
| Conditional disaggregation | Always tries P first; does not preview D to decide whether to skip P |
| Decode booking | Query, then a separate registration; the frontend admits and books in one step |
| Output progress | Prefill completion and final usage only; no output-block updates |
| KV transfer hint | The decode selection's `kv_hint` is discarded |
| Fallback endpoints | Always empty |
| Prefill address | Sends worker id and rank headers; `selected_prefill_endpoint` is not set (`TODO(epp-prefill-endpoint)`) |
| Worker addresses | Discovery and the pod reflector can disagree; the pick fails rather than reselecting (`TODO(epp-endpoint-reconciliation)`) |
