<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prefill Router

`PrefillRouter` chooses prefill workers for disaggregated serving. It has three
users, and each one relies on a different part of its interface:

1. **The frontend pipeline** runs it as an operator between the encoder and the
   decode `RoutingHost`. Each request runs on a prefill worker first, then goes
   to decode with the KV handoff attached. With conditional disaggregation, a
   request can skip the prefill hop and run on its decode worker.
2. **Discovery** creates one router per WorkerSet and moves its prefill target
   as prefill workers come and go.
3. **The inference-gateway EPP** schedules a prefill worker
   (`StageRouter::schedule`) and keeps its booking without dispatching, then
   hands the choice to the frontend in a request header.

This file records the router's side of each contract and why it behaves the
way it does. The step order of one frontend request lives in the doc comment on
`PrefillRouter::generate`. Behavior users see is documented in the Fern docs
(`docs/fern/pages/developer-guide/advanced-customizations/conditional-disaggregation.md`
and the router knowledge-base pages).

## Files

- `mod.rs`: the `PrefillRouter` struct, the `Operator` impl (`generate`),
  `PrefillRouterLifecycle`, the prefill-then-decode path (`prefill_and_decode`),
  the encoder-export rules (`EncoderHandoff`), and decode-request construction
  (`build_decode_request`, `build_decode_router_override`).
- `activation.rs`: constructors, target tracking, binding construction, the
  `ActivationSnapshot`, and `binding_for_request`.
- `provider.rs`: `PrefillEndpointProvider`, how the router reads per-worker
  facts about the prefill endpoint. The model manager implements it.
- `conditional_bypass.rs`: the conditional-disaggregation decision, built on a
  non-admitting decode route preview.
- `admission.rs`: drains the prefill stream into a handoff, a terminal output,
  or an error.
- `handoff.rs`: keeps consuming prefill while decode runs and merges prefill
  failures into the decode stream.
- `stage.rs`: `PrefillRouter` as a `StageRouter` (`schedule`, `preview`,
  `dispatch`), which `generate` runs the prefill stage through; `PrefillPlan`;
  and the prefill leg that `schedule` and `dispatch` take.
- `schedule_tests.rs`: tests of `schedule` as the EPP uses it, and of the
  binding's worker availability.
- `cancellation.rs`: the optional link from the client's cancellation to the
  prefill request.

## Core: Target, Binding, and Activation

A **target** names the prefill endpoint the router should serve. A **binding**
is the router built for that target: the prefill endpoint, its router mode, and
its worker selection. Bindings are built asynchronously, so a target can exist
before its binding does.

| State | Meaning |
|---|---|
| `Active` | A target is set and its binding is built. |
| `Pending` | A target is set but its binding is still building. |
| `Untargeted` | No target was ever set, or the target was cleared. |

Each user handles the states as follows:

| State | Frontend `generate` | Discovery `available_worker_ids_for` | EPP `schedule` |
|---|---|---|---|
| `Active` | Runs the prefill hop. | The binding's available workers. | Books a prefill worker (`PrefillPlan::Booked`). |
| `Pending` | Fails closed: migratable `WorkerUnavailable` (HTTP 503). | Empty set. | Migratable `WorkerUnavailable`. The EPP falls back to aggregated. |
| `Untargeted` | Forwards to decode unchanged, unless the request carries an encoder export that needs a prefill worker. | `None`. | `PrefillPlan::Untargeted`. The EPP routes aggregated. |

Known gap: the EPP column does not fail closed during `Pending`. See
[Use 3](#use-3-the-inference-gateway-epp).

The frontend hot path reads the lifecycle state with one atomic load and takes
the target lock only when the state is not `Active`, with two exceptions that
take it once at the send to check the binding is still the active one: a
request with an encoder export (`StageRouter::dispatch`), and a request with an
export or raw media that conditional disaggregation keeps local
(`dispatch_local_decode`). The EPP's `schedule` resolves the binding the same
way (`binding_for_request`).

## Use 1: The Frontend Pipeline

### Interface

| Item | Caller | Purpose |
|---|---|---|
| `Operator::generate`, through `into_operator()` | `lib/frontend/discovery/src/pipeline.rs` | The pipeline stage. |
| `disabled_with_session_affinity_mode` | `pipeline.rs` | A pass-through router for models without prefill. |
| `conditional_disagg_enabled`, `set_decode_routing_host` | `pipeline.rs` | Wire the decode `RoutingHost`. Required when conditional disaggregation is on. |

`set_decode_routing_host` accepts one host for the router's lifetime.
`generate` expects it whenever the conditional plan keeps a request local.

### `generate` runs the prefill stage through `StageRouter`

`generate` calls the three `StageRouter` methods on `PrefillRouter`:

1. `preview`, with the client's request, decides whether conditional
   disaggregation keeps the request on its decode worker.
2. For remote prefill, `generate` takes the Prefill phase barrier and builds
   the prefill leg (`prefill_leg`): one token, its own cancellation context,
   the session affinity, and, if the request has an encoder export, whether
   that export can be released unused.
3. `generate` resolves the binding again (see "The binding is checked again
   after the Prefill phase barrier") and starts or resumes the request's
   classifier lifecycle for it (see "The classifier lifecycle starts before
   `schedule`").
4. `schedule`, with the leg, resolves the binding itself, runs the LoRA-stage
   and Direct-mode checks, and books a prefill worker. Selection runs on the
   leg's context, which the client cannot stop.
5. `dispatch`, with the leg, the plan and the client's context, sends the
   leg. The client's context is what lets a client cancellation stop the
   prefill (see "Prefill survives client cancellation").

The methods return `impl Future + Send` and are implemented with `async fn`,
so no call boxes its future, and the trait cannot be used as
`dyn StageRouter`. The LoRA-stage check runs
at the activation gate and again in `schedule`; it is a pure check of the
request, and the first one has to precede conditional disaggregation.

### The activation gate runs before conditional disaggregation

This order is inherited, not designed. The gate predates conditional
disaggregation, and ai-dynamo/dynamo#11725 added the conditional branch below
it. No PR or review discussed the alternative of letting conditional
disaggregation decide first.

The current order still has reasons to stay:

- The gate is one atomic load. Conditional planning runs a KV index preview,
  which requests that are rejected or passed through would otherwise pay for.
- In `Untargeted` there is no prefill pool, so a local-or-remote decision has
  nothing to compare against.
- "Fail closed while `Pending`" stays unconditional.

Running conditional disaggregation first would let requests it keeps local
succeed during `Pending`. That changes behavior: it needs a decision on the
`Untargeted` path, a three-state prefill-load signal (see below), and updated
activation tests. Raise it under DEP ai-dynamo/dynamo#15457 rather than in a
refactor.

### `Pending` fails closed instead of passing through

Model admission counts a prefill worker as live when it registers, before this
router has built its binding. Passing through in that window sent aggregated
requests to decode-only workers, which fail with `bootstrap_info is required
for disaggregated decode`. ai-dynamo/dynamo#16736 (issue
ai-dynamo/dynamo#16529) made the window return a retryable 503 instead.

### The binding is checked again after the Prefill phase barrier

A request that passed the gate can reach the binding load after the target was
replaced, while it awaited conditional planning or the phase barrier. The
second check (`binding_for_request`) resolves from a fresh snapshot with the
same rules as the gate. It was added in review of ai-dynamo/dynamo#16736.

If that second check finds `Untargeted`, the request is forwarded to decode
with its tracker back in the phase it arrived in.

`generate` makes this check itself, because the classifier lifecycle starts
on its result. `schedule` then resolves the binding once more when it books.

### Worker lookups go first

A `query_instance_id` request to a KV-routed decode set is an advisory worker
lookup. It goes straight to the decode `RoutingHost` in every activation state,
so it never triggers a conditional bypass or a prefill hop, and never consumes
an encoder export. The built-in routing modes have no lookup path, so there the
annotation changes nothing and the request runs as usual.

### An encoder export constrains the route

A request that arrives from the encode hop carries an encoder export
(`encoder_result`). ai-dynamo/dynamo#19289 added the rules for it, in
`EncoderHandoff`:

| Export | Meaning | Effect |
|---|---|---|
| `None` | No export. | The rules below do not apply. |
| `Releasable` | The encoder can release an unused export. | If the client has stopped, the request is cancelled before prefill is dispatched, and the encoder releases the export. |
| `MustConsume` | The encoder cannot release it. | While a prefill target is active, the request runs remote prefill: it never takes the conditional bypass. Its prefill is never linked to the client's cancellation. |

Two more rules apply to any export:

- When the prefill worker set advertises `requires_encoder_result` (its workers
  cannot encode media inline), a request with an export needs a prefill
  worker. It skips the conditional bypass, and with no prefill target it fails
  with `WorkerUnavailable` rather than passing through.
- The prefill request is sent only while the binding it was planned for is
  still the active one. `StageRouter::dispatch` checks this at the send.

### The bypass marker is router-owned

`generate` strips any client-supplied `x-bypass-remote-prefill` before
anything else, so a client cannot skip remote prefill. Only the conditional
branch adds the marker. It prepends an `x-bypass-remote-prefill` annotation
item to the response stream only when the client listed the marker in
`nvext.annotations`, because the OpenAI SDKs abort on an unrequested
annotation-only frame.

### Conditional planning errors fall back to remote prefill

Cancellation and invalid-argument errors fail the request. Any other planning
error logs a warning and continues through remote prefill, which is the
ordinary route.

### A local decision dispatches decode from the prefill router

When conditional disaggregation keeps a request local, `dispatch_local_decode`
calls the decode `RoutingHost`'s `dispatch_kv_plan_with_validation` itself
instead of `next.generate`. The validation step gives the plan up if the
prefill binding the decision was made against is no longer the active one.
The decode host still owns selection and admission:
ai-dynamo/dynamo#13994 moved them there, as a non-admitting route preview
followed by `plan_kv_route_from_preview`. The prefill router owns only the
local-or-remote decision and the dispatch call.

`next.generate` cannot take the admitted plan. The pipeline edge carries only a
`PreprocessedRequest`, and its routing hints are client fields:
`RoutingHost` validates them as client input at initial selection, and would
select and admit the worker again. #13994 removed that hint path for those
reasons.

Known design debt: decode dispatch belongs to the decode stage. Two directions
would fix it. One carries the admitted plan to the decode `RoutingHost` in a
frontend-only request field, the way `migration_state` travels. The other
reverses the stage order to decode, then prefill, then encode. Raise either
under DEP ai-dynamo/dynamo#15457.

### A missing prefill-load signal means "do not bypass"

The `prefill_load` and `isl_or_load` policies read whether the prefill worker
the router would pick is busy. `None` means the signal is unavailable, and the
load policy treats it as not busy. Three causes produce `None`:

- No threshold resolves: neither `conditional_disagg_prefill_busy_threshold`
  nor `router_queue_threshold` is set. The load policy then never fires, and
  nothing warns about it.
- No binding. A cleared target keeps its binding, so after `generate`'s gate
  this happens only when the target is replaced by a different one, or when
  `preview` is called without the gate. Unless `isl_or_load` still bypasses on
  ISL, the request goes on to `prefill_and_decode`'s second check, which
  decides by the state it finds then:
  - `Pending`: the request fails closed.
  - `Active`, the replacement's binding is built: remote prefill runs on it.
  - `Untargeted`, the target was cleared in the meantime: the request is
    forwarded to decode, unless it carries an encoder export that needs a
    prefill worker.
- The probe returned an error.

### Prefill survives client cancellation

The prefill request runs on an independent cancellation context, and decode
routing proceeds even when the client context is stopped or killed. Stopping
either would orphan an in-flight KV transfer and leak KV blocks
(NVBugs 5969206). The one exception: when both the prefill worker and the
decode worker set advertise `DISAGG_PREFILL_CANCEL_ANYTIME_V1`,
`StageRouter::dispatch`, given the client's context, links the prefill context
to it before the send (`cancellation.rs`), so a client cancellation stops the
remote prefill. A request whose encoder export must be consumed is never
linked.

### The classifier lifecycle starts before `schedule`

In disaggregated serving `PrefillRouter` owns the request's classifier
lifecycle from before prefill selection to the end of the decode response
(see "Classifier ownership in disaggregated serving" in `../README.md`).
`generate` starts it, or resumes the one a failed attempt parked, after the
second binding check and before `schedule`: the prefill scheduler classifies,
queues and gates the request during selection.

The lifecycle is the frontend's. `schedule` and `dispatch` neither start nor
read it, so another caller of `schedule` starts none. KV selection still
returns early for `RequestPhase::Prefill` (`routing_host/kv.rs`) and starts
no lifecycle of its own.

`schedule` resolves the binding once more. If the target was replaced or
cleared between `generate`'s read and that one, `schedule` books on a binding
the lifecycle was not started for, or on none. `generate` then gives the plan
up and fails the request with the activation-pending error, which Migration
retries; the lifecycle is parked for that retry, or aborted when the request
cannot be retried. No await separates the two reads, so only a target change
on another thread can open this window.

## Use 2: Discovery

### Interface

| Item | Caller | Purpose |
|---|---|---|
| `new_with_selection_policy` | `lib/frontend/discovery/src/watcher.rs` | Construct a router for a WorkerSet. |
| `PrefillRouterLifecycle::set_target` | `lib/frontend/discovery/src/model_manager.rs` | Move the target as prefill workers change. |
| `PrefillRouterLifecycle::available_worker_ids_for` | `model_manager.rs` | Report which prefill workers this router can serve. |

### Target changes

`set_target` is synchronous and updates the lifecycle under the target lock:

| Call | Binding | Lifecycle |
|---|---|---|
| Same target as now | Kept | Unchanged |
| A different target | Cleared, rebuilt asynchronously | `Pending` |
| The target its binding was built for | Kept | `Active` |
| `None` | Kept | `Unavailable`, seen as `Untargeted` |

Clearing is synchronous so that requests holding an older catalog snapshot stop
using a removed endpoint before the replacement catalog is published.

### Model admission ignores this lifecycle

WorkerSet selection is gated on registered worker topology, not on this
router's state (`test_is_displayable_ignores_prefill_router_lifecycle` in
`lib/frontend/discovery/src/model.rs`). ai-dynamo/dynamo#16736 considered gating admission on
the lifecycle and rejected it: it would also change the intentional
pass-through when every prefill worker leaves an aggregated-capable
deployment. The router handles the activation window itself.

## Use 3: The Inference-Gateway EPP

### Interface

| Item | Caller | Purpose |
|---|---|---|
| `new` | `deploy/inference-gateway/ext-proc/src/epp.rs`, sidecar testkit | Public constructor. Activates once from `activation_rx`. |
| `StageRouter::schedule` | EPP, sidecar testkit | Select and book a prefill worker, the same selection `generate` runs, without dispatching to it. Takes a `RouteRequest`, so the EPP builds no `PreprocessedRequest`. |
| `PrefillPlan::into_route` | EPP | The booked `RoutePlan`, or `None` with no prefill target. The EPP reads its `target` and keeps it with `RoutePlan::into_booking`. |

### Activation is one-shot

`new` takes a one-shot `activation_rx`. When the EPP discovers a prefill
worker, it sends the endpoint and the router sets a `Legacy` target once.
Nothing clears that target later, so an EPP router never returns to
`Untargeted`. When prefill workers leave, scheduling fails because no worker
is available instead.

### Kept bookings own their cleanup

The EPP keeps a KV-routed plan's booking as a `RouteBooking`, which holds the
exact scheduler booking it admitted. Dropping it enqueues cleanup, and
`release` waits for the scheduler to acknowledge it. Cleanup is tied to that
booking, not to the current binding, so a later rebind cannot release a newer
booking that reused the same request ID and worker. Guarded by
`kept_prefill_booking_releases_exactly_after_rebind`.

A built-in mode selects at `schedule` as it does for a dispatched request: a
round-robin cursor advances, and a load-based mode reserves occupancy.
Occupancy is not keyed by request, so keeping the booking releases it at once
(`kept_prefill_booking_releases_builtin_occupancy`), and the cursor stays
advanced (`rr_prefill_schedule_advances_the_dispatch_cursor`).

The EPP releases each booking once, from whichever response lifecycle callback
runs first.

### Handoff to the frontend

The EPP sends the reserved worker as `x-dynamo-prefill-instance-id` (and
`x-dynamo-prefill-dp-rank`). In Direct routing mode, the frontend's `generate`
requires that preselected worker and returns an error without it. A request
with a preselected prefill worker also skips conditional disaggregation.

Together these mean the frontend's own conditional disaggregation is not
supported under a Direct prefill binding: the request either names a prefill
worker, which skips it, or names none and is rejected before it runs. That is
intended. In Direct mode the external router picks both workers, so the choice
between remote prefill and keeping a request on its decode worker belongs to
the EPP. Guarded by
`direct_prefill_binding_rejects_a_request_conditional_disagg_would_keep_local`.

Not built yet: the EPP making that choice. When it keeps a request local it
names no prefill worker and marks the request
`x-dynamo-routing-mode: aggregated`, as it already does when it falls back to
aggregated routing. The Direct-mode check in `generate` should read that mode
and, for such a request, skip prefill handling and continue the way the
conditional-disaggregation branch does: add the bypass marker, set the Decode
phase, and dispatch to decode. The two branches could then be one. Nothing in
the frontend reads the header today, so the request is rejected.

### Known gap: errors fall back to aggregated

`schedule` separates the cases: `Untargeted` is `PrefillPlan::Untargeted`, and
`Pending` is a migratable `WorkerUnavailable` error. The EPP still falls back
to aggregated routing on any error, including `Pending`, a policy-class queue
rejection, and "No workers available". Only an invalid request, such as an
unknown policy class, fails the pick instead.

What happens to that fallback request depends on the state of the frontend's
own router, which is independent of the EPP's:

- `Active` under a Direct prefill binding: the frontend rejects it at the
  Direct-mode check with "Prefill worker ID required". This is the usual
  outcome after a queue rejection or "No workers available".
- `Pending`: the frontend fails closed with the migratable 503.
- `Untargeted`: the frontend passes it through to decode. Only this case can
  reach a decode-only worker, which is the failure ai-dynamo/dynamo#16736
  fixed for the frontend.

Failing closed on `WorkerUnavailable`, and on the other errors the frontend
rejects, would let the EPP fail where the frontend does, instead of sending a
request the frontend mostly rejects.

## Cross-Use Invariants

### The decode router override is the same in both paths

`build_decode_router_override` (frontend) and `decode_router_config_override`
in `epp.rs` (EPP) both set `assume_kv_reuse` and `track_prefill_tokens` to
`false` and, for ordinary disaggregation, `overlap_score_credit` to `0.0`.
Change them together.

With conditional disaggregation enabled, the frontend leaves
`overlap_score_credit` unset so the base router setting applies. This affects
every request, including those that take remote prefill.

### Every user defines each activation state

A new public entry point adds a column to the state table above and its own
section here, with the tests that guard it.
