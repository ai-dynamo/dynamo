<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prefill Router Invariants

Read `README.md` in this directory before changing `PrefillRouter::generate`,
activation, or conditional disaggregation. It records why the current order and
fallbacks exist. Keep the operation-order doc comment on `generate` accurate
when you change the steps.

## Invariants

Preserve these unless a DEP or an issue explicitly changes them. Each lists the
tests in this directory that guard it.

- **Fail closed while `Pending`. Pass through only when `Untargeted`.** Never
  forward a request to decode without a prefill hop while a target is set.
  Guarded by `pending_target_fails_closed_instead_of_forwarding_to_decode`,
  `untargeted_router_still_passes_through`, and
  `cleared_target_still_passes_through`.
- **Re-resolve activation at the binding load.** A target replaced after the
  gate must fail closed, not pass through. Guarded by
  `target_replaced_mid_flight_fails_closed_at_binding_load`.
- **Worker lookups go to the decode `RoutingHost` in every state.** A request
  is a lookup only when it carries `query_instance_id` and the decode set is
  KV-routed. Guarded by `pending_target_still_serves_query_only_requests`,
  `conditional_disagg_query_only_forwards_to_decode_host`, and
  `instance_annotation_does_not_bypass_prefill_on_executing_routes`.
- **An encoder export that must be consumed never takes the conditional
  bypass**, and its prefill is not linked to the client's cancellation.
  Guarded by `nonreleasable_handoff_survives_late_client_cancellation`.
- **An export passes through to decode unless the prefill set requires it.**
  With no prefill target, a request with an export fails only when the
  prefill set advertised `requires_encoder_result`; otherwise it passes
  through like any other request. Guarded by
  `retired_prefill_enforces_handoff_consumption_policy`.
- **Clients cannot request a conditional bypass.** Strip
  `x-bypass-remote-prefill` from incoming annotations before any policy runs.
  Guarded by `client_bypass_marker_is_stripped_and_reported` and, on the
  bypassed path, `generate_forwards_bypass_marker_only_to_opted_in_clients`.
- **`generate` owns the classifier lifecycle; `schedule` and `dispatch` do
  not.** `generate` starts or resumes it after the second binding check and
  before `schedule`, reports the prefill worker to it, and gives the plan up
  if `schedule` booked on another binding. Do not start or read the
  lifecycle in `schedule`, `dispatch`, or the KV prefill route. Guarded by
  the tests in `tests/classifier.rs`.
- **Prefill survives client cancellation**, and decode routing proceeds after
  the client context stops, unless both worker sets advertise
  `DISAGG_PREFILL_CANCEL_ANYTIME_V1` (see `cancellation.rs`). Guarded by
  `client_cancellation_does_not_cancel_prefill_context` and
  `disconnected_client_does_not_drop_prefill_transfer`.
- **The decode override stays in step with the EPP.** A change to
  `build_decode_router_override` needs the matching change to
  `decode_router_config_override` in
  `deploy/inference-gateway/ext-proc/src/epp.rs`. Guarded by
  `decode_router_override_disables_overlap_and_prefill_tracking` and
  `decode_request_keeps_client_limits_and_applies_prefill_topology`.

## Changing Behavior

- Reordering the activation gate and conditional disaggregation is a behavior
  change, not a refactor. See the README for what it would need to decide.
- When conditional planning gains a new input, decide what a missing value
  means and write it down in the README. Do not let `None` mean several things.
- A new public entry point, or a new caller of an existing one, adds its
  column to the README's activation-state table and its own section there.
  Decide what it does in `Pending` and in `Untargeted` separately.
- Keep refactors behavior-preserving and separate from behavior changes, each
  with its guarding test named in the PR.

## Testing

Run this module's tests with:

```bash
cargo test -p dynamo-router-host prefill_router
```
