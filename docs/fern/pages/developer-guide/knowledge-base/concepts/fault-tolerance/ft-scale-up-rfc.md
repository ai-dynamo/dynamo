---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "DEP: Restore vLLM ranks automatically after fault-tolerant scale-down"
---

**Draft RFC** · Area `fault-tolerance` · Proposed extension to [DEP #19575][ft-dep]

## Summary

Add opt-in capacity restoration to `dynamo-ft-controller`. After a successful
`scale_down`, keep the surviving ranks serving, obtain replacements for the
missing data-parallel (DP) slots, and drive the `scale_up` protocol proposed in
[vLLM #68379][vllm]. Verify inference on every rank before reporting full
capacity. Keep the existing recovery deadline separate from the time spent
waiting for spare GPUs. A device monitor can trigger diagnosis and block
unhealthy placements. One authority serializes recovery and future planned
Elastic Expert Parallelism (EP) changes for each engine world.

## Motivation

Today [`Runner::recovered`][controller] removes dead ranks from the polling set,
observations and store hosts, emits `Event::Recovered`, and returns to
`Watching`. A four-rank world that loses rank 1 can serve indefinitely on
`{0,2,3}`. A later retry can overwrite the last round. Neither the live count
nor the last round's removals identify the full set of slots to replace.

Operators need two answers after a fault. **When could the survivors generate
tokens again?** And **when could the original world serve at full width?**
Restarting all ranks to answer the second question interrupts the first
recovery. [llm-d IRO #130][iro] demonstrates how a standby launcher and two
verification milestones can separate these outcomes.

## Proposal

### Scope and compatibility

Start with one externally load-balanced vLLM world, one controller process,
TP=1, one DP rank per independently replaceable allocation, one API server
per rank and a pre-provisioned standby pool. A supervisor owns processes,
placement, routing and full-world restarts. The controller owns the recovery
decision and protocol. A replacement can reuse a **slot**, never the failed
process identity.

| Mode | Controller and engine contract |
| --- | --- |
| Default | Preserve today's `retry`, `scale_down`, static `--rank` restart rules, and Elastic EP disabled. |
| Restore enabled | Require an explicitly qualified vLLM build implementing [vLLM #68379][vllm], a replacement provider, direct rank endpoints and a supervisor that can fence old instances and gate routes. |
| Future Engine Group | Engine Group records and authorizes the operation. The FT executor runs only that operation and reports its result. Disable autonomous standalone control for that world. |

This changes the [current Elastic EP restriction][readme] only for FT restoration.
Require `--enable-fault-tolerance`, external DP load balancing,
`--enable-expert-parallel`, `--enable-eplb`, sufficient redundant expert slots
and accessible weights, `--all2all-backend nixl_ep`, `--enable-elastic-ep` and
`--elastic-ep-max-dp-size` at least the baseline width. All ranks use the same
validated model and launch profile. Status must remain readable during resize.

Experimental standalone mode uses `--restore-capacity=standby`
(default `off`) and a `--standby-inventory` file managed by the supervisor.
The inventory binds each reservation to its world, slot, instance, launcher
address, advertised rank endpoint and bootstrap host. The controller reads
atomic inventory updates and rejects duplicate slots or stale revisions.
Use `--capacity-wait-timeout`, `--growth-timeout` and `--verify-timeout`
for independent budgets. Supply launcher credentials through
`--launcher-token-file`. See the [standby configuration example](https://github.com/ai-dynamo/dynamo/blob/main/lib/ft-controller/STANDBY.md).

FT status alone cannot identify [vLLM #68379][vllm]. Require an explicit
deployment capability declaration tied to the tested build and validate it at
formation. Refuse an incompatible opt-in configuration before serving. Never
probe support with a live resize. Until qualified, keep the feature experimental.
Initial deployment, physical GPU repair, multi-rank pod eviction, planned
autoscaling and zero-loss request recovery are outside the first milestone.

### Membership and ownership

Treat a world as one set of cooperating ranks. Key it by a stable world name
and a supervisor-issued incarnation that changes on full restart. Store a
monotonic membership generation within that incarnation.

| State | Meaning |
| --- | --- |
| `baseline` | Last committed full set of DP slots. Initially the configured `0..N-1`. Only a successful planned resize changes this target. |
| `active` | Last confirmed serving topology, with slot, immutable instance ID, endpoint, store host and allocation identity per member. |
| `missing` | `baseline − slots(active)`. Retain the displaced identities and evidence that they cannot return. |
| `candidates` | Reserved standbys keyed by missing slot and replacement identity, excluded from normal polling and routing. |
| `operation` | Source generation, frozen survivors, additions, request ID, target, bootstrap address, phase, per-member receipts and absolute deadlines. |

For example, after two confirmed losses, `{0,1,2,3} → {0,2,3} → {0,2}`,
wait for **both** 1 and 3. Restore to four in one operation. A replacement
at rank 1 must have a new identity even if its address is reused. Do not
renumber 2, substitute another slot or lower the baseline to two. A retry
does not change membership. In the initial scope, losing a shared allocation
or a non-replaceable leader requires the supervisor's restart path.

### Recovery sequence

The diagram shows rank 1 failing in a four-rank world. All HTTP calls to
engines go to their individual front ends.

```mermaid
sequenceDiagram
    participant C as FT controller
    participant S as Survivors 0, 2, 3
    participant P as Supervisor and provider
    participant J as Standby for slot 1
    C->>S: scale_down [1] with round D
    S-->>C: Healthy survivors
    C->>S: Verify generation of eight tokens per rank
    C->>P: Confirm old instance stopped and reserve slot 1
    P-->>C: New instance, endpoint and launcher identity
    C->>J: Check standby and placement
    C->>C: Persist growth G and deadline
    C->>S: Concurrent scale_up to 4 with G
    S-->>C: Accepted or independently observed G
    C->>J: Launch slot 1 with G through rank 0
    J->>S: Join external Elastic EP prepare and commit
    S-->>C: G completed and healthy
    J-->>C: G started and healthy
    C->>S: Verify inference
    C->>J: Verify inference
    C->>C: Persist verified target and publication intent for G
    C->>P: Authorize route publication for G
    P-->>C: Acknowledge G and the promoted endpoints
    C->>C: Recheck inference and commit the new generation
```

1. **Restore service.** Keep [the existing decision rules][decision]. Only
   a rank's own `dead` report currently proves death. Wait for every survivor
   to report `unhealthy`, then use the existing concurrent `scale_down` round
   and store relocation logic. Persist the confirmed membership and advance
   its generation on every committed shrink or growth. Preserve
   `Event::Recovered` as the round result. In restore mode also verify each
   survivor through a direct bounded completion and record `serving_restored_at`.
   Keep monitoring the survivors during provisioning. Hold failed slots
   out of routing from detection until the replacement is verified.
2. **Reserve all missing slots.** Ask the supervisor to retire the exact old
   instances and prevent their restart. Require positive confirmation before
   reuse. Reserve by world incarnation, source generation and slot. Check
   model profile, device eligibility, expected slot, fresh instance, endpoint
   and standby status. Re-read membership before dispatch. A second fault
   invalidates the unsent plan and takes priority.
3. **Prepare survivors.** Persist a new growth request ID distinct from the
   shrink ID. Send the same body concurrently to every survivor via
   `POST /v1/fault_tolerance/apply`. Only healthy survivors participate.
   Use a single fan-out within vLLM's current 10-second check-in window for
   multiple survivors. The join timeout is a separate budget.

   ```json
   {
     "instruction": "scale_up",
     "params": {"new_data_parallel_size": 4},
     "request_id": "decode-e7-r12-5e1c14bd"
   }
   ```

4. **Launch replacements.** Once every survivor has acknowledged HTTP 202
   or reported this request as recovering, start all reserved joiners in
   parallel. Waiting for completion here would block the very ranks needed
   to complete the operation. Persist survivor receipts before launch. Recheck
   the deadline and candidate identities before each external action.
   Use the **lowest surviving rank's** reachable
   bootstrap IP and configured DP RPC port. Keep this port distinct from
   the FT store rebuild port. If rank 0 is missing, bootstrap through the
   lowest survivor and let vLLM coordinate the returning rank 0.
5. **Observe and verify.** Apply the checks below. Persist the verified
   target and publication intent under the growth request ID. The supervisor
   publishes routes idempotently for that ID and acknowledges the promoted
   endpoints. Recheck membership and inference, then atomically commit the
   new active endpoints, generation and `capacity_restored_at`. Refresh the
   store host map and polling clients, clear stale observations and preserve
   the store port high-water mark. If publication stalls, reconcile the same
   operation without resending growth. On escalation, withdraw the routes.

### Provider and launcher contract

Keep Kubernetes and device-specific clients outside the decision core. A
`ReplacementProvider` must support reservation, inspection, launch and
release of unused reservations. The first adapter binds pre-provisioned
standbys to slots. A later operator can provision pods using the same contract.
The supervisor owns fencing and route publication. Each external action uses
a durable operation key and a precondition on the exact instance.

Use the [IRO launcher exchange][iro-driver] as the concrete adapter example.
`GET /ranks/1` must identify the expected pod UID, rank, width, state and
launch request ID. After a matching `standby` observation, send
`POST /ranks/1` with the following body.

```json
{
  "pod_uid": "replacement-uid-1",
  "request_id": "decode-e7-r12-5e1c14bd",
  "master_ip": "10.0.0.10",
  "rpc_port": 13345
}
```

The launcher sets `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH=1`, uses the original
`--data-parallel-rank 1`, full `--data-parallel-size 4`, local size one,
and the supplied DP address and RPC port. Only a fixed launch profile is
allowed. Bind the provider's identity to the launcher incarnation as well
as the pod UID. Reject stale UIDs, concurrent conflicting launches and
changed payloads. An identical replay must produce at most one process.
Require authenticated, restricted launcher access and keep credentials out
of the journal. Dynamo's current FT client has no API-key support.
Restrict access to control endpoints. An engine requiring authentication
also needs corresponding client support before enabling restoration.

### What proves completion?

| Participant | Required evidence |
| --- | --- |
| Every survivor | Same instance and rank, matching `last_ft_request_id`, explicit `ft_state: completed`, healthy engine and successful health check. |
| Every joiner | Reserved identity, matching launcher request ID, running process, correct rank from FT status, healthy engine and successful health check. |
| Entire target | One direct, non-streaming `/v1/completions` request per rank with `max_tokens=8` and `ignore_eos=true` returns eight completion tokens. Recheck identities and operation before publishing. |

Parse `completed` explicitly in [`protocol.rs`][protocol]. A survivor can be
healthy before its background task even starts. The legacy `judge_round`
accepts healthy reports without an ID for older engines, so growth needs
a separate judge. A joiner did not receive the FT order and need not report
its ID in vLLM. Use a separate quality test to detect incorrect outputs.

### Crash recovery and failure boundaries

Extend [`RoundStore`][round] with one versioned snapshot per world in restore
mode. Atomically replace the snapshot using the existing file-store durability
rules. Include the last FT round and its confirmation flag, topology, current
operation, store port cursor, milestone timestamps and route publication
state. Carry these fields through later retries and shrinks. A second,
independently written membership file could disagree with the last round
after a crash.

On restart validate the world incarnation, baseline configuration and
instance identities against the supervisor. In restore mode `--rank` seeds
the initial world. Rebuild the current clients from confirmed membership
and fresh identity checks, including replacement endpoints. Retain the
existing unconfirmed-shrink guard. A missing baseline in legacy state
requires a fresh supervisor-confirmed full formation before enabling growth.
Fail closed on corrupt state or a generation mismatch. Reject downgrade
with a pending operation. Keep the legacy state path for disabled mode.

| Durable state or observation | Controller action |
| --- | --- |
| Waiting for resources | Continue serving and polling. Retry reservation with bounded backoff. At the configured wait deadline report a capacity deficit and remain degraded. A fresh eligible placement can reopen planning. |
| Prepared, no send possible yet | Revalidate all members. Discard a stale plan and release unused reservations. Persist `Dispatching` before any survivor HTTP call. |
| Dispatch may have started | Read all survivor statuses and launcher receipts under the saved ID and deadline. Never infer non-delivery from an absent ID. Resume launch only when all survivors have acknowledged or show matching progress. |
| Lost launcher reply | Inspect the same launcher instance. Skip a matching started process. Replay the identical launch only with an idempotent provider and confirmed standby. |
| Old completion, unknown status or temporary 503 | Wait for matching evidence within the existing deadline. Never admit by elapsed time. |
| Conflicting operation, changed identity, explicit failure, second fault during dispatch, or growth deadline exceeded | Withhold new routes, persist escalation and use the existing supervisor restart path. No overlapping round or assumed rollback. |
| Verified target recorded, publication incomplete | Reconcile the same request ID and recheck all ranks before committing membership. |
| Persistence fails | Do not initiate further mutations. If an operation may have started, escalate and require supervisor reconciliation before any new writer acts. |

**Deliberate difference from IRO.** IRO can redispatch pending survivor
requests. Dynamo's [`EngineFt::apply`][engine] promises at most one attempt
per rank per round. Keep that contract. After a crash between sends, an
unobserved request may already be queued. Wait for proof or escalate, even
if this sacrifices a recoverable attempt. The last successful request cached
by vLLM cannot deduplicate requests across process restarts.
Reconsider survivor replay only with a stronger engine contract.

Use distinct deadlines for shrink, replacement availability, growth and
verification. Start the growth deadline before dispatch and carry it
across controller epochs. Bound verification retries and route publication,
then escalate if safe service cannot be established. Never extend the original
engine recovery timeout to wait for hardware. Keep a single controller
replica until the host can fence a stale writer. Epochs in IDs alone do
not prevent a stale writer from acting.

### Device monitoring

An optional, read-only device event adapter wakes the controller's observation
loop. Sources can include [NVSentinel node conditions][nvsentinel], workload
placement data, [DCGM telemetry][dcgm] and future [vLLM GPU fault reports][gpu].
Resolve a timestamped event through the current allocation inventory using
node, device UUID, pod UID, container or process incarnation and DP slot.
Discard duplicates, superseded observations and events predating placement.
A node condition can implicate several slots. Never guess a single victim.

| Evidence | Action |
| --- | --- |
| Device alert while vLLM remains healthy | Refresh FT status immediately, request placement quarantine from the supervisor and use existing bounded wakes for idle peers. No membership change. |
| Rank reports `dead` | Use normal FT evidence and survivor readiness rules. Keep the failed placement quarantined until the device owner clears it. |
| Endpoint unreachable or ambiguous device mapping | Preserve existing unreachable grace and escalation rules. A timeout, eviction request or node cordon cannot prove a process stopped. |
| Device repaired or spare allocated | Recheck identity, admission policy and device health, then evaluate the full candidate set. A clear event alone cannot trigger launch. |

In a later integration an agent may furnish durable death or fencing proof
bound to an instance and generation under FT-R3 of [#19575][ft-dep]. Only
then may the policy remove a silent rank. A capability-gated `pause` can
move still-healthy survivors toward `unhealthy` after a confirmed loss.
Coordinate drain with the supervisor so eviction does not destroy the
evidence needed for recovery. Hardware reset and node repair stay with
the infrastructure owner. If a configured health source is stale, hold
new placements and continue observing survivors.

### One authority for recovery and planned Elastic EP

Follow [Engine Group #13121][eg] for managed worlds. Keep the desired
allocation count, committed DP slot set and current active identities
separate. The provider maps allocations to slots. A planned scale request
changes desired capacity. A fault changes available membership while
preserving the last committed baseline.

| Situation | Arbitration |
| --- | --- |
| Standalone recovery | The controller is the sole writer. The supervisor blocks planned resize calls to this world. |
| Managed recovery | Engine Group records a recover operation with source generation and target, then authorizes one executor. It owns allocation replacement, route changes and restart decisions. |
| Load target changes during recovery | Save the latest desired target. Restore the committed slot set first, then recompute the planned operation from the new generation. |
| Fault during planned resize | Cancel a provably unsent plan. After dispatch, reconcile the actual commit or escalate before any new mutation. |

Use the FT endpoint for restoring holes. A later planned resize can use
`/scale_elastic_ep` on a complete healthy topology. Both paths share the
operation lock, identity checks, launcher, readiness checks and journal.
For example, with baseline four, active `{0,2,3}` and a new desired width
of three, restore slot 1 first. Then a planned shrink may produce `{0,1,2}`.
If the extra slot cannot be provisioned, report the blocked plan and keep
the degraded world serving. Never tell the autoscaler that the target was
met solely because the counts match.

### Decisions for review

- Can the standalone supervisor guarantee that an old process cannot restart
  under a reused slot? Without this guarantee, restrict growth to managed
  worlds that can supply it.
- Should vLLM expose durable request lookup or cancellation by ID? Either
  would reduce restarts after ambiguous dispatch if it can establish that
  an outstanding request can no longer run.
- Which Engine Group generation and executor identity should the provider
  bind to a reservation when the grouped deployment mode lands?

### Delivery and validation

1. **Protocol and decision core.** Add opt-in validation in `cli.rs`,
   wire types in `protocol.rs`, a pure growth planner and judge alongside
   `decision.rs`, and the versioned state in `round.rs`. Keep the default
   path and existing recovery events compatible.
2. **Standalone restoration.** Integrate the phases into `controller.rs`,
   add bounded inference checks and a standby provider. Qualify a pinned
   vLLM build and supervisor together. Dry runs must never reserve, launch,
   send recovery orders, change routes or write state.
3. **Device and operator adapters.** Start with observation and quarantine.
   Require explicit fencing support before enabling silent-rank recovery.
   Implement managed execution only after agreement on operation ownership
   with #19575 and #13121. The GMS rebuild work in [#18892][gms] can use
   the same ownership boundary.

Run `cargo test -p dynamo-ft-controller --lib` and
`cargo test -p dynamo-ft-controller --test recovery` with scripted engines
and a fake supervisor. Exercise the following cases before enabling growth.

| Test | Required result |
| --- | --- |
| Disabled, dry run, old status schema, unqualified build | Legacy tests pass. No growth side effects. Incompatible opt-in fails configuration. |
| Two losses with intervening retry, delayed spare | Original target survives restart. No partial growth. Healthy survivors continue to receive requests. |
| Crash before dispatch, during fan-out, after launcher acceptance and after membership commit | No duplicate survivor POST or process. Resume only supported phases. Preserve deadline and generation. |
| Stale request, reused IP, stale device clear, partition, unknown FT state | No false removal or admission. Check escalation and timeout paths. |
| Concurrent planned shrink, replacement failure, failed verification | Exactly one mutation owner. Never expose unverified joiners. |
| GPU qualification with NIXL EP | Test 4→3→4 with a middle slot and rank 0 separately, then 4→3→2→4. Verify unchanged survivor process IDs, new joiner identities, store relocation, the next recovery and model quality under load. |

Measure time from first fault evidence to verified service and to published
full capacity separately. Record time waiting for resources, time in growth,
missing slots and escalation counts by bounded reason. Correlate detailed
events by world, generation and request ID in logs. Report request errors
and stream stalls during growth. A successful restore can still interrupt
traffic. To roll back, stop new planning, finish or escalate pending work,
and restart from a supervisor-confirmed full world with restoration disabled.

## Alternate Solutions

- **Restart the full world after every shrink.** This works with older
  engines and remains the fallback. It interrupts working survivors and
  requires resources for the full world at once.
- **Drive a regular Elastic EP resize from a replica count.** A count loses
  the identities of missing slots and cannot describe a missing rank 0.
- **Run IRO alongside the autonomous Dynamo controller.** Both could issue
  orders to the same survivors. Use a single authority and reuse the IRO
  launcher contract where practical.

## Requirements

- **MUST** preserve existing behavior unless explicitly enabled and MUST
  validate the selected vLLM build and supervisor capabilities.
- **MUST** serialize topology changes per world and preserve the full target
  through consecutive faults, retries and controller restarts.
- **MUST** confirm retirement before reusing a slot, persist intent before
  dispatch and verify every target member before routing traffic to joiners.
- **MUST** keep a lack of replacement capacity separate from failure of a
  dispatched operation. Never treat an unconfirmed commit as rolled back.
- **SHOULD** expose separate service and capacity recovery measurements and
  allow device adapters to evolve independently of the recovery policy.

## References

- [Dynamo FT controller and its current deployment constraints][readme],
  [DEP #19575][ft-dep], [Engine Group #13121][eg] and [wide EP rebuild #18892][gms].
- [IRO #130][iro] and its [growth planner, dispatch and progress checks][iro-driver].
- [vLLM #68379][vllm], [FT dispatch][dispatch], [survivor check-in][checkin]
  and [external Elastic EP preparation][prepare]. The proposal targets
  the linked PR snapshot. Requalify when the protocol changes.
- [NVSentinel integrations][nvsentinel], [DCGM Exporter][dcgm] and
  [vLLM GPU fault classification proposal][gpu].

[readme]: https://github.com/ai-dynamo/dynamo/blob/53aada6332a98ca895dee588ca115710dc834f0e/lib/ft-controller/README.md
[controller]: https://github.com/ai-dynamo/dynamo/blob/53aada6332a98ca895dee588ca115710dc834f0e/lib/ft-controller/src/controller.rs#L972-L1023
[decision]: https://github.com/ai-dynamo/dynamo/blob/53aada6332a98ca895dee588ca115710dc834f0e/lib/ft-controller/src/decision.rs#L299
[protocol]: https://github.com/ai-dynamo/dynamo/blob/53aada6332a98ca895dee588ca115710dc834f0e/lib/ft-controller/src/protocol.rs#L86-L107
[round]: https://github.com/ai-dynamo/dynamo/blob/53aada6332a98ca895dee588ca115710dc834f0e/lib/ft-controller/src/round.rs#L75-L83
[engine]: https://github.com/ai-dynamo/dynamo/blob/53aada6332a98ca895dee588ca115710dc834f0e/lib/ft-controller/src/engine.rs#L37-L48
[ft-dep]: https://github.com/ai-dynamo/dynamo/issues/19575
[eg]: https://github.com/ai-dynamo/dynamo/issues/13121
[gms]: https://github.com/ai-dynamo/dynamo/issues/18892
[iro]: https://github.com/llm-d-incubation/llm-d-resiliency/pull/130
[iro-driver]: https://github.com/Etelis/llm-d-resiliency-operator/blob/767ecaa5aea801de68fd92d8198b624a74ac3a57/internal/engine/vllm/scaleup.go#L54-L215
[vllm]: https://github.com/vllm-project/vllm/pull/68379
[dispatch]: https://github.com/fangyuchu/vllm/blob/dfe3895a136723f16b1163457c872509198fa9d5/vllm/v1/engine/async_llm.py#L1532-L1571
[checkin]: https://github.com/fangyuchu/vllm/blob/dfe3895a136723f16b1163457c872509198fa9d5/vllm/v1/engine/core_client.py#L1541-L1565
[prepare]: https://github.com/fangyuchu/vllm/blob/dfe3895a136723f16b1163457c872509198fa9d5/vllm/distributed/elastic_ep/external_elastic_ep.py#L730-L847
[nvsentinel]: https://github.com/NVIDIA/NVSentinel/blob/main/docs/INTEGRATIONS.md
[dcgm]: https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html
[gpu]: https://github.com/vllm-project/vllm/pull/71460
