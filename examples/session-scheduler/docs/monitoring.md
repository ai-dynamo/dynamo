<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Monitoring

> [!WARNING]
> **Experimental.** The metric names below are marked Experimental in the [metrics catalog](../../../docs/fern/pages/reference/observability/metrics-catalog.mdx#router-plugin-metrics) and can change between builds.

The Dynamo session scheduler exports counters, histograms and gauges on the frontend's `/metrics` endpoint, so Prometheus can show any of them over any window: attainment over the last 5 minutes or the last hour, TTFT percentiles, waits, why sessions are held, how good the TTFT forecast is, and what the scheduler books in KV. It also writes log lines, and decision logs with one JSON line per decision. Use the metrics to see that something is wrong, and the logs to see why.

The Helm chart of the Dynamo operator already makes Prometheus scrape the frontend and the workers, if the Prometheus operator is installed: see [What Prometheus must scrape](../observability/README.md#what-prometheus-must-scrape). Do not add a second monitor for them. It stores every series twice, and a plain `sum` then shows double the seats, waiters and tokens.

## Reading attainment

Attainment is the share of turns, or of families, that met their class's TTFT and ITL targets (`slo_ttft_ms` and `slo_itl_ms` on the policy class). A turn is one request; a refused turn and its retries are one turn. A family is a root session and its sub-agents. Always read attainment in one of four named views, per tier:

| View | Counts | Clock for the first token | From |
| --- | --- | --- | --- |
| Offered turns | Every turn sent. One refused and never served is late. | From when the turn was first sent | `turns_on_time_total / turns_offered_total` |
| Admitted turns | Turns of admitted families. A refused one is late. | From when the turn was sent, or when its family was let in if that is later | `turns_admitted_on_time_total / turns_admitted_total` |
| Offered families | Share of all families whose offered turns meet the tier's goal | As offered turns | `session_attainment_ratio{view="offered_families"}` |
| Admitted families | Share of admitted families whose admitted turns meet it | As admitted turns | `session_attainment_ratio{view="admitted_families"}` |

- A family is let in when the scheduler decides it may go, not when the router sends its turn. Any wait after that counts against the scheduler. A family moved out by a rotation is still admitted, so its wait to come back counts.
- The family views run from the scheduler's start; the turn views can be windowed.
- A tier without a goal has the two turn views only. Goodput counts output tokens of on-time turns of tiers with a goal; `on_time_tokens_total` counts them for every tier.
- Judge a policy on admitted turns, and always read offered turns beside them, so refusing or delaying users cannot hide. Offered under the goal with admitted on it means the tier does not fit: look at refusals and holds. Admitted under the goal means turns that were let through ran late: check the forecast and the caps.
- A turn with no first token yet is in no turn counter. `unfinished_turns{state="late"}` shows those already past their target. The family views and the periodic report count them as late.

## What to watch

| Watch | Panel | Healthy | Act when |
| --- | --- | --- | --- |
| Offered turns on time | Offered turns, 5m and 1h, against target | 1 h at or above the target line | 1 h under target for 15 minutes; 5 min 15 points under target |
| Admitted turns on time | Admitted turns | At or above target | Under target: the gate admits more than the pool serves on time (forecast or caps) |
| Nobody starves | Refusals, starved and never-served families; oldest waiter | `starved_families` 0; oldest waiter under the tier's wait limit | Starved families for 10 minutes; never-served families growing |
| Why sessions wait | Holds by reason | Mostly `behind_earlier` (order) under load | One reason dominates: `kv_budget` (KV short), `ttft` (prefill backlog), `protect_cap` (the top tier at its cap) |
| Forecast quality | TTFT forecast accuracy | p50 of actual / forecast near 1, most turns within 0.8x to 1.25x | p50 above 1.5 (gate optimistic, admits late turns) or below 0.67 (gate holds turns it could send) |
| KV booking | TOTAL KV booked; drift check | Booking under the pool; `kv_drift_alarm` 0 (absent with a shared pool); `kv_no_dram` 0 | `kv_no_dram` 1 (seats book HBM alone); drift alarm for 10 minutes |
| Turn table room | `turn_table_usage_ratio` | Well under 0.8 | Above 0.8 for 5 minutes; at 1 new turns get a 429 |

## Metrics

Every name starts with `dynamo_component_router_plugin_session_scheduler_`, left out below. `tier` is a configured tier and `policy_class` a policy class; any other value is `unknown`. No metric carries a tenant, session or request id; the decision logs do.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `turns_offered_total`, `turns_served_total`, `turns_on_time_total` | counter | `tier`, `policy_class` | Turns offered (counted when served, or at their first refusal), served, and served on time |
| `turns_admitted_total`, `turns_admitted_on_time_total` | counter | `tier`, `policy_class` | Turns of admitted families, and those on time on the admitted clock |
| `sessions_total` | counter | `tier`, `policy_class` | Families first seen, refused ones included |
| `refusals_total` | counter | `tier`, `policy_class`, `reason` | Turn attempts refused: `wait_limit`; `no_capacity` for new families of tiers that refuse early |
| `refused_with_room_total` | counter | `tier`, `reason` | Attempts refused while their KV fitted |
| `waits_over_limit_total` | counter | `tier`, `state` | Waits that ended in service past the tier's limit: `for_seat`, `between_turns` |
| `on_time_tokens_total` | counter | `tier`, `policy_class` | Output tokens of turns on time from their first offer, every tier |
| `output_tokens_total`, `goodput_tokens_total` | counter | `tier`, `policy_class` | Output tokens of served turns, and of on-time turns of promised pairs |
| `seat_events_total` | counter | `tier`, `event`, `reason` | `seat`, `unseat` and lobby `leave` events by rule |
| `retry_place_kept_total` | counter | `tier` | Seats taken by a retry that kept its place |
| `holds_total` | counter | `tier`, `reason` | New holds of waiting sessions, by reason |
| `rotations_total` | counter | `reason`, `stop` | Rotations by why and by the stopping point they came at |
| `parked_returns_total` | counter | `tier` | Paused sessions whose next turn came back |
| `booking_shrinks_total` | counter | `reason` | Sessions whose KV booking dropped to a shorter prompt: `hint` (the client's compaction header) or `halved` |
| `decode_over_limit_total` | counter | none | Times a decode rank's turns in flight went over its engine's running-request limit (`max_num_seqs`); counted whether or not anything holds at it |
| `ttft_seconds` | histogram | `tier`, `policy_class` | TTFT from first offer to first token; each class's TTFT target is a bucket edge |
| `itl_seconds` | histogram | `tier`, `policy_class` | Mean ITL of each served turn; each class's ITL target is a bucket edge |
| `wait_for_seat_seconds` | histogram | `tier` | A family's wait for its seat; each tier's wait limit is a bucket edge |
| `wait_between_turns_seconds` | histogram | `tier`, `policy_class` | A later turn's wait from first offer to dispatch |
| `ttft_forecast_ratio` | histogram | `tier`, `policy_class` | Actual TTFT from dispatch over the gate's forecast |
| `seated_sessions`, `lobby_sessions`, `parked_sessions` | gauge | `tier` | Family seats, waiting and paused top-level sessions now |
| `refused_families`, `refused_oldest_wait_seconds` | gauge | `tier` | Families refused at the door whose clients still retry, and the longest time since a first refusal. They are not in line and not parked |
| `lobby_oldest_wait_seconds` | gauge | `tier` | The longest current wait |
| `starved_families` | gauge | `tier` | Waiters past their tier's wait limit now |
| `never_served_families` | gauge | `tier` | Families with a refused turn and no served turn since start |
| `held_sessions` | gauge | `tier`, `reason` | Waiting sessions by their latest hold reason |
| `held_turns` | gauge | `tier`, `policy_class`, `reason` | Turns of families with a seat that the gate holds now: `forecast` and `max_num_seqs` (no free decode slot, by the scheduler's or the engines' limit), `prefill` (its prompt would make a turn of a tier with a goal late), `kv_budget`, `family_cap` |
| `kv_booked_tokens` | gauge | `tier`, `state` | TOTAL KV booked by `seated` families. A paused family books nothing. |
| `wait_limit_seconds` | gauge | `tier` | The tier's wait limit from the policy |
| `unfinished_turns` | gauge | `tier`, `policy_class`, `state` | Turns with no first token yet: `on_time` or `late` |
| `kv_budget_tokens`, `kv_pool_tokens` | gauge | `state`; none | KV the scheduler may book (`hot`, `total`), and the shared pool's size from the policy |
| `decode_turns` | gauge | `tier`, `state` | Turns on `shared` and `set_aside` decode workers |
| `decode_slot_wait_seconds` | gauge | `policy_class` | Forecast wait for a decode slot |
| `decode_limit_turns` | gauge | `policy_class` | Turns on decode up to which a turn of the class may join; 0 while no limit is known. The class that gives way counts every turn, the others only the turns of classes that do not give way |
| `prefill_use_ratio`, `prefill_use_limit_ratio` | gauge | `policy_class` | Share of prefill time the class and those above it took in the last 2 minutes, and the share over which its new sessions wait (`rate_thresholds`) |
| `session_attainment_ratio` | gauge | `tier`, `policy_class`, `view` | Offered families and admitted families since start |
| `attainment_target_ratio` | gauge | `tier`, `policy_class` | The pair's target from the policy |
| `kv_drift_engine_tokens`, `kv_drift_booked_tokens`, `kv_drift_ratio`, `kv_drift_alarm` | gauge | none | The KV drift check. Not exported with a shared pool. |
| `kv_no_dram` | gauge | none | 1 while the prefill pool reports no DRAM |
| `turn_table_usage_ratio` | gauge | none | Tracked turns over the turn table's cap (200,000) |

The router's own `dynamo_frontend_router_admission_rejected_total{reason="due_time_passed"}` also counts the 429s at the wait limit.

The [metrics catalog](../../../docs/fern/pages/reference/observability/metrics-catalog.mdx#router-plugin-metrics) has the same list with full descriptions and buckets.

### Turn-taking metrics

Tiers that refuse new families early, by default the `cycle` tiers, add these. [Taking turns](how-it-works.md#taking-turns) explains the rule behind them.

| Metric | Type | Meaning |
| --- | --- | --- |
| `cycle_back_wait_seconds{tier}` | histogram | How long a family waited to get its seat back after a rotation. |
| `returning_member_wait_seconds{tier, lease}` | histogram | How long an idle family waited on its return, `within` 15 minutes or `after`. |
| `new_family_wait_seconds{tier}` | histogram | How long a new family waited from joining the line to its seat. |
| `new_families_seated_total{tier, outcome}` | counter | New families that got their seat, or gave up after the limit: `met` within the limit, `missed` past it. |
| `projected_cycle_wait_seconds{tier}`, `max_cycle_wait_seconds{tier}` | gauge | The forecast for one more family before correction, and the limit. |
| `wait_forecast_correction_ratio{tier}` | gauge | What the forecast is multiplied by. |
| `rotation_families{tier}`, `rotation_slice_seconds{tier}` | gauge | N, and how long a family holds a seat (S / R). |
| `rotation_idle_members{tier}` | gauge | Idle families that left in the last 15 minutes. |
| `rotation_admission_closed{tier}`, `rotation_bound_broken{tier}` | gauge | 1 while new families are refused because of the forecast; 1 while the forecast is over the limit even without a new family. |
| `returning_family_longest_wait_seconds{tier}` | gauge | Longest wait now of a family that lost its seat and is back in line. From half the limit, new families are refused whatever the forecast says. |
| `rotation_families_admitted_total{tier, kind}`, `rotation_refusals_total{tier, kind}` | counter | Families let in and refused. `kind` is `new` or `lapsed` (away for over 15 minutes). Each retry counts again. |
| `refused_families{tier}`, `refused_oldest_wait_seconds{tier}` | gauge | Families refused early whose clients still retry, and the longest time since a first refusal. |
| `rotation_lease_expiries_total{tier, reason}` | counter | Idle families that passed 15 minutes. |

Alert ideas:

- **Waits over the limit**: the 15-minute p95 of `cycle_back_wait_seconds` above `max_cycle_wait_seconds` for 15 minutes.
- **Closed for long**: `rotation_admission_closed` at 1, or `returning_family_longest_wait_seconds` over half the limit, for 30 minutes. Capacity is short for the tier's load.
- **Limit broken**: `rotation_bound_broken` at 1 for 10 minutes. The tier has less capacity than its families need. Add capacity, or wait for families to leave.
- **Correction high**: `wait_forecast_correction_ratio` well above 1 for an hour. Seats turn over unevenly, and new families are refused earlier for it.

## Queries

If two jobs scrape the same frontend, a plain `sum` counts everything twice. The dashboards and the alert rules in this repository avoid that with an inner `max` that keeps `namespace`, `pod` and every label the metric sets itself. For seats per tier:

```promql
sum by (tier) (max by (namespace, pod, tier) (
  dynamo_component_router_plugin_session_scheduler_seated_sessions))
```

Leave out one of the metric's own labels, such as `policy_class`, and the query drops real series. A share, such as the ones below, is close to right either way, because both sides double.

The two jobs read a gauge at different moments, and `max` picks the higher reading. That is too high for a gauge that moves much between scrapes, so the panel of prompt tokens to compute (`dynamo_frontend_worker_active_prefill_tokens`) takes an inner `avg` instead.

Offered turns on time over a window, per tier and class. For admitted turns, use `turns_admitted_on_time_total` over `turns_admitted_total`:

```promql
sum by (tier, policy_class) (increase(dynamo_component_router_plugin_session_scheduler_turns_on_time_total[1h]))
  / sum by (tier, policy_class) (increase(dynamo_component_router_plugin_session_scheduler_turns_offered_total[1h]))
```

Compare with the target the policy sets:

```promql
max by (tier, policy_class) (dynamo_component_router_plugin_session_scheduler_attainment_target_ratio)
```

TTFT p95 over 5 minutes:

```promql
histogram_quantile(0.95, sum by (le, tier, policy_class) (
  rate(dynamo_component_router_plugin_session_scheduler_ttft_seconds_bucket[5m])))
```

Share of turns over the TTFT target: the buckets carry each class's target as an edge, so the share is exact at that edge (here a `standard` class with an 8 s target):

```promql
1 - sum by (tier) (rate(dynamo_component_router_plugin_session_scheduler_ttft_seconds_bucket{policy_class="standard", le="8"}[15m]))
  / sum by (tier) (rate(dynamo_component_router_plugin_session_scheduler_ttft_seconds_count{policy_class="standard"}[15m]))
```

Why sessions wait, as new holds per second by reason:

```promql
sum by (reason) (max by (namespace, pod, tier, reason) (
  rate(dynamo_component_router_plugin_session_scheduler_holds_total[5m])))
```

[Why is this session waiting](#why-is-this-session-waiting) explains each reason. `held_sessions` shows the same reasons for the sessions waiting now.

Forecast accuracy: `ttft_forecast_ratio` is the actual TTFT from dispatch over the TTFT the gate forecast at dispatch. Its p50 over 15 minutes:

```promql
histogram_quantile(0.5, sum by (le, tier, policy_class) (
  rate(dynamo_component_router_plugin_session_scheduler_ttft_forecast_ratio_bucket[15m])))
```

Throughput and goodput are `rate()` of `output_tokens_total` and `goodput_tokens_total`.

## Router-side and client-side measures

These metrics are the router's view. A client-side benchmark measures from the client, and the two differ in known ways:

| Measure | Router-side (these metrics) | Client-side (benchmark) |
| --- | --- | --- |
| Offered turns | Turns that reached the router: served, or refused at least once | Also demand a blocked client never sent (a user waiting on a refused turn does not send its next one), from the client's plan |
| TTFT | First offer to the router (a refused turn's retry keeps the first offer) to the first token the router sees | Client send to first token received, including network |
| Window assignment | A turn counts when it finishes or is first refused | A turn counts by when it was offered |
| Family views | Run-to-date gauges | Per window, from the client's records |
| ITL | Mean over the turn, from the router's first token | Mean over the turn, from the client's first token |

In disaggregated serving the router's first token is the prefill worker's (the KV hand-off), not the decode worker's first streamed token. The router's TTFT is therefore shorter than the client's by the KV transfer and the first decode step, and that time counts in the router's ITL instead, which can push short turns past a tight ITL target.

The offered-turns view counts only turns that clients actually sent, so it cannot see turns a blocked client never sent. Under overload it reads at or above the client's figure. Windowed figures shift by up to one turn duration at the window edges.

## What the router cannot see in KV

The scheduler sees its own bookings, and the KV use the engines report. The drift check compares the two, as a share of the workers' own KV, and its alarm is on over 20%. With a shared pool (`capacity_tokens` in the policy) the check does not run and its metrics are not exported: the booking counts context in the pool, and the engines report only their own KV. Only the engine and the KV events can give:

- **Recomputed tokens.** The router does not see how many prompt tokens the engine computed again. Compare the router's KV reuse counters (`dynamo_component_router_kv_selected_cached_prefix_tokens_total` against `dynamo_component_router_kv_worker_reused_tokens_total`) and the engine's own prefix-cache metrics.
- **Where a session's KV lives now** (HBM, DRAM or gone): KV events and the engine's cache metrics.
- **KV in use with prefix-cached blocks counted.** vLLM reports only the KV of active requests. The drift check adds the host blocks the router has indexed for KVCR, and can still read low.

## Dashboards and alerts

This example has a dashboard in [`observability/`](../observability/README.md), built around the promises: who is on time, who waits, and which rule holds them. Start there. The repository also ships one with a panel for most of the metrics above, [`dev/observability/grafana_dashboards/session-scheduler.json`](../../../dev/observability/grafana_dashboards/session-scheduler.json), with `tier` and `policy_class` variables. Rows: attainment (offered and admitted turns over 5 minutes and 1 hour against target, family views), latency (TTFT and ITL p50 and p95, forecast accuracy), seats and waits, holds, throughput, KV, and decode workers.

Example alert rules are in [`dev/observability/session-scheduler-alert-rules.yml`](../../../dev/observability/session-scheduler-alert-rules.yml). The attainment rules read each pair's target from `attainment_target_ratio`, so they follow the policy file.

| Alert | Fires when | First look |
| --- | --- | --- |
| `SessionSchedulerAttainmentBelowTarget` | 1 h offered turns of a tier with a goal under it for 15 minutes | Holds by reason, refusals, admitted turns of the same tier |
| `SessionSchedulerAttainmentFastBurn` | 5 min offered turns more than 15 points under target for 10 minutes (critical) | A load step or a worker loss |
| `SessionSchedulerAdmittedTurnsLate` | 30 min admitted turns under target for 15 minutes | Forecast accuracy; the top tier's seat cap |
| `SessionSchedulerStarvedFamilies` | A tier has waiters past its wait limit for 10 minutes | `held_sessions` by reason for that tier |
| `SessionSchedulerNeverServedGrowing` | More than 5 new never-served families in an hour | The tier's seat cap and `max_wait_s` |
| `SessionSchedulerTtftForecastBias` | Median actual over forecast TTFT above 1.5 or below 0.67 for 30 minutes | The speed table, and `engine_and_cache` against the engine flags |
| `SessionSchedulerTtftOverTarget` | More than 10% of a class's turns over its TTFT target for 15 minutes; set `le` to your class's target | Prefill backlog, long prefills |
| `SessionSchedulerKvDrift` | The drift alarm is on for 10 minutes. Never fires with a shared pool | Whether the engines report cached KV at all; see [Troubleshooting](troubleshooting.md#kv-drift-alarms-on-a-healthy-pool) |
| `SessionSchedulerNoDram` | `kv_no_dram` is 1 for 5 minutes | The prefill workers' DRAM tier |
| `SessionSchedulerTurnTableNearCap` | `turn_table_usage_ratio` over 0.8 for 5 minutes | Clients that never finish turns; a stuck pool |
| `SessionSchedulerMetricsAbsent` | No `turns_offered_total` for 10 minutes | Whether the plugin loaded (`session scheduler enabled with these settings` in the frontend log) |

## Log lines

| Target or text | Level | Meaning |
| --- | --- | --- |
| `session scheduler enabled with these settings` | info | The policy loaded. `settings` lists every resolved setting, defaults included, under the plugin's internal names. |
| `session_scheduler::metrics` | info | The periodic report, every 60 s, one line per pair: views, turns, sessions, TTFT, ITL, refusals, seats, wait, throughput. |
| `session_scheduler::stats` | info | Every 60 s and at shutdown: `fired:` each configured check and cap with its fire count, and `zero:` the configured ones that never fired. |
| `a request with no session id` | warn | The first sessionless request; the stats line counts the rest. |
| `KV drift: measured KV and the TOTAL booking differ past the threshold` | warn | The drift check tripped. `KV drift back under the threshold` when it clears. |
| `seats must book HBM + DRAM, but the seated-context pool ... reports no DRAM` | error | The policy gives no shared pool and no prefill worker publishes a DRAM tier. See [Deployment](deployment.md#dram-tier-and-the-total-budget). |
| `subagent's tier or class differs from its family root's` | warn | A subagent became a family of its own. |
| `the turn table is at ...% of its cap` | warn | The scheduler tracks almost as many turns as it may. At the cap, new turns get a 429 `turn_table_full`. |
| `only one class gives way to the classes with an on_time goal` | warn | At startup: a second class of tiers without a goal does not give way. |

A check listed under `zero:` all run has never bound. That is the first thing to look at when a knob seems to do nothing.

## Decision logs

Set `DYN_SESSION_SCHEDULER_LOG_DIR` to a directory before the frontend starts. The plugin writes these files there. `t` is seconds since the scheduler was built (when the router created it), not wall time.

| File | One line per | Use it to |
| --- | --- | --- |
| `scheduler.hold.jsonl` | Change in a waiting session's verdict | See why a session waits |
| `scheduler.seat.jsonl` | Seat, unseat, lobby leave, family event | Follow a session's seats over time |
| `scheduler.seats.jsonl` | Sweep (at most one a second) | Seats, waiters and floor per tier; prefill load; the rotation of each tier that refuses early |
| `scheduler.price.jsonl` | Dispatched turn | The prefill time each turn was priced at, and its cached tokens |
| `scheduler.decode.jsonl` | Change of a decode rank's running-request limit, or its turns passing the limit | Decode workers that hold more turns than the engine runs |
| `scheduler.stats.jsonl` | Report, plus a final line | Fire counts per check and counters |
| `scheduler.refuse.jsonl` | New family refused early (`no_capacity`) | See who was refused and why: `rules` is `forecast`, `returning_wait` or both, with the forecast (`n`, `seats`, `rate_per_s`, `projected_wait_s`, `limit_s`) and `returning_waited_s` |

The files are buffered and flushed at every sweep. Do not delete them during a run. **They grow fast on a busy system:** in 75 live minutes of case A, `scheduler.hold.jsonl` alone reached 559 MB. Watch the size of the volume on long runs, or leave the logs off.

### Why is this session waiting

Each `scheduler.hold.jsonl` line has `t`, `session`, `tenant`, `tier`, `class`, `family`, `verdict`, `prev`, `detail`, and `kv` (`hbm`, `dram` of the prefill pool, `hot_hbm` of the decode pool, and the plugin's `hot` and `total` bookings). `verdict` is `admit`, `expire` (refused at the wait limit), or a hold reason:

| Verdict | Held by | Relieved by |
| --- | --- | --- |
| `behind_earlier` | An earlier session of its class holds; the line names it under `ahead` | The session ahead seating or leaving |
| `kv_budget` | Its KV does not fit HOT or TOTAL | Seats ending, idle seats giving way, more DRAM |
| `ttft` | Its forecast TTFT is over the limit for its class | Prefill backlog draining |
| `decode` | The decode step it adds would pass `decode_headroom` x ITL | Decode batch shrinking |
| `livecap` | The turns it would add are more than decode can run on time | Turns finishing |
| `prefill_rho` | Prefill use over the last 2 minutes is over the class's `rate_thresholds` | Less prefill work |
| `protect_cap` | Its `protect` tier is at its own seat cap | A seat of its tier freeing, the cap rising |
| `family_cap` | The pool is full and its family already runs its share of turns | The family's turns finishing |

Turns of a tier without a goal are also held while no decode worker has a free slot, or while their prompt would make a turn of a tier with a goal late (at most for their own tier's `max_wait_s`). That hold is not in this file. The stats line counts it as `decode_cap_holds`. If the session has a seat, `held_turns` counts its turn now, with the limit that holds it as the reason. With `DYN_LOG=info,session_scheduler=debug` the frontend log also says `decode cap holding` and `decode cap released`. Under load that is many lines a second.

```bash
grep '"session":"acme-run-1"' scheduler-logs/scheduler.hold.jsonl | tail -5
```

To find what holds most, count verdicts by tier:

```bash
jq -r '[.tier, .verdict] | @tsv' scheduler-logs/scheduler.hold.jsonl | sort | uniq -c | sort -rn | head
```

### Seat events

`scheduler.seat.jsonl` lines carry `event` and `why`:

| `event` | `why` values |
| --- | --- |
| `seat` | `admit`, `fit_at_limit`, `idle_return` (an idle-ended session came back), `parent` (a subagent on its family's seat), `child`, `family` (a subagent that went on with its family's seat after the last request of the parent) |
| `unseat` | `cycle` (a `cycle` tier's rotation), `rotate_out` (a `share` tier's), `family_parked` (a member of a family that was rotated), `idle_end` (idle for `idle_end_s`), `idle_headroom`, `idle_yield` and `idle_long` (an idle seat ended to free KV), `session_final` |
| `leave` | `expire`, `cancel`, `overdue` (away past its retry window), `no_request` (nothing of the family waits any more), `idle_end` |
| `family` | `orphan`, `adopt`, `promote` |
| `lease` | `expiry`: a family that left has been away for over 15 minutes and no longer counts in the rotation |

An unseat at a rotation also names the stopping-point rule in `stop_by` (`hint`, `gap`, `max_requests` or `idle`) and why the seat moved in `rotate`: `slice` (its turn was over), `slice_floor` (a waiter had waited half the limit), `gone` (its client seems to have gone), `share` or `yield`.

### Tier picture over time

`scheduler.seats.jsonl` has, per sweep, `prefill_rho` (prefill seconds let through over the pool's seconds in the last 2 minutes), `prefill_backlog_tokens`, and per tier `seated`, `riders`, `waiting`, `in_flight`, `floor`, `hot` and `total`. A `protect` tier also has `protect` with its `cap`, `scale`, `kv_seats` and `compute_seats`.

```bash
jq -c '{t, gold: .tiers.gold | {seated, waiting, protect}}' scheduler-logs/scheduler.seats.jsonl | tail -3
```

## Forecast audit log

Set `DYN_SESSION_SCHEDULER_FORECAST_LOG=1` together with the log directory to write `scheduler.forecast.jsonl`. It never changes a decision.

- `kind: pass`: every prefill pass and one decode pass in 16 per worker, with what the speed table (`tab`) and the fitted model the gate reads (`fit`) predicted, against the measured `step`.
- `kind: fpm`: per-request detail of a pass, when the worker sends it.
- `kind: turn`: per finished turn, the forecast TTFT and decode step at dispatch against the measured TTFT and mean ITL.

Use it to check the speed table against your engine, and as the input for a new one. A forecast that is consistently high holds sessions the pool could serve; one that is low lets in sessions that then miss.
