<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Session scheduler: design and debugging guide

What the code does, who consumes what, what it depends on, and how to debug it.

Other documents, not repeated here:

- The policy file and the modules: [README.md](README.md).
- How to run, deploy, tune and judge it: the example in
  [`examples/session-scheduler/`](../../../../examples/session-scheduler/README.md).
- The plugin interface: `docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-routing-api-reference.md`.

Paths below are under `src/` of this crate unless they start with `lib/`, `dev/` or `docs/`. Tests are in `plugin/tests/` unless a file is named.

Tier names and their number belong to the customer. Gold, silver and bronze are only the example.

## 1. System map

```mermaid
flowchart LR
  C[Client and gateway] -->|headers, agent hints| FE[Frontend]
  FE --> PR[Prefill router]
  PR -->|classify| PL[Session scheduler]
  PL -->|lane, due time or expiry| Q[Prefill queue]
  Q -->|may this turn go| PL
  Q --> PW[Prefill worker]
  PW --> DR[Decode routing]
  DR -->|pick a worker| PL
  DR --> DW[Decode worker]
  RT[Classifier runtime] -->|lifecycle events, tick| PL
  POOL[Worker pools] -->|KV, capacity| PL
  PW -->|forward passes| PL
  DW -->|forward passes| PL
  PL --> MET[Prometheus metrics]
  PL --> LOGS[Decision logs]
```

The plugin never talks to a worker. It lives in one router process, holds all its state in memory, and is not shared between frontend replicas. A restart forgets every seat.

| Part | Where |
| --- | --- |
| Plugin | `lib/router/plugins/session-scheduler` |
| Classifier interface and runtime | `lib/router/admission/src/classifier` |
| Router host: prefill router, feeds, metrics | `lib/router/host/src` |
| Policy file parsing, queue | `lib/router/kv-router/src/scheduling` |

### Words

| Word | Meaning |
| --- | --- |
| Turn | One request. |
| Family | A session and its sub-agents. One seat, one place in line. Every limit counts families. |
| Seat | A family's right to run turns. |
| Let in | The moment a family first gets a seat. |
| Lobby, the line | The families that wait for a seat. |
| Away | Refused at the wait limit. Its place is kept for the client's retry. |
| Absent | A family in line with no request in the queue. |
| Paused | A family that gave up its seat and may come back. It books no KV. |
| Stopping point | A gap in which a family can give up its seat. |
| HOT | KV of turns in flight, on the decode GPUs. |
| TOTAL | KV of every seated family, between turns. |
| Promised pair | A tier and class with an `on_time` goal. |
| Filler | The class without a goal, which gives way. |

## 2. The path of a turn

1. **Read** (`plugin.rs`, `classify.rs`, `inputs.rs`). Tenant and tier come from the request's metadata, which the gateway's `x-dynamo-meta-tenant` and `x-dynamo-meta-tier` headers set. The class is the router's. A session is known by its id and tenant together (`classify::session_key`), and so is a parent, because clients pick their ids. A session keeps the tier and class of its first request; a later request with others is counted (`pair_changes`). Session, parent, turn id and hints come from the session context: the turn id and hints are read from its captured headers. Hints are the client's word, and a session's booking and its tier's seats are sized by them, so they are cut to what a session can come to: context, output and next prompt within the model's context length, the pause within `idle_end_s` (`Hints::within`).
2. **Refuse at once, or take it in** (`scheduler/arrive.rs`, `scheduler/rotation_gate.rs`). A full turn table answers 429 `turn_table_full`. The door of a tier that takes turns may answer 429 `no_capacity` to a new family (section 4). Otherwise the turn joins its family. A turn of a waiting new family gets a due time: its first offer plus `max_wait_s`. The first turn of a sub-agent whose family holds a seat is refused at that limit too, but ordered by its class's first-token target: it is work under way, and goes ahead of the waiting families.
3. **Ask to go** (`scheduler/gate.rs`). The router asks for the head of each session's lane. A seated family's turn goes unless its KV or a decode slot is missing. A family without a seat goes when nobody is ahead of it and the seat checks pass (section 3).
4. **Leave** (`scheduler/progress.rs`). The family takes its seat when the router sends the turn, not when the gate says yes.
5. **Decode** (`decode.rs`, `worker_limits.rs`). The turn goes to a decode worker within that worker's limit. The pick is counted at once (`decode_ledger.rs`).
6. **Finish** (`scheduler/progress.rs`). First token, end, cancel or refusal. The turn is judged. A turn refused at its due time gets a plain 429 and its family keeps its place.

A sweep runs after each step and at least once a second. It ends idle seats, rotates seats, steps the limits, and writes metrics and logs. When something a held turn waits for may have changed, the router is told to ask again.

## 3. Who gets a seat

### Service order

`fairness.rs`. The class with the tighter first-token target goes first, whatever the tiers (`class_rank` in `config.rs`); a `tier_order` that says otherwise is warned of at load. Within a class, waiters are ordered like this:

1. A tier under its `floor_seats` first.
2. Then the better tier, as `tier_order` is written.
3. Then, within a tier, the tenant with fewer seats.
4. Then by time waited. A waiter whose context sits in GPU memory may pass one that arrived up to 2 s earlier, when the first three are equal.

The order is strict: a lower tier of a class gets its `floor_seats`, and what the better tier's line leaves. A `protect` tier at its own seat cap cannot use a seat, so its line holds no other tier up. A `protect` tier never waits behind a waiter of a lower tier that is not itself `protect`. A family that the gate let go but the router has not placed for 1 s holds nobody back. A tier behind the door is one line by time waited, new and returning families alike.

### Seat checks

`admission.rs`. Each check that fails is the hold reason in the logs and metrics.

| Reason | Holds when | Not applied to |
| --- | --- | --- |
| `behind_earlier` | A waiter ahead of it in the order still waits | |
| `kv_budget` | Its next turn does not fit HOT, or its context does not fit TOTAL | |
| `ttft` | Its forecast first token is over 1.2 x the target | A turn that misses its target even on an idle pool |
| `decode` | The decode step with it added is over `decode_headroom` x the tightest promised ITL | |
| `livecap` | The turns it would add, at its class's measured duty, are more than decode runs on time | `protect` tiers, a tier under its floor, filler that is limited by turn |
| `prefill_rho` | Prefill use of the last 120 s is over the class's `rate_thresholds` | `protect` tiers, a tier under its floor |
| `protect_cap` | A `protect` tier is at its own seat cap | A tier under its floor |
| `family_cap` | The pool is full and the family already runs its share of turns | A family with no turn in flight |
| `decode_cap` | No decode worker has a free slot, or the turn's prompt would make a turn right behind it miss the tightest first-token target of the tiers above it that have a goal | Turns of tiers with a goal |

`decode_cap` holds a turn, not a waiting session. It is not in the hold log, `holds_total` or `held_sessions`. The stats line counts it under `decode_cap_holds`, and at debug level the frontend log says `decode cap holding` and `decode cap released`.

The `prefill` part of it asks about the turn behind, not about the turn's own first token. The engine shares a pass between prompts, so one long prompt on a free worker costs a turn behind it one pass, and several together cost it a queue. `prefill_rho` limits the average over 120 s and new seats only. This limits what goes at once, for every turn of a tier without a goal, because most of a new family's prompt tokens come after its first turn. It counts only tiers with a goal that come before the turn's own in `tier_order`: while none of them has a turn waiting or running, it holds nothing. It never holds a turn longer than the turn's own tier's `max_wait_s`. The answer projects the prefill queues, so it is asked last: after the slots, and for a turn that needs a seat only when no other family of its own tenant is in front of it. A turn that is behind one is held as `behind_earlier`. The shortest prompt is asked first: when even that would make the turn behind it late, the one answer holds every turn until a queue changes.

`held_turns` counts the turns the gate holds now although their family has a seat, for any reason (`decode_cap` by what binds: `forecast`, `max_num_seqs` or `prefill`). Each turn keeps the gate's last answer, and the 10 s state refresh counts them. A session without a seat is not in it. A `family_cap` hold is in `held_sessions` too.

The same refresh shows two of the loads the rules above compare with a limit: `prefill_use_ratio` with `prefill_use_limit_ratio` (`prefill_rho`), and `decode_limit_turns` (`decode_cap`).

A turn whose family has a seat is held less. The HOT rule for seated turns never holds a turn of a tier with a goal, and one of a tier without a goal waits at most 120 s for it. A second turn of a family at the same time, such as a sub-agent's, also has to pass `family_cap`. That can hold it while HOT is short, with a goal or without, unless the tier is `protect`.

A waiter of a tier without a goal that fits in KV is seated just before its wait limit, whatever the order says (`fit_at_limit`).

### KV

- **TOTAL** is `total_headroom` x the larger of the prefill workers' HBM and their DRAM. With `capacity_tokens` set, that figure replaces the workers' DRAM. It is the larger, not the sum, because a block in HBM is taken to be in DRAM too.
- **HOT** is `hot_share` x the decode pool's HBM. A tier books up to its `gate_share`.
- `kv_reserve` is kept for a tier only while the tier is short.
- A paused family books nothing. Its KV stays as long as the cache keeps it.
- A booking drops when the client sends `x-dynamo-hint-compacted: true`, or when a prompt falls below half the booking.

### A protect tier's own cap

`fairness.rs`, `scheduler/limits.rs`. The cap is the smaller of the seats KV holds and the seats compute serves on time, times a scale between 0.25 and 2. The scale is stepped every 10 s. It falls when the tier's seated turns run late and the pool is busy. It rises again when they are on time.

### Giving way

`scheduler/limits.rs`, `steering.rs`. The filler class gives way to the classes with a goal by a level between 0 and 1, stepped once a second. The level is the larger of two needs: the KV the waiting turns of those classes lack, and how far their on-time share is burning its budget. Only one class gives way.

### Forecast

`forecast.rs`, `queue_model.rs`. Step times are fitted per worker to the forward passes, with the speed table as the starting point. The fit forgets with a time constant of 600 s. The first token of a turn is forecast by running vLLM's scheduler over a model of each prefill worker's queue. That model needs `budget_tokens`, `long_prefill_tokens` and `adaptive` to match the engine.

### Decode workers

`worker_limits.rs`. Each decode worker has a limit: the least of the batch that keeps the tightest ITL on it, the engine's `max_num_seqs`, and what its KV holds. Turns with a goal keep the fewest workers that hold them. The other workers are set aside for filler. The picker takes no settings.

## 4. Taking turns

### Rotation

`fairness.rs`, `scheduler/seats.rs`. Every 5 s the scheduler looks whether waiters need seats, and moves as many as it takes to serve each one within 90 % of `max_wait_s`. A seat moves only at a stopping point:

| Rule | `stop_by` |
| --- | --- |
| The client's `x-dynamo-hint-stopping-point: true` | `hint` |
| A hinted pause of at least 30 s, for a client that never sent the header | `gap` |
| `max_requests` requests with no other stopping point | `max_requests` |
| The family idle for 120 s | `idle` |

Which seat goes first:

| `rotate` | Rule |
| --- | --- |
| `gone` | The client seems to have gone: idle for twice its hinted pause and at least 120 s, or 600 s with no hint |
| `slice` | A `cycle` family that reached `cycle_stops` and `min_seat_s` |
| `slice_floor` | A `cycle` family at any stopping point, once the oldest waiter has waited half the limit. `cycle_stops` and `min_seat_s` do not apply then |
| `share`, `yield` | A `share` family, for its own tier or for a higher one |

A `protect` tier's seats never rotate.

### Idle seats

`scheduler/seats.rs`. Idle seats also end to free KV, lowest tier first:

- `idle_headroom`: booked TOTAL is over 85 % of the budget. Seats end down to 80 %.
- `idle_yield`: a waiter is held on TOTAL.
- `idle_long`: the same, for a seat on a hinted pause of at least 300 s, after 60 s.

A seat counts as idle after 60 s or twice its hinted pause, whichever is longer. A seat of a higher tier than the waiter's ends only after 3600 s. `idle_end` is different: the family was silent for the whole `idle_end_s`.

### The door

`rotation.rs`, `turnover.rs`, `wait_error.rs`, `scheduler/rotation_gate.rs`. On by default for `cycle` tiers. It judges a new family only. A sub-agent of a known family, or a parent whose sub-agent came first, is never judged.

The forecast wait is `(N + 1 - S) / R`:

- S is the tier's seats.
- N is the families seated, waiting, or idle for under 900 s. Idle ones count by their chance of coming back.
- R is the seats its waiters get per second while the tier has a queue.

The forecast is multiplied by a correction, read from the last 128 families: the factor that would have covered `let_in_on_time` of their real waits. It is never under 1, and is 1 until 20 families are judged.

**The 90 % rule.** A new family is let in while the corrected forecast is at most `admit_below` (0.9) x `max_wait_s`. The refusal log calls this rule `forecast`.

**The half-limit rule.** While a family that lost its seat has waited half of `max_wait_s`, no new family of the tier is let in. The refusal log calls this rule `returning_wait`. The half is fixed in the code. `rotation_admission_closed` shows only the 90 % rule; `returning_family_longest_wait_seconds` shows this one, refreshed every 10 s.

The door arms after 300 s of queueing, or half the limit when that is shorter. A free seat with nobody in line is always given.

The shipped policies give gold and silver a limit of 180 s. Gold does not take turns, so for gold it is how long a new family is held before a 429. The place of a refused family is kept for twice the limit, and so is the clock of its first offer (`known_session` in `scheduler/arrive.rs`). A retry after that counts as a new turn, and the wait before it no longer counts against the on-time share. So a shorter limit can also raise the share.

### When a member ends

A family keeps one seat until its last member is done. A member is done when it sends `x-dynamo-session-final`.

- **The member that holds the seat ends while others are in play.** One of them takes the seat over (`promote`), also one that only waits. That can happen several times in a row.
- **Nobody else is in play.** The seat ends at once. The scheduler cannot know that a sub-agent is still to come: parents often start one with their last request.
- **A sub-agent comes within `min_idle_s` (60 s) of that.** The family goes on with its seat (seat event `family`). The sub-agent does not join the line. It needs KV room, as a member of a seated family does. The time and the stopping points the seat had run count on, so a family cannot escape its turn this way.
- **A sub-agent comes later, or the ended session itself comes back.** It joins the line.

60 s is how long an idle seat is safe when others need its KV. A sub-agent that takes the seat over and goes quiet loses it by the same idle rules. The seat may have gone to a waiter in between, so for a while the tier can hold one seat more than its line would give.

### The rejoin rule

What happens when a family comes back after losing its seat:

| How it lost the seat | On its return |
| --- | --- |
| The scheduler took it: a rotation, a wrong guess that the client had gone, or an idle seat ended for KV | It always joins the line, or for `keep_place_s` when that is set |
| It left by itself: `x-dynamo-session-final`, or silent for `idle_end_s` | It joins the line for 900 s. After that it is judged as a new family |

It joins behind every family already waiting and ahead of those that come later. A family back from a rotation has no due time, so it is not refused for waiting. A late member, a subagent sent after its parent finished, is the exception: it has the wait limit whatever its family's head does.

### A family that gives up

A family refused at its wait limit is away. Its place and its first offer are kept for the retry. While none of its requests is in the queue it is also absent:

- The order check passes over it, so it holds nobody up.
- No idle seat ends for it.
- Its place ends two wait limits after the refused attempt arrived, so one after its 429 (`leave`, `overdue`).

A retry with another `x-dynamo-turn-id` is the next turn, with a clock of its own.

## 5. Consumers

Who reads what the plugin writes. Check these before you rename or remove anything.

| Output | Consumer |
| --- | --- |
| Metrics `dynamo_component_router_plugin_session_scheduler_*` | `dev/observability/grafana_dashboards/session-scheduler.json`, `dev/observability/session-scheduler-alert-rules.yml`, `examples/session-scheduler/observability/session-scheduler-dashboard.json` |
| Metric names and labels | `docs/fern/pages/reference/observability/metrics-catalog.mdx` lists every one |
| Decision logs | The sim scorer, and the scripts that build result pages. They live outside this repo |
| Lane key, due time, expiry | The prefill queue |
| Decode picks | Decode routing, when `worker_selection.decode` names the plugin |
| 429 messages `no_capacity`, `turn_table_full` | Clients and gateways |

What clients must send is in [`examples/session-scheduler/docs/client-contract.md`](../../../../examples/session-scheduler/docs/client-contract.md).

## 6. Dependencies

What the plugin needs from the rest of Dynamo, and what happens without it.

| Need | Where | Without it |
| --- | --- | --- |
| Classifier, dispatch gate, lifecycle events | `RequestClassifier`, `DispatchGate`, `ClassifyEvent` in `lib/router/admission/src/classifier/mod.rs` | No plugin |
| Every request is classified | `lib/router/host/src/prefill_router/mod.rs` | While no prefill pool is active, requests get a 503. A prefill hop in another router mode serves requests unclassified, with a warning: run it with `--router-mode kv` |
| Events timed by the router | `ClassifyEvent`, `AbortReason` | No TTFT or ITL, no outcomes. A cancel and a refusal could not be told apart |
| Worker pools | `RequestClassifierContext::pool`, `PoolWorker` in `lib/router/admission/src/classifier/pool.rs`, filled by `lib/router/host/src/worker_pool.rs` | The KV and decode checks are blind |
| Decode worker of a turn | The picker's own picks, and `ClassifyEvent::DecodeSent` | Decode turns are not counted, so no limit per worker holds |
| Forward passes | `RequestClassifierContext::forward_passes`, fed by `lib/router/host/src/forward_pass_feed.rs`. Workers need `DYN_FORWARDPASS_METRIC_PORT` and `DYN_FPM_PUBLISH_MODE=full` | The forecast stays on the speed table. With the default publish mode it misses passes while the load is steady |
| Per-request detail of passes | `ForwardPass::request_detail`. Prefill workers need `DYN_FPM_REQUEST_DETAIL=1` | The model of the engine's queue drifts from the engine |
| Trusted tenant and tier | `RequestInputs::METADATA`, `RequestProgress::metadata`. The gateway sets the headers and strips the client's | Every request lands in the default tier, or a client names its own |
| Session, parent, turn id and hints | `lib/frontend/protocols/src/agents.rs`, `lib/router/protocol/src/session.rs` | Sessions become one-request sessions |
| Class targets | `RequestClassifierParameters::policy_classes` | The policy is refused at start |
| Engine slot limit | `max_num_seqs` from the worker's runtime config | Decode limits come from ITL and KV only |
| Plugin metrics | `RequestClassifierContext::metrics`, exported by `lib/router/host/src/plugin_metrics.rs` | Reports go to the log only |
| Clock and ticks | `RequestClassifier::tick`, `next_wakeup`, `tick_interval` | Timed work runs only when an event arrives |
| Held requests move when the prefill target changes | `lib/router/host/src/prefill_router/` | A held request stays in the old queue and fails when its workers are gone |
| Shared cache lookups | `--shared-cache-type vllm_mooncake` and `DYN_MOONCAKE_KV_EVENTS_ENDPOINT` on the frontend | Prompts in the pool are priced as cold |

Typed by hand, because no interface carries them yet: `capacity_tokens`, `load_tokens_per_s`, `budget_tokens`, `long_prefill_tokens`, `adaptive`.

## 7. Observability

### Metrics

All names and labels are in the metrics catalog. They are registered in `telemetry.rs`, `metrics.rs` and `rotation.rs`. State gauges refresh every 10 s. The report line comes every 60 s.

Read attainment in one of four views, never as a bare "on time":

| View | Counts | Clock |
| --- | --- | --- |
| `offered_turns` | Every turn sent, refused ones as late | From its first offer |
| `admitted_turns` | Turns of families that were let in | From its first offer, or from when the family was let in if later |
| `offered_families` | Families whose offered turns meet the goal | As offered turns |
| `admitted_families` | Families let in whose turns meet the goal | As admitted turns |

### Decision logs

Set `DYN_SESSION_SCHEDULER_LOG_DIR` before the frontend starts. Fields are defined in `decision_log.rs`. `t` is seconds on the scheduler's clock.

| File | One line per | Main fields |
| --- | --- | --- |
| `scheduler.hold.jsonl` | Changed verdict of a waiter | `verdict`, `prev`, `detail`, `kv`, `ahead`, `yield_scale`, `hot_terms` |
| `scheduler.seat.jsonl` | Seat event | `event`, `why`, `stop_by`, `rotate`, `waited_s`, `router_s`, `let_in_t`, `seats` |
| `scheduler.seats.jsonl` | Sweep | per tier `seated`, `waiting`, `in_flight`, `hot`, `total`, `protect`; `parked`, `refused`, `rotation`, `batch_yield` |
| `scheduler.refuse.jsonl` | Family refused at the door | `kind`, `rules`, `n`, `seats`, `rate_per_s`, `projected_wait_s`, `limit_s`, `returning_waited_s` |
| `scheduler.decode.jsonl` | Decode rank limit learned or passed | `event`, `worker`, `limit`, `in_flight` |
| `scheduler.price.jsonl` | Dispatched turn | `isl`, `cached`, `best_cached`, `priced_s`, `rho_class` |
| `scheduler.stats.jsonl` | Report, and one last line | fire counts per check |
| `scheduler.forecast.jsonl` | Forward pass, and finished turn | `kind`, `tab`, `fit`, `step`. Needs `DYN_SESSION_SCHEDULER_FORECAST_LOG=1` too |

`why` in the seat log:

| `event` | `why` |
| --- | --- |
| `seat` | `admit`, `fit_at_limit`, `idle_return`, `parent`, `child`, `family` |
| `unseat` | `cycle`, `rotate_out`, `family_parked`, `idle_end`, `idle_headroom`, `idle_yield`, `idle_long`, `session_final` |
| `leave` | `expire`, `cancel`, `overdue`, `no_request`, `idle_end` |
| `family` | `orphan`, `adopt`, `promote` |
| `lease` | `expiry` |

### Log lines worth knowing

| Text | Meaning |
| --- | --- |
| `session scheduler enabled with these settings` | Every resolved setting, once at start. Compare two builds with this line |
| `session_scheduler::stats` (target) | How often each check fired. A check under `zero` never did anything |
| `the turn table is at ...` | Over 80 % of 200,000 tracked turns |
| `seats must book HBM + DRAM, but ...` | No shared pool in the policy and no host tier from the workers |
| `KV drift: measured KV and the TOTAL booking differ past the threshold` | Over 20 % apart. Expected with vLLM, which does not report cached KV. With a shared pool the check does not run |

## 8. Debugging

Start with the hold reasons, then follow one session.

```bash
jq -r '[.tier, .verdict] | @tsv' scheduler.hold.jsonl | sort | uniq -c | sort -rn
grep '"session":"<id>"' scheduler.hold.jsonl scheduler.seat.jsonl scheduler.refuse.jsonl
jq -c '{t, r: .rotation.silver}' scheduler.seats.jsonl | tail -3
```

| Symptom | Look at | Likely cause |
| --- | --- | --- |
| Everyone waits `behind_earlier` | `ahead` on those lines: who is ahead, its state, its own verdict | The head is held on its own size. If `ahead.away` is true, check the absent rule |
| Idle pool, `ttft` or `decode` holds | `tab` and `fit` against `step` in the forecast log | Speed table or `engine_and_cache` does not match the engine |
| New families refused although seats are free | `rules` and `returning_waited_s` in the refusal log | `returning_wait`: someone let in before is waiting. A free seat is given only when nobody is in line |
| New families refused, forecast looks too long | `rotation.<tier>.correction`, `rate_per_s` | Bursty turnover raised the correction, or R is low because nobody reaches a stopping point |
| Waits pass the limit | Seat log: whose seats were taken, `rotate`, and which tier got them | A higher tier near its limit, or seats still filling after a start |
| A returning user was refused | Its last `unseat` and `leave`; `kind` in the refusal log | `lapsed`: it left by itself over 900 s ago, or `keep_place_s` ran out |
| A retry waited from scratch | The refused attempt and the retry | A different turn id, a retry more than one wait limit after the 429, or a refusal at the door, which keeps no place |
| Bronze gets nothing | `batch_yield.kv` and `batch_yield.guard` in the seats log | Expected while a tier with a goal is short. With under 30 judged turns, `guard` counts only the lateness those turns prove, so a cluster that just started or has little to do does not hold bronze |
| Late turns in bursts | `family_cap` holds by family | One parent started many sub-agents on a full pool |
| Sub-agents hold seats of their own | `family` in the seat log; `family_mismatches` in the stats | The first request had no parent header, or another tier or class |
| Gauges move but no turn is counted | Lifecycle events | A turn is counted when it finishes or is first refused |

## 9. Invariants and their tests

Run them with `cargo test -p dynamo-session-scheduler`.

| Invariant | Test |
| --- | --- |
| A refused family holds nobody up while away | `a_refused_family_holds_nobody_up_while_it_is_away`, `no_idle_seat_ends_for_a_refused_family_that_is_away` |
| A refused turn and its retry are one turn | `a_refused_session_keeps_its_place_and_first_offer_for_its_retry`, `a_refused_turn_and_its_served_retry_are_one_turn_for_steering` |
| A place ends when the retry never comes | `an_away_session_whose_retry_is_overdue_ends` |
| Another turn id is another turn | `a_request_naming_another_turn_is_not_the_refused_turns_retry` |
| Who the scheduler unseats may come back | `a_family_whose_seat_was_taken_is_never_refused_while_it_keeps_its_place`, `a_family_whose_idle_seat_ended_for_kv_keeps_its_place` |
| Families let in come before new ones | `a_waiting_returning_family_holds_other_unseats_and_the_door` |
| A free seat with nobody in line is given | `a_free_seat_with_nobody_in_line_is_never_refused` |
| A gated tier is one line | `a_gated_tier_is_one_line_by_time_waited` |
| A parent is not judged when its sub-agent is in | `a_parent_joins_its_seated_sub_agent_whatever_the_door_says` |
| A client that has gone gives its seat first | `the_seat_of_a_user_who_has_gone_is_given_away_first` |
| A family holds one seat | `an_arriving_parent_adopts_its_orphan_family_with_one_seat` |
| A family's seat outlives its parent | `a_sub_agent_right_after_its_parents_last_request_goes_on_with_the_seat`, `a_member_without_a_seat_goes_on_with_its_parents`, `a_seat_goes_on_through_members_that_end_one_after_another` |
| A family that is done, or goes quiet, loses its seat | `a_family_that_is_done_does_not_get_its_seat_back_later`, `a_sub_agent_that_goes_quiet_loses_the_seat_it_took_over` |
| A seated turn with a goal is not held on HOT, unless its family runs another one (`family_cap`) | `a_promised_tiers_seated_turn_is_never_held_on_hot` |
| A client's hints cost other sessions no more than one long context | `the_largest_hint_takes_no_other_session_its_seat_or_its_place`, `the_largest_hint_counts_as_one_context_in_the_tier_cap` |
| A session id reaches only its own tenant's session | `an_id_names_a_session_of_its_own_tenant_only`, `a_parent_id_names_a_session_of_its_own_tenant_only` |
| Each decode turn is placed by the scheduler that sent it | `the_picker_follows_a_request_to_the_scheduler_that_sent_it` |
| A refusal is told from a cancel by its reason | `refusal_follows_the_abort_reason_not_the_due_time` |
| The tier is read from the gateway's metadata, never from agent headers | `the_registered_scheduler_reads_the_tier_from_metadata_not_agent_headers` |
| The full turn table drops only lost turns | `the_turn_table_at_its_cap_evicts_only_lost_turns_and_refuses_new_ones` |
| No module reads the system clock | `tests/no_system_clock.rs` |
| The shipped policy files load | `tests/policy_file.rs` |
| The short policy gives the full settings | `the_short_policy_resolves_to_the_full_settings` in `policy.rs` |

## 10. Known limits

The behavior in items 1 and 3 to 5 was seen in offline replay of earlier builds that are not public. Item 1 was seen again on this version (`gold-near-limit` in the example's `expected.json`). Items 1, 4 and 5 have not been repeated on GPUs. Earlier versions ran case B there, and showed items 2 and 3. This version's scheduler ran it too, and showed item 3; for item 2 that run was not checked. The figures are in "Live runs on GPUs" in the example's `docs/how-it-works.md`.

1. **A top tier near its own limit crowds out the tier below.** The seats taken from the lower tier do not come back to it: filler skips the live cap and can take them. The lower tier's waits then pass its limit. `rotation_bound_broken` shows it, and only more capacity fixes it. With a short wait limit the top tier's own new families are refused too: at 180 s, 123 and 149 `gold` families got a 429 in the first 20 minutes of two replays (seeds 53 and 59), and got in after a retry. By the end of the two hours, 1 and 17 new `gold` families had no seat: all of them had first tried in the last minute.
2. **In a rush of new users some are seated after a wait limit of a few minutes.** Offline replay of a development build that is not public, 1,200 users in 10 minutes, 180 s, eight seeds: 31 to 364 `cycle` families a run seated later than 1.1 times the limit (908 in all), the longest wait 233 to 353 s, most of them in the first 20 minutes. None at 600 s on four seeds.
   - Likely cause, not proven: the forecast's rate R still holds the growth of the last 2 minutes while the seats fill for the first time, so the door lets in more families than prefill can seat in time. On seeds 53 and 59 a second group (205 families) had given a seat up and came back late.
   - Part of it came with the rule that a sub-agent keeps its family's seat: the same eight seeds had 385 late without it. How it adds to them is not known.
   - Tried and dropped: a brake on giving up seats while `prefill_rho` holds the line. Late families fell from 720 to 384 on the four seeds it was built on, and rose from 188 to 221 on four new ones.
3. **Late first tokens come in bursts.** Most turns held then are sub-agent turns held by `family_cap`. Seen in replay, and in live runs of case B. In the live bursts most late `silver` turns were short sub-agent turns that `family_cap` had held for about as long as the first-token target. Long prompts are not the cause.
4. **The door is a lottery among those refused.** A retry is judged against the line as it is then, so most families let in pass one that was refused earlier.
5. **Users who never leave keep others out.** With long stays, some families are never seated.
6. **Turns of seated families skip the first-token and decode checks.** Only new seats are judged.
7. **With every decode worker lost, the plugin counts the prefill workers as decode.** `RouterPool` falls back to the classifier's own workers.
8. **A refusal at the wait limit marks the session away even when another of its turns waits.** An aborted final turn does not end its session.
9. **A parent whose sub-agents are only paused counts as busy**, so its idle seat is not ended (`busy_parents`).
10. **The compaction hint is one header.** `x-claude-code-context-compacted` is not read.
11. **The defaults were measured on one model and one GPU type.** They do not adapt. Only the step times are fitted.
12. **One router replica.** Seats and the line are not shared.
13. **The drift check covers only KV the engines report.** With a shared pool it does not run and its gauges are not exported: the booking counts context in the pool, the engines report their own KV, and the plugin does not know how a booking splits between them. With vLLM and no shared pool it still compares unlike figures, since vLLM leaves out cached KV, and no key turns it off.
14. **A rollout starts empty.** The frontend builds a scheduler for each set of decode workers. When a rollout replaces the workers under a new worker set, the new scheduler knows no seats, no line and no step times. While both sets serve, each scheduler books the whole TOTAL budget, `capacity_tokens` included. The decode picker follows each request to the scheduler that sent it (`PoolSlot` in `decode.rs`).
15. **A best-effort turn with an expiry goes last in its class.** Under `edf` with no first-token target, the router orders such a turn behind those with a due time.
16. **A turn can be refused at its wait limit just after the gate let it go.** The limit is set once, when the turn arrives, and the gate cannot lift it. A turn that got its go within the last moments, and then waits for prefill room, is refused. Its place is kept, but the retry can wait for the whole limit again. In simulation it was seen only on a best-effort tier with a 300 s limit.

17. **Which look gives up a seat can depend on the order in which the router asks about held turns.** What a tier's line needs is kept from the last answer that is not "behind another" (`note_seat_need` in `scheduler/gate.rs`). Two waiters of a tier can both get such an answer in one instant, for example a turn that was let go and waits for prefill room, and the first one behind it. The last one asked then decides, and a rotation can move by a look of 5 s. The router asks in the order of a hash that is random in each process, so two live runs of one build can differ slightly for this reason alone. Offline replay uses a fixed hash: one replay is one draw.
18. **The index of a Mooncake pool outlives its workers by 30 minutes** (`KEEP_UNUSED` in `vllm_mooncake_cache.rs`), also where the workers lend the pool its memory and the blocks are lost with them. The time is not a setting yet. The index is found by the pool's endpoint, not by the model.
19. **A tier without a goal can hold more seats than its turns can use.** Seats are limited by KV, turns by the decode slots that the tiers above leave. Such a family can hold a seat and get no turn for minutes. It is also asked to give its seat to a waiting family of a tier above, when what holds that family is decode and not seats. A new family's turn has a due time and that of a seated best-effort family has none, so the new one is offered a free decode slot first. Seen on GPUs in case B.
20. **Prompts sent to a prefill worker are not overtaken.** Turns of a tier without a goal are checked against the prefill use of their class, not against the turns of a better tier that come next. Seen on GPUs in case A.

## 11. Core changes made for the plugin

What Dynamo gained so that the plugin can see and do what it needs, with the subject of the commit that added it.

| The plugin can now | Commit |
| --- | --- |
| See when and why a request's state changed, when prefill ended, and which decode worker runs it | feat(router): tell a request classifier when, where and why, and call it on time |
| Work on time, not only on requests | feat(router): tell a request classifier when, where and why, and call it on time |
| See both worker pools | feat(router): show a request classifier both worker pools and the engines' passes |
| Know the longest context a worker accepts | feat(router): show a request classifier both worker pools and the engines' passes |
| See each engine pass | feat(router): show a request classifier both worker pools and the engines' passes |
| Know that passes are missing | feat(router): show a request classifier both worker pools and the engines' passes |
| See what a pass did for each request (vLLM) | feat(router): show a request classifier both worker pools and the engines' passes |
| Export its own metrics | feat(router): show a request classifier both worker pools and the engines' passes |
| Read the turn id and the client's hints | feat(router): tell a request classifier who sent a request and what it was promised |
| Read the tenant and tier | feat(router): tell a request classifier who sent a request and what it was promised |
| Read the classes' targets, ITL included | feat(router): tell a request classifier who sent a request and what it was promised |
| Limit a wait and leave the order alone | feat(router): tell a request classifier who sent a request and what it was promised |
| Order a request by its due time and still limit its wait | feat(router): tell a request classifier who sent a request and what it was promised |
| Keep a held request when the prefill workers change | fix(router): keep a classifier's held requests right when workers or clients leave |
| See every request, or have it refused | fix(router): keep a classifier's held requests right when workers or clients leave |
| See a held request end when its client leaves | fix(router): keep a classifier's held requests right when workers or clients leave |
| Refuse at a wait limit without an error in the log | fix(router): keep a classifier's held requests right when workers or clients leave |
| See prompts held in a Mooncake pool | feat(router): credit blocks in a vLLM Mooncake pool |
| Use the credit for a large Mooncake pool | feat(router): credit blocks in a vLLM Mooncake pool |

Dynamo already had the classifier, the dispatch gate, lanes, due times, the events `Sent`, `Responding`, `Completed` and `Aborted`, `WorkerInputs::CACHE` and `WorkerInputs::LOAD`, captured agent headers, and worker-selection policies.

Offline replay runs a request classifier too, since `feat(replay): run a request classifier in offline replay`.
