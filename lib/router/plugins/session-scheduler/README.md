# dynamo-session-scheduler

A router request classifier, dispatch gate and decode picker that seats agent sessions by tenant tier
and keeps each promised (tier, class) pair on target.

It needs a KV pool that all prefill workers share, such as Mooncake. Without one, use another
scheduler.

It is built only on the router's plugin interfaces (`dynamo_kv_router::plugins`; the dispatch gate is
under `experimental`), so it is also an example of how to write a scheduler of your own for Dynamo.
[Core inputs](#core-inputs) lists what it reads and through which interface.

- Policy: `policies/` holds router policy files, and `policy.rs` their format (see
  [Policy file](#policy-file)).
- Registration: `dynamo_session_scheduler::register(&mut RouterPluginRegistry)` registers the
  classifier and the decode picker under `session-scheduler`. Link it from a plugin catalog.
- The path of a turn, step by step with the file for each, is at the top of `src/lib.rs`.

## Components

| Module | What it does |
| --- | --- |
| `policy`, `config` | the policy file and its defaults; the resolved settings and their checks |
| `plugin` | the router's interfaces: classify, dispatch gate, events, ticks |
| `classify`, `inputs` | tenant, tier and class, due time, the clock of a retry; what the router delivers |
| `scheduler` | the state, one file per job: `arrive`, `gate`, `progress`, `seats`, `rotation_gate`, `limits`, `passes`, `report` |
| `session` | the session table: families, seats, KV booking, the lobby |
| `admission` | seat checks: KV (seated context in TOTAL, turns in flight in HOT, reserves, floors) and compute (first token, decode, live cap, prefill use) |
| `fairness` | service order, rotation, and a `protect` tier's own seat cap |
| `rotation`, `turnover`, `wait_error` | rotation admission: a new family is refused at once (429 `no_capacity`) while its forecast wait is over the tier's limit; how fast seats turn over; how wrong the recent forecasts were |
| `forecast`, `queue_model` | step times fitted from forward passes; the prefill engines' queues |
| `steering` | on-time windows of the promised pairs, and how far the class without a goal gives way |
| `decode`, `decode_ledger`, `decode_limit`, `worker_limits` | the decode picker, the turns on each decode worker by tier and class, the engines' slot limits, and the limit per decode worker |
| `metrics`, `telemetry`, `stats`, `decision_log` | reports, live metrics, fire counters, optional logs |

## Policy file

An operator writes four things. Everything else has a default in code.

1. **The order of the tiers** (`tier_order`), every tier once, best first. A waiting family of an
   earlier tier is served first, and when room runs short the last tier gives way first. Tier names
   and their number are yours, and the order of the lines under `tiers` does not matter. A tier that
   is missing, repeated or unknown is refused at load. The order holds within a policy class: the
   class with the tighter `slo_ttft_ms` is served first, so a better tier in a slower class than a
   worse tier's waits behind it. That is warned of at load.
2. **Promises.** The latency targets of each class (`slo_ttft_ms`, `slo_itl_ms` of the file's
   `policy_classes`), and per tier: its `on_time` goal, `when_full` (`protect`, `cycle`
   or `share`), one wait limit `max_wait_s`, and for a `cycle` tier `cycle_stops` and `min_seat_s`,
   what a family runs before it gives its seat to a waiting one (not a minimum: once a family has
   waited half of `max_wait_s`, one stopping point is enough), and `keep_place_s`, how long it
   keeps its place after that. By default it always does: its next turn joins the line however full
   the tier is. It stands behind every family already waiting, and ahead of those that come later,
   so it cannot wait for ever. **With a number, the scheduler may refuse people it already let in:**
   a family that comes back later than that is judged like a new one. An idle seat ended early to free KV
   counts as taken too. A family that ends its own session, or sits idle for the whole `idle_end_s`,
   left by itself and is judged like a new one. The unit of every limit is the family: a session and
   its sub-agents.
3. **Engine and cache facts** (`engine_and_cache`). The scheduler is not given these today, so they
   are set by hand and must match the deployment.
4. **The speed table** (`speed_table`), a file of its own with the engine's measured step times.

The shipped files give silver, which takes turns, a `max_wait_s` of 180 s. Gold does not take
turns. Its 180 s is how long a new gold family is held before a 429.

`advanced:` replaces a default. The keys, with their defaults:

| Key | Default | What it does |
| --- | --- | --- |
| `default_class` | `standard` | class of a request that names none |
| `default_tier` | the last of `tier_order` | tier of a request that names none |
| `hot_share` | 0.9 | share of decode GPU KV that turns in flight may book |
| `total_headroom` | 0.95 | share of the seated-context budget that seats may book |
| `decode_headroom` | 0.9 | share of the promised ITL a decode step may take |
| `admit_below` | 0.9 | a new family is refused early when its forecast wait is over this share of `max_wait_s` |
| `let_in_on_time` | 0.9 | the forecast wait of a new family is raised, by the recent forecasts against the real waits, until it covers this share of them. With fewer than 20 families to judge, the forecast is not raised |
| `idle_end_s` | 86400 | session state is dropped after this long without a request |
| `max_requests` | 64 | requests after which a family that never pauses may be moved |
| `rate_thresholds` | 0.95 for a class with an `on_time` goal, else 0.85 | prefill busy share over which a new session of the class waits |
| `tiers.<tier>.kv_reserve`, `floor_seats` | `protect` 0.3 and 2, `cycle` 0 and 1, `share` 0 and 0 | KV share and seats kept for the tier |
| `tiers.<tier>.gate_share` | 0.25 for a tier without an `on_time` goal beside one with a goal, else 1 | share of the HOT budget the tier may book |
| `batch_yield` | the class of the tiers without a goal gives way to the classes with one | which class gives way. Required when the tiers without a goal use more than one class |
| `rotation_admission_tiers` | the `cycle` tiers | tiers that refuse new families early; a `share` tier may be listed |

One margin has no key. **While a family that lost its seat has waited half of `max_wait_s` to get
one back, no new family of that tier is let in** (429 `no_capacity`, rule `returning_wait` in
`scheduler.refuse.jsonl`); a new family still gets in when a seat is free and nobody is in line. It
holds however good the forecast looks. Why: people already let in were promised a turn within the
limit. In simulation, on an earlier build that is not public, the rule left fewer families never let in, and
output was the same within 1 %.
The half is a fixed value in `src/scheduler/rotation_gate.rs`.

These are defaults measured on one model and one GPU type, the ones the shipped files are for.
Learning them per deployment is future work. The router logs every resolved setting once at start.

Known limits:

- Only one class gives way. When `batch_yield` is written and the tiers without a goal use two
  classes, the other class does not give way, and the load warns about it.
- A tier is expected to send one class, the one its line names. Classes with equal latency targets
  are ranked by name.
- The scheduler does not know the shared pool's size and load speed, or the prefill engine's step
  budget, long prompt limit and adaptive flag. They should come from the workers and Mooncake.
- `queue_policy`, `quantum` and `worker_selection` belong to the router, not to this plugin, so the
  file has to carry them.
- `rate_thresholds` and the other defaults do not adapt to another model or GPU.
- A `protect` tier near its limit can crowd out the tier below it. Seats taken from that tier can
  then go to best-effort families, which skip the live cap, and the lower tier's waits pass its
  limit.
- `max_wait_s` holds while the tier has enough capacity. When a protected tier nearly fills the pool
  it becomes a target, and `rotation_bound_broken` is the signal to add capacity. Waits can also pass
  it while seats first fill after a start: in simulation of an earlier build, at 180 s for silver, the longest
  wait was 1.2 to 1.5 times the limit. See [DESIGN.md](DESIGN.md).
- Best-effort seats are limited by KV, and best-effort turns by decode. When a promised tier is
  oversold, such a family can hold a seat and get no turn for minutes.
- A turn that was sent to a prefill worker is not overtaken. Long prompts of a tier without a goal
  can so delay the tiers above.
- When the pool is full, a family with many sub-agents runs only its share of turns at once. The
  turns held for this (`family_cap`) come in bursts and can be late.
- A new family that is refused early keeps no place. Its retry is judged against the line as it is
  then, so a family that arrives later can be let in first.

### A family that gives up

A family refused at its wait limit keeps its place for its client's retry, for two wait limits after
the refused attempt. Until the retry comes the family has no request to serve, so it holds nobody
up: the families behind it go first, and no idle seat ends for it. If no retry comes, its place ends
(`leave`, `overdue` in the seat log).

## Time

All time comes from `clock.rs`: the classifier context's clock
(`RequestClassifierContext::now`), which is tokio's in the router. A test or a simulator can
drive that clock instead. Due times, holds, idle end, rotation, steering windows, the sweep and
the logs' `t` follow it, so the same input at the same times repeats the decisions. Dynamo's
offline replay does this: it runs the plugin on simulated engines, with the replay's own clock.
The example's simulation suite is built on it. Lifecycle events are
timed by their `at` (the router's time of the transition, on the same clock), not by when they
arrive, so delivery lag under load does not count against a turn's TTFT or ITL.
`tests/no_system_clock.rs` fails if another module reads the system clock. The plugin starts
no timer of its own: the host calls `RequestClassifier::tick`, which runs
`SessionScheduler::tick`, at the plugin's `next_wakeup` and every `tick_interval` (one second).
The router does this from its tick task. `next_wakeup` is `None` once every session has ended, so
a host that drives the clock can tell that nothing is left to do.

## Core inputs

Every input comes from a Dynamo core API; none is a temporary stand-in. Each sits behind one
trait or struct in `inputs.rs` (or `metrics::MetricsSink`), so a core API change touches one
spot. Lifecycle events are read in `plugin.rs` (`on_event`).

| Input | Core API | How the plugin reads it |
| --- | --- | --- |
| Trusted tenant and tier | request metadata (`RequestInputs::METADATA`) | `MetadataIdentity`: `tenant` and `tier`, from the `x-dynamo-meta-tenant` and `x-dynamo-meta-tier` headers. The gateway sets both and strips any a client sent |
| Next think time, next-turn tokens | the session's agent headers | `HeaderHints`: `x-dynamo-hint-next-request-ms` and `x-dynamo-hint-next-new-tokens`; osl from `nvext.agent_hints.osl` |
| The conversation was shortened | the session's agent headers: `x-dynamo-hint-compacted: true` on the first request after it | `HeaderHints`: the session books that request's size. Without the hint it does so when the prompt falls below half the booking |
| HOT pool HBM (decode), TOTAL pool HBM and DRAM (prefill in disagg) | `RequestClassifierContext::pool` | `RouterPool` |
| Decode batch, forward passes, prefills and KV loads per request | `RequestClassifierContext::forward_passes` | `RouterPool` and `plugin.rs`: read as they arrive, and before each classify, event and tick |
| HBM residency of a waiting session | router KV overlap | per-worker device, host and disk overlap blocks (`WorkerInputs::CACHE`) |
| Dispatch, prefill done, first output, finish, abort | lifecycle events | `Sent`, `DecodeSent`, `PrefillDone`, `Responding`, `Completed`, `Aborted`; a cancelled finish ends the turn as an abort |
| Metrics export | `RequestClassifierContext::metrics` | `telemetry::Telemetry` (counters, histograms, state gauges) and `metrics::ExportSink` (run-to-date gauges) register on the router's registry for plugins |
| Turns on each decode worker, by tier and class | the decode picker's own picks, and the lifecycle events | `DecodeLedger`: a pick counts at once, and the end of a turn wakes the queue |

## KV booking

A seated family's context books the TOTAL budget. Only turns in flight book the HOT budget. A family
that gave up its seat books nothing. In disagg the two budgets read different pools; aggregated,
both read the same workers.

- **TOTAL** is `total_headroom` x the room that keeps a session's KV between turns: the larger of
  the prefill workers' HBM and their DRAM. DRAM is `capacity_tokens` when the policy gives a shared
  pool, else what the workers register as host tiers. It is the larger and not the sum, because a
  block in HBM is taken to be in DRAM too.
- **HOT** is `hot_share` x the decode pool's HBM. A tier books up to its `gate_share` of it.

Without a shared pool, a TOTAL pool with HBM but no DRAM books HBM alone. After 60 s the plugin logs
it as an error, counts `kv_no_dram_alarms` and sets the `kv_no_dram` gauge.

HBM residency is only an ordering preference: a waiter whose context sits in HBM may go ahead of a
waiter of the same tier and tenant load that arrived up to 2 s earlier.

## Decision logs

`DYN_SESSION_SCHEDULER_LOG_DIR=<dir>` writes, for the sim scorer (off when unset; all JSON
lines written with `serde_json`, fields in `src/decision_log.rs`):

- `scheduler.hold.jsonl`: each verdict that changed, with the reason. A `behind_earlier` line
  also names the session ahead and its state.
- `scheduler.seats.jsonl`: per sweep, each tier's seated and waiting sessions and floor,
  with the prefill pool's busy fraction and backlog, and each gated tier's rotation.
- `scheduler.seat.jsonl`: each seat, unseat and lobby leave, with why.
- `scheduler.refuse.jsonl`: each new family refused at once, with the forecast and the rule.
- `scheduler.decode.jsonl`: each decode rank's running-request limit, and when its turns pass it.
- `scheduler.price.jsonl`: each dispatched turn, with the prefill time it was priced at.
- `scheduler.stats.jsonl`: the fire counters, with each report and a final line.
- `scheduler.forecast.jsonl`: forward passes and finished turns against the forecast. Written only
  when `DYN_SESSION_SCHEDULER_FORECAST_LOG=1` is set too.

The fire counters (`src/stats.rs`) are kept whether or not the logs are on: every configured
check and cap with how often it fired, as a `session_scheduler::stats` log line every
report and once when the scheduler is dropped. A configured knob at 0 is listed under `zero`. `t` is seconds on the scheduler's clock since the scheduler was
built.
