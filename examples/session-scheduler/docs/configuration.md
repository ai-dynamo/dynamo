<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Configuration

> [!WARNING]
> **Experimental.** Keys and defaults can change between builds. The defaults were measured on one model and one GPU type.

The Dynamo session scheduler reads one router policy file, passed to the frontend with `--router-policy-config` (or `DYN_ROUTER_POLICY_CONFIG`). The router owns the top-level keys. The plugin's keys sit under `request_classifier.parameters`.

You write three things there: what each tier is promised, facts about the engines and the cache, and a table of measured step times. Everything else has a default. Unknown keys are refused and the values are checked together at startup, so a typo or an inconsistent file stops the frontend with `invalid session-scheduler configuration: <reason>`. When the file loads, the plugin logs `session scheduler enabled with these settings` with every resolved setting. That log uses the plugin's internal setting names, which differ from the keys on this page.

Example policies are in [`policies/`](../../../lib/router/plugins/session-scheduler/policies). The schema is [`src/policy.rs`](../../../lib/router/plugins/session-scheduler/src/policy.rs).

How to read the tables:

- **Default** is the value used when the key is absent. *required* means the file must set it.
- Durations end in `_s` (seconds) or `_ms` (milliseconds). Shares and fractions are between 0 and 1 unless noted.
- `<tier>` and `<class>` stand for a tier name (`gold`) and a policy class name (`standard`). The names and the number of tiers are yours.

> [!IMPORTANT]
> YAML 1.1 reads a bare `on`, `off`, `yes` or `no` as a boolean. Write `true` and `false` for booleans, and quote string values that look like booleans.

## File layout

```yaml
policy_classes:                  # router: classes with their TTFT and ITL targets
  - name: standard
    slo_ttft_ms: 2000
    slo_itl_ms: 20
    quantum: 4
  - name: best_effort
    slo_itl_ms: 100
    quantum: 1
default_policy_class: standard   # router
request_classifier:
  type: session-scheduler
  parameters:                    # the plugin
    tier_order: [gold, silver, bronze]   # best first
    tiers:
      gold:   {on_time: 0.9, when_full: protect, max_wait_s: 180}
      silver: {on_time: 0.7, when_full: cycle, max_wait_s: 180, cycle_stops: 8, min_seat_s: 120}
      bronze: {class: best_effort, when_full: share, max_wait_s: 3600}
    engine_and_cache:
      budget_tokens: 65536
      long_prefill_tokens: 8192
      adaptive: false
    speed_table: policies/my-speed-table.yaml
    advanced: {}                 # optional: replace a default
worker_selection:                # router: the plugin's decode picker
  decode: {type: session-scheduler, parameters: {}}
```

## Router keys

The router parses these keys, documented in [Configuration and Tuning](../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#policy-class-queues). The plugin depends on the ones below.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `policy_classes[].slo_ttft_ms` | integer, ms | none | The TTFT target the plugin judges a turn by. A class with no TTFT target is never late on TTFT. |
| `policy_classes[].slo_itl_ms` | integer, ms | none | The ITL target the plugin judges a turn by. A class in which a tier has an `on_time` goal needs both targets. |
| `policy_classes[].queue_policy`, `quantum` | string, integer | see the router's page | The order inside a class, and the class's share of the queue. The example policies set both. |
| `default_policy_class` | string | the only class | Class of a request with no `x-dynamo-meta-policy-class` header. |
| `request_classifier.type` | string | none | `session-scheduler` selects the plugin. |

The tenant and tier come from the `x-dynamo-meta-tenant` and `x-dynamo-meta-tier` headers. No key in the file renames them.

The example policies set no `prefill_busy_threshold_frac`. The scheduler's own checks decide when a turn leaves the queue. If you set one, the router holds turns on it as well.

A class declared for more than one model in the file must carry the same targets in each.

## Tier order

`tier_order`. A list of every tier once, best first, for example `[gold, silver, bronze]`. It is required. Neither the names of the tiers nor the order of the lines under `tiers` ranks them. A tier that is missing, listed twice or unknown is refused at load.

The order holds within a policy class. Between classes, the one with the tighter `slo_ttft_ms` goes first, and one without that target goes last. Classes with the same target go by name. So a better tier must not use a slower class than a worse tier: `gold` in `best_effort` waits behind `silver` in `standard`, whatever `tier_order` says. The frontend warns of such a pair at load.

Among waiting families of one policy class, the next seat goes:

1. to a tier that holds fewer than its `floor_seats`;
2. then to the better tier;
3. within a tier, to the tenant with the fewest seats;
4. then to the family that has waited longest.

When room runs short, the last tier gives way first.

The order is strict, so `floor_seats` is what keeps a lower tier served while a better tier of its class always has a line. A `cycle` tier keeps 1 seat and a `protect` tier 2. A `share` tier keeps none: its families can all wait out `max_wait_s` and be refused. If it sends the same class as a better tier, give it a floor (`advanced.tiers.<tier>.floor_seats`). One exception: a `protect` tier at its own seat cap cannot use a seat, so its line holds no lower tier up.

**Moving an older file over.** Files used to rank the tiers by `tiers.<tier>.share`, or by `advanced.shed_order`. Both are refused at load now:

- Remove `share` from every tier. Write `tier_order` beside `tiers`, from the largest share to the smallest. The sizes of the shares have no replacement: two tiers of one class no longer split seats by weight.
- If the file has `advanced.shed_order`, remove it and write the same list the other way round. It put the tier that gives way first at the start; `tier_order` puts the best tier there.

`when_full: share` is something else and stays as it is.

## Tiers

`tiers.<tier>`. What each tier is promised. Every limit counts families: a session and its subagents.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `on_time` | float in (0, 1) | absent: best effort | The share of the tier's turns that must meet the TTFT and ITL targets of its class. |
| `class` | policy class | `advanced.default_class` | The class `on_time` is judged in, or the class a tier without a goal sends. |
| `when_full` | `protect`, `cycle` or `share` | *required* | What happens when more families want a seat than fit. See below. |
| `max_wait_s` | seconds | *required* | The longest a waiting turn is held before a 429. For a `cycle` tier it is also the longest wait between a family's turns that rotation aims for, and the limit new families are let in against. It holds while the tier has enough capacity; past that it is a target. See [Taking turns](how-it-works.md#known-limits). |
| `cycle_stops` | integer >= 1 | 8 | `cycle` only: the stopping points a family reaches before it gives its seat to a waiting one. Not a minimum: once a family has waited half of `max_wait_s`, one is enough. |
| `min_seat_s` | seconds | 120 | `cycle` only: the seat time a family has before it gives its seat away. Not a minimum: it no longer applies once a family has waited half of `max_wait_s`. |
| `keep_place_s` | seconds | absent: always | How long a family keeps its place after the scheduler took its seat. Only for a tier with [rotation admission](#early-refusal). |

A tier with no `on_time` goal waits behind the tiers above it in `tier_order` that have one: each of its turns, also from a family that has a seat, is held while its prompt would make their next turn miss its TTFT target. A turn held this way is released at the latest at its own tier's `max_wait_s`, which is 3,600 s for bronze as shipped.

> [!IMPORTANT]
> With `keep_place_s` set, the scheduler may refuse people it already let in. A family that comes back later than that is judged like a new one.

The three values of `when_full`:

- **`protect`**: a family keeps its seat. The tier limits its own seats to what KV and compute can serve on time, so new families wait rather than slow the seated ones.
- **`cycle`**: families take turns. A seated family gives its seat to a waiting one at a stopping point, once it has reached `cycle_stops` and `min_seat_s`. Neither is a minimum: once a family has waited half of `max_wait_s`, one stopping point is enough, however short the seat was. When more families wait than fit, that is the usual case. See [Known limits](how-it-works.md#known-limits). New families that would wait too long are refused early.
- **`share`**: seats spread across waiting families, and go to higher tiers first when those need them.

## Engine and cache

`engine_and_cache`. The scheduler cannot read these facts yet, so they are typed by hand and must match the deployment. See [Deployment](deployment.md).

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `capacity_tokens` | integer | absent: no shared pool | Usable KV of the pool the prefill workers share, in tokens. [How to get it](deployment.md#size-of-the-pool-in-tokens). Without it, seats book against the workers' own HBM and the host tiers they register. |
| `load_tokens_per_s` | float > 0 | absent | How fast a prefill worker loads KV from the shared pool. Set both this and `capacity_tokens`, or neither. |
| `budget_tokens` | integer | *required* | The prefill engine's new tokens per step (vLLM `--max-num-batched-tokens`). |
| `long_prefill_tokens` | integer | *required* | The most new tokens one long prompt takes per step (vLLM `--long-prefill-token-threshold`). 0 is off. |
| `adaptive` | bool | *required* | Whether the engine runs `--long-prefill-token-threshold-adaptive`. |

## Speed table

`speed_table` is *required*. It is the path of a YAML file, absolute or relative to the router's working directory, or the table itself. It holds step times measured on your model, GPU and tensor-parallel size. The forecast starts from it and is then fitted to the forward passes the engines report.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `prefill_tokens` | list | *required* | Uncached tokens in a prefill step, ascending. |
| `prefill_s` | list, seconds | *required* | The time of each such step. Same length as `prefill_tokens`. |
| `prefix_weight` | float | 0 | The cost of a cached token, as a share of an uncached one. |
| `decode_batch` | list | *required* | Turns running in a decode step, ascending. |
| `decode_context` | list | *required* | Their mean context in tokens, ascending. |
| `decode_s` | list, seconds | *required* | The time of each decode step: one row per `decode_batch`, one column per `decode_context`, written row after row. |

## Advanced

`advanced`. Each key replaces a default. Leave the block out unless you have measured a reason.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `default_class` | policy class | `standard` | Class of a request that names none, and of a tier with no `class`. |
| `default_tier` | tier | the last of `tier_order` | Tier of a request that names none, or one the policy does not define. |
| `hot_share` | float in (0, 1] | 0.9 | Share of the decode pool's HBM that turns in flight may book. |
| `total_headroom` | float in (0, 1] | 0.95 | Share of the seated-context room that seats may book. |
| `decode_headroom` | float > 0 | 0.9 | Share of the promised ITL a decode step may take. |
| `admit_below` | float in (0, 1] | 0.9 | A new family is refused early when its forecast wait is over this share of `max_wait_s`. |
| `let_in_on_time` | float in (0, 1) | 0.9 | The forecast wait of a new family is raised until, for this share of recent families, it was no shorter than the real wait. |
| `idle_end_s` | seconds | 86400 | Session state is dropped after this long without a request. |
| `max_requests` | integer >= 1 | 64 | Requests after which a family that never pauses is at a stopping point. |
| `rate_thresholds.<class>` | float > 0 | 0.95 for a class with an `on_time` goal, else 0.85 | Prefill busy share over which a new session of the class waits. `<class>` is a name from `policy_classes`, not a tier. If no class has a first-token target, see [below](#no-first-token-target). |
| `tiers.<tier>.kv_reserve` | float | `protect` 0.3, else 0 | KV share kept for the tier while it is short of room. The sum over tiers is at most 1. |
| `tiers.<tier>.floor_seats` | integer | `protect` 2, `cycle` 1, `share` 0 | Seats kept for the tier. Other tiers leave KV room for them, and they skip most compute checks. |
| `tiers.<tier>.gate_share` | float in (0, 1] | 0.25 for a tier without an `on_time` goal beside one with a goal, else 1 | Share of the HOT budget the tier may book. |
| `batch_yield` | object | see below | Which class gives way to which. |
| `rotation_admission_tiers` | list of tiers | the `cycle` tiers | Tiers that refuse new families early. A `share` tier may be listed; a `protect` tier is refused. |

### No first-token target

`rate_thresholds` holds new sessions back so that seated ones keep their first-token target. A class without one (`slo_ttft_ms`) gets nothing for that wait, and with the default of 0.85 its new users can wait minutes. If no class in the policy has a first-token target, set the limit well above 1 for the classes your tiers use, for example:

```yaml
request_classifier:
  type: session-scheduler
  parameters:
    advanced:
      rate_thresholds: {standard: 10}
```

Simulated, case B with every user in one `share` tier of class `standard` and no first-token target:

| | Default, 0.85 | 10 |
| --- | --- | --- |
| First answer of new users, median, seeds 53 / 59 | 200 / 403 s | 0.4 / 0.5 s |
| Output, tokens a second, seeds 53 / 59 | 27,000 / 27,200 | 27,900 / 28,400 |

The value was tried after the result with the default was known. It was not tested for a policy where another class has a first-token target. Keep the default there: the limit may protect that class.

### Batch yield

By default, the class of the tiers without an `on_time` goal gives way to the classes with one, by as much as those need. The file is refused when tiers without a goal use more than one class, until `batch_yield` names the one that gives way. The other class then does not give way, and the load warns about it.

| Key | Type | Meaning |
| --- | --- | --- |
| `batch_yield.class` | policy class | The class that gives way. |
| `batch_yield.watch` | list of policy classes | The classes it gives way to. Each must rank above it. |

### Early refusal

A tier listed in `rotation_admission_tiers` refuses a new family at once, with HTTP 429 `no_capacity`, when the family would wait too long. `admit_below` and `let_in_on_time` set how close to `max_wait_s` it goes. One rule has no key: while a family that lost its seat has waited half of `max_wait_s` to get one back, no new family of that tier is let in, unless a seat is free and nobody is in line. See [Taking turns](how-it-works.md#taking-turns).

## Decode picker

`worker_selection.decode` with `type: session-scheduler` and empty `parameters`. The picker places each turn on a decode worker within the limit the scheduler works out for that worker, so that turns with a goal and turns without one can sit apart. It takes no settings. Without this block, the router's default selection places decode turns.

## Without a shared pool

Use another scheduler, such as [ThunderAgent](../../../docs/fern/pages/use-cases/agents/thunderagent-program-scheduler.md). This one does not keep an agent on its worker, so without a shared KV pool prompts are computed again.

## Environment variables

| Variable | Where | Effect |
| --- | --- | --- |
| `DYN_SESSION_SCHEDULER_LOG_DIR` | frontend | Directory for the decision logs. Off when unset. |
| `DYN_SESSION_SCHEDULER_FORECAST_LOG` | frontend | `1`, with the log directory set: write the forecast audit log. It changes no decision. |
| `DYN_FORWARDPASS_METRIC_PORT` | vLLM workers | Turns on forward-pass metrics, which the forecast is fitted to. Without it the forecast stays on the speed table. |
| `DYN_FPM_PUBLISH_MODE` | workers | `full`: publish every pass. The default, `on_change`, leaves out passes while the load is steady. |
| `DYN_FPM_REQUEST_DETAIL` | vLLM prefill workers | `1`: forward passes carry per-request queue detail, which the TTFT forecast reads. Off by default. |
| `DYN_MOONCAKE_KV_EVENTS_ENDPOINT` | frontend | The Mooncake master's KV event endpoint. Needed with `--shared-cache-type vllm_mooncake`, so that the router and the scheduler see prompts held in the pool. |

## Tuning

Tune the scheduler by what you promise first, by the facts about your engines second, and by the `advanced` defaults last. Before you change a default, check that `engine_and_cache` and the speed table match the deployment. A wrong fact looks like a wrong default.

Then find which resource binds. The hold reasons in `scheduler.hold.jsonl` and the fire counts in the stats line ([Decision logs](monitoring.md#decision-logs)) tell you:

| Most holds are | The pool is |
| --- | --- |
| None, or `behind_earlier` briefly | Not contended |
| `ttft`, `decode`, `livecap`, `prefill_rho` | Short of compute |
| `kv_budget` | Short of KV |
| `protect_cap` on the top tier | Unable to fit the top tier |

Write a new policy file for each change rather than editing one in place, so that you can go back and compare.

### Promises

These keys say what users are sold. Set them from that, not from a benchmark.

| Key | Effect |
| --- | --- |
| `tiers.<tier>.on_time` | The share of turns that must be on time. Best-effort work gives way when a tier falls near it, so a higher goal leaves less room for best-effort work. |
| `tiers.<tier>.max_wait_s` | The longest wait. In a `cycle` tier a shorter limit makes seats rotate sooner and refuses new families earlier. Fewer families are let in, and each gets its turn sooner. |
| `tiers.<tier>.cycle_stops`, `min_seat_s` | How long a family runs before it gives up its seat, while nobody has waited half of `max_wait_s`. Lower values rotate sooner and recompute more context. When the tier is well over what fits, `max_wait_s` sets the pace instead. |
| `tiers.<tier>.keep_place_s` | Absent, a family that lost its seat may always come back. A number lets the scheduler refuse people it already let in. |
| `tier_order` | Who is served first and who gives way first. |

If your `max_wait_s` already holds some of the promise back, do not lower `admit_below` as well. The two margins add up and leave capacity unused.

### No contention

Every tier fits, and the plugin should change little.

- Compare throughput with the router alone on the same load: the same policy file without `request_classifier` and `worker_selection`.
- If sessions still wait, read the hold reasons. `ttft` or `decode` holds on an idle pool mean the speed table is too slow for your engine. Fix the table, not the thresholds.
- Keep `floor_seats` small. Floors only matter under contention.

### Compute-short

Turns would miss their TTFT or ITL if everyone had a seat. Lower tiers give way to those with a goal.

| Key | Effect |
| --- | --- |
| `advanced.rate_thresholds.<class>` | Lower: fewer new sessions while prefill is busy, better TTFT for those already seated, less throughput. |
| `advanced.decode_headroom` | Lower: a stricter decode check, fewer seats, lower ITL. |
| `advanced.tiers.<tier>.gate_share` | The share of HOT a tier may book. Lower it for best-effort work that crowds decode. |
| `advanced.tiers.<tier>.floor_seats` | Seats kept for a tier. Raise it to give a lower tier more certain service. |
| `advanced.batch_yield` | Which class gives way to which. The default is right when only one class has no goal. |

### KV-short

Sessions' contexts do not fit in the room for seated context. Seats are set by the TOTAL budget.

| Key | Effect |
| --- | --- |
| `engine_and_cache.capacity_tokens` | At most what the shared pool holds before it evicts. Booking more shows up as recompute. Booking less leaves seats empty. |
| `advanced.total_headroom` | Share of TOTAL that seats may book. Lower it if seated sessions' context is recomputed. |
| `advanced.tiers.<tier>.kv_reserve` | KV kept for a tier while it is short of room. Raises its chance of an immediate seat, at the cost of lower tiers' seats. |
| `advanced.idle_end_s` | How long an idle session is remembered. Idle seats give way earlier when KV is short, so this rarely matters. |

More DRAM, or a larger shared pool, is the most direct fix.

### Top tier does not fit

The top tier alone overflows compute or KV. A `protect` tier limits its own seats so that the seated sessions stay on time. New sessions wait and, past `max_wait_s`, get 429s. The tier below it is crowded out: its seats are taken, and its waits pass its own limit. In two simulated runs of 2 hours with `gold` near its limit, 123 and 149 `gold` families got a 429 at 180 seconds in the first 20 minutes. All of those retried after 2 seconds, kept their place, and got a seat. By the end of the two hours, 1 and 17 new `gold` families had no seat: all of them had first tried in the last minute. On an earlier build with a limit of 600 seconds nobody of `gold` was refused, and the longest wait was 430 seconds. The shorter limit needs clients that retry: one that gives up on its first 429 never gets in.

| Key | Effect |
| --- | --- |
| Engine `--long-prefill-token-threshold` and `--long-prefill-token-threshold-adaptive` | Warm turns are not stuck behind one long cold prefill. Keep the engine flags and `engine_and_cache` equal. |
| `tiers.<tier>.max_wait_s` | How long a new session waits for a seat before a 429. The refused session keeps its place for its retry. |
| `advanced.tiers.<tier>.kv_reserve`, `floor_seats` | Room kept for the tier, or for the one below it. |

When the top tier alone does not fit, no setting serves every session, and the tier below cannot keep its wait limit. `rotation_bound_broken` at 1 for that tier says so. Add capacity, or accept that some sessions wait past the limit.

### Load and start-up

- **Best-effort work goes first.** As load grows, tiers with a goal take the room that best-effort work used.
- **Then the tier that takes turns.** Its families wait longer between turns, up to its limit, and new families are refused.
- **A cold start costs the tier that does not fit.** Seats fill in the first minutes, before any have turned over, so the forecast of the wait has little to go on. In simulation nearly all waits past a short limit fell in this time.
- **Judge a change on a run of an hour or more.** The on-time windows need enough finished turns, and turns of the first 10 minutes are left out of the longer ones.
