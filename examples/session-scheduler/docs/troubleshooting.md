<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Troubleshooting

> [!WARNING]
> **Experimental.** Log text and file fields can change between builds.

To find out why the Dynamo session scheduler holds or refuses sessions, start from the metrics: `held_sessions` and `holds_total` by reason say why sessions wait, `seated_sessions` and `lobby_sessions` who has the room, and the attainment views whether it matters ([Monitoring](monitoring.md)). Then turn on the decision logs (`DYN_SESSION_SCHEDULER_LOG_DIR`) for the details; most answers are in `scheduler.hold.jsonl` and the `session_scheduler::stats` log line ([Decision logs](monitoring.md#decision-logs)).

## Startup

| Symptom | Cause | Fix |
| --- | --- | --- |
| `invalid session-scheduler configuration: ...` | A key value or combination the plugin refuses; the message names it | Fix the named key. See the [Configuration](configuration.md). |
| `unknown field ...` | A misspelled key, or a file written for an older format | Use the keys in the [Configuration](configuration.md). |
| `the router policy file declares no policy_classes` | The targets are missing | Put `slo_ttft_ms` and `slo_itl_ms` on `policy_classes`. |
| `a promised class needs slo_ttft_ms and slo_itl_ms` | A tier has `on_time`, but its class lacks a target | Add the target, or remove `on_time`. |
| `default_class ... is not a policy class` | No class is named `standard` | Set `advanced.default_class`. |
| `speed_table "...": ...` | The file cannot be read or parsed. A relative path starts at the router's working directory | Fix the path or the file. |
| `engine_and_cache needs both capacity_tokens and load_tokens_per_s, or neither` | One of the two is missing | Set both, or neither. |
| `tier_order does not list tier ...`, `lists tier ... twice` or `names unknown tier ...` | The order and `tiers` do not name the same tiers | List every tier once, best first. |
| ``a tier has no `share` any more`` or ``there is no `advanced.shed_order` any more`` | A file written for an older format | Remove the key, and list the tiers in `tier_order`, best first. |
| `tiers without an on_time goal use more than one class` | The scheduler cannot tell which class gives way | Set `advanced.batch_yield`. |
| `cycle_stops and min_seat_s need when_full: cycle` | A key of a `cycle` tier on another tier | Remove it. |
| `keep_place_s needs a tier that refuses new families early` | The tier has no rotation admission | Remove it, or list the tier in `advanced.rotation_admission_tiers`. |
| `unknown request-classifier type "session-scheduler"` | The build's plugin catalog does not include the plugin | Use a build with the `custom-policy` feature (the default wheel and images). |
| Warning `A request classifier or request queueing is configured, but both run only on a KV-routed prefill hop` | The prefill workers use another router mode, so requests are served without the scheduler | Start the frontend with `--router-mode kv`, and check the router mode the prefill workers ask for. |
| Every request gets a 503 | There is no active prefill pool. The scheduler cannot see a request without one, and Dynamo does not send it to decode unclassified | Check that prefill workers are registered. |
| A key seems ignored | YAML 1.1 read `on` or `yes` as a boolean | Write `true` and `false`; quote string values. |
| With file discovery (`DYN_DISCOVERY_BACKEND=file`), repeated `Too many open files (os error 24)` from discovery and KV event watches | The host has run out of inotify instances, which every process of the same user on the node shares (often 128) | Raise `fs.inotify.max_user_instances` on the node, or use etcd discovery. Requests still flow, but KV events may be missed. |

## All requests are held

Nothing is dispatched, or almost nothing, and the lobby grows for every tier.

```bash
curl -s localhost:8000/metrics | grep 'session_scheduler_held_sessions{' | grep -v ' 0$'
```

| What you see | Cause | Fix |
| --- | --- | --- |
| Every waiter `behind_earlier`, one head held | The head waits for room, and the others for the head | Read the head's own verdict: it is under `ahead` in the `behind_earlier` lines |
| `ttft` or `decode` holds on a quiet pool | The speed table is much slower than the engine | Measure the table again ([Forecast Drift](#forecast-drift)) |
| `kv_budget` holds and `kv_booked_tokens` near `kv_budget_tokens{state="total"}` | TOTAL is full of seated sessions. Idle ones end by themselves after 60 seconds or twice their hinted think time | Add DRAM or a larger shared pool; ask clients to send `x-dynamo-session-final` |
| `kv_budget` holds with little booked | The scheduler knows less KV than you think: `capacity_tokens` is too low, HBM only (`kv_no_dram` is 1), or decode workers not yet registered | Check `capacity_tokens`; [No DRAM](#no-dram); check the workers registered |
| New turns get 429 `turn_table_full` | The turn table is at its cap of 200,000 tracked turns | Look for clients that never finish turns; `turn_table_usage_ratio` shows how close it is |

## Every request lands in the default tier

The tier header is missing, named differently, or holds a tier the policy does not define.

- Check that the gateway sends `x-dynamo-meta-tier`. If the frontend sets `DYN_METADATA_HEADER`, the header starts with that prefix instead.
- Check the tier names under `tiers`; an unknown name falls to `advanced.default_tier`. The frontend warns of the first one, and the scheduler's stats line counts them (`unknown_tiers`).
- Look at `tier` in `scheduler.seat.jsonl` lines.

## The top tier misses its target

Read the tier's hold reasons and its seat cap first. In these examples the top tier is `gold`:

```bash
jq -r 'select(.tier=="gold") | .verdict' scheduler-logs/scheduler.hold.jsonl | sort | uniq -c
jq -c '{t, p: .tiers.gold.protect}' scheduler-logs/scheduler.seats.jsonl | tail -5
```

| What you see | Cause | Fix |
| --- | --- | --- |
| Many `protect_cap` holds, `waiting` high | The tier alone exceeds what the pool serves on time; the cap holds new sessions so seated ones stay on time | Add capacity, or raise the tier's `max_wait_s`. See [Tuning](configuration.md#top-tier-does-not-fit). |
| Seated turns late, few holds | Turns queue behind long cold prefills on the prefill workers | Check the vLLM `--long-prefill-token-threshold` flags and `engine_and_cache`. |
| Late turns in bursts, `family_cap` holds | Families with many subagents run only their share of turns while the pool is full. The hold can be as long as the first-token target. In the bursts of an earlier [live run](how-it-works.md#live-runs-on-gpus) it had held most of the late `silver` turns, and most of those were short subagent turns | A known limit. Add decode capacity, or start fewer subagents at once. |
| `ttft` holds on an idle pool | The speed table is slower than the engine | Fix the speed table ([Deployment](deployment.md#step-table-and-forward-pass-metrics)). |
| The tier's holds are `behind_earlier` with `ahead` naming a lower tier | Should not happen for a `protect` tier. The order of the tiers may be wrong | Check `tier_order`. |

Read the views before you conclude: offered turns count every refused turn as late, admitted turns only those of families that were let in. A tier at its cap can show admitted turns on target and offered turns under it.

## A tier is never seated

`seated_sessions` for the tier stays at 0 or at its floor while `lobby_sessions` grows.

1. Check the requests carry the tier. A tier header the policy does not know lands in the default tier ([below](#every-request-lands-in-the-default-tier)).
2. Read the tier's hold reasons:

   ```bash
   jq -r 'select(.tier=="silver") | .verdict' scheduler-logs/scheduler.hold.jsonl | sort | uniq -c | sort -rn
   ```

3. Match the reason in the table below. A tier with `floor_seats` always gets room for that many seats, so a tier stuck at exactly its floor is being held by a higher tier, not broken.

## A tier is starved

| What you see | Cause | Fix |
| --- | --- | --- |
| The tier's seats stay at its floor while a higher tier has holds | The higher tier needs the room | Expected when the higher tier is near its own limit. Add capacity, or raise the lower tier's `floor_seats`. |
| `kv_budget` holds, TOTAL full | Seated sessions fill the KV | Add KV; check that clients send `x-dynamo-session-final`. |
| Bronze never served | See [Bronze Is Never Served](#bronze-is-never-served) | |
| New sessions refused with 429 `no_capacity` before their wait limit | The tier takes turns, and one more family would wait too long, or a family let in before is already waiting long. `rules` in `scheduler.refuse.jsonl` says which | Expected when the tier does not fit. See [Taking turns](how-it-works.md#taking-turns). |
| One session at the head of the lobby holds everyone behind it | A head held on its own size | Check the head's verdict under `ahead` in `behind_earlier` lines. |

## Bronze is never served

Here `bronze` stands for the tier without a goal. It is best effort: it fills the room the other tiers leave. When a tier with a goal is short, bronze gives way by design. It is a problem only when those tiers are on target and bronze still gets nothing.

| What you see | Cause | Fix |
| --- | --- | --- |
| `batch_yield.level` near 1 in `scheduler.seats.jsonl` | A tier with a goal needs the room. `kv` and `guard` beside it say whether its waiters need KV or its turns run late | Expected. To give bronze a better chance of a few seats, set `advanced.tiers.bronze.floor_seats`. |
| Bronze waits on `prefill_rho` | Prefill use is over the threshold of its class | Raise `advanced.rate_thresholds.best_effort` |
| `decode_cap_holds` rises in the stats line | No decode worker has a slot for bronze's turns | Expected while decode is full |
| Bronze refused at the wait limit | Bronze's `max_wait_s` passed | Raise it. A waiter that fits when its limit comes is seated instead of refused |
| Every bronze request has the wrong class | The gateway sends the wrong class with the tier | Fix the gateway's mapping |

## Recompute

Returning sessions re-prefill context they had before: TTFT spikes on warm turns, and prefill tokens are well above new tokens.

| Cause | Fix |
| --- | --- |
| TOTAL counts more room than the cache holds, so seated context is evicted | Check `capacity_tokens` against the shared pool; lower `advanced.total_headroom`. |
| Idle seats ended under pressure, and their sessions came back | Expected when KV is short. Look for `idle_headroom`, `idle_yield` and `idle_long` unseats followed by `idle_return` seats in `scheduler.seat.jsonl`. Send `x-dynamo-hint-next-request-ms`, so that a client that is only thinking keeps its seat longer, or add DRAM. |
| A rotated session's KV was dropped by the cache | A paused family books nothing, so its KV stays only as long as the cache keeps it. Add DRAM, or raise the tier's `max_wait_s` so seats rotate less often. A higher `cycle_stops` helps only while no family has waited half of `max_wait_s`. |
| Warm turns placed away from their cached worker, with no shared pool | Check the prefill worker selection (`worker_selection.prefill`) and its cache weights. This plugin places only decode turns. |

## A shared pool gets no credit

With `--shared-cache-type vllm_mooncake`, prompts that are in the pool are priced as new: forecasts of the first token run high, and more turns are held than prefill needs.

| What you see | Cause | Fix |
| --- | --- | --- |
| `dynamo_router_shared_cache_errors_total` rises, and the frontend log says `Missed Mooncake KV events; forgot the pool contents`, `Mooncake KV event stream failed` or `Dropping invalid Mooncake KV event frame` | The router lost events, so it no longer knows what the pool holds and starts again from nothing. It learns an object when the pool stores it, and an object that is already there is not announced again. In a pool that is full and steady the credit comes back slowly, as objects are evicted and stored again | Find why events are lost: the network between the Mooncake master and the frontend, or a frontend short of CPU. Watch the counter: it should not rise once the frontend is connected. |
| The frontend log says `Dropped the index of the Mooncake pool` | All prefill workers were gone for more than 30 minutes. The master does not announce the blocks it already holds again | None. The credit comes back as blocks are stored again. |
| Prompts are priced as cached after all prefill workers restarted, but their first tokens are slow | The prefill workers lend the pool its memory, as in the example (`"mode": "embedded"`), so the blocks went with them. The frontend keeps its view of the pool for 30 minutes and can still count them | Restart the frontend whenever all prefill workers restart. See the known gap in [What has been tested](deployment.md#what-has-been-tested). |
| Neither counter rises, but known prompts are still priced as new, or evicted ones as cached | The Mooncake master can drop events before it numbers them, when its own queue is full. The router can not see that | Check `dropped_events` on the Mooncake master. |
| `dynamo_router_shared_cache_untracked_total` rises | The pool holds more objects than the router tracks | See [KV Cache Offloading](../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/kv-cache-offloading.mdx). |

## Forecast drift

The seat checks decide on the forecast, so a wrong forecast shows up as the wrong holds.

| What you see | Cause | Fix |
| --- | --- | --- |
| `ttft` or `decode` holds never fire under clear overload | The speed table is faster than the engine, or flat past the batch sizes you run | Measure the table again, up to the batch sizes you run. |
| `ttft` holds on a lightly loaded pool | The speed table is slower than the engine, or `engine_and_cache` does not match the engine flags | Fix the one that is wrong. |
| The forecast never changes over time | No forward passes arrive | Set `DYN_FORWARDPASS_METRIC_PORT` on every worker, and `DYN_FPM_REQUEST_DETAIL=1` on the prefill workers. |
| The frontend warns that forward passes are missing | Workers publish a pass only when their load changed, which is the default | Set `DYN_FPM_PUBLISH_MODE=full` on every worker. |

Turn on `DYN_SESSION_SCHEDULER_FORECAST_LOG=1` and compare the `fit` predictions with `step` in `kind: pass` lines, by prefill size and by decode batch.

## KV drift alarms on a healthy pool

`KV drift: measured KV and the TOTAL booking differ past the threshold` keeps firing, and `kv_drift_alarm` is 1. The alarm never changes a decision; it says the plugin's bookings and what the engines hold disagree by more than 20% of the pool.

- **Live vLLM pool.** vLLM reports only its active requests' KV: prefix-cached blocks count as free. The check then compares unlike figures. The alarm cannot be turned off in the policy file; silence its alert.
- **Shared KV pool.** The check does not run, and its metrics are not exported. If you see the alarm, the policy sets no `capacity_tokens`.
- **`kv_drift_ratio` positive and growing.** The engines hold more than the plugin books: sessions the plugin thinks ended still hold KV.
- **`kv_drift_ratio` negative, with recompute.** The plugin books more than the engines keep. Lower `advanced.total_headroom`, and check `capacity_tokens`.

## No DRAM

`seats must book HBM + DRAM, but the seated-context pool ... reports no DRAM` and `kv_no_dram` at 1. The policy gives no shared pool and no prefill worker registers a DRAM tier, so seats book on HBM alone. With a shared pool or a KVCR memory service, set `capacity_tokens` and `load_tokens_per_s`. Otherwise give the workers a KVCR host tier in the engine process, as in [Deployment](deployment.md#dram-tier-and-the-total-budget).

## Refused retries start over

A retried session waits from scratch, and `retry_place_kept_total` does not move.

- The retry came more than one wait limit after the 429.
- The retry sent a different `x-dynamo-turn-id` from the refused turn, so it counts as the next turn.
- The retry used a different session id.
- The refusal was an early one (`no_capacity`). A family refused before it got in keeps no place.

## A client waits forever

The frontend shows nothing in flight and has logged `request completed` for the request, but the client still waits for the end of the answer. We have seen this in 3 of 34 live runs, one request in each, and do not know the cause. One of the three runs used Duru and not the session scheduler. In the two runs whose frontend log we have, the frontend had finished the whole answer.

- Give the client a read timeout that it can live with. It must be longer than the longest `max_wait_s` in the policy, because a request that waits in line gets no bytes.
- If you see it, save the open sockets (`/proc/net/tcp`) of the client and the frontend before you stop either. They show which side still holds the connection.

## Subagents take their own seats

`seated_sessions` grows with subagents instead of staying one per family.

- Subagents do not send `x-dynamo-parent-session-id`, or send it only on later requests.
- A subagent's tier or class differs from its root's: look for `subagent's tier or class differs from its family root's` in the log.
- A subagent's first request reached the router without its parent header.
