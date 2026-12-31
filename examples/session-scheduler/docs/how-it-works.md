<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# How the session scheduler works

> [!WARNING]
> **Experimental.** Keys, defaults, metrics and log fields can change between builds. The defaults were measured on one model and one GPU type. Check them on your own traffic before you rely on them.

The Dynamo session scheduler is a router plugin, type `session-scheduler`, for many tenants running agent sessions on one shared pool. It is built on the same [plugin surface](plugin-surface.md) that you can write your own scheduler on.

It runs on the prefill router of a disaggregated deployment as a request classifier and dispatch gate. It decides which sessions hold a seat, in what order waiting sessions get one, and when each turn may leave the router queue. The goal is that every tier with an on-time goal meets it, and that spare capacity goes to best-effort work.

## What it does

For every request, called a turn, the plugin does four things:

1. **Classify.** It reads the tenant, tier, policy class and session id the gateway and client sent, and gives the request a queue lane keyed by its session. A turn of a new session gets a due time: its arrival plus its tier's wait limit.
2. **Refuse early.** In a tier whose sessions take turns, a new family that would wait too long is refused at once with HTTP 429. See [Taking turns](#taking-turns).
3. **Queue.** The turn waits in the router's policy-class queue. Each session has its own lane, so a held session blocks only itself.
4. **Gate.** Before a turn leaves the queue, the plugin answers Go or Hold. A turn of a seated session goes. A session without a seat waits in the lobby until the seat checks pass. A turn still waiting at its due time gets a plain HTTP 429.

```mermaid
flowchart LR
    Client["Client + gateway<br/>tenant, tier, class, session"] --> FE[Frontend]
    FE --> PR["Prefill router"]
    PR -->|classify| SS["Session scheduler"]
    SS -->|"lane = session, due time"| Q["Policy-class queue"]
    Q -->|"each head: Go or Hold"| SS
    Q -->|Go| PW["Prefill worker"]
    PW --> DW["Decode worker"]
    PW -.->|"forward-pass metrics, KV state"| SS
```

## Concepts

| Term | Meaning |
| --- | --- |
| Tier | The commercial priority of a tenant. You choose the names and how many there are; these pages use `gold`, `silver` and `bronze` as the example. A tier has a place in the order of tiers, a wait limit and a rule for when it is full. |
| Class | The performance level: a router policy class with its own `slo_ttft_ms` and `slo_itl_ms`. The example policy has `standard`, with targets for time to first token (TTFT) and inter-token latency (ITL), and `best_effort`, with an ITL target only. |
| On-time goal | The share of a tier's turns that must meet the TTFT and ITL targets of its class (`on_time`), for example 0.9 for gold. A tier and class with a goal is a promised pair. A tier with no goal is best effort. |
| Seat | A session admitted to run. A seated session's context is booked against KV. |
| Lobby | Sessions waiting for a seat. The next seat goes to the best tier that has a waiter, and within a tier to the tenant with the fewest seats. |
| Family | A root session and the subagents that name it as parent. A family holds one seat and one place in line. |
| Stopping point | A gap in which a family can give up its seat: a hint from the client, a long think time, an idle seat, or a set number of requests. Seats rotate only at stopping points. |
| Paused | A family that gave up its seat and may come back. It books no KV while it is paused. |
| HOT and TOTAL | The two KV budgets. HOT is decode GPU memory (HBM) for turns in flight. TOTAL is where every seated family's context is booked between turns: the larger of the prefill pool's HBM and its DRAM, or the shared KV pool. |

Each tier also says what happens when more families want a seat than fit (`when_full`):

| `when_full` | Behavior | Example tier |
| --- | --- | --- |
| `protect` | Seated sessions keep their seats. The tier caps its own seats at what KV and compute can serve on time, so new sessions wait rather than slow the seated ones. | gold |
| `cycle` | Families take turns. At a stopping point a seated family gives its seat to one that waits, and joins the line again with its next turn. The scheduler paces this so that each family gets a turn within the tier's wait limit, and refuses new families early when they would not. | silver |
| `share` | Seats spread across waiting families. Seats go to higher tiers first when those need them. | bronze |

## Taking turns

In a tier with `when_full: cycle`, families take turns. At a stopping point a seated family is paused and the next waiter takes its seat. If nothing limited how many families join, the wait to get a seat back would grow without bound under overload.

So a new family is let in only while its forecast wait fits the tier's `max_wait_s`. Otherwise its request gets an immediate HTTP 429 with the reason `no_capacity` and no place in line, so a gateway can send it elsewhere or the client can retry later. This is on by default for every `cycle` tier. A subagent of a family that is already in is never judged as a new one.

### The forecast

For each tier the plugin knows:

- S, the tier's family seats;
- N, the families in the rotation: seated, waiting, and those that went idle in the last 15 minutes, each idle one weighted by its chance of coming back soon;
- R, how many seats the tier's waiters get per second, measured while families wait.

The forecast wait of one more family is `(N + 1 - S) / R`. It is an average, and seats come free in bursts, so it is multiplied by a correction read from recent families: how long they really waited against what was forecast. The correction is never under 1, and it is 1 until 20 families have been judged. `advanced.let_in_on_time` sets the share of recent families it must cover.

A new family is let in while the corrected forecast is at most `admit_below` x `max_wait_s`, by default 90% of the limit.

The rule acts only when it is needed. Until families have been waiting for a while (5 minutes, or half the limit when that is shorter), every family is let in. A free seat with nobody in line is always given.

#### Families already waiting come first

One more rule holds however good the forecast looks. While a family that lost its seat has waited half of `max_wait_s` to get one back, no new family of that tier is let in. People already let in were promised a turn within the limit.

### Worked example

```yaml
request_classifier:
  parameters:
    tiers:
      silver: {on_time: 0.7, when_full: cycle, max_wait_s: 180}
```

Say silver holds S = 100 seats and its waiters get R = 0.4 seats per second. 120 families are seated or waiting, and 30 idle ones weigh 10 in all, so N = 130. A new family's forecast is `(130 + 1 - 100) / 0.4` = 78 seconds. With a correction of 1.2 that is 93 seconds, under 0.9 x 180 = 162, so it is let in. At N = 155 the forecast is 140 seconds, corrected to 168, and the family gets a 429 `no_capacity`.

### Coming back

A family whose seat the scheduler took always comes back to the line, however full the tier is, unless `keep_place_s` on the tier sets a limit. It joins behind every family already waiting and ahead of those that come later, so it cannot wait for ever. A family that left by itself is judged like a new one after 15 minutes. Before that it joins the line without being judged, but its turns can still be refused at the wait limit. So can a turn of a subagent that starts after its parent has finished. [Headers and hints](client-contract.md#coming-back) has the full rules, and what happens to clients that give up.

The settings are under [Early refusal](configuration.md#early-refusal), and the metrics under [Turn-taking metrics](monitoring.md#turn-taking-metrics).

## When to use it

The scheduler needs a KV pool that all prefill workers share, such as Mooncake.

Use it when:

- Several tenants share one pool and send multi-turn agent sessions with long contexts and subagents.
- You promise tiers different service levels and the pool is sometimes overloaded.
- You run disaggregated prefill and decode with KV-aware routing and a shared KV pool.

Do not use it when:

- The prefill workers share no KV pool. Use a scheduler that keeps each agent on its worker: see [Without a shared pool](configuration.md#without-a-shared-pool).
- Load never exceeds capacity. Without contention nobody waits for a seat, and the plugin adds little.
- You run more than one frontend replica for one model. Session state lives in one frontend process.
- The prefill hop is not KV-routed. A request classifier runs only on a KV-routed prefill hop. With another router mode there, Dynamo serves requests without the scheduler and logs a warning.

## How it differs from the router alone

| | Router with policy classes | Session scheduler |
| --- | --- | --- |
| Unit of admission | Request | Session, or family of sessions |
| What it admits against | Worker busy thresholds; reject at the class due time | Seats booked against KV (HOT and TOTAL), and a forecast of TTFT and decode step time |
| KV between turns | Prefix cache, best effort | Each seated family's context stays booked. A paused family books nothing, and its KV stays only as long as the cache keeps it. |
| Overload | Classes share by weight; every tier degrades | Best-effort work gives way first, by as much as the tiers with a goal need |
| Within a tier | Per-request order (EDF, FCFS, WSPT) | `protect`, `cycle` or `share` per tier, by family |
| Client contract | Optional class header | Tenant, tier, class and session headers; optional hints |

The plugin uses the router's queue, policy classes and worker selection. It does not replace them.

## What it needs

| Need | Why | Where to set it |
| --- | --- | --- |
| A KV pool that all prefill workers share | A session's turns may run on any prefill worker, and seats book context against the pool. Without it, prompts are computed again and seats book HBM alone. | [Deployment](deployment.md#dram-tier-and-the-total-budget) |
| A frontend with `--router-mode kv` and `--router-policy-config <file>` | The plugin is a request classifier on the KV router. It reads the policy file at startup. | [Quickstart](quickstart.md) |
| A Dynamo build with the request classifier and dispatch gate on the prefill router | The plugin classifies each request, keeps it in a per-session queue lane, and answers Go or Hold before dispatch. Builds without the `session-scheduler` entry in the plugin catalog fail at startup with an unknown classifier type. | Default wheel and runtime images (`custom-policy` feature) |
| Disaggregated prefill and decode, prefill KV-routed | TOTAL reads the prefill pool, HOT the decode pool. The shipped policy and results assume disaggregation. | [Deployment](deployment.md#topology) |
| A speed table for your model and GPU | The forecasts start from its step times. The policy file is refused without one. | [Deployment](deployment.md#step-table-and-forward-pass-metrics) |
| Forward-pass metrics (FPM) on every worker | The TTFT and decode forecasts are fitted to measured passes, and read the engines' queues from them. | `DYN_FORWARDPASS_METRIC_PORT`, `DYN_FPM_PUBLISH_MODE=full`, `DYN_FPM_REQUEST_DETAIL=1` |
| vLLM prefill flags that match the policy file | The forecast runs a model of the engine's queue with these values. | [Deployment](deployment.md#engine-flags) |
| A gateway that sets tenant, tier and class headers | The plugin trusts these headers. Clients must not set their own tier. | [Headers and hints](client-contract.md) |
| A single frontend replica per model | Seats, lobby and session state live in one process. | - |

## Known limits

- **One frontend replica per model.** Seats and the line are kept in one process and are not shared.
- **It does not keep an agent on its worker.** Without a shared KV pool, many turns move to a worker that does not hold their prompt. See [Without a shared pool](configuration.md#without-a-shared-pool).
- **A wait limit holds only while the tier has enough capacity.** For a family that waits to get its seat back, the limit is what rotation aims for. When a protected tier nearly fills the pool, the tier below it loses seats, and its limit becomes a target that waits can pass. The gauge `rotation_bound_broken` is 1 when the forecast says the limit cannot be kept. Treat it as the signal to add capacity.
- **Prompts of a tier without a goal can delay the tiers above it.** Once sent to a prefill worker, a turn is not overtaken. In [live case A](#case-a), the prefill workers had been sent more than twice as many new `bronze` tokens in the 2 seconds before a late `gold` turn as before one on time. No setting that we tried fixes this without losing output.
- **When many users arrive at once, some are seated after a wait limit of a few minutes.** This is a known fault, not a setting to tune. See [A rush of new users](#a-rush-of-new-users).
- **A tier whose families do not pause turns over slowly.** Seats rotate only at stopping points.
- **It does not yet use how a reply ended.** Dynamo can tell it whether a reply ended in a tool call, but it does not read that. Without pause hints from the client, a family reaches a stopping point only after 64 requests or 120 idle seconds. Our published results are with hints. On two seeds of case B in simulation, turning them off made no clear difference to `gold` or `silver`. Other cases and real clients are not measured. See [Stopping points](client-contract.md#stopping-points).
- **A seat on a `cycle` tier can be short.** `cycle_stops` and `min_seat_s` are not minimums. Once a family has waited half of `max_wait_s`, a seated one gives way at its next stopping point. Simulated with the shipped policy (`max_wait_s` 180, `min_seat_s` 120) on seeds 53 and 59: with 1,140 long-staying `silver` families, 27% and 24% of the `silver` seats that rotated had lasted less than 120 seconds, and 9% and 7% no more than about 6 seconds. In case B, 8% and 23% had lasted less than 120 seconds. Over 90% of the rotations in these four runs came from the half-limit rule.
- **A tier near its own limit crowds out the tier below it.** Size the pool so that the top tier fits with room to spare.
- **Large families can see late turns in a burst.** When the pool is full, a family runs only its share of turns at once, so a parent that starts many subagents waits for some of them.
- **A tier without a goal can hold seats that it cannot use.** Its seats are limited by KV, but its turns by the decode limit that protects the other tiers. In [live case B](#case-b), about 154 `bronze` families had a seat at a time, and about 20 of their turns ran. Over the whole run, 254 `bronze` families got an answer, and 34 of them later waited 10 minutes or more for another one. In minutes 15 to 75 it was 13 of 249. They also lost their seats often: 350 times, from 168 families, and a typical seat had answered 4 turns by then. 314 of these seats were taken for a waiting `silver` family, although decode and not seats held `silver` back. A new family can also be offered a free decode slot before families that already have a seat. Count running turns, not seats, to see what such a tier gets: `in_flight` beside `seated` in [`scheduler.seats.jsonl`](monitoring.md).
- **Engine and cache facts are typed by hand.** The scheduler cannot read the shared pool's size or the prefill engine's step limits yet. Wrong values give wrong forecasts, so state what the engines really run.
- **The defaults do not adapt to another model or GPU.** They are fixed values in the code. The forecast itself is fitted to your engines while it runs.
- **Without first-token targets, the default prefill limit only makes new users wait.** In simulation the median new user waited minutes for a first answer. If no class in the policy has such a target, raise the limit. See [No first-token target](configuration.md#no-first-token-target).
- **It works best when refused users go elsewhere.** If every refused client keeps retrying, the door stays shut and new families wait outside instead of in line.
- **Refused families have no order.** Each retry is judged against the line as it is then, so a family that arrives later can be let in first.

### After a start

Earlier versions kept new users of a tier without a goal (`bronze`) out for up to 10 minutes after the frontend started, and then let them in together. Their prompts filled the prefill queues, and turns of the tiers above got their first token late. This version has two changes for it:

- **Best effort starts at once.** Such a tier gives way while a tier above it runs late. With fewer than 30 judged turns, the scheduler now counts only the lateness that those turns prove, and it reads turns from the start.
- **A `bronze` turn waits while its prompt would make a `gold` or `silver` turn late.** It waits at most for its own tier's `max_wait_s`.

Live runs on GPUs, seed 59, two prefill and two decode workers, share of turns on target in the first 15 minutes of load, `gold` / `silver`:

| Run | Before the change | This version | Policy classes |
| --- | --- | --- | --- |
| Case A | .934 / .924 | .968 / .970 | .999 / .991 |
| Case A with a burst of `silver` users at minute 30 | .852 / .866 | .974 / .961 | 1.000 / .993 |

There is one run in each cell, with the same users. The policy classes ran at the same time as the runs before the change. The session scheduler still has more late turns than they do in these minutes.

### A rush of new users

When many new users arrive within minutes, the scheduler lets in more of them than it can seat in time. Some then get their first seat after `max_wait_s`.

**How large.** Simulated, not on GPUs: two prefill and two decode workers, 1,200 users in the first 10 minutes, and a `cycle` tier (`silver`) with a limit of 180 seconds. A run is 2 hours and has about 2,200 `silver` users.

| Seed | 53 | 59 | 61 | 67 | 131 | 137 | 139 | 149 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `silver` users seated later than 1.1 times the limit | 157 | 364 | 88 | 111 | 31 | 50 | 56 | 51 |
| Longest wait, seconds | 258 | 353 | 235 | 265 | 233 | 252 | 262 | 261 |

- **When.** Most in the first 20 minutes, while the tier's seats fill for the first time.
- **What still held.** `gold` and `silver` met their on-time goals in every run.
- **With a limit of 600 seconds** nobody was seated later than 1.1 times the limit, on the four seeds tested (53 to 67) with an earlier build. Seeds 53 and 59 were run again on this version, and the longest wait was 1.07 times the limit.
- **With a slower start** there were about 90% fewer: 64 when the users arrived over 30 minutes and 54 over 60, against 582 over 10 (seeds 53 and 59 together, counted in the seat log). The late ones came when the seats first filled, not at the start. The users are drawn anew for each speed, so this is a comparison of like loads, not of the same users.

**Why.** The forecast for a new family looks at how fast seats came free in the last minutes. While the seats fill for the first time that rate is too high, so the forecast is too short. This is the likely cause, not a proven one.

**What did not help.** A brake on giving up seats while prefill is full was tried. It halved the late seatings on the seeds it was built on, and did not lower them on four new ones (188 without it, 221 with it), so it is not in.

**What you can do.** Bring users over in steps, or set a longer `max_wait_s` for the tier.

### Where the numbers come from

The figures in these pages are simulated unless they say live. They come from development builds. Those are not public, so you cannot rebuild them. The table numbers them, so that figures of one build can be told from those of another. [Compare schedulers](compare-schedulers.md#cases-a-and-b) says which builds its own tables come from.

| Figures | Build |
| --- | --- |
| Late seats in a rush of new users, slower starts, and hints that are off by 20% | Build 1 |
| `gold` close to its own limit, with its wait limit at 600 seconds | Build 2, an earlier state of this version |
| The brake that was tried, the rule for returning families, and earlier live runs | Other earlier builds |

Build 2 made the same decisions as build 1 in the six runs that were compared: four of case B and one each of cases A and C, byte for byte.

All of these runs used policies with `budget_tokens` 8192, `long_prefill_tokens` 1024 and `adaptive` on, and a `max_wait_s` of 600 for `gold`. The example policies now have the values that their engines run, and 180 for `gold`.

The version before the change to how best-effort work starts was compared with build 2 in simulation, with the old policy values and one seed (59):

- **Cases B and C: the same requests, refusals and prices.** In case B two pairs of `silver` families gave up their seats in another order, because a pause that a client announces now counts for 24 hours at most.
- **Case A: the same within noise.** The router asked about the sessions that wait in another order, and that order can move a rotation by a few seconds. In case A one `bronze` family gave up its seat 8 seconds earlier. `gold` on time was 0.977 instead of 0.978, `silver` 0.976 in both, and weighted on-time output 0.2% lower. Three more orders gave one or the other of these two results.
- **In a live router that order is random in each process,** so two runs of one build can differ for this reason alone.

With the present policy values, that version also met both goals in cases A and B (seed 59). The figures of this version are in [`expected.json`](../simulation/expected.json):

| Seed 59, minutes 15 to 75 | A, old values | A, present values | B, old values | B, present values |
| --- | --- | --- | --- | --- |
| `gold` on time, turns of users let in | 0.977 | 0.976 | 0.993 | 0.992 |
| `silver` on time, turns of users let in | 0.976 | 0.966 | 0.938 | 0.925 |
| `silver` on time, all turns offered | 0.976 | 0.966 | 0.928 | 0.914 |
| Weighted on-time output, tokens a second | 16,380 | 16,317 | 24,037 | 23,970 |
| New `silver` users never let in | 0 | 0 | 64 of 722 | 81 of 731 |
| `silver` seatings later than 1.1 times the limit, whole run | 0 | 0 | 364 | 146 |

In case B these differences are within the spread between runs that follows, except for the late seatings with the old values.

**A tiny change can move case B by a lot.** We ran it in simulation with a `max_wait_s` of 179, 179.5, 180.5 and 181 for `silver` instead of 180, and changed nothing else. The ranges over these four runs and the one with 180, in minutes 15 to 75:

| | Seed 53 | Seed 59 |
| --- | --- | --- |
| `silver` on time, turns of users let in | 0.922 to 0.967 | 0.925 to 0.948 |
| Weighted on-time output, tokens a second | 24,174 to 24,778 | 23,970 to 24,314 |
| New `silver` users never let in | 20 to 29 | 44 to 81 |
| `silver` seatings later than 1.1 times the limit | 33 to 51 | 82 to 199 |

So do not judge a change on a single run. Use several seeds, and run a few changes that should not matter, such as these, beside the one you test.

### Live runs on GPUs

**These are examples of single runs, not a promise.** All live figures in these guides are here, except the [first minutes after a start](#after-a-start), the [live comparison with ThunderAgent and Duru](compare-schedulers.md#cases-a-and-b) and the example in [Run a case on a cluster](run-a-case-on-a-cluster.md).

The session scheduler's runs below used a development build with the same plugin code as this version. The policy classes had the same users (seed 59) and targets, in earlier runs.

#### Case A

Case A ran for 75 minutes on GB200 with DeepSeek-V4.1-Flash, on 16 GPUs: two prefill and two decode workers of four GPUs, and a Mooncake pool. It was set up with [these guides](run-a-case-on-a-cluster.md). The clients sent exact hints.

| Minutes 15-75 | Session scheduler | Policy classes |
| --- | --- | --- |
| `gold`, offered turns on time (goal 0.90) | 0.972 | 0.998 |
| `silver`, offered turns on time (goal 0.70) | 0.973 | 0.994 |
| Output on time, weighted 2, 1 and 0.5, tokens a second | 16,910 | 14,200 |
| All output, not weighted, tokens a second | 26,920 | 21,130 |
| Users with a wait of 10 minutes or more for a first token | 7.8%, all `bronze` | None |

- **Both met both goals.** The session scheduler gave 19% more weighted output, nearly all of it `bronze`. The policy classes had fewer late `gold` and `silver` turns, and no very long waits.
- **`gold` was lowest in minutes 15 to 40,** at 0.954, against 0.999 for the policy classes. The published version before this one had 0.930 there, with the same users. Besides the change, the newer run differed in one setting: it wrote the forecast log.
- **Slightly more `bronze` users waited long than before the change:** 9.8% of them for 10 minutes or more. We had set 9.1% as our limit before the run. The difference is about 13 users, and we have not measured how much this figure varies between runs.
- **One `bronze` request never ended for its client,** although the frontend had counted it as finished. It happened once in the run with the burst too, and in runs of other versions and of Duru. We do not know why: see [A client waits forever](troubleshooting.md#a-client-waits-forever).

#### Case A with a burst of silver users

The same set-up with many new `silver` users at minute 30, seed 59.

| Minutes | Session scheduler, `gold` / `silver` | Policy classes, `gold` / `silver` |
| --- | --- | --- |
| 15 to 75 | 0.960 / 0.943 | 0.995 / 0.839 |
| 30 to 35, the burst | 0.851 / 0.796 | 1.000 / 0.427 |
| 35 to 40 | 0.917 / 0.929 | 0.990 / 0.719 |

Weighted output on time was 17,220 tokens a second in minutes 15 to 75, against 15,150. **During the burst `gold` was below its goal on the session scheduler, and not on the policy classes,** which let `silver` wait instead. Before the change, `gold` had 0.787 in these five minutes.

Of the `bronze` users, 6.5% waited 10 minutes or more for a first token. We had set 5.9% as our limit before the run, so this missed it. We have not measured how much this figure varies between runs.

#### Case B

Case B ran for 75 minutes on the same set-up as case A. The clients sent exact hints. The policy classes are Dynamo's own, without a session scheduler, on an earlier build.

Each cell has minutes 15 to 75, and then only the last 20 of them, 55 to 75.

| Minutes 15-75 / 55-75 | Session scheduler | Policy classes |
| --- | --- | --- |
| `gold`, offered turns on time (goal 0.90) | 0.977 / 0.973 | 0.985 / 0.994 |
| `silver`, offered turns on time (goal 0.70) | 0.912 / 0.905 | 0.000 / 0.000 |
| `silver`, median time to first token (target 2 s) | 0.49 s / 0.53 s | 60 s / 78 s |
| New `silver` families that were never let in | 287 of 720 / 153 of 228 | None: policy classes refuse nobody |
| Output on time, weighted 2, 1 and 0.5, tokens a second | 23,480 / 22,560 | 7,760 / 7,610 |
| All output, not weighted, tokens a second | 23,000 / 21,980 | 21,670 / 19,560 |

- **The session scheduler met both goals, also in the last 20 minutes.** The run before the change had `silver` at 0.870 over the hour and 0.771 in the last 20 minutes, with the same users. That is one run of each, so we do not say that the change caused all of it.
- **More new `silver` families were never let in than in the run before the change:** 287 of 720, against 243 of 729. Two runs of one version have differed by 44 to 81 on this count. So this is not shown to come from the change, and not ruled out.
- **We chose the settings of the policy classes.** `gold`, `silver` and `bronze` have a quantum of 8000, 2000 and 1000, and stop at a prefill load of 1.0, 0.95 and 0.85: see [`policy-classes.yaml`](../simulation/schedulers/policy-classes.yaml). The run also had a decode limit for each class, which the router ignores in disaggregated serving. Nobody else has reviewed these settings. Policy classes refuse nobody, so when `silver` does not fit, all its turns wait, 60 seconds in the median, and none is on time.
- **Do not compare the two output rows with each other.** The first counts only tokens of turns that were on time, and counts a `gold` token twice and a `bronze` token half. The second counts every token once.
- **The session scheduler keeps its promises to those it lets in by turning others away.** Read the on-time shares together with the families that were never let in.
- **One run does not show much.** Five runs with these users, each with another version of the scheduler, gave `silver` 0.918, 0.888, 0.882, 0.927 and 0.919 in minutes 15 to 54. The last is the one in the table. In simulation a tiny change of one setting moves case B by as much: see [Where the numbers come from](#where-the-numbers-come-from). So this does not rank the versions.

[The scorer's guide](../scoring/README.md) explains the terms.
