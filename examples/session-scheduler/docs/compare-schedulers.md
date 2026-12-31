<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Compare schedulers

> [!WARNING]
> **Experimental.** Some cells wait for parts that do not exist yet. See [What is missing](#what-is-missing).

Dynamo can schedule agent sessions in several ways. This page shows how to run them in simulation on the same users, and how to see what each user got. You need no GPU.

> [!IMPORTANT]
> **Compare with a KV pool that all prefill workers share, such as Mooncake.** The session scheduler needs one. Without one, use another scheduler.

No scheduler here is best for every case. Start from what you need: promises to paying tiers, work done by agents that all count the same, or an equal slowdown for all.

## The schedulers

| Name | What it is made for | Knows tiers | Knows first-token and pace targets | Refuses users | Session room it counts |
| --- | --- | --- | --- | --- | --- |
| `m1`, the session scheduler | Keeping promises to paying tiers when not everybody fits | Yes | Yes | Yes, with a 429 | The shared KV pool, prefill and decode |
| `policy-classes` | Giving classes of requests a share of the prefill workers | Yes, as classes | First token only, to order a class | No | None |
| `thunderagent` | Keeping agent programs' KV on the GPUs while they use tools | No | No | No | GPU KV of the prefill workers |
| `duru` | Slowing every agent down by the same factor | No | No | No | The same as ThunderAgent |

> [!NOTE]
> **Corrected: earlier results for ThunderAgent and Duru were wrong, and the mistake was ours, not theirs.** Our simulation told both schedulers which prompt tokens were already cached, which the live router does not do for them, so it counted too little prefill work in progress. We also ran Duru with a `prefill_busy_threshold_frac` of 1.0, which made more users wait long. The simulation now follows the live router, Duru's threshold is 16, and every ThunderAgent and Duru row on this page was run again.

> [!IMPORTANT]
> **ThunderAgent and Duru run here outside what their authors describe.** ThunderAgent's guide covers aggregated workers and counts GPU KV only. These cells have separate prefill and decode workers and a shared KV pool. Neither team has reviewed the settings: they are ours. The session scheduler was tuned on these scenarios. ThunderAgent and Duru are not told any tier or target, so shares on target measure something they do not aim for. Repeat this note beside every table that you share.

So do not rank them, and do not judge them by one figure. On-time output per tier is the session scheduler's own goal, and equal slowdown is Duru's. Each also has a scenario near to what it is made for:

| Scheduler | Scenario to look at | What to read there |
| --- | --- | --- |
| `m1` | `b`: one promised tier does not fit | Turns on target per tier, with the users it did not serve |
| `policy-classes` | `a`: the promised tiers fit, best effort fills the rest | Turns on target per class, and all output |
| `thunderagent` | `more-agents-than-cache`: agents that wait for tools, with more KV than the GPUs hold | Turns finished an hour while all slots are full |
| `duru` | `small-and-large-agents`: short and long runs side by side | Slowdown at p90, and its evenness |

In commands, file names and tables, `m1` is the session scheduler.

**The files in `simulation/schedulers/` are not complete for a live router.** `run_suite.py` adds the latency targets to `policy-classes.yaml` (`slo_ttft_ms` and `slo_itl_ms` per class) and `calibration_path` to `duru.yaml`. Without targets, the classes have no deadline to order by. After you ran a cell, its folder has the complete `policy.yaml`: use that one, with `duru-calibration.json` on the router's disk and its path corrected.

Each scheduler has one policy file. Some rows of [`suites.yaml`](../simulation/suites.yaml) replace a value in it, and the table below names them. Do not tune a scheduler for one case.

| Scheduler | Policy file | What is not a default, and why |
| --- | --- | --- |
| `m1` | [`policy.yaml`](../kubernetes/base/policy.yaml) and its overlays, with the values that `suites.yaml` replaces | The tiers, the engine facts and the speed table. For the agents without tiers, one tier that may use all GPU KV |
| `policy-classes` | [`policy-classes.yaml`](../simulation/schedulers/policy-classes.yaml) | One class per tier: gold, silver and bronze have quantum 8000, 2000 and 1000, and `prefill_busy_threshold_frac` 1.0, 0.95 and 0.85, so lower tiers stop at a lower prefill load. We chose these values. The runner copies the cell's targets into it. For the agents without tiers, one class |
| `thunderagent` | [`thunderagent.yaml`](../simulation/schedulers/thunderagent.yaml) | Nothing: the setup of [its guide](../../../docs/fern/pages/use-cases/agents/thunderagent-program-scheduler.md) with default parameters. The guide's session affinity is left out, because replay cannot combine it with a classifier |
| `duru` | [`duru.yaml`](../simulation/schedulers/duru.yaml) | Four settings, listed next |

What we changed for Duru:

| Setting | Default | Here | Why |
| --- | --- | --- | --- |
| `prefill_busy_threshold_frac`: how much prefill work a worker may have before new turns wait in the router, in multiples of `max_batched_tokens` | None | 16 | Our choice, see below. Duru orders the turns that wait there. Without a threshold it still holds agents back, but few turns wait for a busy worker |
| `prefill_budget` | 512 | 65536 | The prefill workers' `max_batched_tokens` |
| `calibration_path` | A fixed cost per token | Step times from the cell's speed table | The session scheduler has the same table |
| `thunderagent.acting_token_weight`: how much of an idle agent's KV counts | 1 | 0.5 | Our choice, see below |

> [!IMPORTANT]
> **We chose Duru's weight by our measure, not by Duru's.** Of 0.01, 0.5 and 1, the value 0.5 gives the most output on target over cases A and B together (two seeds, tiers weighted 2, 1 and 0.5). In case A alone, 0.01 is slightly ahead. **By Duru's own goal, an equal slowdown, 0.01 is better than 0.5 in both cases**, and fewer users wait 10 minutes or more. With 0.5, four users who came at least 10 minutes before the end had no answer, over the four runs. For ThunderAgent we compared 0.01 and its default, 1, and the default is better by our measure. Show Duru's default and 0.01 next to 0.5.
>
> **We chose the threshold after we had seen results.** On case B with seed 59, the values 4, 16, 64 and none were level. Against 1.0, 16 leaves fewer users waiting 10 minutes or more and slows users more evenly, in cases A and B with both seeds. In three of those four runs it gives 3 to 5 % less output.

| Rows | Duru's weight | ThunderAgent's weight |
| --- | --- | --- |
| The gold, silver and bronze cases | 0.5 | 1, the default |
| `a-duru-defaults`, `b-duru-defaults` | 1, the default | - |
| `more-agents-than-cache`, `small-and-large-agents` | 1, the default | 1, the default |
| `*-light-idle` | 0.01 | 0.01 |
| `*-two-workers` | 1, or 0.01 with `-light-idle`. Duru also counts the decode worker (`capacity_override: 2`) | - |

The `-light-idle` rows suit a shared pool better: an idle agent's KV can wait in the pool, which neither scheduler can see. We took the weight, 0.01, from the sweep on cases A and B and added its rows before we ran these scenarios with a shared pool, but after earlier runs of them without one. We added the `-two-workers` rows and the session scheduler's share of GPU KV after we had seen results with the pool. Read each scheduler's defaults and its better setting side by side.

## Run one

From `examples/session-scheduler/simulation`:

```bash
python3 run_suite.py --suite short --scheduler thunderagent --cell b-s59.thunderagent \
  --inputs ./inputs --out ./out
```

`--scheduler` takes `m1` (the default), `policy-classes`, `thunderagent` or `duru`. A cell's name ends in its scheduler, except for `m1`. Leave out `--cell` to run every cell of the suite. Start with a short run: `--hours 0.33` simulates 20 minutes.

What is the same for all four: the users and when they come, the engines and their step times, the KV pool, and the retries. Only the policy file differs, and the policy class that each user sends, because `policy-classes` needs the tier as the class and the last two take one class.

Users wait for their answers before they go on. So a slow scheduler also gets fewer turns, and the same user can send more turns on one scheduler than on another.

**How long a turn can wait.** ThunderAgent lets a turn in without room once it has waited 1,800 seconds (`resume_timeout_seconds`). Duru does not use that limit and has none in time. It lets a turn in without room when its agent has been served too little for its work (`alpha`, 1 by default), however long that takes. So a wait under Duru can be longer than 1,800 seconds. The simulated users wait as long as it takes. A real client may give up first: on a cluster, set its read timeout above these waits, as [Run a case on a cluster](run-a-case-on-a-cluster.md#4-start-the-load-client) says.

## The scenarios

[`suites.yaml`](../simulation/suites.yaml) has them all, and `--dry-run` prints them with what each one waits for. [Commands for each figure](#commands-for-each-figure) says how to score them.

| Scenario | Rows | Schedulers |
| --- | --- | --- |
| Everything promised fits, best effort fills the rest | `a` | All |
| One tier does not fit, at several loads | `b-800`, `b`, `b-1600` | All |
| A small KV pool | `c` | All |
| Twice the workers and users | `a-4p4d` | All |
| A rush: all users arrive within 2, 10, 30 or 60 minutes | `rush-2`, `b`, `rush-30`, `rush-60` | All |
| A burst of one tier, early or late | `burst-*` | All |
| Users who leave without a word | `leaves*` | All |
| Long stays, with and without breaks | `long-*` | All |
| The top tier nearly fills the system | `gold-near-limit` | All |
| Looser targets | `*-8s-40ms` | All. ThunderAgent and Duru do not read targets, so only their score changes |
| Other wait limits, wrong hints | `b-wait*`, `b-longer-turns`, `*-hints*` | `m1` only: the others have no wait limit and read no hints |
| Wrong step times | `speed-table-*` | `m1` and `duru`. No inputs yet |
| Agents without tiers, more KV than the GPUs hold | `more-agents-than-cache*` | All |
| Agents without tiers, short and long runs | `small-and-large-agents*` | All |
| The top tier does not fit, a lost worker, 4 and 24 hours | `e-*`, `f-*`, `loses-*`, `*-4h`, `*-24h` | No inputs or no setting yet |

### Cases A and B

The tables cover turns sent in minutes 15 to 75 of a two-hour run. Each cell has two seeds, 53 / 59. On target means the first token within 2 s and at most 20 ms per token, or 8 s and 40 ms where the column says so. All these shares also count, as missed, the turns that users would have sent by then if they had not been waiting. [The schedulers](#the-schedulers) says what each one aims for: ThunderAgent and Duru are not told any tier or target.

**Case A: gold and silver fit, bronze fills the rest**

**Simulated. We chose the settings, and the teams behind ThunderAgent and Duru have not reviewed them. Both run here outside what their authors describe.**

| Scheduler | Gold on target | Silver on target | Silver at 8 s / 40 ms | Silver ms per token, median | Output, thousand tokens a second | Waited 10 minutes or more | Users never answered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Session scheduler, told 2 s / 20 ms | .986 / .988 | .986 / .987 | 1.000 / 1.000 | 17.4 / 17.4 | 25.8 / 25.7 | .154 / .103 | 2 / 3 |
| Session scheduler, told 8 s / 40 ms | .498 / .384 | .461 / .432 | .993 / .998 | 20.2 / 20.4 | 27.3 / 27.4 | .308 / .330 | 141 / 108 |
| ThunderAgent, default | .606 / .598 | .543 / .581 | .570 / .633 | 15.5 / 15.5 | 20.7 / 20.2 | .669 / .630 | 1 / 0 |
| ThunderAgent, light idle, 0.01 | .000 / .000 | .000 / .000 | .512 / .643 | 26.4 / 26.5 | 29.1 / 28.9 | .209 / .006 | 3 / 3 |
| Duru, default weight | .358 / .398 | .347 / .341 | .351 / .345 | 10.3 / 10.2 | 10.4 / 10.2 | .425 / .423 | 8 / 15 |
| Duru, 0.5, the file in this example | .568 / .549 | .541 / .565 | .549 / .574 | 15.0 / 15.0 | 18.8 / 19.1 | .346 / .333 | 7 / 10 |
| Duru, light idle, 0.01 | .000 / .001 | .000 / .000 | .535 / .634 | 26.3 / 26.3 | 29.1 / 28.8 | .205 / .151 | 2 / 3 |

The last column counts users who had no answer when the run ended, over the whole run. Everyone in it came after minute 75. For the session scheduler told 8 s / 40 ms, 139 of the 141 and 105 of the 108 were bronze, which it serves last. The users who waited 10 minutes or more there were all bronze too.

**Case B: silver does not fit**

**Simulated. We chose the settings, and the teams behind ThunderAgent and Duru have not reviewed them. Both run here outside what their authors describe.**

| Scheduler | Gold on target | Silver on target | Silver at 8 s / 40 ms | Silver ms per token, median | Output, thousand tokens a second | Waited 10 minutes or more | Users never answered (came in minutes 15 to 75) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Session scheduler, told 2 s / 20 ms | .993 / .994 | .806 / .773 | .856 / .800 | 18.0 / 17.9 | 23.4 / 23.4 | .185 / .229 | 223 / 215 (29 / 23) |
| Session scheduler, told 8 s / 40 ms | .034 / .039 | .025 / .032 | .995 / .989 | 24.5 / 25.2 | 27.5 / 28.0 | .027 / .063 | 1 / 4 (0 / 0) |
| ThunderAgent, default | .631 / .656 | .656 / .680 | .660 / .686 | 14.8 / 15.3 | 19.3 / 20.3 | .585 / .591 | 1 / 2 (0 / 0) |
| ThunderAgent, light idle, 0.01 | .001 / .000 | .000 / .000 | .998 / .996 | 25.3 / 26.6 | 28.0 / 28.6 | .000 / .000 | 1 / 3 (0 / 0) |
| Duru, default weight | .379 / .359 | .359 / .315 | .362 / .317 | 10.4 / 10.2 | 10.4 / 10.3 | .457 / .442 | 18 / 32 (0 / 0) |
| Duru, 0.5, the file in this example | .632 / .538 | .645 / .556 | .712 / .618 | 15.6 / 15.1 | 20.0 / 19.5 | .314 / .298 | 3 / 18 (0 / 0) |
| Duru, light idle, 0.01 | .001 / .000 | .000 / .000 | .996 / .983 | 25.4 / 26.6 | 28.0 / 28.7 | .000 / .000 | 3 / 7 (0 / 0) |

The last column counts the same over the whole run, and in brackets those of them who came in minutes 15 to 75. Most of the 223 and 215 users that the session scheduler told 2 s / 20 ms never answered came after minute 75: 187 and 185. It refused 220 and 209 of them with a 429. The other schedulers refuse nobody, so their users wait instead.

- **At 8 s / 40 ms the light settings do well in case B, and so does the session scheduler when it is told to aim there.** The light settings give the most output in both cases, and in case B none of their users waited 10 minutes. They beat the session scheduler's 2 s / 20 ms run at that looser target. Told 8 s / 40 ms, the session scheduler is level with them: it gets .995 / .989 of silver there, against .998 / .996 for ThunderAgent and .996 / .983 for Duru. In case A it is ahead: .993 / .998, against .512 / .643 and .535 / .634.
- **At 2 s / 20 ms the light settings miss almost every turn**, because they run at about 26 ms per token.
- **Whose settings these are.** We chose the light settings, Duru's 0.5 and its threshold of 16 after we had seen results. We tuned the session scheduler on these cases. Neither other team has reviewed our settings.
- **Rows.** `*-8s-40ms` tells the session scheduler 8 s / 40 ms, and `*-duru-defaults` gives Duru its default weight, with our threshold, prefill budget and step times. The suites have no row for the light settings in cases A and B: set `acting_token_weight` to 0.01 in the policy file. Policy classes are not in these tables: in simulation they [do not match a live run yet](#limits-of-the-simulation).
- **Where the rows come from.** All are our own runs of these cells. The session scheduler's 2 s / 20 ms rows can be checked against [`expected.json`](../simulation/expected.json), which holds its results only. Nothing in the repository confirms its 8 s / 40 ms rows, the rows of ThunderAgent and Duru, or any row of the next section, policy classes included: run the cells to check them.
- **Builds.** The session scheduler's 2 s / 20 ms rows are from a development build with this version's plugin code. Its 8 s / 40 ms rows here, and its rows in the next section, are from the version before, without the [change for best effort](how-it-works.md#after-a-start). The rows of ThunderAgent and Duru are from that version too, and the change does not touch them. Those of policy classes are from an earlier build. The [corrected simulation](#the-schedulers) changes nothing for a scheduler that asks which prompt tokens are cached, as the session scheduler and policy classes do: on case B with seed 59 the request records of both were the same with it, byte for byte.

**Live: case B on GPUs, seed 59**

**One live run each. We chose the settings, and the teams behind ThunderAgent and Duru have not reviewed them.** The cluster, model and targets are those of [Live runs on GPUs](how-it-works.md#live-runs-on-gpus).

| Scheduler | Gold on target | Silver on target | Silver at 8 s / 40 ms | Silver ms per token, median | Output, thousand tokens a second | Waited 10 minutes or more | Users never answered (came in minutes 15 to 75) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Session scheduler, told 2 s / 20 ms | .977 | .743 | .796 | 18.0 | 23.0 | .211 | 317 (287) |
| ThunderAgent, default | .701 | .660 | .666 | 15.6 | 20.1 | .605 | 0 (0) |
| Duru, 0.5, threshold 16 | .559 | .566 | .615 | 14.8 | 19.6 | .279 | 0 (0) |

- **The rows of ThunderAgent and Duru agree with the simulation,** to within .05 on target, 1% of output and 2 points of long waits.
- **The session scheduler's silver is about .03 lower than simulated,** .743 against .773. Its gold and its output are within about 2%, and the share of users who waited 10 minutes is within 2 points. Many more new silver users were never served than in the simulation: 287 against 23. The live run before this one had silver at .700.
- **Turns sent, without the turns that waiting users would have sent:** gold and silver were on target for .977 and .912 on the session scheduler, .967 and .968 on ThunderAgent, and .867 and .878 on Duru. So ThunderAgent serves well those it lets run, and makes others wait. The session scheduler refuses some new silver users instead: 287 of 720 were never served.
- **The live runs last 75 minutes and then finish what is waiting,** so the last column cannot be compared with the two-hour simulated runs.
- **Each row is one run.** The difference on silver between the session scheduler and ThunderAgent is within what one run can show. The one on gold is not.
- **The three runs were hours apart, on three builds.** The session scheduler ran on a development build with this version's plugin code, ThunderAgent on an earlier one, and Duru on the version published before this one. ThunderAgent's clock changed after its run, which is not meant to change anything on a live router. ThunderAgent ran without the session affinity of its guide, as in simulation. Policy classes with the same users are in [Live runs on GPUs](how-it-works.md#case-b).


### Agents without tiers

These two scenarios have no tiers, no targets and nobody to turn away, so the session scheduler has no promise to keep. Its part is only to show what it costs or gains there. All four schedulers get the same fixed list of agent runs, on one prefill and one decode worker with a shared KV pool.

The slowdown needs one more run, where each agent has the system to itself. That row, `small-and-large-agents-alone`, is only in the comprehensive suite, and the command for the short suite's schedules does not make its schedule. From `examples/session-scheduler/simulation`, with [the traces](../simulation/README.md#make-the-schedules) in place:

```bash
python3 make_schedules.py --traces traces --inputs inputs agents-48-small-large-longer-alone-s59
python3 run_suite.py --suite comprehensive --scheduler policy-classes \
  --cell small-and-large-agents-alone-s59.policy-classes --inputs ./inputs --out ./out
```

This cell simulates about 385 hours, because the agents run one after another. It took us about 10 minutes.

Then compare the runs you have:

```bash
cd ../scoring
python3 experience.py agents ../simulation/out/small-and-large-agents-s59 \
  ../simulation/out/small-and-large-agents-s59.duru \
  --alone ../simulation/out/small-and-large-agents-alone-s59.policy-classes
```

Slowdown is the time an agent has a request in progress, waiting in the router included and tools not, divided by the same time when it runs alone.

Each cell has two seeds, 53 / 59.

**Simulated. We chose the settings, and the teams behind ThunderAgent and Duru have not reviewed them. Both run here outside what their authors describe.**

| Scheduler | `more-agents-than-cache`: turns an hour while all slots are full | `small-and-large-agents`: slowdown at p90 |
| --- | --- | --- |
| `m1` | 7,897 / 7,938 | 4.69 / 4.46 |
| `policy-classes`, one class | 8,500 / 8,476 | 5.36 / 5.57 |
| `thunderagent`, default | 2,375 / 2,324 | 16.75 / 15.44 |
| `thunderagent`, light idle, 0.01 | 7,895 / 7,989 | 4.45 / 4.65 |
| `duru`, default weight | 2,089 / 1,927 | 17.99 / 18.31 |
| `duru`, light idle, 0.01 | 8,032 / 8,058 | 4.15 / 4.01 |

**The session scheduler does not lead here.** Normal routing with one class finishes the most turns, and Duru with the light setting has the lowest slowdown at p90. We chose the light settings after we had seen results. Policy classes [do not match a live run yet](#limits-of-the-simulation), so do not decide on their row.

- **Holding agents back, not routing.** With one worker of each kind there is no choice of worker.
- **`*-light-idle`** counts an idle agent for 1 % of its KV in ThunderAgent and Duru. By default they count it in full, against the GPUs only, although the pool could hold it.
- **`small-and-large-agents-with-queue`** gives normal routing the same queue threshold as Duru, 16. It tells Duru's gain from the threshold's. Its slowdown at p90 is 5.17 / 5.31, close to normal routing without a threshold. So the lower slowdown of Duru with the light setting comes from Duru, not from the threshold.

### Reading a rush

Nobody can serve everyone in a rush. More users come at once than the prefill workers can read prompts for. So do not ask whether all were served. Ask:

| Question | Where to look |
| --- | --- |
| How well are the users treated that it takes? | Turns on target during the rush and after it. For the session scheduler, the admitted view |
| How fast does it say no? | The refusals of the session scheduler, and how long a refused user kept trying until it got in |
| How long until the first answer? | "Wait until first answer, new users", for every scheduler. It runs from a user's very first try and includes the time it was refused. The other three refuse nobody, so their users wait instead |
| How quickly does it recover? | The same figures in later windows, against the last ones of the run |

Give the window with `--minutes`, for example `0-10`, `10-20` and `60-75`, and compare the output on target of each with the steady level. Each length of rush has its own draw of users, with the same mix. So compare the schedulers within one row, not user by user between rows.

## See what users got

`experience.py` reads the request and refusal records, which every scheduler writes. It counts the same way for all of them.

```bash
cd ../scoring
python3 experience.py run ../simulation/out/b-s59 --minutes 15-75
python3 experience.py compare ../simulation/out/b-s59 ../simulation/out/b-s59.thunderagent --minutes 15-75
python3 experience.py user ../simulation/out/b-s59 cp000012
```

| Command | Shows |
| --- | --- |
| `run` | A table per tier, and the users with the worst time. With the session scheduler's logs, also what held them |
| `compare` | The same table side by side, how many users had a shorter or longer wait than on the first run, and who lost or gained most. It takes two runs or more |
| `agents` | Work done and slowdown, for the scenarios without tiers |
| `user` | Everything that happened to one user, in order |

Read these together:

| Figure | Why |
| --- | --- |
| Users never served, and users refused | A scheduler that turns people away looks good for those who got in. Refused users are in every figure here, and their wait runs to the end |
| Share of users who waited 10 minutes or more for a turn | A scheduler that refuses nobody can still leave users stuck after their first answer. Read it with the two figures above |
| Share of offered turns on target | The promise as the user sees it, from when the turn was first sent. In a class without a first-token target, a turn that never got an answer counts as missed. `score.py` leaves such turns out |
| Output of all turns | Whether the promise was paid for with work left undone |
| Longest wait once served | A wait in the middle of a task |
| Prompt tokens computed again | Work that is repeated because the KV was gone |
| Slowdown, and its evenness | How much longer users took than on an idle system, and whether some paid for others. Evenness is 1 when all are slowed alike. All being equally late is also even, so read it beside the slowdown |

[`score.py`](../scoring/README.md) judges a run against its promises. For another scheduler, give it the cell's `promises.yaml`, which holds the tiers and targets of the same cell on the session scheduler, and leave out `--scheduler-logs`:

```bash
python3 score.py --policy ../simulation/out/b-s59.duru/promises.yaml \
  --requests ../simulation/out/b-s59.duru/requests.jsonl \
  --refusals ../simulation/out/b-s59.duru/refusals.jsonl \
  --schedule ../simulation/out/b-s59.duru/schedule/schedule.json \
  --minutes 15-75 --out ../simulation/out/b-s59.duru/score
```

Its admitted views stay empty, because only the session scheduler lets users in. For the session scheduler, show offered and admitted turns side by side.

### Commands for each figure

These are the figures to compare for cases A and B:

| Figure | Where to read it |
| --- | --- |
| Gold and silver on target | "On-time share of turns offered and owed" in `score.md`, from the command above. It needs `--schedule`: without it, turns that users would have sent by then are not counted |
| Silver at 8 s / 40 ms | The same line, with the looser targets in the promises: see below |
| Silver ms per token, median | "Token ms", the first value, in `score.md` |
| Output, thousand tokens a second | "All tokens a second", all tiers, in `score.md` |
| Waited 10 minutes or more | `experience.py run <cell> --minutes 15-75` |
| Users never answered | "Users never served" of `experience.py run <cell>` without `--minutes`, for the whole run |

To score the same run at 8 s / 40 ms, change the two targets in a copy of its promises. This changes only the score, not what the scheduler was told:

```bash
sed -e 's/slo_ttft_ms: 2000$/slo_ttft_ms: 8000/' -e 's/slo_itl_ms: 20$/slo_itl_ms: 40/' \
  ../simulation/out/b-s59.duru/promises.yaml > ../simulation/out/b-s59.duru/promises-8s-40ms.yaml
python3 score.py --policy ../simulation/out/b-s59.duru/promises-8s-40ms.yaml \
  --requests ../simulation/out/b-s59.duru/requests.jsonl \
  --refusals ../simulation/out/b-s59.duru/refusals.jsonl \
  --schedule ../simulation/out/b-s59.duru/schedule/schedule.json \
  --minutes 15-75 --out ../simulation/out/b-s59.duru/score-8s-40ms
```

A cell that was told 8 s / 40 ms, such as `b-8s-40ms-s59`, has those targets in its own `promises.yaml`. To score it at 2 s / 20 ms, use the `promises.yaml` of `b-s59`.

## Example: one user's timeline

The scorer has a small made-up run that you can use now, without a simulator:

```console
$ python3 experience.py user example cp000001
cp000001000000:made-up:session:root, silver, 3 turns

    1.08 min  main                     turn 1: sent
    1.08 min  main                     scheduler: got a seat (admit)
    1.09 min  main                     turn 1: first token after 0.6 s, 8,000 prompt tokens, 0 from cache
    1.34 min  main                     turn 1: done, 1,000 tokens at 15.0 ms
    1.50 min  main                     turn 2: sent
    1.51 min  main                     turn 2: first token after 0.7 s, 9,000 prompt tokens, 8,000 from cache
    1.76 min  main                     turn 2: done, 1,000 tokens at 15.0 ms
    2.00 min  main                     scheduler: lost its seat (cycle)
    2.08 min  main                     turn 3: sent
    7.15 min  main                     scheduler: got a seat (admit)
    7.17 min  main                     turn 3: first token after 305.0 s, 10,000 prompt tokens, 1,000 from cache, 8,000 computed again
    7.42 min  main                     turn 3: done, 1,000 tokens at 15.0 ms
```

This user was served twice, gave its seat to somebody else, and then waited five minutes. The KV was gone by then, so 8,000 tokens were computed a second time. An average over all users would not show it. Lines that start with `scheduler:` need the session scheduler's logs.

## Limits of the simulation

- **Policy classes do not match a live run yet.** Mark their results that way, and do not decide on them. For both schedulers on the same GPUs, see [Live runs on GPUs](how-it-works.md#live-runs-on-gpus).
- **Disaggregated serving with a shared pool.** Here ThunderAgent and Duru run on the prefill workers. They do not manage decode, and they do not count the pool.
- **Engine priority.** Simulated engines run requests in the order they arrive, so Duru's option to send a priority to the engine has no effect.
- **Duru and earlier answers.** A trace has no token IDs for answers. Duru sees how many tokens an answer has so far, but gives no cache credit for them in the next turn.
- **Session affinity.** Replay does not combine it with a request classifier, so ThunderAgent and Duru run without it. They send a session back to its worker themselves.
- **No review yet.** Ask the authors of the other schedulers to check their settings before you publish a comparison.

## What is missing

Some cells of the comprehensive suite wait for a setting, a schedule or a table. [The suite's guide](../simulation/README.md#what-is-missing) has the list. All cells of the short suite can run once you have [made the schedules](../simulation/README.md#make-the-schedules).
