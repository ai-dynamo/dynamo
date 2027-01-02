<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Planner Gym

**Experimental.** Compare LLM inference autoscaling policies with NVIDIA Dynamo's
CPU replay simulator, or benchmark existing OpenAI-compatible deployments with
[AIPerf](https://github.com/ai-dynamo/aiperf). The Python package is named
`autoscaling_arena`.

The Gym has two parts:

- The **[Autoscaling Gym](#autoscaling-gym)** is a fixed benchmark. Seven planners
  replay the same 60 traces in simulation, 30 on aggregated and 30 on
  disaggregated serving, under the same GPU ceiling, and are ranked by goodput
  per GPU.
- **[Match Configs](#start-here)** compare autoscalers on your own workload,
  model, engine, hardware model, and service-level objectives (SLOs): Dynamo
  Planner, a Python KEDA/HPA policy port, reactive scaling, fixed capacity,
  [Dynamo-MPC and Dynamo-Agent](#dynamo-mpc-and-dynamo-agent). The report ranks
  SLO-qualified requests per second per average allocated GPU. It also reports
  latency, the fraction of requests meeting the SLO, GPU-hours, and scaling
  activity.

The KEDA entry models controller behavior; it does not deploy Kubernetes or a
live KEDA controller. Simulation estimates performance and does not replace
validation on a serving deployment.

## Autoscaling Gym

Seven planners replay the same 60 traces in simulation, 30 on aggregated and 30 on
disaggregated serving, under the same GPU ceiling. The result is an interactive
leaderboard of all 420 runs, ranked by **goodput per GPU**: one self-contained
HTML report that works offline.

**Open it:** [`leaderboards/60traces/index.html`](leaderboards/60traces/index.html)
from a local checkout, in any browser. [More ways to open it](#open-the-leaderboard).

![Overview tab under the Dynamo Hub header: the leader of each serving topology and, for every planner, its places on the 30 traces and its mean rank](docs/images/leaderboard/overview.png)

The Overview tab:

1. **Back to the Dynamo Hub.** Every page opens with the hub's header. "All
   dashboards" under it, and the Dashboards tab of the header, lead to the
   dashboards of the [Dynamo Hub](https://ai-dynamo.org/#dashboards).
2. **Six tabs.** Each is a standalone page of the same report.
3. **Theme.** Light or dark; the browser keeps the choice.
4. **How to read.** Opens the notes folded at the end of the page: the terms,
   the ranking rules and the planner notes.
5. **Leader** of each serving topology, with its mean rank. The tiles beside
   them count the traces and the results. Only results that pass validation
   are scored: 420 of 420.
6. **Place on a trace.** One bar per planner: the number of traces on which it
   placed first to fifth, or sixth and lower, by goodput per GPU, the darkest
   part for first. A tie counts at its average place, rounded half down. Hover
   a part for the counts.
7. **Mean rank** of every planner; lower is better. It orders the rows.
8. **Opens the full leaderboard** of that topology.
9. **All numbers.** The table behind a chart, folded under it. Here: place,
   mean rank, wins, mean good rate, completed runs and the number of traces at
   each place.

Below the two cards the Overview plots
[goodput per GPU against good rate](#goodput-per-gpu-against-good-rate) for
each topology.

The content of a page is a centered column, at most 1,240 px wide. A narrower
window stacks what stands side by side, and a heatmap wider than its card
scrolls inside it.

The marks †, ‡, §, ¶, ‖ and # by a planner's name point to its note in the
Planners block of a page: what the planner is, as in the table below. †, ‡, ¶
and ‖ also say that the settings of Dynamo-planner, Dynamo-MPC, KEDA and
Reactive were selected per trace, on that trace (in-sample), and # that
Dynamo-RL was trained on replays of these traces (in-sample as well); see
[Current standings](#current-standings).

| Planner | What it is |
| --- | --- |
| Dynamo-planner † | The Planner built into Dynamo, with its load-based and throughput-based scaling policies. It runs its own planner configuration for each trace ([details](leaderboards/60traces/per-case-planner-config/README.md)) |
| Dynamo-MPC ‡ | A model predictive controller. At every step it forecasts the arrival rate and predicts TTFT and ITL of the candidate fleets with a performance model of the engines over a horizon that covers the cold-start delay. By default it takes the fleet with the most requests within the latency objectives per GPU-second. It runs its own settings for each trace, which can ask instead for the smallest fleet whose predicted latency stays within a target, or the closest one when none does, and can switch scaling up, down or both off ([details](docs/mpc.md)) |
| Dynamo-Agent § | Uses the open decision model KnowLine-31B to make every scaling decision directly: from the measured serving outcomes, the model chooses the next fleet among the feasible options ([details](docs/dynamo-agent.md)) |
| Dynamo-RL # | One scaling policy for all traces, learned offline by reinforcement learning: a neural network reads the measured load, queues, latency and fleet and chooses how many workers to add or remove. It is mixture-of-experts-like, trained on the replays of the best planner of each trace, and has no settings per trace ([details](docs/rl.md)) |
| Static | Keeps the original fleet for the whole trace; the baseline |
| KEDA ¶ | Port of the KEDA/HPA scaling policy. It runs settings selected for each trace ([details](leaderboards/60traces/per-case-planner-config/README.md)) |
| Reactive ‖ | Reactive scaling policy. It runs settings selected for each trace ([details](leaderboards/60traces/per-case-planner-config/README.md)) |

These are the names on the leaderboard. Saved runs keep the labels they were
recorded with: `Dynamo`, `cloudAI-MPC` and `KnowLine-31B`.

This directory holds the leaderboard and everything that produces it: the replay
runners, the planners, Dynamo-Agent's serving and GPU campaign tools,
result import, analysis and the page builder.

### What each tab answers

| Tab | Question it answers | What you can do there |
| --- | --- | --- |
| Overview (above) | Who leads each serving topology? | Compare mean ranks and the places behind them; see [goodput per GPU against good rate](#goodput-per-gpu-against-good-rate) for both topologies; read the scoring rules under "How to read" |
| [Aggregated, Disaggregated](#aggregated-and-disaggregated) | How do the planners rank on one topology, and on each trace? | Switch between all, throughput and latency traces; see [goodput per GPU against good rate](#goodput-per-gpu-against-good-rate) for the view or for one trace; compare the planners on every trace in a heatmap; search traces; open any trace's details |
| [Latency & SLO](#latency--slo) | Did a planner serve within the latency objectives? | Scan 420 color-flagged cells, by the worst of three signals or by one of them; open the diagnosis of a red result |
| [Datasets](#datasets) | What is each trace, and what serves it? | See every trace's load over time, SLO, engine configuration and GPU limits; filter by topology, regime or name; read the GPU policy |
| [Traces](#traces) | What happened on one trace, and when? | Read every metric of the seven planners; zoom into their queue, latency, workers and GPUs over time |

### The ranking rules

- **Goodput per GPU** is the score of one planner on one trace: requests per
  second that met both latency objectives, divided by the average number of
  simulated GPUs over the trace. Higher is better.
- **Rank per trace.** The seven planners are ranked 1 to 7 by that score. Exact
  ties share the average rank and split the win.
- **Mean rank** over the traces of a topology orders the leaderboard. Lower is
  better and every trace has equal weight. Only traces that all seven planners
  completed count; today that is all 30 per topology.
- **Good rate** is the share of attempted requests that met both objectives.
  It is reported next to the rank and is not part of it.
- **Same GPU ceiling for everyone.** Each trace allows the original Static GPU
  allocation plus 3 × the largest per-worker GPU cost. Every planner starts
  with the original fleet and Static keeps it. Active, starting and draining
  workers all count against the ceiling. GPU hours are simulated serving GPUs;
  the physical GPUs that run Dynamo-Agent's model are not included.

A trace ID such as `A-HT-S03` reads: serving topology (`A` aggregated, `D`
disaggregated), regime (`HT` throughput-focused, `LC` latency-focused), then the
initial deployment (`S01`–`S10` start with 2 workers, `L01`–`L05` with 16). The
regime sets the latency objectives:

| Regime | Traces | TTFT objective | ITL objective |
| --- | --- | ---: | ---: |
| HT · throughput | S01–S07, L01–L03 | 2,000 ms | 50 ms |
| HT · throughput | S08–S10, L04–L05 | 5,000 ms | 50 ms |
| LC · latency | S01–S07, L01–L03 | 500 ms | 15 ms |
| LC · latency | S08–S10, L04–L05 | 1,500 ms | 15 ms |

TTFT is time to first token and ITL is the request-mean inter-token latency.
The [trace inventory](docs/traces-60.md) lists the dataset behind each trace,
and the [Datasets tab](#datasets) shows each trace's load, engines and GPU
limits.

### Reading each tab

The figures below follow one trace, `A-HT-S03`, through the tabs. The two
figures of the Latency & SLO tab show disaggregated serving and `D-HT-S03`,
the trace of the same dataset there. All figures show the light theme in a
window 1,280 px wide.

#### Aggregated and Disaggregated

One tab per serving topology, with the same layout. Aggregated workers do both
prefill and decode; disaggregated serving has a prefill pool and a decode pool.

![Aggregated tab: the regime switch, the tiles of the view and the leaderboard, a bar per planner of its places on the 30 traces](docs/images/leaderboard/topology-ranking.png)

1. **Regime switch.** All 30 traces, the 15 throughput-focused ones or the 15
   latency-focused ones. The tiles, the leaderboard and the two charts below
   it follow the switch.
2. **Traces compared.** The traces every planner completed. Only these are ranked.
3. **Place on a trace.** The bars of the Overview: the traces on which the
   planner placed first to fifth, or sixth and lower.
4. **Mean rank** orders the rows.
5. **Wins.** Traces on which the planner had the best score; a tie splits the win.
6. **Mean good rate** on the same traces. Read it with the rank: here
   Dynamo-Agent meets the objectives more often than Reactive and is sixth, a
   place below it, as it uses more GPU hours.
7. **All numbers.** The leaderboard as a table.

Below the leaderboard the tab plots
[goodput per GPU against good rate](#goodput-per-gpu-against-good-rate). A
heatmap of every planner on every trace follows it.

![Aggregated tab: a heatmap of the goodput per GPU of every planner on every trace, as a percentage of the best planner on the trace](docs/images/leaderboard/topology-cases.png)

1. **Search** by trace ID or dataset, or show only traces with pending or failed runs.
2. **Color.** Goodput per GPU as a percentage of the best planner on the
   trace, in six steps. The best planner is the darkest and reads 100.
3. **Trace.** One column per trace, grouped by regime and initial deployment.
   Hover its ID for the requests, the length, the objectives, the starting
   fleet, the GPU ceiling and the worker bounds. A click opens the trace's
   details: the same facts, each planner's score, goodput, good rate, mean
   TTFT and ITL, P99 TTFT, GPU hours and SLO status, Dynamo-Agent's model
   decisions and decision latency, the simulation's wall time and memory, the
   fingerprints of the source results, and a link to the trace in the Traces tab.
4. **Planner.** One row per planner, in the order of the leaderboard. Hover a
   cell for that run's goodput per GPU, rank, good rate and GPU hours. A click
   opens the trace's details with the planner's row marked.
5. **All numbers.** Goodput per GPU of every run, in requests per second per
   GPU; the best of a trace is highlighted.

The tab ends with the planner notes, the GPU policy and the folded reading
notes. The GPU policy is a chart: one bar per group of fleets, from Static's
GPUs to the ceiling.

#### Goodput per GPU against good rate

The rank compares goodput per GPU only, and a planner can raise that score by
serving fewer requests within the objectives. This chart sets one against the
other. It is on the Aggregated and Disaggregated tabs, below the
leaderboard, and follows the regime switch. The Overview has it for each
topology over all 30 traces, with the means alone and without the trace
selector.

![Aggregated tab: goodput per GPU against good rate of the seven planners on 30 traces, with the Pareto front of their means and the means in a table](docs/images/leaderboard/pareto.png)

1. **Trace selector.** All traces of the view, or one of them.
2. **Planners.** One color per planner, as in the Traces tab. A button takes
   its planner out of the chart, the front and the table, and puts it back.
3. **Vertical axis.** Goodput per GPU as a percentage of the best planner on
   the same trace: the planner that is first on a trace is at 100% on it.
4. **Horizontal axis.** Goodput as the share of the trace's requests that were
   served within both objectives, which is the good rate. Both axes end at
   100% and start under the lowest value shown.
5. **Planner mean.** A small dot is one planner on one trace. A large, named
   dot is a planner's mean over the traces shown. Up and right is better. Of two
   means closer than a dot, the one on top is drawn smaller.
6. **Pareto front.** The ringed means: no other planner shown is at least as
   good on both axes and better on one. A line joins them; a front of one
   planner is its ring alone. Every other mean is matched or beaten on both
   axes by a ringed one.
7. **Table.** The means in numbers, each with a bar, and whether each is on
   the front. It is beside the chart in a wide window and below it in a narrow
   one.

With one trace selected, the large dots are the planners on that trace, the
front is taken over them, and the table adds goodput in requests per second and
goodput per GPU. Hover a dot for its planner, its trace and its values. The
means cover the traces that all seven planners completed, as the ranks do, so a
planner's mean on the horizontal axis is its mean good rate in the
leaderboard.

On aggregated serving one mean is on the front: Dynamo-RL's, with 68.0% of
the requests at 98.2% of the best goodput per GPU. On disaggregated serving
two means are on it: Dynamo-planner's with 75.5% of the requests at 99.3% of
the best goodput per GPU, and Dynamo-Agent's with 77.3% at 84.5%.

#### Latency & SLO

A planner can score well and still miss its objectives. This tab shows, for all
420 results, how many requests met the objectives and how far the mean latency
is from them. It opens with the counts per color and the objectives, followed
by the filters, the color key and one heatmap per topology. The figure shows
the tab down to the heatmap of disaggregated serving.

![Latency & SLO tab: the results by color for each topology, the SLO limits, the choice of what colors the cells, and the heatmap of disaggregated serving with one cell per planner and trace](docs/images/leaderboard/latency.png)

1. **Results at a glance.** One bar per topology: its results by flag.
2. **SLO limits.** The TTFT and ITL objectives of each regime and group of traces.
3. **Color by.** The flag of a result ("Alert"), or one of its three checks:
   good rate, mean TTFT or mean ITL against the objective, with the value in
   the cell. Beside it are the regime switch and a search by trace ID or
   dataset.
4. **Color key** of the view. The flag is the worst of the three checks, by
   the rules below; colored by flag, a red cell carries a "!".
5. **Planner.** One row per planner; a cell is that planner on one trace.
   Hover a cell for good rate, mean TTFT and mean ITL. A click opens the
   trace's details, as does the trace ID above its column.
6. **Diagnose.** A red result with a saved diagnosis has a folded corner and
   is named under its chart. Its cell or its name opens the diagnosis: the
   result explained from the saved queue and fleet history of that run.
7. **All numbers.** The table of the heatmap: good rate, mean TTFT and mean
   ITL of every result. The badge is the mean divided by the objective:
   `24.68×` is a mean TTFT of 49,350.4 ms against an objective of 2,000 ms.

| Flag | Rule |
| --- | --- |
| Red | Good rate below 20%, or mean TTFT or mean ITL at least 5 × its objective |
| Yellow | Not red, and good rate at most 50% or a mean above its objective |
| No alert | Good rate above 50% and both means within their objectives |

"No alert" does not mean that every request met its objectives.

<img src="docs/images/leaderboard/diagnosis.png" width="620" alt="Diagnosis of Static on D-HT-S03: good rate, queue peaks and the fleet it kept">

The button at the end of a diagnosis opens the trace's details.

#### Datasets

What every planner is given. The 60 traces are grouped by their 11 datasets,
with one card per trace: its load over time, its SLO and, folded under
"Engine and GPUs", the engines that serve it and the GPUs a planner may use.
The tab opens with a line that spells out a trace ID. After the datasets it
states once what all 60 traces share: the model, the router, the system, the
backend, the engine arguments and the runtime settings. "How to read a trace"
at the end of the page explains the trace IDs, the load chart and the GPU
policy.

![Datasets tab: the filters and two traces of Azure 2024 Conversation, each with its load over time, SLO, engine and GPUs](docs/images/leaderboard/datasets.png)

1. **Filters.** Topology, regime, and a search by trace ID or dataset; here
   `HT-S03` leaves two traces of one dataset. The line below counts the traces
   and datasets shown.
2. **Trace.** The trace ID opens the trace in the Traces tab. The badges name
   its topology, regime and initial deployment.
3. **Load over time.** Arriving requests per second, the series of the first
   chart in the Traces tab, with a dot at the peak. Below it: requests, length,
   mean rate and peak rate.
4. **SLO.** The TTFT and request-mean ITL objectives of the trace.
5. **Engine.** For each worker pool, the settings that differ between traces
   or pools: GPUs per worker, TP, Attention DP and MoE TP / EP. A disaggregated
   trace has one line for prefill and one for decode. The figure shows
   "Engine and GPUs" unfolded.
6. **GPUs.** Static's fleet, the ceiling worked out from it (`40 = 16 + 3 × 8`),
   the minimum, and the worker bounds of each pool.

The peak rate is the highest full time bucket of the chart; a shorter last
bucket is drawn and not counted. The engine settings are those of each trace's
base config, `configs/60traces/<trace>.yaml`, saved as `inputs/engines.json`
and checked by the build against the saved Static replays
([report details](leaderboards/60traces/README.md#datasets-tab)).

#### Traces

One trace at a time: every metric of the seven planners, then their behavior
while the trace replayed. A trace's details in the other tabs link here, and the
address names the trace (`traces.html#A-HT-S03`), so a view can be shared.

![Traces tab: the trace picker, the trace's facts and its leaderboard as bars, with the table of every metric unfolded](docs/images/leaderboard/trace-table.png)

1. **Trace picker.** The 60 traces by topology and regime; the arrows step through them.
2. **Trace facts.** Serving, length, requests, objectives and GPU allowance.
   Hover the allowance for the fleet and the worker bounds.
3. **Goodput per GPU** ranks the planners on this trace. Its bar is the share
   of the best planner.
4. **Good rate** of the trace's requests. A value next to a limit of the SLO
   flag is written with enough digits to tell it from the limit: the 49.97%
   of the figure is 50.0% at one decimal.
5. **Average GPUs** against the GPU ceiling, with a line at Static's GPUs.
6. **Latency.** Mean TTFT and mean ITL as multiples of the objective, with a
   line at the objective.
7. **All numbers**, unfolded in the figure, adds goodput, GPU hours, P95 and
   P99 TTFT, P95 end-to-end latency, scaling activity and SLO status. The
   badges are multiples of the objective. Scale events are changes of a pool's
   worker count; oscillations are reversals, a pool scaled one way and then
   back. The SLO status is the flag of the Latency & SLO tab.

On this trace Dynamo-MPC serves 80.1% of the requests within the objectives
with 21.0 GPUs on average and is first. Dynamo-RL serves 80.2% with 21.1 GPUs
and is second, KEDA 77.4% with 20.6 GPUs and is third, Dynamo-Agent 87.2%
with 23.6 GPUs and is fourth, and Reactive 84.8% with 23.5 GPUs and is fifth.
Dynamo-planner keeps the starting fleet of 16 GPUs, as Static does, and both
serve 50.0%.

![Traces tab: arrivals, queue, latency, cache use, workers and GPUs of every planner over the time of the trace](docs/images/leaderboard/trace-behavior.png)

1. **One line per planner.** The checkboxes hide and show planners. Pointing
   at a planner here or in the leaderboard brings its lines out.
2. **Zoom and move.** Scroll over a chart to zoom around the pointer. Drag to
   pick a period, or choose "Drag to move" to slide along the trace; Shift swaps
   the two. The buttons and the arrow, `+`, `-` and `0` keys do the same, and a
   double-click returns to the whole trace.
3. **Value axes** fit the period shown, or the whole trace when the box is
   cleared. A log scale is available for queue and latency.
4. **The whole trace**, with the period shown as a window to drag or resize.
5. **Objectives.** Dashed red lines mark the TTFT and ITL objectives, and the
   GPU ceiling on the last chart.
6. **Hover** for every planner's value in that time bucket.

The charts share one time axis: arriving requests, requests in queue, TTFT, ITL,
KV cache utilization, ready workers (prefill and decode separately on
disaggregated serving) and provisioned GPUs. A chart of prefix cache reuse
appears only for a run that recorded it; no run of the current results did.
Each point is a mean over a time bucket, and a trace has at most 600 points:
5 seconds to 20 minutes each, by trace length. The six hours shown explain the
table above: Reactive holds 3 workers, KEDA, Dynamo-MPC and Dynamo-RL hold 3
for most of the time, with Dynamo-MPC and Dynamo-RL between 2 and 4,
Dynamo-Agent moves between about 2 and 4.5, and Dynamo-planner and Static stay
at 2 while their ITL is above the 50 ms objective in most buckets.

### Current standings

The runs of Dynamo-planner, KEDA, Reactive and Static, 60 each, were replayed
on 2026-12-07 (UTC) on this tree. Dynamo-planner, KEDA and Reactive ran each
trace with its own settings ([how they reproduce](docs/reproducibility.md)).
Dynamo-MPC's 60 runs were replayed on 2026-12-10 (UTC) on this tree, each
trace with its own settings
([per-trace settings](docs/mpc.md#per-trace-settings-for-the-60-traces),
[Dynamo-MPC's row](docs/reproducibility.md#dynamo-mpcs-row)).
Dynamo-Agent's 60 runs were replayed on 2026-12-05 and 2026-12-06 (UTC) on
this tree, with its one configuration
([Dynamo-Agent's row](docs/reproducibility.md#dynamo-agents-row)).
Dynamo-RL's 60 runs were replayed on 2026-12-30 (UTC), with its one policy
([Dynamo-RL's row](docs/reproducibility.md#dynamo-rls-row)).
All 420 runs used the same simulator build, and every planner completed all
30 traces of each topology.

These tables are those of the report pages and of
[leaderboard-summary.csv](leaderboards/60traces/leaderboard-summary.csv). The
runs behind them are in
[aggregated-runs.csv](leaderboards/60traces/aggregated-runs.csv) and
[disaggregated-runs.csv](leaderboards/60traces/disaggregated-runs.csv).

The configuration of Dynamo-planner, KEDA, Reactive and Dynamo-MPC for a trace
was selected on that trace, by the score that ranks it, so their ranks are
in-sample. Dynamo-Agent runs one configuration on all 60 traces. Dynamo-RL
runs one learned policy on all 60 traces; the policy was
[trained on replays of these traces](docs/rl.md#training), so its ranks are
in-sample as well. The
[per-case record](leaderboards/60traces/per-case-planner-config/README.md)
lists every configuration of Dynamo-planner, KEDA and Reactive, how it was
selected, and the ranks of the three planners with their default settings.
[Dynamo-MPC's guide](docs/mpc.md#per-trace-settings-for-the-60-traces)
describes how its settings were selected.

**To do: optimize every planner per trace.** Dynamo-planner, KEDA, Reactive
and Dynamo-MPC run a configuration optimized for each trace:
[dynamo-planner-config.json](configs/60traces/dynamo-planner-config.json),
[keda-config.json](configs/60traces/keda-config.json),
[reactive-config.json](configs/60traces/reactive-config.json) and
[dynamo-mpc-config.json](configs/60traces/dynamo-mpc-config.json).
Dynamo-Agent needs the same per-trace optimization before the comparison is
like for like. Dynamo-RL has no settings per trace, and Static keeps the
original fleet and has nothing to tune.

#### Aggregated serving, 30 traces

| Position | Planner | Mean rank ↓ | Wins ↑ | Mean good rate ↑ | Simulated GPU-hours |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Dynamo-RL | 2.517 | 9.67 | 67.96% | 19,264.8 |
| 2 | Dynamo-MPC | 2.900 | 7.33 | 67.46% | 18,851.1 |
| 3 | Dynamo-planner | 3.333 | 4.33 | 67.71% | 18,969.5 |
| 4 | KEDA | 3.550 | 4.17 | 66.07% | 19,743.1 |
| 5 | Reactive | 3.750 | 4.17 | 64.08% | 17,814.9 |
| 6 | Dynamo-Agent | 5.833 | 0.00 | 66.25% | 22,034.2 |
| 7 | Static | 6.117 | 0.33 | 62.34% | 27,718.9 |

#### Disaggregated serving, 30 traces

| Position | Planner | Mean rank ↓ | Wins ↑ | Mean good rate ↑ | Simulated GPU-hours |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Dynamo-planner | 2.233 | 12.00 | 75.46% | 18,819.2 |
| 2 | Dynamo-RL | 2.383 | 13.00 | 74.73% | 18,693.3 |
| 3 | Dynamo-MPC | 3.233 | 2.50 | 73.54% | 18,956.8 |
| 4 | Reactive | 3.667 | 0.00 | 72.58% | 20,011.4 |
| 5 | KEDA | 4.117 | 1.50 | 72.55% | 22,065.4 |
| 6 | Dynamo-Agent | 5.967 | 1.00 | 77.28% | 25,084.3 |
| 7 | Static | 6.400 | 0.00 | 57.12% | 23,897.4 |

The same data without a browser:

| File | Contents |
| --- | --- |
| [leaderboard-summary.csv](leaderboards/60traces/leaderboard-summary.csv) | Rankings per topology, for all traces and for HT and LC separately |
| [aggregated-runs.csv](leaderboards/60traces/aggregated-runs.csv), [disaggregated-runs.csv](leaderboards/60traces/disaggregated-runs.csv) | Every run of a topology |
| [static-latency-runs.csv](leaderboards/60traces/static-latency-runs.csv) | Static's latency measurements |
| [leaderboards.json](leaderboards/60traces/leaderboards.json) | The scoring evidence behind every table, and the engine settings of the Datasets tab under `engines` |
| [validation.json](leaderboards/60traces/validation.json) | The validation record of the saved results |

### Open the leaderboard

Open `leaderboards/60traces/index.html` from a local checkout in a browser. The
six pages need no server, no network and no benchmark run. Only the links at
the top of a page leave the report: to the Dynamo Hub, the docs, GitHub and
Slack.

GitHub's file viewer shows HTML as source and does not run it. Without a
checkout, open a page on GitHub, select **Download raw file** and open the
downloaded file. Each page is complete by itself; the tab links work when the
six pages are in one folder.

### Rebuild and verify the leaderboard

Python 3.11 or 3.12 rebuilds the pages; replay and GPU inference are unnecessary.
The versioned `leaderboards/60traces/inputs/` contains the complete current
scores, GPU audits, configurations, engine settings, reduced diagnostic
evidence and time series.

```bash
python leaderboards/60traces/build_leaderboards.py
```

To verify the saved HTML, CSV and JSON byte for byte without modifying them,
with Python 3.12:

```bash
python leaderboards/60traces/build_leaderboards.py --check
```

Python 3.11 rebuilds the same report with differences in the last digits of
some means and GPU-hour totals, so its `--check` reports that the saved files
differ.

See [reproducibility](docs/reproducibility.md) for the input and runtime pins,
and for how closely a replay reproduces the saved results.
[Report details](leaderboards/60traces/README.md) describe the scoring, the
inputs and their validation.

After publishing new results, refresh the tables under
[Current standings](#current-standings) from the `all` rows of
`leaderboard-summary.csv`, and capture the figures of this page again:

```bash
CHROME_ENDPOINT=http://127.0.0.1:9222 node leaderboards/60traces/capture_figures.mjs
```

Start Chrome for it with the flags given in the last section of the
[report details](leaderboards/60traces/README.md#tests-and-browser-check):
software GL, and no `--disable-gpu`. The script prints the red result that
the two figures of the Latency & SLO tab show.

Then update the sentences of this page that state results:

- under [Autoscaling Gym](#autoscaling-gym), item 5 of the Overview figure
  (the validated results);
- under [Aggregated and Disaggregated](#aggregated-and-disaggregated), item 6
  of the first figure (the two planners it compares, their places and GPU
  hours);
- the last paragraph of
  [Goodput per GPU against good rate](#goodput-per-gpu-against-good-rate): the
  planners on each front and their percentages;
- under [Reading each tab](#reading-each-tab) and
  [Latency & SLO](#latency--slo), the result the two figures show, item 7 of
  the first figure (the `24.68×` example) and the alternative text of the
  diagnosis figure;
- under [Traces](#traces), the paragraph after the first figure (the good
  rates, GPUs and places on `A-HT-S03`) and the last two sentences of the
  section (the workers each planner holds in the six hours shown).

### Resources

| Work | CPU and RAM | Physical GPUs |
| --- | --- | --- |
| Rebuild saved HTML and analysis | 1 CPU, 1 GiB RAM | 0 |
| Full CPU replay campaign | Example policy: 8 CPU cores, 512 GiB RAM; up to 8 runs on distinct single-core slots, reserving 64 GiB | 0 |
| One KnowLine decision server | Budget 16 CPU cores; replay RAM remains subject to each trace's reservation | 2 × 80 GiB GPUs for bf16 weights |
| Parallel GPU campaign | Reference node: 64 CPU cores, about 2 TiB RAM; 4 replay/server lanes with 384 GiB replay RSS guards | 8 × 80 GiB GPUs per node: 2 per lane |

CPU and memory settings are configurable. The planner checks reservations and
available capacity before starting work; large jobs run alone when required.
These are execution profiles, not measured minimum requirements. The GPU
campaign defaults to two node queues with four concurrent traces per node.
`run_campaign.py knowline` takes another node count and node shape
([options](docs/comparison-60.md#knowline-on-a-gpu-cluster)).
The longest cases start on separate nodes; smaller cases fill each free lane,
reusing its loaded model.
Serving GPUs shown in the result tables are simulated allocations. Only the
KnowLine decision model needs physical GPUs.

### Run the benchmark

On Linux, install Dynamo's replay runtime and this package:

```bash
bash scripts/setup_simulation_env.sh
source .venv/bin/activate
python -m pip install -e '.[sim,jev,analysis,test]'
```

The runtime is Dynamo's own build with the simulator release it pins; the Gym
adds no native code. Replay streams request results to JSONL, skips detailed
per-tick planner charts, and retains lifecycle events for exact GPU-hour scoring
plus sampled telemetry for diagnosis. Full trace windows, seeds, request counts,
SLOs, and worker limits remain intact.

Prepare the inputs using [data/README.md](data/README.md), then:

```bash
python scripts/run_campaign.py cpu --workspace runs/benchmark
```

The CPU command prepares and executes all 360 CPU jobs on up to eight cores.
The same entry point starts all 60 KnowLine cases on GPU nodes, two by default,
after model setup, as described in [docs/comparison-60.md](docs/comparison-60.md). It checks
that the replay runtime is installed before any replay starts. Server replacement,
memory isolation and allocation continuation are part of the maintained
scheduler. Completed cases are preserved; no separate recovery script is needed.

The decision contract is documented in [docs/dynamo-agent.md](docs/dynamo-agent.md).

### Collect and publish a new campaign

```bash
python scripts/run_campaign.py collect --kind cpu --workspace runs/benchmark
python scripts/run_campaign.py collect --kind knowline --workspace runs/benchmark
python scripts/run_campaign.py publish --collection runs/benchmark/exports
```

Collect on the machine holding each campaign, then place both export directories
under one local `exports/` directory before publication. Collection requires
resident-GPU audits and complete trace measurements. The publisher accepts all
360 CPU and 60 KnowLine exports and refreshes analysis for their exact hashes.
Detailed timeline extraction remains available through `extract_diagnostics.py`.
The curves of the Traces tab come from each run's telemetry; see
[report details](leaderboards/60traces/README.md#traces-tab).

`publish` replaces all 420 saved results with those of the collection. Large
input traces and the campaign workspace are ignored by Git.

The versioned compact `inputs/` remain sufficient to rebuild HTML after a fresh
checkout. The expanded traces can be regenerated from `reproduction/` when a new
replay is required.

### Validate

```bash
python -m pytest -q
```

This runs the Gym's tests and those of the report builder in
`leaderboards/60traces`.

Browser checks use `leaderboards/60traces/check_browser.mjs` with a local
Chrome DevTools endpoint supplied through `CHROME_ENDPOINT`.

## Start Here

Use the [getting started guide](docs/getting-started.md) to run Planner and KEDA
against 100 requests from Dynamo's bundled public Mooncake trace. No separate
trace download or model weights are required.

From `dynamo/gyms/planner-gym` on Linux with Python 3.12, Rust, and Dynamo's
[source-build prerequisites](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md):

```bash
bash scripts/setup_simulation_env.sh
source .venv/bin/activate
python scripts/run_match_config.py configs/match.quickstart.yaml --validate-only --print-matrix
python scripts/run_match_config.py configs/match.quickstart.yaml
```

Open `runs/quickstart/report.html` after the two runs succeed. Full metrics and
provenance are saved in `runs/quickstart/results.json`; replay diagnostics and
telemetry are under `runs/quickstart/artifacts/`.

> [!NOTE]
> The simulation setup requires Linux because Dynamo's pinned AISimulate wheel
> is Linux-only. Trace generation, config validation, scoring, saved reports,
> and endpoint benchmarking also work on macOS. Python 3.11–3.12 is supported
> for the standalone package; use 3.11 or 3.12 for simulation.

## Choose a Workflow

| Goal | Entry point | Requirements |
| --- | --- | --- |
| First offline comparison | [Getting started](docs/getting-started.md) | Linux and a native Dynamo build |
| Generate seven synthetic workloads | `python scripts/gen_traces.py --seed 0` | Python standard library |
| Configure a comparison matrix | [Match Config guide](docs/usage.md#user-guide-run-a-match-config) | Gym; Dynamo for sim, AIPerf for real |
| Run independent configurations with checkpoints | [Reproducible suites](docs/usage.md#reproducible-suites-and-bounded-execution) | Gym; native runtime for simulation |
| Build six schedule-shaped workloads from your data | [Golden Set builder](docs/usage.md#build-a-golden-set-from-an-external-base-trace) | Gym and a source trace |
| Replay recorded requests | [Recorded trace guide](docs/usage.md#bring-your-own-recorded-trace) | User-supplied Mooncake or Dynamo request traces |
| Compare running deployments | [Endpoint benchmarking](docs/usage.md#user-guide-benchmark-live-endpoints) | AIPerf and existing endpoints |
| Add an autoscaler | [Extension guide](docs/usage.md#add-an-offline-autoscaler) | Dynamo's engine interface |
| Use the hosted Jev decision engine | [Jev guide](docs/jev.md) | Simulation environment and a TypeSafe API key |
| Add the Dynamo-MPC controller | [Dynamo-MPC guide](docs/mpc.md) | Simulation environment |
| Add Dynamo-Agent | [Dynamo-Agent guide](docs/dynamo-agent.md) | The same, plus a locally served KnowLine-31B model |
| Run the 60-trace benchmark | [Autoscaling Gym](#run-the-benchmark) | Simulation environment and the 60 traces; GPUs for Dynamo-Agent's model |

All commands run from `gyms/planner-gym`. Relative paths inside a Match Config
resolve from the YAML file's directory. The scripts are source-checkout tools;
the installed wheel provides the Python package.

For tools that do not need simulation, create a separate environment:

```bash
python3.12 -m venv .venv-tools
source .venv-tools/bin/activate
python -m pip install -e '.[test,jev]'
python scripts/gen_traces.py --seed 0
python scripts/run_match_config.py configs/match.quickstart.yaml --validate-only
```

The base dependencies are PyYAML, Plotly, and psutil. The `test` and `jev` extras add
pytest and the optional HTTP client; `sim` adds the Planner's Python dependencies
and NumPy, with which Dynamo-RL evaluates its policy.
Dynamo's native runtime and AIPerf are installed separately.

## Dynamo-MPC and Dynamo-Agent

Two more offline autoscalers can join a simulated Match Config:

| Planner | Select with | Guide |
| --- | --- | --- |
| Dynamo-MPC | `type: mpc` | [Dynamo-MPC](docs/mpc.md) |
| Dynamo-Agent | `type: jev` with `provider: self_hosted` | [Dynamo-Agent](docs/dynamo-agent.md) |

**Dynamo-MPC** is a model predictive controller. A capacity model built from
AISimulate prefill and decode predictions, an arrival forecast and a
cold-start order book evaluate each candidate fleet. The controller picks the
fleet expected to serve the most SLO-satisfying requests per GPU-second. It
needs no training.

**Dynamo-Agent** is a scaling agent around the open decision model
KnowLine-31B, served locally. Code builds the measured observations and the
feasible joint prefill/decode fleets, the model chooses among them, and every
answer is validated before it is applied.

Both read measured SLO outcomes from replay telemetry (`completion_feedback`),
which the AISimulate release pinned by Dynamo emits. Each guide states the
requirement. The [Autoscaling Gym](#current-standings) compares both with the
other planners on 60 traces.

## Metrics

A request meets an SLO only when it satisfies every configured threshold.
Dropped or failed requests count against the good-request rate.
For simulation, `metrics.short_output_itl` explicitly selects whether one-token
outputs fail an ITL constraint (`fail`, the default) or skip that check (`skip`,
matching native replay). Incompatible summary-only scoring fails explicitly.
Scorecard schema 3 records the policy, measurement interval, and GPU cost basis.

| Metric | Definition |
| --- | --- |
| `goodput_rps` | SLO-qualified requests / benchmark seconds |
| `good_rate` | SLO-qualified requests / attempted requests |
| `gpu_hours` | Provisioned GPU allocation integrated over replay time by Dynamo |
| `average_gpus` | `gpu_hours / benchmark_hours` |
| `goodput_per_gpu` | `goodput_rps / average_gpus` |
| `oscillation_count` | Scaling direction reversals across worker pools |

Read efficiency together with good-request rate and latency. A policy can rank
well on efficiency while missing many SLOs. Simulated allocation includes
starting and draining workers, weighted by GPUs per worker. Live endpoint
comparisons lack deployment telemetry and therefore cannot rank by GPU cost.
An optional arrival measurement window includes eventual outcomes during drain
while integrating GPU allocation over the selected interval. Full-replay latency
percentiles remain context metrics; they are not relabeled as window percentiles.

| Built-in SLO | Time to First Token (TTFT) | Inter-token Latency (ITL) | End-to-end latency |
| --- | --- | --- | --- |
| `interactive` | 300 ms | 50 ms | Unconstrained |
| `agentic` | Unconstrained | 200 ms | 3,000 ms |
| `relaxed` | 2,000 ms | 50 ms | Unconstrained |

The [usage guide](docs/usage.md) describes the eight-workload catalog, matrix
expansion, report timelines, custom SLOs, and trace formats. The
[replay integration guide](docs/replay-integration.md) describes the boundary
with Dynamo and the telemetry contract.

## Development

```bash
python -m pip install -e '.[test,jev]'
python -m pytest -q
```

The standalone CI job runs on Python 3.11 and 3.12 and exercises config
validation, trace processing, scoring, report rendering, mocked backend
contracts, and the Autoscaling Gym's report builder. It does not build Dynamo
or run the native adapter tests in `test_adapter_lifecycle.py`,
`test_adapter_observations.py`, `test_budgeted_replay.py`, `test_jev.py`,
`test_knowline_efficiency.py`, `test_limited_engine.py`, `test_mpc.py`,
`test_outcome_feedback.py` and `test_planner_config_keys.py`; these modules,
a few tests of `test_match_backend_wiring.py` and `test_mpc_wiring.py`, and
the tests of `test_rl.py` that build the planner are skipped when Dynamo
imports are unavailable. After the
[full setup](#start-here), run the same test command to include them, then run
the quickstart to verify actual native replay.

## Limitations

- The online runner targets existing deployments; it does not provision servers
  or collect their GPU cost or controller telemetry.
- Synthetic traces are open-loop arrival schedules. They do not model tool
  delays or completion-dependent conversation turns.
- Golden Set construction loads its source scope into memory. Bound it with
  `--max-source-requests` and `--max-source-hashes`, or narrow the input first.
- The legacy leaderboard scripts overwrite fixed diagnostic filenames. Use
  Match Configs for isolated session and run artifacts.
- JSONL request capture avoids a Python request list, but the native runtime
  still buffers terminal rows before writing them. Summary capture uses less
  memory; explicit windows require memory or JSONL capture. RSS limits apply
  to the isolated worker and its descendants.
- Hosted Jev call latency is measured separately and does not advance simulated
  time. See its guide before interpreting results.

For setup, data, and endpoint failures, see
[troubleshooting](docs/usage.md#troubleshooting).
