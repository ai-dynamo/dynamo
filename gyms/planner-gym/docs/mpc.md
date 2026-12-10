<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo-MPC

Dynamo-MPC is a model predictive controller for offline Gym matches. Select
`type: mpc` in a Match Config; [match.mpc.example.yaml](../configs/match.mpc.example.yaml)
runs it beside Planner and the CPU baselines. The implementation is
`MPCAutoscaler` in `adapters/mpc.py`; controller tests live in
`tests/test_mpc.py`. It needs no trained checkpoint. The Autoscaling Gym's
saved runs carry its earlier label, `cloudAI-MPC`.

```bash
python scripts/run_match_config.py configs/match.mpc.example.yaml --validate-only --print-matrix
python scripts/run_match_config.py configs/match.mpc.example.yaml
```

> [!NOTE]
> Dynamo-MPC reads measured outcomes from replay telemetry and needs the
> `completion_feedback` block described under [Runtime requirement](#runtime-requirement).
> The AISimulate release pinned by Dynamo emits that block.

## Decision model

Every `poll_interval_s` the controller plans the cold-start delay plus five
further intervals for each candidate fleet, predicts the latency each fleet
would give, and takes the fleet with the most good requests for the GPU time
it holds.

### Capacity and latency

The capacity model combines prefill time, decode step time and the KV-cache
concurrency limit. For aggregate workers, the sustainable request rate is:

```text
c_sat = min(0.9 * rank_kv_tokens / (isl + osl), rank_max_num_seqs)
worker_mu = attention_dp / (prefill_seconds + (osl - 1) * decode_step_seconds(c_sat) / c_sat)
```

Prefill produces a request's first token, so it takes `osl - 1` decode steps.

Below saturation the latency model follows how a worker runs. The
attention-DP ranks of a worker run their forward passes as one group, and a
pass ends when its slowest rank ends. A pass that carries a prefill on any
rank therefore takes that prefill's time, and every decoding request of the
worker waits for it. Requests that arrive during a pass are prefilled in the
next one, side by side on their ranks, in chunks of the engine's token budget
for a pass. The model keeps two kinds of pass, decode-only and with prefill,
and the share of each: ITL is the mean pass time, and TTFT is the rest of the
pass in flight plus the request's own prefill passes. A saturated worker
prefills in every pass, so its ITL is a prefill pass, of at most the token
budget, plus a decode step at `c_sat`.

The decode step time depends on the requests a rank decodes together. In
steady state that is Little's law at the offered load. The controller also
reads the requests in flight now from the latest pass of every rank, because
they stay until they are done, whatever arrives next: over each step of the
plan the count moves from what is in flight to the steady level at the pace
of one residence time. A fleet that is reduced while long requests are in
flight is therefore predicted with those requests on fewer workers.

Three corrections tie the model to what the run measures:

- **Capacity.** A bounded correction learns from completions during saturated
  intervals: the queue holds more than six requests and more than one poll
  interval's arrivals at both ends of the interval, and the ready workers did
  not change. Aggregate workers carry one correction. In disaggregated mode
  the prefill pool learns from what it delivered (arrivals minus the growth
  of its queued and running requests) while the decode queue is not backed
  up, and the decode pool learns from step time: every rank reports the
  duration of its latest forward pass and the requests in it, and the
  controller compares that duration with the modelled step for the same
  batch. A pass counts once. Each sample moves a correction by at most a
  tenth of the way toward a measured ratio held between 0.25 and 4.
- **Latency level.** The measured mean TTFT and ITL of an interval over the
  ones modelled for it are tracked with a 30-second time constant, each ratio
  held between 0.25 and 4. Predictions for every candidate are multiplied by
  them, so the model only has to give the ratio between fleets. An interval
  counts when the fleet in service is the one the prediction was modelled
  for and no worker is starting or draining. After a fleet change, the
  requests that were in flight belong to neither fleet, so no interval that
  begins within one residence time of the change (at most a minute) is
  learned from. For added workers the change is when they are ready, after
  the cold start, or when they are seen ready if they come up late.
- **Share of good requests.** A request is good when it holds both
  objectives, and requests differ from the mean of their interval. Two
  curves, one for TTFT and one for ITL, give the share of requests within the
  objective against the mean latency over that objective. Each telemetry
  interval's sample of completed requests (at most 64 TTFT/ITL pairs) is
  recorded under the ratio of its own mean, with the share that held the
  objective. Counts fade with a half-life of 15 minutes. A curve starts from
  a smooth expectation (half the requests good when the mean equals the
  objective), hears from neighbouring ratios, and is kept non-increasing. The
  expected good share of a candidate is the product of the two curves at its
  predicted latencies. A request of one output token has no ITL. Such
  requests have their share and their own TTFT curve, and the two curves
  above cover the others: as the scoring profile's `short_output_itl` rule
  says, a one-token request is good when it holds its TTFT, or never.

Arrival-rate forecasts use coarse bins of three poll intervals, an
exponentially weighted level, change-point detection and significant linear
trends. With `burst_sigma` set, a change is taken before its bin is full once
the arrivals so far are that many Poisson standard deviations (and at least
eight requests) away from the level and differ from it by a factor of 1.8.
Token lengths and cache-hit rates use smoothed observations, each from its
first one.

### Plan

A pending replica costs GPUs immediately but contributes service capacity only
after its cold-start delay. The plan counts replicas in three ways. Replicas
the replay reports ready serve from the first plan step. A replica whose
cold-start delay ends exactly at the decision time also serves from the first
step, although the replay snapshot of that instant still lists it as starting.
A replica still starting after that delay is late: the plan expects it at the
next control interval and does not count it in the current one. While no
replica of a pool is ready or due, the plan gives that pool no serving
capacity.

### Objective

The controller maximizes good requests per GPU-second with a Dinkelbach
objective: over the plan, predicted good requests minus `rho * GPU-seconds`.
`rho` is the measured goodput per GPU-second of the run so far, including
failed requests and the GPUs of starting and draining workers; until outcomes
exist it comes from the capacity model. `rho_scale` multiplies it: above one
the controller gives up more good requests for a GPU-second, below one fewer.
A change of fleet is charged against what it gains, 1.5 worker-seconds at
`rho` for each worker added and 10 for each worker removed, and a fleet must
score at least 5% better than the current one to replace it. Fleets are
scored from the step at which workers ordered now are ready. That is the
scoring window, not the service plan: a fleet that only adds workers serves
as the current one until they are ready, while a removal changes service in
the first step, and its guards read the whole plan.

With `target_margin` set the controller uses a constrained form instead: it
takes the smallest fleet (the cheapest pair in disaggregated mode) whose
predicted TTFT and ITL stay within `target_margin` times their objectives
over the plan. A fleet that keeps or adds workers is judged from the step at
which workers ordered now are ready, since it serves as the current one
until then; a smaller fleet is judged over the whole plan. If no fleet holds
the target, the smallest that comes as close as any is taken. A value below one keeps room inside the objectives; a value
above one accepts latencies beyond them for fewer GPUs.

### Scale-up and scale-down

Scale-up uses the mean forecast and is taken at once. A backlog also raises
the fleet directly: in aggregated mode to the smallest fleet whose plan
clears the queue, never below the orders already placed; in disaggregated
mode, once the queue would take longer than the TTFT objective to drain, to
the pair that clears it, or to the pair that leaves the smallest queue if
none does.

Scale-down has to pay for itself. A removed worker holds its GPUs until its
requests are done, which for long outputs is many minutes, and a removal that
is undone soon after loses more than it saves. At every decision the
controller computes what one worker fewer in a pool would save over the plan
under the 80th-percentile forecast. A reduction needs all of the following:

- no replica of the pool is pending, and the outcomes of at least 30 requests
  have been seen;
- the saving was positive on `ceil(cold_start_s / poll_interval_s)`
  consecutive decisions (at least one);
- the savings since they began, counted per poll interval, have added up to
  the price of the removal: `patience` times `rho` times the worker's GPUs
  times its drain time. The drain time is three mean residence times of a
  request, at most 30 minutes, for a decode or aggregate worker, and three
  mean TTFTs for a prefill worker. A reduction by several workers needs
  the price of each. The sum falls again while the smaller fleet does not
  save, and starts from zero after every change;
- the smaller fleet scores better even if the upper forecast comes true. In
  the constrained form it must hold the target with 15% room under that
  forecast.

`patience` below one removes workers sooner, which suits traces whose load
falls and stays low; above one it holds the fleet through short dips.

`scale_up: false` and `scale_down: false` switch a direction off. No pool
then grows, or none shrinks, in an exchange between the pools either, and
with both off the fleet stays as it starts.

The initial fleet stays in place until a positive-duration traffic
observation is available; an empty startup snapshot is not evidence of zero
demand.

### Disaggregated serving

In disaggregated mode the controller evaluates separate prefill and decode
counts within the run's GPU budget and total-worker limits. The plan keeps
one backlog per stage: prefill capacity (`prefill_count * prefill_rate`) drains
arrivals and the prefill backlog, and decode capacity (`decode_count *
decode_rate`) drains what prefill hands over and the work already waiting at
decode. Work waiting at decode does not pass through prefill again, and
sustained throughput is `min(prefill_count * prefill_rate,
decode_count * decode_rate)`. The first token of a request that meets no
backlog takes its wait for the prefill pass in flight, its own passes, the KV
transfer and the decode worker's step that produces the token. A prompt
beyond the prefill engine's token budget takes full passes and then its last
one. Requests that wait for the pass in flight are served like the rest of
the measured queue, which every pair plans from, but owe no queue wait: the
first-token time holds theirs. They are counted for the fleet in service, at
most the arrivals of one pass and at most what its next pass takes. The model
includes per-pool pending replicas and the GPU cost of each pool.
Attention-DP throughput and load use each engine's configured parallelism.
Shared transfer bandwidth is not multiplied by the rank count.

The feasible set enforces `prefill_count * prefill_gpu_cost + decode_count *
decode_gpu_cost <= backend.gpu_budget` together with pool and total-worker bounds.
The same set governs normal optimization, backlog recovery and reallocation.
A pool exchange may bypass the ordinary scale-down rule when both directions
are on, neither pool has pending orders and the coupled plan improves without
worsening queue or latency beyond the current plan/SLO bounds. In the
constrained form a pool is reduced under the same rule or in such an
exchange, also when the current pair misses the target.

## Configuration

| Setting | Purpose |
|---|---|
| `forward_model` | `ais` predicts with AISimulate for the configured engines' model, system, backend and parallelism; `roofline` is an analytical approximation that takes only the engines' attention-DP rank counts |
| `slo_ttft_ms`, `slo_itl_ms` | Controller latency targets; they must equal every SLO profile in the Match Config |
| `poll_interval_s` | Decision cadence, a multiple of the 5-second telemetry interval (default 5) |
| `min_replicas`, `max_replicas` | Candidate bounds; applied to each pool in disaggregated mode |
| `cold_start_s` | Replica startup delay, filled from the decode or aggregate engine's `cold_start_delay_s` if omitted; a set value must equal the engine's delay |
| `rho_scale` | Multiplies the efficiency weight `rho` (default 1) |
| `patience` | Multiplies the price a removal must pay back before it is taken (default 1) |
| `target_margin` | Constrained form: the smallest fleet whose predicted latency stays within this multiple of the objectives. Unset, the fleet is chosen by good requests against GPU time |
| `burst_sigma` | Poisson standard deviations at which a change in arrivals is taken before its forecast bin is full (default 0: off) |
| `scale_up`, `scale_down` | `false` switches that direction off (default `true`) |
| `gpus_per_worker` | Aggregate/decode worker cost, filled from the engine if omitted; a set value must equal the engine's GPU count |
| `prefill_gpus_per_worker`, `kv_transfer_gbps`, `kv_bytes_per_token` | Disaggregated prefill cost and transfer parameters, filled from the engine where available; a set prefill cost must equal the engine's GPU count |

Match Config defaults are a 5-second cadence, bounds 1–8, and controller
targets 300 ms TTFT / 50 ms ITL. These are generic defaults. Set the latency
targets and replica limits explicitly when adding MPC to a case. The planning
horizon, the charges for a fleet change and the backlog threshold are fixed.

Match Config validates what the controller cannot handle at run time. The
controller plans against one TTFT/ITL pair, so `slo_ttft_ms` and `slo_itl_ms`
must equal every SLO profile, and a profile with an end-to-end target is
rejected. The starting fleet must fit `backend.gpu_budget`. In disaggregated
mode `max_replicas` may be larger than both pools could reach together,
because the controller chooses only among the pairs that fit the budget; an
aggregated `max_replicas` the budget cannot hold is rejected unless
`backend.worker_limits` bounds the fleet. Worker GPU costs
must match the deployed engines, so the controller scores the GPU-seconds
replay charges. The controller plans with one cold-start delay, so a
disaggregated match whose prefill and decode engines have different
`cold_start_delay_s` is rejected, and so is a `cold_start_s` that differs from
the engine's delay or an engine delay set to `null`.
`poll_interval_s` must be a multiple of the telemetry interval, and
`backend.replay.telemetry_sample_interval_s` must be 5; both are checked by
`--validate-only`. The aggregated search considers every fleet size between
its smallest and largest feasible size, so the controller rejects a feasible
set with a gap; the Match runner always supplies a contiguous range.

`forward_model: ais` uses the AISimulate identity of the configured engines
and does not follow a custom `extra_args.timing_model`. Where AISimulate has
no estimate for an operating point, the controller logs a warning and uses the
analytical roofline for that point.

In disaggregated mode, separate AIS sessions predict prefill and decode using
each pool's deployed role and engine parallelism. Aggregate workers reuse one
session for both phases, so prefill and decode pools with different tensor
parallelism keep their own predictions.

The Match runner supplies the feasible `(prefill, decode)` fleets from the
resolved backend: every whole-worker pair inside the replica bounds whose GPU
cost fits `backend.gpu_budget`, and inside `backend.worker_limits` when set.
The controller chooses only among them. With `backend.worker_limits`, the
replay adapter also holds every controller to the budget during transitions:
starting and draining workers keep their GPUs, so a rebalance reduces one pool
first and admits growth only as those GPUs become free. The Autoscaling Gym
sets the budget per case: the original Static GPU allocation plus three times
the largest worker's GPU cost, which gives ceilings of 36, 40, 104, 136 or 152
GPUs.

## Per-trace settings for the 60 traces

[dynamo-mpc-config.json](../configs/60traces/dynamo-mpc-config.json) holds
Dynamo-MPC's settings for each case of the
[60-trace benchmark](comparison-60.md): the keys that case adds to the `config`
of its `type: mpc` autoscaler. An empty entry adds none and leaves the defaults
above. Only seven settings are used: `rho_scale`, `patience`, `target_margin`,
`burst_sigma`, `poll_interval_s`, `scale_up` and `scale_down`.

Of the 60 cases, 1 keeps the defaults, 48 set one to three of these settings,
and 11 switch both directions off. A case with both directions off holds its
starting fleet, which is the Static allocation.

The settings of a case were selected on that same case, by goodput per GPU,
so its score with them is in-sample. The search was small and ran on the
simulator release Dynamo pins: 22 to 48 settings on each of the 38 shortest
cases, 6 to 20 on each of the 14 medium ones, and five on each of the eight
longest. Among settings with the same score the entry with the fewest keys
was taken. Where the best fleet never changed, the entry switches both
directions off.

The controller was corrected after that search. With the corrected controller,
each entry that can remove workers was replayed again beside two copies with
`patience` at a third and at a tenth, and the best of the three was kept. Five
cases that still ranked lower got two or three further entries. The four cases
with the largest replays (A-HT-S04, D-HT-L01, D-HT-L02 and D-HT-S04) were left
out of this second pass and keep their entries.

The policy key `dynamo_mpc_config` of
[comparison.yaml](../configs/60traces/comparison.yaml) names the file, and
campaign preparation merges a case's entry into `config` of the `mpc`
autoscaler of its job
([format and checks](comparison-60.md#dynamo-mpc-settings-for-each-case)).
The [current standings](../README.md#current-standings) are those of runs with
these settings ([Dynamo-MPC's row](reproducibility.md#dynamo-mpcs-row)).

## Runtime requirement

The controller requires five-second native telemetry
(`backend.replay.telemetry_sample_interval_s: 5`) in which every sample carries
`completion_feedback` with `schema_version == 1`: cumulative terminal,
completed and SLO-satisfying request counts, integrated GPU-seconds, and up to
64 paired TTFT/ITL samples per interval. A replay runtime without that block
stops at the first sample with an explicit error; MPC never substitutes a
guess for a missing measurement. The AISimulate release pinned by Dynamo emits
the block, starting with the pin `0.15.0-dev.202611230000000114`; earlier
Dynamo builds do not. The Match runner passes the scorer's
short-output policy to the controller and records the `paired-slo-feedback-v2`
policy identity in each result.
