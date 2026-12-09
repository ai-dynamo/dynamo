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

The capacity model combines prefill time, decode step time and the KV-cache
concurrency limit. For aggregate workers, the sustainable request rate is:

```text
c_sat = min(0.9 * rank_kv_tokens / (isl + osl), rank_max_num_seqs)
worker_mu = attention_dp / (prefill_seconds + (osl - 1) * decode_step_seconds(c_sat) / c_sat)
```

Prefill produces a request's first token, so it takes `osl - 1` decode steps.
The latency estimate below saturation uses the same limit `c_sat` on the
requests a rank decodes together.

Capacity is evaluated at saturation. Offered load also enters the latency
estimate, while a bounded correction learns scheduler effects from observed
completions during saturated intervals. Aggregate workers carry one
correction. In disaggregated mode the prefill pool and the decode pool each
carry their own. The prefill correction is learned from what the pool
delivered, the arrivals minus the growth of its queued and running requests,
over saturated intervals: its queue is above `reactive_queue_threshold` at
both ends of the interval and its ready workers did not change. The controller
sees no queue reading in between, so a queue that empties and refills within
one interval is read as saturated too. The interval also needs the decode
queue at or below the threshold, because prefill that cannot hand its requests
over is not running at its capacity. The decode correction is learned from
step time, because a decode rank reaches the ITL target long before it fills
up and a queue forms: every rank reports the duration of its latest forward
pass and the requests in it, and at every decision the controller compares
that duration with the modelled step for the same batch. A pass counts once,
at the first decision that sees it. This correction
enters the decode pool's capacity and its predicted ITL. Each sample moves a
correction by at most a tenth of the way toward a measured ratio that is
itself held between 0.25 and 4. Arrival-rate forecasts use coarse
bins, an exponentially weighted level, change-point detection and significant
linear trends. Token lengths and cache-hit rates use smoothed observations.

A pending replica costs GPUs immediately but contributes service capacity only
after its cold-start delay. The plan counts replicas in three ways. Replicas
the replay reports ready serve from the first plan step. A replica whose
cold-start delay ends exactly at the decision time also serves from the first
step, although the replay snapshot of that instant still lists it as starting.
A replica still starting after that delay is late: the plan expects it at the
next control interval and does not count it in the current one. While no
replica of a pool is ready or due, the plan gives that pool no
serving capacity. Candidate plans cover the cold-start delay plus `horizon`
control intervals. The controller maximizes an approximation of good requests
per GPU-second using a Dinkelbach objective: predicted good requests minus
`rho * GPU-seconds`, with `rho` tracking measured recent efficiency. Both TTFT
and ITL enter the predicted good-request fraction.

Replay supplies exact cumulative terminal, completed and joint-SLO success
counts plus integrated GPU-seconds. The controller computes `rho` from the
trailing `rho_window_s` completion window once outcomes exist, including failed
requests and GPUs occupied by starting/draining workers. Until then it uses its
capacity model. This online window is not the final arrival-cohort score:
completion delays can cross decision intervals.

A deterministic reservoir retains at most 64 paired TTFT/mean-ITL observations
per telemetry interval. MPC keeps at most 256 latency residual pairs from the
last 60 seconds, comparing outcomes with the previous decision's prediction.
It learns only when the observed fleet is the one the prediction was modelled
for, which is the workers ready at that decision, and the sample has no
starting or draining workers. A prediction made while a worker is starting is
therefore not learned from. Each decision reads every telemetry sample
delivered since the previous one, so a `poll_interval_s` above the telemetry
interval uses the pairs of all its samples. Candidate joint success uses these
paired residuals, blending with the model's smooth prior until 32 samples
arrive.
In the residuals, one-token outputs obey the scoring profile's
`short_output_itl` rule. The prior does not: it multiplies a TTFT term and an
ITL term for every request, because the controller observes the mean output
length and not the share of one-token outputs. Until residuals arrive, a
workload of one-token outputs is therefore scored by the prior as if it had
decode steps.
The correction remains an approximation: completed requests can have started
under an earlier fleet, and observed residuals need not transfer perfectly to
an untried fleet.

Scale-up uses the mean forecast. Scale-down requires no pending replicas and a
smaller fleet that remains below 75% utilization, half the TTFT limit and the
calibrated ITL limit under
the 80th-percentile forecast at every plan step. That check must hold on
`ceil(cold_start_s / poll_interval_s)` consecutive decisions (at least one)
before the fleet shrinks. A queue-spike
response accounts for capacity already starting. The initial fleet stays in
place until a positive-duration traffic observation is available; an empty
startup snapshot is not evidence of zero demand.

In disaggregated mode the controller evaluates separate prefill and decode
counts within the run's GPU budget and total-worker limits. The plan keeps
one backlog per stage: prefill capacity (`prefill_count * prefill_rate`) drains
arrivals and the prefill backlog, and decode capacity (`decode_count *
decode_rate`) drains what prefill hands over and the work already waiting at
decode. Work waiting at decode does not pass through prefill again, and
sustained throughput is `min(prefill_count * prefill_rate,
decode_count * decode_rate)`. The model includes KV-transfer cost, per-pool
pending replicas and the GPU cost of each pool. Attention-DP throughput and
load use each engine's configured parallelism. Shared transfer bandwidth is
not multiplied by the rank count.

The feasible set enforces `prefill_count * prefill_gpu_cost + decode_count *
decode_gpu_cost <= backend.gpu_budget` together with pool and total-worker bounds.
The same set governs normal optimization, backlog recovery and reallocation.
If no candidate clears the backlog within the horizon, recovery selects the
feasible pair with the smallest remaining queue. A pool exchange may bypass
the ordinary scale-down hold when neither pool has pending orders and the
coupled plan improves without worsening queue or latency beyond the current
plan/SLO bounds.

## Configuration

| Setting | Purpose |
|---|---|
| `forward_model` | `ais` predicts with AISimulate for the configured engines' model, system, backend and parallelism; `roofline` is an analytical approximation that takes only the engines' attention-DP rank counts |
| `slo_ttft_ms`, `slo_itl_ms` | Controller latency targets; they must equal every SLO profile in the Match Config |
| `poll_interval_s`, `horizon` | Decision cadence (a multiple of the 5-second telemetry interval) and planning horizon beyond cold start |
| `min_replicas`, `max_replicas` | Candidate bounds; applied to each pool in disaggregated mode |
| `cold_start_s` | Replica startup delay, filled from the decode or aggregate engine's `cold_start_delay_s` if omitted; a set value must equal the engine's delay |
| `scale_up_penalty`, `scale_down_penalty` | Optional switching costs |
| `rho_min`, `rho_window_s` | Efficiency weight floor (default `1e-6`) and measured trailing window; also the startup model's smoothing window. The window holds whole telemetry intervals: every interval that ends inside it counts in full, so it can reach back up to one interval further than the configured value. A value below `poll_interval_s` is raised to it |
| `reactive_queue_threshold` | Threshold for the queue-spike floor |
| `gpus_per_worker` | Aggregate/decode worker cost, filled from the engine if omitted; a set value must equal the engine's GPU count |
| `prefill_gpus_per_worker`, `kv_transfer_gbps`, `kv_bytes_per_token` | Disaggregated prefill cost and transfer parameters, filled from the engine where available; a set prefill cost must equal the engine's GPU count |

Match Config defaults are a 5-second cadence, horizon 5, bounds 1–8, and
controller targets 300 ms TTFT / 50 ms ITL. Switching penalties default to
1.5 for scale-up and 10 for scale-down through Match Config; set both to zero
when the scale-down rule should supply all hysteresis. These are generic
defaults. Set the latency targets and replica limits explicitly when adding
MPC to a case.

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
above. 34 cases have settings of their own and 26 keep the defaults. Only
existing settings were searched: `scale_up_penalty`, `scale_down_penalty`,
`horizon`, `poll_interval_s`, `rho_window_s`, `rho_min` and
`reactive_queue_threshold`.

The settings of a case were selected on that same case, by goodput per GPU,
so its score with them is in-sample. The search was small and had two rounds,
both on the simulator release Dynamo pins:

1. Before the per-pool corrections, 20 cases ran 48 settings (the defaults
   among them), three ran 29 to 43, 35 ran three to five, and two ran the
   defaults alone.
2. With the corrections of the prefill pool and of the latency calibration in
   place, 38 cases ran their best setting of the first round again beside the
   defaults. A case keeps that setting where it scored more than 1% above the
   defaults.

Each case was then replayed with its entry on this tree: once on 2026-12-04
(UTC), and again on 2026-12-08 (UTC) with exactly the same goodput per GPU.
The 60 runs of 2026-12-08 are Dynamo-MPC's results in the report and its row
in the [current standings](../README.md#current-standings)
([Dynamo-MPC's row](reproducibility.md#dynamo-mpcs-row)). Their metrics are in
[aggregated-runs.csv](../leaderboards/60traces/aggregated-runs.csv) and
[disaggregated-runs.csv](../leaderboards/60traces/disaggregated-runs.csv).

Against the defaults on every case, replayed on the same simulator release
before the corrections, goodput per GPU is 1.18 times as high in the geometric
mean over the 60 cases: 1.49 on A-HT, 1.11 on A-LC, 1.03 on D-HT and 1.12 on
D-LC. Six disaggregated cases are more than 1% lower: `D-HT-S03` (0.71),
`D-HT-S08` (0.72), `D-HT-L05` (0.83), `D-LC-L05` (0.87), `D-HT-S10` (0.92) and
`D-HT-S04` (0.94). The corrections account for these six. With the same
settings they change no aggregated case by more than 0.5% and lower goodput
per GPU on the disaggregated ones, to 0.97 times on D-HT and 0.98 times on
D-LC: the corrected prefill capacity is lower than the modelled one, so the
controller holds more prefill workers. On D-HT the mean good rate rises from
66.5% to 81.1% and the GPU-hours from 10,563 to 14,115.

The policy key `dynamo_mpc_config` of
[comparison.yaml](../configs/60traces/comparison.yaml) names the file, and
campaign preparation merges a case's entry into `config` of the `mpc`
autoscaler of its job
([format and checks](comparison-60.md#dynamo-mpc-settings-for-each-case)).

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
