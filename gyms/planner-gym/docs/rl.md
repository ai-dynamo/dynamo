<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo-RL

Dynamo-RL is a scaling policy learned offline by reinforcement learning. One
neural network, with one set of weights and no settings, scales every case of
the [Autoscaling Gym](../README.md#autoscaling-gym). It is
mixture-of-experts-like: it was trained on the replays of the best planner of
each trace, a different planner from trace to trace.

What a learned policy brings:

- **No settings to optimize.** Dynamo-planner, Dynamo-MPC, KEDA and Reactive
  run settings selected for each trace. Dynamo-RL runs the same weights on
  every trace.
- **A general method.** At run time the policy needs no performance model of
  the engines and no load forecast, only telemetry. It learns from replays,
  whichever planner made them, so covering a new case means adding its
  replays to the training data and training again.
- **Fast.** A decision is one forward pass of a small network, under a
  millisecond on one CPU core. It searches no candidate fleets and calls no
  model server.

Select it with `type: rl` in a Match Config. The implementation is
`RLAutoscaler` in `adapters/rl.py`, with its weights in
`adapters/rl_policy.npz` and its tests in `tests/test_rl.py`.

> [!NOTE]
> Dynamo-RL serves only the 60 cases of the benchmark, which it was trained
> for. A run with another SLO, pool size, GPUs per worker or GPU budget is
> refused when the replay starts.

## Run it

After the [setup](../README.md#run-the-benchmark) and the
[input preparation](../data/README.md):

```bash
python scripts/prepare_comparison.py --output runs/comparison
python scripts/run_comparison.py runs/comparison/plan.json \
  --rolling --execute --keep-going --planners rl
```

The autoscaler entry of a prepared config has an empty `config`; a config
with any key is rejected:

```yaml
autoscalers:
  - name: Dynamo-RL
    type: rl
    start:
      decode: 2
    config: {}
```

The planner reads the latency objectives, the worker bounds, the GPUs per
worker and the GPU budget from the run. It evaluates its network with NumPy,
which the `sim` extra installs. Like
[Dynamo-MPC](mpc.md#runtime-requirement), it needs replay telemetry with the
`completion_feedback` block and
`backend.replay.telemetry_sample_interval_s: 5`.

## Decision

Every five seconds the planner builds 58 inputs from the telemetry sample of
that instant, from earlier samples and from the case. The network, a residual
network of 1.1 million parameters, scores nine changes of each pool's worker
count: −8, −4, −2, −1, 0, +1, +2, +4 and +8. The score of a pair of changes is
the sum of the two, and the planner takes the best-scored fleet that the case
allows: each pool within its worker bounds, the fleet within the GPU budget,
and the added workers within the GPUs that no requested or draining worker
holds.

On aggregated serving there is one pool, and a change past a bound stops at
the bound. On disaggregated serving a decision changes each pool by at most
four workers.

| Inputs | Count | What they are |
| --- | ---: | --- |
| Load | 8 | Arrival rate, smoothed over a few samples and over five minutes, and its trend; mean input and output length of completed requests, their trend and age; completion rate |
| Queues and cache | 5 | Requests waiting and running in each pool; KV-cache use of the decode workers |
| Latency | 4 | Mean TTFT and mean ITL of the last sample over their objectives, and the requests each mean covers |
| Recent outcome | 4 | Share of the last minute's completions that met the SLO; time since the last fleet change and its direction; time since the start |
| Fleet | 17 | Requested, ready, starting and draining workers of each pool, as a share of the pool's maximum and as a count; GPUs held as a share of the budget |
| Case | 8 | Topology; TTFT and ITL objectives; maximum workers and GPUs per worker of each pool; GPU budget |
| Flags | 8 | Whether a measurement above was available in this sample |
| Start-up time | 4 | Always zero: the benchmark's cases start a worker at once |

No input names the trace, the dataset or a planner.

## Training

The policy was trained once, offline, on saved replays. The training code is
not part of the Gym.

- **Dataset.** Each trace was replayed by its best planner: the leaderboard
  entry with the highest goodput per GPU on that trace among Dynamo-MPC,
  Dynamo-planner, KEDA, Reactive and Static, with its settings for the trace.
  The choice is genie-aided, as it uses the results: Dynamo-MPC on 22 traces,
  Dynamo-planner on 21, KEDA on 8, Reactive on 7 and Static on 2. Every
  five-second step of a replay is one sample: the inputs, the fleet change the
  planner made, the requests completed within the SLO and the GPU-seconds
  held.
- **Sampling.** A trace of n steps contributes about √(n × 17,280) samples, so
  that a long trace does not drown a short one, and up to half of them are
  steps with a fleet change. This gives 754,967 training samples: 754,633
  from these replays and the other 334 from non-best replays of the same
  traces.
- **Learning.** Conservative Q-learning (CQL). The reward of a step is its
  requests within the SLO minus the cost of the GPU-seconds it held.

The policy is scored on the traces it was trained on, so its ranks in the
[current standings](../README.md#current-standings) are in-sample, as are
those of the planners with settings per trace. How it scales a workload
outside the 60 traces is not measured here.
