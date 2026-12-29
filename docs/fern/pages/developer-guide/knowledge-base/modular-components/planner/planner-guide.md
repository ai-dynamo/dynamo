---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Configure Planner
subtitle: Find where each Planner setting is documented, and configure the performance model, burst scaling, and periodic retune.
---

Deploy with [Get Started with Planner](../../../../kubernetes/auto-deployment/planner-get-started.mdx)
first. The [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx)
lists every field, default, and validation rule.

<a id="plannerconfig-reference"></a>
<a id="scaling-modes"></a>
<a id="optimization-target"></a>
<a id="scaling-mode-fields-sla-mode"></a>
<a id="scaling-and-prediction-settings"></a>
<a id="throughput-based-scaling-settings"></a>
<a id="load-based-scaling-settings"></a>
<a id="general-settings"></a>
<a id="traffic-prediction-settings"></a>
<a id="kalman-filter-settings"></a>
<a id="diagnostics-reports"></a>
<a id="runtime-minimum-endpoint-api"></a>
<a id="unavailable-scaling-inputs"></a>
<a id="scheduling--plugin-pipeline"></a>
<a id="dgdr-example"></a>
<a id="integration-with-profiler"></a>
<a id="hierarchical-deployments"></a>
<a id="monitoring-and-limitations"></a>
<a id="current-limitations"></a>
<a id="load-based-scaling"></a>
<a id="general"></a>
<a id="monitoring"></a>
<a id="grafana-dashboard"></a>
<a id="prometheus-metrics"></a>
<a id="advisory-mode"></a>
<a id="diagnostics-metrics"></a>
<a id="html-diagnostics-reports"></a>
<a id="see-also"></a>

## Find a Setting

Planner reads one `PlannerConfig`. On Kubernetes, place it under
`spec.features.planner` in a DynamoGraphDeploymentRequest (DGDR). The profiler
writes the final config, including a generated `ais_perf_model` when available,
to a ConfigMap that the Planner reads with `--config`. Thorough sweeping can add
a separate profile-data ConfigMap; see the [Profiler Guide](../profiler/profiler-guide.md).

| To change | Go to |
|---|---|
| Worker roles, optimization target, or SLA scaling methods | [Choose a Planner Mode](choose-planner-mode.md) |
| Latency targets, replica floors, GPU budget, and advisory validation on Kubernetes | [Tune the Planner](../../../../kubernetes/auto-deployment/dynamo-planner.mdx) |
| A scaling knob, starting from an observed symptom | [When to tune the scaling knobs](../../../../kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs) |
| Predictive sizing cadence, headroom, or feedforward behavior | [Throughput-based scaling reference](../../../../reference/components/planner-configuration.mdx#throughput-based-scaling) |
| Reactive cadence, FPM sampling, scale-down gates, or cooldowns | [Load-based scaling reference](../../../../reference/components/planner-configuration.mdx#load-based-scaling) |
| Replica floors, budgets, topology, or runtime environment | [Core settings](../../../../reference/components/planner-configuration.mdx#core-settings) and [GPU budgets](../../../../reference/components/planner-configuration.mdx#gpu-budget) |
| The traffic predictor and its warmup | [Load prediction reference](../../../../reference/components/planner-configuration.mdx#load-prediction), [predictor examples](planner-examples.md#custom-load-predictors), and [Kalman filter tuning](planner-examples.md#kalman-filter-tuning) |
| The performance model behind `sla` | [Performance Model](#performance-model-sla-mode) on this page |
| Pipeline cadence, tick deadlines, or external plugins | [Scheduling and plugin pipeline reference](../../../../reference/components/planner-configuration.mdx#scheduling-and-plugin-pipeline) and [Runtime Pipeline](planner-design.md#runtime-pipeline) |
| Metrics, diagnostics reports, missing inputs, or runtime floor and budget changes | [Planner Operations](planner-operations.md) |
| Backend requirements and scale-down limitations | [Current Limitations](planner-operations.md#current-limitations) |
| Scaling for bursts, rate steps, and mixed prompt lengths | [Burst Scaling](#burst-scaling-experimental) on this page |
| One policy that decides both pools together, by a model of the engines or by a decision model | [MPC and Agent Scaling](#mpc-and-agent-scaling-experimental) on this page |
| Router and Planner parameters, retuned from served traffic | [Periodic Retune](#periodic-retune-experimental) on this page |
| Several DGDs, a shared GPU budget, or one endpoint over multiple pools | [Global Planner Guide](global-planner-guide.md) |

<a id="pre-deployment-sweeping"></a>

## Performance Model (SLA mode)

With `optimization_target: sla`, Planner converts latency targets into replica
counts using a per-role performance model. `pre_deployment_sweeping_mode`
selects how bootstrap data is generated: `rapid` (default), `thorough`, or
`none`. See [Warm up the performance model](../../../../kubernetes/auto-deployment/dynamo-planner.mdx#warm-up-the-performance-model)
for the cost and accuracy of each.

SLA mode constructs each role's model through
`aisim_core.sdk.RustForwardPassPerfModel.best_available(config)`. Set
`ais_perf_model` to one config per deployed worker type: a list with a `prefill` and a
`decode` config for disaggregated deployments, or an `aggregated` config for an
aggregated deployment. Each config in a list names its `worker_type`. One config
without `worker_type` covers every worker type. For the keys of a config, see
[Unified perf-model input](https://github.com/ai-dynamo/aisimulate/blob/main/docs/perf-model/configuration.md#unified-perf-model-input)
in the AISimulate documentation.

New configurations default to `estimation_mode: auto` and `fallback_policy: deny`.
Auto searches `op_level`, `fpm_interpolation`, then `fpm_regression`; `deny` prevents
fallback only when you explicitly select a mode. Without `ais_perf_model`, the
Planner creates a cold `fpm_regression` model and trains it from self-benchmark
or live forward-pass metrics (FPM).

Each config accepts the complete upstream schema, including ordered `systems_paths`,
`database_mode`, `transfer_policy`, quantization and speculation settings, and
nested `estimator_config` controls. Explicit estimator controls override the
Planner's sampling defaults. `fpm_sample_bucket_size: 16` corresponds to a
`[4, 4]` grid; regression and correction may use separate grids. Unknown fields
are rejected, and so is a worker type that appears twice. The retired
`aic_perf_model` field and `hf_id` / parallel-pick shape are rejected.

> [!WARNING]
> **Deprecated.** Use a list of configs. Removed in v1.9. The `roles` and
> `dataset_profiles` keys of `ais_perf_model` still work and print one warning.
> `dynamo.replay.run_trace_replay` and `run_synthetic_trace_replay` print it too for a
> `planner_config` written this way. `roles` and `dataset_profiles` can be written
> together when they name different worker types. Either of them next to any other key
> of `ais_perf_model` is an error.

At startup, the planner always tries to fetch self-benchmark results from the `get_perf_metrics` Dynamo endpoint. If unavailable, it falls back to rapid-mode AIC interpolation data or profiler-generated data (npz or JSON) at `profile_results_dir` when configured. These sources are converted to ForwardPassMetrics and used to tune or bootstrap the perf model. With `pre_deployment_sweeping_mode: none`, the planner can still start; throughput decisions report `model_not_ready` until native AIS estimates are available or enough live FPMs have warmed the regression fallback.

KV hit rate and speculative decode accept length are runtime signals rather
than predicted traffic shape. Planner reuses the latest valid observations;
before any arrive, it applies no prefix-cache discount and uses accept length `1.0`.

Configure the role models in a DynamoGraphDeploymentRequest:

```yaml
spec:
  features:
    planner:
      optimization_target: sla
      mode: disagg
      ais_perf_model:
        - worker_type: prefill
          model: Qwen/Qwen3-32B
          system: h200_sxm
          backend: vllm
          estimation_mode: auto
          fallback_policy: deny
          tp: 1
        - worker_type: decode
          model: Qwen/Qwen3-32B
          system: h200_sxm
          backend: vllm
          estimation_mode: auto
          fallback_policy: deny
          tp: 1
          estimator_config:
            fpm_regression:
              sampling:
                bins_per_axis: [4, 4]
                max_observations: 64
              min_observations: 5
```

> [!NOTE]
> With `optimization_target: sla`, the profiler compares `model`, `system`, `backend`,
> `tp`, and the other parallelism keys of each config with the deployment it selects. A
> key you leave out counts with its default, so no `tp` means `tp: 1`. A difference fails
> the request, for example
> `ais_perf_model entry for prefill: tp=1 conflicts with selected deployment tp=2`.
> Leave `ais_perf_model` unset to let the profiler write it. For the full rule, see
> [`ais_perf_model` in the DynamoGraphDeploymentRequest reference](../../../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#performance-model-and-pre-deployment-sweeping).

## Burst Scaling (Experimental)

> [!WARNING]
> **Experimental.** The options were developed and compared in planner-in-the-loop replay. On a
> live Planner the Prometheus reader is covered by unit tests only: run with `advisory: true`
> first, and compare the recommendations with the replica counts the deployment needed.

The throughput loop sizes each pool for the mean request rate of its interval, and the load loop
reacts to the engines' own latency estimates. Neither sees a burst that is shorter than its
interval, and an estimate can stay below the target while the latency users observe misses it.
`burst_scaling` adds the frontend's request counters and latency histograms, read from Prometheus
once per scrape, as a second source of evidence for both loops. Every option is off by default; a
config without `burst_scaling` scales exactly as before.

| Symptom | Option | What it changes |
|---|---|---|
| The pool is sized for the interval mean, and bursts inside the interval miss the SLA | `throughput.peak_demand` | Throughput sizing uses the peak of the short-window request rate when it is above the predicted demand |
| The performance model overestimates what a replica sustains within the SLA | `throughput.sla_feedback` | The utilization that throughput sizing plans for is lowered while the frontend observes misses |
| The load loop scales a pool down between bursts and the next burst misses the SLA | `load.scale_down_floor` | A scale-down is refused unless the smaller pool still serves the recent peak rate |
| Observed TTFT or ITL misses the SLA while the engines' estimates stay below it | `load.observed_latency` | The observed latency triggers a scale-up too |

`load.observed_latency` comes with four guards, each on by default once the option is on:

- **Feasibility.** A request whose prefill alone takes longer than `ttft_ms` on an idle engine
  misses the target at any pool size. The Planner estimates the share of such requests from the
  buckets of the input-length histogram, with the performance model's prefill time at each bucket
  edge, and subtracts it from the miss share. It is an estimate over buckets, not a classification
  of single requests. When the mean input length is itself that long, misses are counted against
  idle prefill time + `ttft_ms` instead, so a growing queue still scales the pool.
- **Learned capacity.** When the observed latency triggers at `n` replicas, the Planner remembers
  the request rate per replica that missed the target, and for 30 minutes a scale-down does not
  count on more than that. Without it, a performance model that overestimates
  the capacity makes the pool oscillate: the observed latency scales it up, and the scale-down
  check returns it to the size that missed.
- **Effect check.** When two scale-ups in a row do not reduce the observed excess, the trigger is
  disabled for 30 minutes and the Planner logs a warning.
- **Upper bound.** The trigger does not take a pool above twice the replicas the performance
  model asks for at the recent peak rate (`observed_latency_min_utilization: 0.5`).

This configuration enables the options of both loops that add capacity for bursts:

```yaml
mode: disagg
optimization_target: sla
ttft_ms: 500
itl_ms: 50
enable_throughput_scaling: true
enable_load_scaling: true
throughput_target_utilization: 0.85
burst_scaling:
  throughput:
    peak_demand: true
  load:
    scale_down_floor: true
    observed_latency: true
```

The options trade GPUs for SLA attainment: they add replicas for the peaks, and the learned
capacity keeps them while a pool is close to its limit. Replay a recorded trace with and without
them to see both sides before you enable them; see
[Replay Burst Scaling](aisimulate-planner-replay.mdx#replay-burst-scaling).

Requirements and limits:

- `optimization_target: sla`, `throughput_metrics_source: frontend`, and a performance model for
  the options that need a per-replica capacity (`scale_down_floor`, the feasibility guard, and the
  upper bound). Without the capacity those options stand down one by one.
- The frontend's histogram buckets set what can be observed. A TTFT miss is counted from the
  largest bucket edge that is not above `ttft_ms`, so choose `ttft_ms` at or just above an edge.
- Prometheus must scrape the frontend at `signals.scrape_interval_seconds`. When Prometheus returns
  nothing newer than `signals.max_staleness_seconds`, the options stand down until samples arrive;
  a utilization that `sla_feedback` calibrated stays in force meanwhile. An interval is read only
  when every frontend that Prometheus returns was scraped in it: while Prometheus, or the scrape
  of one frontend, stalls, Prometheus repeats the last scrape, and nothing is read. When scrapes
  return, the requests counted meanwhile are spread evenly over the intervals of the gap, so a
  stall is read neither as intervals without traffic nor as a burst after it. A frontend that
  Prometheus fails to scrape (its `up` is 0) is waited for in the same way, for up to
  `signals.max_staleness_seconds`; after that the series go on without it. A frontend that is
  no longer a scrape target is not waited for.
- The section is fixed at startup, and a config that enables an option cannot use `retune`.

| Next | Guide |
|---|---|
| Understand the series, the windows, and each rule | [Planner Design](planner-design.md#burst-scaling-experimental) |
| Look up every field and default | [`burst_scaling` reference](../../../../reference/components/planner-configuration.mdx#burst-scaling-experimental) |
| Compare the options on a recorded trace | [Replay Burst Scaling](aisimulate-planner-replay.mdx#replay-burst-scaling) |

## MPC and Agent Scaling (Experimental)

> [!WARNING]
> **Experimental.** Both policies were developed in planner-in-the-loop replay. On a live Planner
> they read the frontend's Prometheus series; that path is covered by unit tests and by replay
> with emulated series only. Run with [`advisory: true`](../../../../reference/components/planner-configuration.mdx#advisory-mode)
> first.

The throughput and load loops size each pool on its own. `mpc_scaling` and `agent_scaling` each
replace both loops with one policy that chooses the prefill and decode replicas together, toward
the most requests within `ttft_ms` and `itl_ms` per GPU-second. They are the Dynamo-MPC and
Dynamo-Agent entries of the [Autoscaling Gym](https://github.com/ai-dynamo/dynamo/tree/main/gyms/planner-gym),
which compares them with the Planner's loops on 60 traces.

| Policy | How it decides | Needs |
|---|---|---|
| `mpc_scaling` | Forecasts the arrival rate, predicts TTFT and ITL of the candidate fleets with the performance model over a horizon that covers the cold-start delay, and takes the fleet with the most good requests per GPU-second | `ais_perf_model`, written as perf model configs and not as `dataset_profiles` |
| `agent_scaling` | Sends the admissible fleets and the measured outcomes to a decision model, and applies its choice at or above `min_confidence` | A decision endpoint and a positive `max_gpu_budget` |

```yaml
mode: agg
optimization_target: sla
ttft_ms: 2000
itl_ms: 50
max_gpu_budget: 40
ais_perf_model:
  model: Qwen/Qwen3-32B
  system: h200_sxm
  backend: vllm
mpc_scaling:
  enabled: true
  cold_start_seconds: 30
```

```yaml
mode: disagg
optimization_target: sla
ttft_ms: 2000
itl_ms: 50
max_gpu_budget: 40
agent_scaling:
  enabled: true
  base_url: http://127.0.0.1:18080
  model: PelaAI/KnowLine-31B-Gen1
```

`base_url` is the address at which the Planner reaches the decision server. `127.0.0.1:18080` is
the server of the [Dynamo-Agent guide](https://github.com/ai-dynamo/dynamo/blob/main/gyms/planner-gym/docs/dynamo-agent.md)
on the Planner's own host; a Planner in a pod needs the server's Service address.

Each policy is a builtin plugin of the [runtime pipeline](planner-design.md#runtime-pipeline):
it proposes absolute replica targets, and the minimum endpoints, the GPU budget, and the later
stages apply to them as to any proposal.

Requirements and limits:

- `optimization_target: sla` and `mode` `agg` or `disagg`. A config that enables one policy has
  the load and throughput loops off, and cannot enable the other policy, `retune`, or
  `burst_scaling`.
- Both learn from the outcomes of completed requests, and neither substitutes a guess for a
  missing measurement: without feedback a policy holds the fleet, and the tick records a
  rejected proposal (`mpc_scale_no_feedback` or `agent_scale_no_feedback`).
- `feedback: frontend`, the default, reads the outcomes from the frontend's Prometheus series,
  one 5-second scrape at a time: the requests that ended and those of them that succeeded
  (`requests_total` by status), and the TTFT and ITL histograms. A live Planner reads them from
  Prometheus, and replay emulates them. The share of requests within an
  objective is read from the histogram bucket that holds it, so its resolution is the bucket
  width of the frontend (`DYN_METRICS_TTFT_*`, `DYN_METRICS_ITL_*`); the ITL share counts token
  gaps, not requests. A request that completes without an output token counts as completed and
  meets no objective: the shares apply to the completions that produced a first token. In each
  scrape these are at most the requests that ended with output (the count of
  `output_sequence_tokens`), and at most the first tokens observed until then, so the first
  token of a stream that is still open counts for no other request. Prometheus must scrape the
  frontend every 5 seconds
  (`burst_scaling.signals.scrape_interval_seconds`), and a scrape is read one scrape later
  (`lag_scrapes: 1`). While the newest sample is older than 10 seconds when the series are
  read, the policy holds the fleet; `burst_scaling.signals.max_staleness_seconds` does not
  change that limit. A sample is dated at the end of its 5-second interval and holds scrapes
  taken in that interval, so a scrape can be up to 5 seconds older. While Prometheus, or the
  scrape of one frontend, stalls, no sample is produced, and the policy holds the fleet after
  10 seconds instead of reading intervals without traffic. When scrapes return, the intervals
  of the gap get their samples, with the requests counted meanwhile spread evenly over them.
  The same holds while Prometheus fails to scrape a frontend, for up to
  `burst_scaling.signals.max_staleness_seconds`: after that the policy reads the other
  frontends alone.
- The first requests that end with a new status or error type create a series on the frontend.
  Such a series counts from zero when the frontend was scraped before, so its first requests
  are counted.
- A live Planner takes the request rate from the same series, under the same 10-second
  limit: the requests the frontend started over the policy's `adjustment_interval_seconds`,
  rounded up to whole scrape intervals, up to the newest readable scrape. The request lengths
  and the KV hit rate are averages over `throughput_adjustment_interval_seconds`. The request
  rate is kept when that window has no ITL, as with responses of one token, and when no request
  ended in it: the policy then gets the request lengths that were last measured. Replay hands
  a policy the requests of its interval as the simulator counts them, without the scrape lag.
- `feedback: telemetry` reads the per-request feedback of replay telemetry and works in replay
  only: a live Planner refuses it at startup. It is scored against the SLA of the replay, so set
  that to the Planner's `ttft_ms` and `itl_ms` (`sla_ttft_ms` and `sla_itl_ms`, or
  `evaluation.sla`).
- A fleet outside the minimum endpoints, `max_replicas`, or the GPU budget is first brought back
  inside them. `agent_scaling` does that without asking the model.
- A worker that is starting belongs to the fleet a policy decides on, so holding the fleet does
  not cancel a scale-up that is in flight. A worker that was removed holds its GPUs until it has
  drained: with frontend feedback, replay counts the draining workers, and a live Planner takes
  the workers that left the fleet to drain until the deployment has settled. No worker is added
  on GPUs that a draining worker holds.
- The MPC searches the candidate fleets on a thread of its own, so a long search (many fleets,
  a long `cold_start_seconds`) does not block the Planner. A decision that is not ready when the
  pipeline's deadline passes is not applied, and the ticks that follow hold the fleet until that
  search has ended. The controller does not record that decision, so the next search plans from
  the fleet in service.
- The MPC records a decision once the pipeline has the fleet it applies. A fleet that a later
  stage or a budget changed is recorded as it was applied. A decision that a constraint dropped,
  whose tick was skipped, or that the Planner made with `advisory: true` is not recorded.
- The sections are fixed at startup. A runtime change of the GPU budget, the minimum endpoints,
  or the SLA targets builds the policy again: it applies from the next decision, and a policy
  on frontend feedback first waits for the scrapes that begin after the change. A minimum above
  `max_replicas` is rejected, and so is a `max_gpu_budget` that the policy cannot run with: one
  below the GPUs of the smallest fleet it plans, or none where `agent_scaling` is on or the
  replica bounds alone leave more than 100,000 fleets.

| Next | Guide |
|---|---|
| Look up every field and default | [`mpc_scaling` and `agent_scaling` reference](../../../../reference/components/planner-configuration.mdx#mpc-and-agent-scaling-experimental) |
| Replay a policy offline, or compare both in a recommendation | [Replay MPC and Agent Scaling](aisimulate-planner-replay.mdx#replay-mpc-and-agent-scaling-experimental) |
| The MPC's model and its settings | [Dynamo-MPC guide](https://github.com/ai-dynamo/dynamo/blob/main/gyms/planner-gym/docs/mpc.md) |
| The decision request and the model | [Dynamo-Agent guide](https://github.com/ai-dynamo/dynamo/blob/main/gyms/planner-gym/docs/dynamo-agent.md) |

## Periodic Retune (Experimental)

> [!WARNING]
> **Experimental.** `retune.executor` selects where retune runs. With `local`, the default, it runs
> only in offline simulation: `aisimulate predict --stack dynamo` and
> `dynamo.replay.run_trace_replay`, and a live Planner rejects it at startup. With `dgdr`, a live
> Planner on Kubernetes retunes three KV router knobs, and with scaling its own Planner fields,
> through DGDR v1beta2 Requests; it is for development clusters only. See
> [Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md).

Retune lets the Planner tune its own runtime parameters from the traffic it served. Every
`retune.interval_seconds`, it takes the window of the request trace that just ended and replays it
once per candidate parameter point, on the deployment's engine configuration and from the replica
counts at the window start. It scores each candidate on `retune.objective`, by default SLA goodput
per GPU: SLA-good output tokens per second of the window, divided by the GPUs provisioned. The
objective takes the DGDR v1beta2 `spec.objective.metric` values, such as `ThroughputPerGPU` or
`TTFT`; see [Objectives](../../../../reference/components/planner-configuration.mdx#objectives).
When the best candidate beats the current point on the same window by more than
`min_improvement_percentage`, the Planner switches to it.

Retune searches parameters a running deployment can change without a restart:

- **Router parameters** of the KV router, in `retune.router`: `overlap_score_credit`,
  `prefill_load_scale`, `temperature`, and four more `/router_policy` parameters.
- **Planner runtime fields**, in `retune.planner`: the scaling policy (which scaling modes run, and
  their intervals), load-scaling sensitivity, the load predictor,
  `max_throughput_scaling_replicas`, and the thresholds of `optimization_target: load`.

The engine, the topology, the router mode, Planner settings fixed at startup such as
`scheduling.scale_interval_seconds` and the FPM sampling, and `ttft_ms` / `itl_ms` stay as
configured. Minimum worker counts and GPU budgets are user constraints: retune never searches
them, and every candidate replays within them.

Retune supports two scenarios:

| Scenario | Planner | Searched | Each candidate replay |
|---|---|---|---|
| Fixed replicas | Retune-only mode: `retune` set with both `enable_load_scaling: false` and `enable_throughput_scaling: false`. The Planner never scales | Router parameters | Keeps the replica counts fixed |
| Autoscaling | Load-based or throughput-based scaling, or both. `retune.objective` must be `GoodputPerGPU` or `ThroughputPerGPU`, because the candidates' GPU counts differ | Router parameters, Planner fields, or both | Runs the current Planner with the candidate's fields |

With `advisory: true`, the Planner still runs every sweep but only records the decision it would
apply, with outcome `advisory`; the router and Planner parameters keep their starting values.

A decision lands at least one Planner tick after its sweep launches, and later when
`decision_latency_seconds` models the sweep's duration; the old parameters serve traffic until
then. All candidates of a window share one random seed, so a candidate that changes
no routing or scaling decision ties the current point and is kept. A candidate that changes
decisions is judged on one replay of one window, so `min_improvement_percentage` sets the margin
it must clear; see
[Measure the Gain](aisimulate-planner-replay.mdx#measure-the-gain).

This minimal fixed-replica configuration searches the 108-point default router domain every six
hours. It is a `PlannerConfig` for the `planner_config` argument of `dynamo.replay.run_trace_replay`
(see [Run Retune from Python](aisimulate-planner-replay.mdx#run-retune-from-python)), not a DGDR
`spec.features.planner` fragment: a live Planner rejects it, because it uses the default
`executor: local`. In `aisimulate predict`, the `planner` section takes `retune` and the two
scaling flags, and `mode` comes from `engine.mode`; see
[Scenario 1](aisimulate-planner-replay.mdx#scenario-1-fixed-replicas-router-only).

```yaml
mode: disagg
enable_load_scaling: false
enable_throughput_scaling: false
retune:
  interval_seconds: 21600
  router: default
```

| Next | Guide |
|---|---|
| Run retune offline and read its decisions | [Simulate Retune](aisimulate-planner-replay.mdx#simulate-retune-experimental) |
| Run retune on a live development cluster | [Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md) |
| Understand windows, candidates, scoring, and decision timing | [Planner Design](planner-design.md#retune-experimental) |
| Look up every field and the search-domain syntax | [`retune` reference](../../../../reference/components/planner-configuration.mdx#retune-experimental) |
