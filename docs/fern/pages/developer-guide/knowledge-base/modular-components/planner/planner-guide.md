---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner Guide
subtitle: Configures Planner optimization targets, scaling modes, and PlannerConfig fields for production deployments.
---

The Dynamo Planner is an autoscaling controller that adjusts prefill and decode engine replica counts at runtime to meet latency SLAs. It reads traffic signals (Prometheus metrics or load predictor output) and engine performance models to decide when to scale up or down.

Forward Pass Metrics (FPM) are per-iteration scheduler records from inference workers. They describe batch composition, queue depth, token counts, and forward-pass duration. The Planner uses these records to tune its performance model from live traffic or to build a regression model when a native AISimulate estimate is unavailable.

For a quick overview, see the [Planner overview](overview.md). For architecture internals, see [Planner Design](planner-design.md).

## Scaling Modes

The planner supports four optimization targets that determine how scaling decisions are made:

- **`throughput`** (default): Uses static thresholds on queue depth and KV cache utilization. No SLA targets or profiling needed. Works out of the box.
- **`latency`**: Same approach as `throughput` but with more aggressive thresholds — scales up earlier and tolerates less queuing. Ideal for latency-sensitive workloads.
- **`load`**: Uses user-defined prefill queue token thresholds and decode KV utilization thresholds for reactive load-based scaling.
- **`sla`**: Uses the Planner engine-query layer with forward-pass estimates from the AIConfigurator compatibility API in the `aisim` wheel, plus online FPM tuning or FPM regression fallback, to target specific TTFT/ITL values. Supports both throughput-based (predictive) and load-based (reactive) scaling modes. For advanced users who need precise SLA control.

**When to use which:**

- Start with **`throughput`** (the default) — it works immediately with no configuration.
- Switch to **`latency`** if your workload has strict latency requirements and you prefer to over-provision rather than queue.
- Use **`load`** when you want direct control through prefill queue and decode KV utilization thresholds.
- Use **`sla`** when you want to target specific TTFT/ITL values with native AISimulate estimates, optional bootstrap profiling data, or live FPM warmup.

## PlannerConfig Reference

The planner is configured via a `PlannerConfig` JSON/YAML object. When using the
profiler, place this under `spec.features.planner` in the DGDR spec. Any
PlannerConfig field listed below can be set there; DGDR passes that object to
the Planner service for validation.

> [!NOTE]
> This section covers the most common fields. For every field, sub-object, default, and validation rule, see the [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx).

```yaml
spec:
  features:
    planner:
      mode: disagg
      backend: vllm
      # optimization_target defaults to "throughput" — works out of the box
```

For SLA-based scaling:

```yaml
spec:
  features:
    planner:
      optimization_target: sla
      enable_throughput_scaling: true
      enable_load_scaling: false
      pre_deployment_sweeping_mode: rapid
      mode: disagg
      backend: vllm
```

To evaluate Planner behavior without changing replica counts, turn on advisory mode:

```yaml
spec:
  features:
    planner:
      advisory: true
```

Advisory mode is suggestion-only. The Planner computes recommended replica counts, logs them, exports them as diagnostics, and shows them in HTML reports. The recommendations are not applied as scaling decisions: the Planner does not execute scaling actions or change the deployment. Planner-in-the-loop replay honors it too: the replay keeps the simulated deployment fixed, reports the recommendations, and records [retune](#periodic-retune-experimental) decisions without applying them; see [Replay in Advisory Mode](aisimulate-planner-replay.mdx#replay-in-advisory-mode).

### Optimization Target

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `optimization_target` | string | `throughput` | `throughput`: scale based on queue/utilization thresholds. `latency`: aggressive low-latency thresholds. `load`: user-defined prefill queue and decode KV utilization thresholds. `sla`: AISimulate performance modeling with `ttft_ms`/`itl_ms` targets. |

When `optimization_target` is `throughput`, `latency`, or `load`, load-based scaling is automatically enabled and throughput-based scaling is disabled. The `ttft_ms`/`itl_ms` fields are ignored.

### Scaling Mode Fields (SLA mode)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enable_throughput_scaling` | bool | `true` | Enable throughput-based scaling. Only used when `optimization_target: sla`. |
| `enable_load_scaling` | bool | `false` | Enable load-based scaling. Only used when `optimization_target: sla`. |

At least one scaling mode must be enabled when using `optimization_target: sla`.

### Pre-Deployment Sweeping

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `pre_deployment_sweeping_mode` | string | `rapid` | How to generate optional bootstrap performance data: `rapid` (AIC simulation, ~30s), `thorough` (real GPUs, 2-4h), or `none` (skip). |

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
are rejected, and so is a worker type that appears twice.

Configure model identity and estimator controls through `ais_perf_model`.
The retired `aic_perf_model` field and `hf_id` / parallel-pick shape are rejected.

> [!WARNING]
> **Deprecated.** Use a list of configs. Removed in v1.9. The `roles` and
> `dataset_profiles` keys of `ais_perf_model` still work and print one warning.
> `dynamo.replay.run_trace_replay` and `run_synthetic_trace_replay` print it too for a
> `planner_config` written this way. `roles` and `dataset_profiles` can be written
> together when they name different worker types. Either of them next to any other key
> of `ais_perf_model` is an error.

At startup, the planner always tries to fetch self-benchmark results from the `get_perf_metrics` Dynamo endpoint. If unavailable, it falls back to rapid-mode AIC interpolation data or profiler-generated data (npz or JSON) at `profile_results_dir` when configured. These sources are converted to ForwardPassMetrics and used to tune or bootstrap the perf model. With `pre_deployment_sweeping_mode: none`, the planner can still start; throughput decisions report `model_not_ready` until native AIS estimates are available or enough live FPMs have warmed the regression fallback.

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

### Throughput-Based Scaling Settings

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `throughput_adjustment_interval_seconds` | int | `180` | Seconds between throughput-based scaling decisions. |
| `max_throughput_scaling_replicas` | int | `8` | Maximum replica-count change per component from one throughput observation. The capped target persists until the next throughput observation. GPU and power budgets may reduce it further; endpoint and out-of-band budget recovery take precedence. |
| `throughput_metrics_source` | string | `frontend` | Prometheus traffic source for throughput scaling: `frontend` reads `dynamo_frontend_*` metrics from the public Frontend; `router` reads `dynamo_component_router_*` metrics from a LocalRouter. Use `router` for pool-local Planner in GlobalPlanner deployments. |
| `throughput_target_utilization` | float | `1.0` | Share of the modeled per-replica capacity that throughput sizing plans to use: replicas = `ceil(demand / (utilization × capacity))`. `1.0` sizes at the capacity; a lower value adds headroom. Range `(0, 2]`. |
| `throughput_require_eligible_capacity` | bool | `false` | Do not size a pool from a capacity estimate that misses the SLA; the decision reason is `capacity_misses_sla`. While the estimate misses, the pool has no throughput lower bound, and the other pool of a disaggregated deployment is still sized. |
| `throughput_mode` | string | `floor` | `floor`: the sized replica count is a lower bound for load-based scaling. `feedforward`: load-based scaling keeps the level, and the sized count applies only when load-based scaling scales up, when demand rises by one replica's share, or as a scale-down target while every engine is idle. `feedforward` requires `optimization_target: sla`, both scaling modes, and `mode` `disagg` or `agg`. See [Feedforward Mode](planner-design.md#feedforward-mode). |
| `min_endpoint` | int | `1` | Minimum endpoints for `agg` mode. In `disagg` mode, applies the same minimum to prefill and decode. In `prefill` or `decode` mode, supplies the active role when its role-specific field is `null`. May be `0` for scale-to-zero compatibility. |
| `prefill_min_endpoint` | int or `null` | `null` | Minimum prefill endpoints for `disagg` and `prefill` modes. When set, replaces the prefill value from `min_endpoint`. Must be at least `1`. |
| `decode_min_endpoint` | int or `null` | `null` | Minimum decode endpoints for `disagg` and `decode` modes. When set, replaces the decode value from `min_endpoint`. Must be at least `1`. |
| `max_gpu_budget` | int | `8` | Maximum total GPUs the planner may allocate. |
| `ttft_ms` | float | `500.0` | TTFT SLA target (ms) for scaling decisions. |
| `itl_ms` | float | `50.0` | ITL SLA target (ms) for scaling decisions. |

### Load-Based Scaling Settings

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `load_adjustment_interval_seconds` | int | `5` | Seconds between FPM tuning updates and load-based scaling decisions. Even when only throughput scaling is enabled, live FPM observations are fed into the perf model at this interval. Must be shorter than `throughput_adjustment_interval_seconds`. |
| `max_num_fpm_samples` | int | `64` | Maximum retained FPM observations for online tuning or regression. |
| `fpm_sample_bucket_size` | int | `16` | Number of buckets for observation retirement (must be a perfect square). |
| `load_scaling_down_sensitivity` | int | `80` | SLA-mode scale-down sensitivity 0–100 (100=aggressive). 0 blocks model-based scale-down, but a fully idle pool still shrinks one replica at a time to its endpoint floor (minimum 1); see [Unavailable Scaling Inputs](#unavailable-scaling-inputs). Ignored unless `optimization_target` is `sla`. |
| `load_min_observations` | int | `5` | Minimum observations before making scaling decisions. |
| `load_scale_down_min_completion_ratio` | float or `null` | `null` | In-flight veto: no load-based scale-down while completions are below this fraction of arrivals over the request-flow window (at least 20 arrivals). Needs the request flow, which a live Planner receives on throughput ticks only. Range `(0, 1]`; `null` disables. |
| `load_scale_down_spacing_request_factor` | float | `0.0` | Minimum time between load-based scale-downs of a pool, as a multiple of the mean request duration (at most 600 seconds). Needs the request flow and its mean request duration. `0` disables. |
| `load_scale_down_hold_share_ticks` | float | `0.0` | A scale-down of a pool needs `floor(value × G / g)` consecutive load ticks, where `G` is the GPU count of the ready fleet and `g` the GPU count of one replica of the pool. Range `[0, 100]`; `0` disables. |
| `load_scale_cooldown_seconds` | float | `0.0` | No load-based scaling change of a pool for this many seconds after one, scale-ups included. Each pool has its own cooldown. `0` disables. |
| `load_agg_itl_estimate` | string | `worst_case` | Aggregated ITL estimate in SLA mode: `worst_case` (a forward pass that carries a typical prefill) or `expected` (an estimate of the mean over decode passes with and without prefill). Ignored unless `mode` is `agg`. |

Eight of these fields are off by default, and a config that sets none of them scales exactly as a Planner without them: the three rows from `throughput_target_utilization` to `throughput_mode`, and the five rows from `load_scale_down_min_completion_ratio` to `load_agg_itl_estimate`. The Planner reads them at startup; the runtime configuration API rejects them and retune does not search them. For the symptom each one addresses and a starting value, see [When to tune the scaling knobs](../../../../kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs). For the rules, see [Scale-Down Gates and Cooldown](planner-design.md#scale-down-gates-and-cooldown) and [Feedforward Mode](planner-design.md#feedforward-mode).

### General Settings

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `mode` | string | `disagg` | Planner mode: `disagg`, `prefill`, `decode`, or `agg`. |
| `backend` | string | `vllm` | Backend: `vllm`, `sglang`, `trtllm`, or `mocker`. |
| `environment` | string | `kubernetes` | Runtime environment: `kubernetes`, `virtual`, or `global-planner`. |
| `namespace` | string | env `DYN_NAMESPACE` | Dynamo logical/runtime namespace for the deployment. |
| `advisory` | bool | `false` | Suggestion-only mode. Compute, log, export, and report recommended replica counts without executing scaling actions or changing the deployment. Planner-in-the-loop replay honors it too and records retune decisions without applying them. |

### Traffic Prediction Settings

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `load_predictor` | string | `arima` | Prediction method for request count, ISL, and OSL: `constant`, `arima`, `kalman`, or `prophet`. Runtime metadata such as KV hit rate and speculative decode accept length uses the latest valid observation instead. |
| `load_predictor_log1p` | bool | `false` | Apply log1p transform to predicted request count, ISL, and OSL data. |
| `prophet_window_size` | int | `50` | Window size (seconds) for Prophet predictor. |
| `load_predictor_warmup_trace` | string | `null` | Path to a warmup trace file for bootstrapping predictions. |

KV hit rate and speculative decode accept length are runtime engine/router signals, not traffic shape. The planner stores the latest valid observation for each signal and reuses it until a newer valid value arrives. On cold start, missing KV hit rate means no prefix-cache discount, and missing accept length means `1.0`.

### Kalman Filter Settings

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `kalman_q_level` | float | `1.0` | Process noise for level component. |
| `kalman_q_trend` | float | `0.1` | Process noise for trend component. |
| `kalman_r` | float | `10.0` | Measurement noise. |
| `kalman_min_points` | int | `5` | Minimum data points before Kalman predictions activate. |

### Diagnostics Reports

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `report_interval_hours` | float or `null` | `24.0` | Generate an HTML diagnostics report every N hours (simulated time). Set to `null` to disable periodic report generation. |
| `report_output_dir` | string | `./planner_reports` | Directory for HTML diagnostics reports. |
| `live_dashboard_port` | int | `8080` | Port for the live diagnostics dashboard HTTP server. Set to `0` to disable. When enabled, visit `http://host:port/` to view a real-time Plotly report of accumulated snapshots. |
| `control_api_port` | int | `9086` | Port for the loopback-only runtime endpoint and GPU budget API. Set to `0` to disable. |

### Runtime Minimum Endpoint API

The Planner listens on `127.0.0.1:<control_api_port>` and supports `GET` and partial `PATCH` requests at `/v1/min-endpoints`. The API has no authentication and is not exposed by a Kubernetes Service. It uses `prefill_min_endpoint` and `decode_min_endpoint` in disaggregated mode, the active component's field in single-component mode, and `min_endpoint` in aggregated mode. Every mode also accepts `min_gpu_budget` and `max_gpu_budget`. A response includes the active endpoint fields and both GPU budgets. Updates are process-local, are not written back to the Planner ConfigMap, and apply to the next planner tick.

In Kubernetes, port-forward to the Planner pod and patch the active mode's field. The following example updates a Planner in `disagg` mode:

```bash
kubectl port-forward pod/<planner-pod> 9086:9086
curl http://127.0.0.1:9086/v1/min-endpoints
curl --request PATCH http://127.0.0.1:9086/v1/min-endpoints \
  --header 'Content-Type: application/json' \
  --data '{"prefill_min_endpoint": 8, "decode_min_endpoint": 8, "min_gpu_budget": 16, "max_gpu_budget": 64}'
```

The update is atomic. Use `-1` to disable either GPU budget. The Planner rejects malformed values, fields that are inactive for the current mode, a `min_gpu_budget` greater than `max_gpu_budget` when both are enabled, and minimum footprints that exceed `max_gpu_budget` or the configured power budget. The same checks run at startup, so an infeasible minimum configuration fails before the Planner enters its tick loop. Scale-up has no per-component maximum endpoint setting; the existing GPU, power, Global Planner, and cluster-capacity limits remain the upper bounds.

> [!WARNING]
> If a scaling submission loses its acknowledgement after the Planner stops waiting for it, a later submission error leaves the outcome unknown. The Planner then stops automatic effect submission to avoid duplicating an action that the remote service might have applied. Runtime `GET` and `PATCH` remain available. Verify the deployment's desired and Ready replica counts, then restart the Planner to resume automatic submission.

The same diagnostic signals surfaced in these reports are also exported as Prometheus metrics under the `dynamo_planner_*` prefix—for example estimated TTFT/ITL (`dynamo_planner_estimated_ttft_ms`, `dynamo_planner_estimated_itl_ms`), recommended replica counts (`dynamo_planner_predicted_num_prefill_replicas`, `dynamo_planner_predicted_num_decode_replicas`), per-engine capacity and FPM queue depths, and load/throughput scaling decision enums.

The Replica Counts plot overlays actual prefill/decode replicas with discrete recommendation markers for the Planner's recommended prefill/decode replicas. When `advisory: true`, these recommended counts are suggestions only; the Planner records what it would do without applying the change.

### Unavailable Scaling Inputs

`dynamo_planner_signal_unavailable{component,signal}` reports missing inputs on
their most recent scheduled observation. After the consecutive-observation
threshold defined by `SIGNAL_DEGRADATION_OBSERVATIONS` in
[planner_metrics.py](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/planner/monitoring/planner_metrics.py)
is reached, the Planner logs `Planner degraded signal` and increments
`dynamo_planner_degraded_signals_total{component,signal}` once for that episode.
A successful observation clears the gauge and allows a later outage to produce
a new alert. Ticks that do not request a signal do not count as missing samples.

The signals distinguish missing FPM, stale FPM, worker discovery join failures,
missing speculative accept length, and unavailable traffic observations.
`load_inputs` and `throughput_inputs` report `missing_engine_metadata` from the
scaling paths' own metadata checks, such as missing KV capacity or batching
limits. Normal performance-model warmup (`insufficient_data` or
`model_not_ready`) remains visible in decision diagnostics and does not trigger
a degraded-input alert. For a pool with ready workers, metadata health changes
only when a scaling path actually evaluates that metadata; skipped, idle, or
zero-demand decisions do not clear an existing metadata alarm. An explicitly
empty pool clears its metadata alarm.
Runtime FPM samples expire after three load-adjustment
intervals measured from local receipt. Idle heartbeats refresh that receipt
time. Samples from workers absent from discovery are excluded and logged with
their worker IDs.
Each discovered worker must provide a fresh sample for every DP rank declared
in its model card. A worker or rank that has never published is unavailable;
the Planner does not use a partial component snapshot to infer idle capacity.
A snapshot is also unavailable if any rank's payload is malformed or uses an
unsupported FPM schema version.

Missing, non-finite, or failed router request-counter queries produce unavailable
demand, matching the frontend collection behavior. An explicit counter value of
zero remains a valid idle observation.

Fresh idle FPM can reduce an SLA pool without waiting for a cold performance
model. A valid zero-demand throughput prediction can also reduce a pool without
a capacity estimate. Missing observations do not count as idle. Replica floors,
GPU budgets, pending rollout checks, and downstream actuation constraints still
apply. A restarted Planner uses observed deployment counts to resume decisions.
These model-independent idle paths retain at least one worker per active role,
even when `min_endpoint: 0`: without a publisher or a ready capacity model, they
cannot independently wake a fully stopped pool.

### Scheduling / plugin pipeline

The planner runs through the builtin plugin pipeline by default. The base
pipeline cadence lives under the `scheduling` sub-tree of `PlannerConfig`;
plugin registration, transport, and auth settings live under
`plugin_registration`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `scheduling.scale_interval_seconds` | float | gcd of enabled builtin intervals | Base pipeline cadence. The pipeline wakes once per interval; each plugin's `execution_interval_seconds` decides whether that plugin fires on the tick. By default, the cadence is the gcd of `load_adjustment_interval_seconds` and, when throughput scaling is enabled, `throughput_adjustment_interval_seconds`, preserving existing config fire times. |
| `scheduling.tick_max_duration_seconds` | float | `30.0` | Outer wall-clock deadline wrapping the full plugin pipeline. Exceeding it aborts the tick; the next tick runs from a clean state. Replay does not apply it. |
| `plugin_registration.transport.request_timeout_seconds` | float | `5.0` | Per-plugin RPC timeout. Plugins exceeding this raise `PluginTimeoutError`; the stage continues with the remaining plugins. Replay does not apply it to in-process plugins. |

Existing planner fields still drive the builtin plugins:

- `load_adjustment_interval_seconds` schedules `builtin_load_propose`, which reads FPM and worker-count observations and applies the current load-based algorithm.
- `throughput_adjustment_interval_seconds` schedules `builtin_load_predict` and `builtin_throughput_propose`. The throughput proposer requires the prediction from the same tick, so it only fires when the predict plugin fires.
- When both builtins propose targets in the same tick, load-based scaling runs after throughput-based scaling and preserves the existing behavior: throughput updates the lower-bound replicas, then load-based scaling can adjust above that floor and apply the global GPU budget clamp.
- After the plugin pipeline finishes, the planner applies the same final effective component minimums and GPU-budget safety checks to built-in and external-plugin targets before scaling the deployment.

#### DGDR example

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: my-deployment
spec:
  model: Qwen/Qwen3-0.6B
  features:
    planner:
      optimization_target: sla
      enable_load_scaling: true
      ttft: 200.0
      itl: 10.0
      pre_deployment_sweeping_mode: rapid
      scheduling:
        tick_max_duration_seconds: 30.0
      plugin_registration:
        transport:
          request_timeout_seconds: 5.0
```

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

A sweep takes time, so the decision lands at least one Planner tick after the sweep launches, and
later when `decision_latency_seconds` models the sweep's duration. The old parameters serve traffic
until then. Each candidate is replayed once, and all candidates of a window share one random seed,
so a candidate that changes no routing or scaling decision ties the current point and is kept; see
[Candidates and the Sweep](planner-design.md#candidates-and-the-sweep).
A candidate that changes decisions is judged on one replay of one window, so
`min_improvement_percentage` sets the margin it must clear; see
[Measure the Gain](aisimulate-planner-replay.mdx#measure-the-gain).

This minimal fixed-replica configuration searches the 108-point default router domain every six
hours. It is a `PlannerConfig` for the `planner_config` argument of `dynamo.replay.run_trace_replay`
(see [Run Retune from Python](aisimulate-planner-replay.mdx#run-retune-from-python)), not a DGDR
`spec.features.planner` fragment: a live Planner rejects it, because it uses the default
`executor: local`. For a live Planner, see
[Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md).
In `aisimulate predict`, the `planner` section takes `retune` and the two scaling flags, and `mode`
comes from `engine.mode`; see
[Scenario 1](aisimulate-planner-replay.mdx#scenario-1-fixed-replicas-router-only).

```yaml
mode: disagg
enable_load_scaling: false
enable_throughput_scaling: false
retune:
  interval_seconds: 21600
  router: default
```

To run retune and read its decisions, see
[Simulate Retune](aisimulate-planner-replay.mdx#simulate-retune-experimental), and to run it on a
live deployment, see [Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md).
For windows, candidates, scoring, and decision timing, see
[Planner Design](planner-design.md#retune-experimental). For every field and the
search-domain syntax, see the
[`retune` reference](../../../../reference/components/planner-configuration.mdx#retune-experimental).

## Integration with Profiler

When the profiler runs with planner enabled, it:

1. Selects the best prefill and decode engine configurations
2. Generates engine performance data (prefill TTFT vs ISL, decode ITL vs KV-cache utilization)
3. Saves the `PlannerConfig` and performance data into separate Kubernetes ConfigMaps
4. Adds the planner service to the generated DGD, configured to read from those ConfigMaps

The planner receives its config via `--config /path/to/planner_config.json` which is mounted from the `planner-config-XXXX` ConfigMap. When thorough bootstrap data is generated, profiling data is mounted from the `planner-profile-data-XXXX` ConfigMap.

See the [Profiler Guide](../profiler/profiler-guide.md) for the full profiling workflow and how to configure pre-deployment sweeping.

## Hierarchical Deployments

If you want one public endpoint for a model but multiple private DGDs optimized for different request classes, use a hierarchical deployment:

- one control DGD with `Frontend`, `GlobalRouter`, and `GlobalPlanner`
- one or more prefill pool DGDs
- one or more decode pool DGDs

In the current workflow, run profiling independently for each intended pool, then compose the final control DGD plus pool DGDs manually. See the [Global Planner Guide](global-planner-guide.md).

## Current Limitations

### Load-based scaling

Load-based scaling has the following known limitations. Throughput-based scaling is not affected by any of these.

**Requires ForwardPassMetrics (FPM).** Load-based scaling uses per-engine per-iteration metrics delivered via the Dynamo event plane (ForwardPassMetrics). The KV Router is **not** required for load-based scaling. FPM availability by backend:

- **vLLM** — supported. Automatically enabled when the engine uses `InstrumentedScheduler` and `DYN_FORWARDPASS_METRIC_PORT` is set.
- **TensorRT-LLM** — supported, including attention-DP. Enabled with `--fpm-trace`, `DYN_FORWARDPASS_METRIC_PORT` or `--publish-metrics`, each of which also turns on the engine's `enable_iter_perf_stats`; `--publish-kv-events` does not enable it. Dynamo publishes one FPM channel per attention-DP rank and disables FPM emission if the runtime schema is missing required fields.
- **SGLang** — supported. Enabled when `DYN_FORWARDPASS_METRIC_PORT` is set; requires the upstream FPM module, which ships in the SGLang runtime as of `sglang==0.5.13.post1` (SGLang >= v0.5.13). See the [SGLang FPM section](../backends/sglang/observability.md#forward-pass-metrics-fpm).

FPM delivery alone does not establish decode scaling support: KV-utilization
decisions also require the worker's KV capacity metadata. TensorRT-LLM
deployments that omit `total_kv_blocks` or `kv_cache_block_size` cannot use that
decode scaling path. When the scaling decision reports `missing_engine_metadata`,
`dynamo_planner_signal_unavailable{component="decode",signal="load_inputs"}`
is set. The decision logs identify the missing capacity metadata.

### General

**In-flight requests during scale-down.** When the Planner scales down a worker, the worker is terminated without waiting for in-flight requests to complete. Requests that were mid-prefill on the terminated worker will fail. In disaggregated deployments, this can also affect decode workers that were waiting on KV cache transfers from the terminated prefill worker. **Workaround:** For an aggregated deployment, set `min_endpoint`. For a disaggregated deployment, set `min_endpoint` to apply the same floor to prefill and decode, or set `prefill_min_endpoint` and `decode_min_endpoint` when the components need different floors. For a single-component deployment, set the active role's field; when that field is unset, `min_endpoint` supplies the active role. With `optimization_target: sla`, a lower `load_scaling_down_sensitivity` value reduces model-based scale-down events; the endpoint floors are what keep capacity on an idle pool.


## Monitoring

### Grafana Dashboard

Deploy the planner dashboard:

```bash
kubectl apply -n monitoring -f deploy/observability/grafana-planner-dashboard-configmap.yaml
```

The dashboard shows:
- Worker counts and GPU usage over time
- Observed TTFT, ITL, request rate, sequence lengths
- Predicted load and recommended replica counts
- Engine perf model status

### Prometheus Metrics

When `PLANNER_PROMETHEUS_PORT` is set, the planner serves its own metrics endpoint. Exported series use the `dynamo_planner_*` naming convention (underscores and standard unit suffixes), replacing older `planner:*`-style names.

**Throughput-based scaling** pulls traffic metrics from the cluster-wide Prometheus server:
- Request count and duration
- TTFT and ITL distributions
- Input/output sequence lengths

Planner can read these traffic signals from either the public `Frontend` or a pool-local `LocalRouter`. Use `throughput_metrics_source: "frontend"` for a single-DGD deployment. Use `throughput_metrics_source: "router"` for GlobalPlanner / multi-pool deployments so each pool Planner reads its own router traffic instead of the shared public endpoint.

| Planner input | Frontend source | Router source |
|---|---|---|
| Request count | `dynamo_frontend_requests_started_total` | `dynamo_component_router_requests_started_total` |
| TTFT | `dynamo_frontend_time_to_first_token_seconds` | `dynamo_component_router_time_to_first_token_seconds` |
| ITL | `dynamo_frontend_inter_token_latency_seconds` | `dynamo_component_router_inter_token_latency_seconds` |
| Request duration | `dynamo_frontend_request_duration_seconds` | `dynamo_component_request_duration_seconds` until router-specific duration metrics are available |
| Input sequence length / ISL | `dynamo_frontend_input_sequence_tokens` | `dynamo_component_router_input_sequence_tokens` |
| Output sequence length / OSL | `dynamo_frontend_output_sequence_tokens` | `dynamo_component_router_output_sequence_tokens` |
| KV hit rate | `dynamo_component_router_kv_hit_rate` | `dynamo_component_router_kv_hit_rate` |

The throughput planner uses request count, ISL, OSL, and optional KV hit rate as the core traffic forecast inputs. The router component metric supplies KV hit rate for both traffic metric sources. TTFT, ITL, and request duration are also scraped and exported as observed diagnostics.

The request-count metrics increase when the Frontend accepts a request or the router scheduler admits it, before the response completes. Planner falls back to the corresponding completed-request counter when an older Frontend or router does not expose the started counter. This compatibility fallback can underestimate demand during backpressure.

**Load-based scaling** uses ForwardPassMetrics (FPM) from the Dynamo event plane:
- Per-iteration wall time, scheduled prefill/decode tokens, and queued request status
- Delivered via `FpmEventSubscriber` with automatic engine discovery and lifecycle tracking
- No router `/metrics` scraping required

FPM observes engine-side scheduled and queued work. It does not include requests still queued in the `LocalRouter` before engine assignment.

Core gauges on the planner port include replica counts (`dynamo_planner_num_prefill_replicas`, `dynamo_planner_num_decode_replicas`), observed traffic (`dynamo_planner_observed_*`), replica recommendations (`dynamo_planner_predicted_num_prefill_replicas`, `dynamo_planner_predicted_num_decode_replicas`), and cumulative `dynamo_planner_gpu_hours`.

Throughput prediction gauges `dynamo_planner_predicted_requests_per_second`, `dynamo_planner_predicted_input_sequence_tokens`, and `dynamo_planner_predicted_output_sequence_tokens` are wired from throughput-scaling traffic prediction and exposed alongside observed sequence-length metrics.

### Advisory mode

Set `advisory: true` to run the local Planner in suggestion-only mode. This is recommended when you are evaluating a new Planner configuration, validating SLA targets, or reviewing how the Planner would react to production traffic before allowing it to scale workers.

In advisory mode, the Planner still observes traffic and FPM data, computes recommended prefill and decode replica counts, logs recommendation summaries, exports predicted replica metrics, and includes recommendations in diagnostics reports. The recommendations are not applied as scaling decisions: the Planner does not execute scaling actions, send replica changes to Kubernetes or GlobalPlanner, or mutate the deployment. A planner-in-the-loop replay of an advisory configuration keeps the simulated deployment fixed, reports the recommendations, and records [retune](#periodic-retune-experimental) decisions, which run only in simulation, without applying them; see [Replay in Advisory Mode](aisimulate-planner-replay.mdx#replay-in-advisory-mode).

#### Diagnostics metrics

Additional series support dashboards and offline analysis:

- **Perf-model latency estimates:** `dynamo_planner_estimated_ttft_ms` and `dynamo_planner_estimated_itl_ms` reflect the maximum estimated TTFT and ITL from the engine perf model across engines.
- **Engine capacity:** `dynamo_planner_engine_prefill_capacity_requests_per_second` and `dynamo_planner_engine_decode_capacity_requests_per_second` report single-engine prefill and decode capacity under the configured SLA.
- **Scaling decision reasons:** `dynamo_planner_load_scaling_decision` and `dynamo_planner_throughput_scaling_decision` are Enum gauges whose state labels encode why each mode chose to scale, hold, or skip (for example `scale_up`, `no_fpm_data`, `set_lower_bound`).
- **Per-engine FPM queue depths:** `dynamo_planner_engine_queued_prefill_tokens`, `dynamo_planner_engine_queued_decode_kv_tokens`, and `dynamo_planner_engine_inflight_decode_kv_tokens` are labeled with `worker_id` and `dp_rank` for each engine.

### HTML diagnostics reports

The planner can emit periodic, self-contained HTML diagnostics files with interactive Plotly charts.

Configure this in `PlannerConfig` (or the equivalent YAML / constructor wiring your deployment uses):

- `report_interval_hours`: interval in **simulated** time between reports (default `24.0` hours); set to `None` to disable.
- `report_output_dir`: directory where HTML files are written (default `./planner_reports`).
- `live_dashboard_port`: port for a real-time HTTP dashboard (default `8080`). Set to `0` to disable. An aiohttp server starts on the given port and serves the current accumulated snapshot data as an interactive Plotly report at `http://<host>:<port>/`. Unlike periodic reports, the live dashboard does **not** clear snapshots — it always shows all data accumulated since the last periodic report (or since startup if periodic reports are disabled).

Reports aggregate per-tick snapshots and use `TickInput.now_s` for timestamps, so they behave the same in live runs (wall clock) and in **replay** with a simulated clock. Typical charts cover worker counts, recommended replica counts, observed versus estimated latencies versus SLA targets, request rate, engine capacity, scaling decision timelines, and input/output sequence lengths. In the Replica Counts plot, actual replicas are shown as lines and the Planner's recommended prefill and decode replica counts are shown as discrete markers at the ticks where recommendations were produced. This is especially useful with `advisory: true` because those recommendations are suggestions only.

## See Also

- [Planner overview](overview.md) — Capacity decisions and the getting-started workflow
- [Planner Design](planner-design.md) — Architecture and algorithm internals
- [Planner Examples](planner-examples.md) — Planner-specific configuration examples
- [Simulate Planner Decisions with AISimulate](aisimulate-planner-replay.mdx) — Replay a trace through the Planner offline, including retune
- [DGDR Templates](../../../../recipes/kubernetes-templates/dgdr.mdx) — DGDR YAML examples, sample configurations, advanced patterns
- [Global Planner Guide](global-planner-guide.md) — Multi-DGD coordination, shared GPU budgets, single-endpoint multi-pool deployments
- [Profiler Guide](../profiler/profiler-guide.md) — How profiling data is generated
