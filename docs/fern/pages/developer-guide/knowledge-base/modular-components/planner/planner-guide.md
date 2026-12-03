---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Configuration and Tuning
subtitle: Choose scaling settings, configure performance models, and understand periodic retune.
---

Use this guide after your first deployment to choose scaling settings and
understand performance-model and retune configuration. For deployment commands,
follow [Get Started with Planner](../../../../kubernetes/auto-deployment/planner-get-started.mdx)
and [Tune the Planner](../../../../kubernetes/auto-deployment/dynamo-planner.mdx)
in the Kubernetes Guide. For metrics and failure investigation, use
[Planner Operations](planner-operations.md).

## Scaling Modes

Start with the default `throughput` target for queue- and utilization-based
scaling. Use `sla` when you have numeric Time To First Token (TTFT) and
Inter-Token Latency (ITL) targets. See [Choose a Planner Mode](choose-planner-mode.md)
for topology, target, scaling-method, and environment choices.

## PlannerConfig Reference

The [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx)
documents the full schema, including every field, default, and validation rule.

For Kubernetes deployments, place Planner settings under `spec.features.planner`
in a DynamoGraphDeploymentRequest (DGDR). Follow
[Get Started with Planner](../../../../kubernetes/auto-deployment/planner-get-started.mdx)
for a complete manifest and [Tune the Planner](../../../../kubernetes/auto-deployment/dynamo-planner.mdx)
for the SLA workflow and guardrails. The
[Planner Configuration reference](../../../../reference/components/planner-configuration.mdx)
is the canonical source for every field, default, and validation rule.

### Optimization Target

The default `throughput` target and the `latency` and `load` targets use load
thresholds. They ignore numeric latency targets and the two scaling-method
switches. See [optimization targets](choose-planner-mode.md#choose-the-optimization-target)
before selecting a policy.

### Scaling Mode Fields (SLA mode)

Under `sla`, enable predictive sizing, reactive load correction, or both; at least
one must be enabled. See [SLA scaling methods](choose-planner-mode.md#choose-scaling-methods-for-an-sla)
for the recommended starting configuration.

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

## Scaling and Prediction Settings

<a id="throughput-based-scaling-settings"></a>
<a id="load-based-scaling-settings"></a>
<a id="general-settings"></a>
<a id="traffic-prediction-settings"></a>
<a id="kalman-filter-settings"></a>

| Task | Guide or reference |
|---|---|
| Set predictive sizing cadence, headroom, or feedforward behavior | [Throughput-based scaling reference](../../../../reference/components/planner-configuration.mdx#throughput-based-scaling) |
| Set reactive cadence, FPM sampling, scale-down gates, or cooldowns | [Load-based scaling reference](../../../../reference/components/planner-configuration.mdx#load-based-scaling) |
| Set replica floors, budgets, topology, or runtime environment | [Core settings](../../../../reference/components/planner-configuration.mdx#core-settings) and [GPU budgets](../../../../reference/components/planner-configuration.mdx#gpu-budget) |
| Select and warm up a traffic predictor | [Load prediction reference](../../../../reference/components/planner-configuration.mdx#load-prediction) and [predictor examples](planner-examples.md#custom-load-predictors) |
| Tune Kalman filter parameters | [Kalman filter tuning](planner-examples.md#kalman-filter-tuning) |

Use [symptom-based tuning](../../../../kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs)
to decide which setting to change. KV hit rate and speculative decode accept
length are runtime signals rather than predicted traffic shape. Planner reuses
the latest valid observations; before any arrive, it applies no prefix-cache
discount and uses accept length `1.0`.

<a id="diagnostics-reports"></a>
<a id="runtime-minimum-endpoint-api"></a>
<a id="unavailable-scaling-inputs"></a>

For diagnostics, runtime capacity updates, and missing inputs, see
[Planner Operations](planner-operations.md). The
[reporting reference](../../../../reference/components/planner-configuration.mdx#diagnostics-and-reporting)
and [runtime API reference](../../../../reference/components/planner-configuration.mdx#runtime-minimum-endpoint-api)
provide the field contracts.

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

## Monitoring and Limitations

<a id="current-limitations"></a>
<a id="load-based-scaling"></a>
<a id="general"></a>
<a id="monitoring"></a>
<a id="grafana-dashboard"></a>
<a id="prometheus-metrics"></a>
<a id="advisory-mode"></a>
<a id="diagnostics-metrics"></a>
<a id="html-diagnostics-reports"></a>

Use [Planner Operations](planner-operations.md) for
[backend requirements](planner-operations.md#load-based-scaling),
[scale-down limitations](planner-operations.md#general),
[metrics](planner-operations.md#prometheus-metrics),
[advisory validation](planner-operations.md#advisory-mode), and
[HTML diagnostics reports](planner-operations.md#html-diagnostics-reports).
Replica floors do not provide request draining.

## See Also

- [Planner overview](overview.md) — Capacity decisions and the getting-started workflow
- [Planner Design](planner-design.md) — Architecture and algorithm internals
- [Planner Examples](planner-examples.md) — Planner-specific configuration examples
- [Simulate Planner Decisions with AISimulate](aisimulate-planner-replay.mdx) — Replay a trace through the Planner offline, including retune
- [DGDR Templates](../../../../recipes/kubernetes-templates/dgdr.mdx) — DGDR YAML examples, sample configurations, advanced patterns
- [Global Planner Guide](global-planner-guide.md) — Multi-DGD coordination, shared GPU budgets, single-endpoint multi-pool deployments
- [Profiler Guide](../profiler/profiler-guide.md) — How profiling data is generated
