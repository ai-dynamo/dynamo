---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner Design
---

import { TableCodeStyles } from "@/components/TableCodeStyles";

<TableCodeStyles />

This page explains Planner internals for contributors and integration authors.
For the operator benefit and first deployment, start with the [Planner overview](overview.md).

## Overview

The Planner is Dynamo's autoscaling controller. It supports two scaling modes: **throughput-based** (using profiling data and traffic prediction) and **load-based** (using real-time engine metrics and online regression). This document covers the internal architecture, algorithms, and design trade-offs for both modes.

## Reuse Policy and Actuation Independently

The policy decides desired replica counts; the connector applies those counts
to a deployment. Built-in policies run through the same pipeline that accepts
custom policy proposals. Start by configuring the built-ins, then use a policy
plugin when the existing decisions do not express your workload requirements.

A custom deployment system is a separate integration choice: it needs an
actuation connector even when it reuses a built-in policy. Replacing the policy
does not by itself replace Kubernetes actuation. See
[Connector Design](#connector-design) and the
[Virtual Connector examples](planner-examples.md#virtual-connector)
for that boundary.

## Runtime Pipeline

The runtime planner is driven by `OrchestratorEngineAdapter`, which wraps the
local scaling algorithms as builtin plugins and runs the same plugin pipeline
used by external gRPC plugins. To add your own plugin, see
[Write a Planner Plugin](write-a-planner-plugin.mdx).

1. **OBSERVE**: `NativePlannerBase` and the engine adapter collect worker
   counts, traffic metrics, and forward-pass metrics. Observations are exposed
   through `PipelineContext.observations`.
2. **PREDICT**: `builtin_load_predict` runs on the throughput interval. It
   consumes traffic observations and emits predicted request count, ISL, OSL,
   KV hit rate, and speculative accept length for this tick.
3. **PROPOSE**: `builtin_throughput_propose` consumes same-tick predictions and
   updates the throughput lower bound. `builtin_load_propose` consumes FPM and
   worker observations and applies the load-based +/-1 scaling algorithm.
4. **RECONCILE / CONSTRAIN**: The generic pipeline merges proposals from
   builtin and external plugins. After CONSTRAIN, the engine adapter applies
   the local planner's final effective component minimums and GPU-budget invariants before
   returning any scaling effect.
5. **EXECUTE**: The adapter returns `PlannerEffects.scale_to`; `NativePlannerBase`
   applies those targets through the configured connector.

For compatibility with existing configs and DGDR-generated planner payloads,
`load_adjustment_interval_seconds` and `throughput_adjustment_interval_seconds`
still define the builtin plugin fire intervals: `load_adjustment_interval_seconds`
schedules `builtin_load_propose`, and `throughput_adjustment_interval_seconds`
schedules the predict and throughput-propose pair above. The base
`scheduling.scale_interval_seconds` defaults to the greatest common divisor of
those enabled intervals, so existing load and throughput fire times are preserved.

![Each tick runs OBSERVE, which collects traffic, forward-pass metrics (FPM) and worker counts and records worker counts and FPM in the shared state. PREDICT turns traffic into predicted request count, ISL, OSL, KV hit rate and accept length. PROPOSE runs the throughput and load plugins in parallel: throughput reads and writes the throughput lower bound in the shared state; load reads perf models, worker inventory and the lower bound and proposes a plus or minus one step. RECONCILE merges the proposals from builtin and external plugins. CONSTRAIN applies the minimum replica counts and the GPU budget. EXECUTE returns scale_to targets, which the connector applies. The shared state, PlannerScalingState, holds worker inventory, perf models, runtime metadata, tick diagnostics and the throughput lower bound, and is private to the builtin plugins.](../../../../../assets/img/planner-plugin-pipeline.svg)

### Why Two Scaling Loops?

The two builtin scaling loops serve different control horizons.
Throughput-based scaling is the slower predictive capacity loop: it uses a
longer traffic window, load prediction, and profiling or perf-model capacity
estimates to provision for sustained demand. This avoids reacting to short-lived
metric noise and gives scale-out enough time to complete before the predicted
load arrives.

Load-based scaling is the faster reactive SLA-correction loop. It uses current
FPM, queue, worker-count, and online perf-model observations to handle short-term
overload, prediction or profiling error, runtime metadata changes such as KV hit
rate or speculative accept length, and the actual state observed after previous
scaling actions.

When both loops are enabled, throughput-based scaling sets the replica lower
bound, and load-based scaling runs more frequently above that floor. This keeps
capacity that was predicted for near-future demand from being removed because of
short idle periods, while still allowing the planner to react faster than the
throughput interval when real-time SLA pressure appears.

That is the default, `throughput_mode: floor`. With
`throughput_mode: feedforward`, load-based scaling keeps the replica level and
the throughput sizing applies only to changes; see
[Feedforward Mode](#feedforward-mode).

### Builtin Shared State

The pipeline context is a per-tick data plane: observations, predictions, and
proposals are produced for the current tick and passed through the public plugin
API. The builtin local planner also needs cross-tick state to preserve existing
planner behavior. That state is kept in `PlannerScalingState`, which is private
to the builtin plugins and the engine adapter rather than exposed as a public
gRPC plugin contract.

`PlannerScalingState` stores:

- **Worker inventory**: current ready prefill/decode counts, expected counts, and
  whether a prefill or decode scale operation is still in progress.
- **Perf models**: prefill, decode, or aggregated `PlannerEnginePerfModel`
  instances, including pre-deployment benchmark FPMs and online FPM updates.
- **Throughput lower bounds**: the current prefill/decode floor produced by
  throughput-based scaling. Load-based scaling can scale above this floor but
  cannot scale below it.
- **Load-gate and feedforward state**: per pool, the cooldown end, the hold
  count and the spacing clock of the
  [load gates](#scale-down-gates-and-cooldown), and their request-flow window;
  the scale-down target of each pool and the demand history of
  [feedforward mode](#feedforward-mode).
- **Runtime metadata**: last observed KV hit rate and speculative accept length.
  These use last-value semantics and are input features for capacity estimation.
- **Per-tick diagnostics scratch**: estimated TTFT/ITL, predicted traffic shape,
  engine RPS, decision reasons, lower bounds, and execution/audit metadata used
  by metrics and HTML reports.
- **Worker capabilities and budget inputs**: component GPU counts and runtime
  capabilities used to clamp final targets to the effective component minimums and GPU budgets.

Predictor history is intentionally not stored in `PlannerScalingState`.
`builtin_load_predict` owns the request-count, ISL, and OSL predictor state and
passes same-tick output through `PredictionData`. This keeps PREDICT -> PROPOSE
dependencies explicit while allowing the builtin proposer plugins to share the
state that is inherently cross-tick, such as perf-model fitting and throughput
floors.

## Throughput-Based Scaling

Throughput-based scaling is implemented by two builtin plugins:
`builtin_load_predict` and `builtin_throughput_propose`.

### Step 1: Traffic Observation

On throughput-cadence ticks, the engine adapter queries Prometheus for traffic
metrics from either the frontend or router, depending on
`throughput_metrics_source`:

- request count
- average input sequence length (ISL)
- average output sequence length (OSL)
- KV hit rate
- speculative decode accept length
- completed request count, which with the request count and the mean request
  duration forms the request flow of the
  [load gates](#scale-down-gates-and-cooldown)

The observation window is `throughput_adjustment_interval_seconds`, while the
outer pipeline cadence remains `scheduling.scale_interval_seconds`.

### Step 2: Load Prediction

The planner forecasts three traffic-shape values for the next interval:

- `next_num_req`: Number of requests
- `next_isl`: Average input sequence length
- `next_osl`: Average output sequence length

Four predictor implementations are available:


| Predictor    | Algorithm                                | Best For                         |
| ------------ | ---------------------------------------- | -------------------------------- |
| **Constant** | `next = current`                         | Stable workloads, long intervals |
| **ARIMA**    | Auto-ARIMA with optional log1p transform | Trending/seasonal patterns       |
| **Kalman**   | Local linear trend Kalman filter         | Bursty traffics                  |
| **Prophet**  | Facebook Prophet time-series model       | Complex seasonality              |


All predictors support warm-starting from trace files
(`load_predictor_warmup_trace`).

Runtime metadata that describes engine/router behavior is not forecast with
these predictors. KV hit rate and speculative decode accept length use
last-value semantics: the planner stores the latest valid Prometheus
observation and reuses it until a newer valid value arrives. Cold start falls
back to no KV hit-rate discount and accept length `1.0`.

### Step 3: Capacity Estimation

`builtin_throughput_propose` consumes same-tick predictions and asks the
planner perf model for prefill/decode capacity under the configured SLA
targets. The perf model is bootstrapped from the first available source:

1. worker `get_perf_metrics` self-benchmark data
2. AI Configurator interpolation when `aic_interpolation` is present
3. `profile_results_dir` NPZ/JSON fallback data
4. live FPM regression warmup when no pre-deployment data is available

The Planner constructs all estimators through
`aisim_core.sdk.RustForwardPassPerfModel.best_available(config)` using the
canonical configurations in `ais_perf_model` (one configuration per worker type). AISimulate owns
schema validation, selection, tuning, and prediction. Dynamo binds immutable
worker identity and runtime limits, and derives queue drain, TTFT, ITL, and capacity.
New configurations default to `auto` selection with `deny` fallback. Auto still
searches op-level, FPM interpolation, then FPM regression. Without a native-model
configuration, the Planner explicitly constructs a cold regression model for its
worker role. Configuration changes rebuild that model and replay its retained
observations; training state is local to the consumer.
Runtime metadata such as KV hit rate and speculative accept length are applied
as input features, not as persistent correction-factor flags.

The runtime limits that a worker publishes (`max_num_batched_tokens`,
`max_num_seqs`, and the KV cache size) are the limits of one attention-DP rank.
For a perf model built with `attention_dp: N`, the capacity search sizes the
batch of one rank within those limits, estimates the forward pass with all `N`
ranks carrying that batch, and reports `N` times the request rate of one rank
as the capacity of one worker.

One optional field, `throughput_require_eligible_capacity`, decides whether a
capacity answer that misses the SLA is used for sizing. It is off by default,
which leaves the sizing unchanged. A capacity answer can miss the SLA, because
the model found no eligible operating point or because its modeled TTFT or ITL
is above the target. By default the Planner logs a warning and sizes from that
answer. With the field on, the pool is left alone on that throughput tick: it
is not sized, its decision reason is `capacity_misses_sla`, and the other pool
of a disaggregated deployment is sized as usual. With load scaling enabled, the
lower bound of a pool that is left alone is the neutral value
`max(1, min_endpoint)`, so load-based scaling may scale the pool down while the
answer misses the SLA. With throughput scaling alone, the pool keeps its
current count. There is no hysteresis: an answer that sits at the SLA boundary
can pass on one throughput tick and miss on the next.

A pool for which the perf model has no capacity answer at all reports
`model_not_ready`. In floor mode that holds both pools of a disaggregated
deployment at their current counts, and the other pool reports
`partner_not_ready`. In [feedforward mode](#feedforward-mode) such a pool is
left alone in the same way as a pool whose answer misses the SLA.

### Step 4: Proposal and Lower Bound

The throughput proposer converts predicted load and per-engine capacity into
replica targets:

```text
replicas = max(ceil(demand_rps / (throughput_target_utilization × per-worker capacity)), endpoint floor)
```

`demand_rps` is the predicted request count divided by the observation window.
The capacity is the request rate that the perf model estimates one worker
sustains under the SLA targets. The default `throughput_target_utilization` of
`1.0` sizes at that rate; a value below `1.0` adds headroom, and a value above
`1.0` (at most `2.0`) plans fewer replicas than the model asks for. With zero
predicted demand the result is `max(1, min_endpoint)`.

When both throughput and load scaling are enabled, throughput-based scaling
writes the result as a lower bound. With the default `throughput_mode: floor`,
the faster load-based proposer can scale above that bound but will not scale
below it. With `throughput_mode: feedforward`, the bound applies only on the
load ticks described in [Feedforward Mode](#feedforward-mode).

### Step 5: Scaling Execution

The merged pipeline result becomes `PlannerEffects.scale_to`. The runtime base
then calls the configured connector to apply component replica targets.

## Connector Design

### Interface

```python
class PlannerConnector(Protocol):
    async def async_init(self)
    async def validate_deployment(self, ...)
    async def wait_for_deployment_ready(self)
    def get_model_name(self, ...)
    def get_gpu_counts(self, ...)
    def get_worker_info(self, ...)
    async def get_actual_worker_counts(self, ...)
    async def set_component_replicas(self, targets, blocking=True)
```

### KubernetesConnector

Directly PATCHes the DGD resource to update replica counts. The operator watches for DGD changes and reconciles component deployments.

**Design decisions:**

- Uses `DYN_PARENT_DGD_K8S_NAME` to find its parent DGD (injected by operator)
- Resolves services by `subComponentType` field (prefill/decode), with fallback to legacy component names
- Validates deployment structure on startup: checks that prefill and decode services exist and model names match

### VirtualConnector

For non-native environments (e.g., custom orchestrators). Writes scaling decisions to the distributed runtime via `VirtualConnectorCoordinator` (Rust binding). External systems use `VirtualConnectorClient` to poll decisions and report completion.

**Scaling decision flow:**

1. Planner writes `(num_prefill, num_decode, decision_id)` to runtime
2. External system reads decision via `client.wait()`
3. External system executes scaling
4. External system reports completion via `client.complete(decision)`
5. Planner sees `scaled_decision_id >= decision_id` and proceeds

**Timeout**: If scaling isn't acknowledged within 1800s (configurable), the planner proceeds with new decisions anyway.

## Performance Interpolation

The planner uses pre-deployment profiling data (NPZ files) to map (throughput, ISL/OSL, context_length) -> (TTFT, ITL). This data comes from the SLA-driven profiling process (either online GPU profiling or AI Configurator estimation).

Two interpolators are maintained:

- **Prefill interpolator**: Maps (throughput_per_gpu, ISL) -> TTFT
- **Decode interpolator**: Maps (throughput_per_gpu, context_length) -> ITL

The interpolators use the profiling sweep granularity to determine precision. Finer granularity means more profiling samples but more accurate interpolation.

## Initialization

The `python -m dynamo.planner` entrypoint loads `PlannerConfig`, constructs
the mode-specific planner wrapper, and then initializes the selected
connector. The runtime base validates worker topology, discovers worker
capabilities, installs any available pre-deployment FPMs into the perf model,
bootstraps builtin and configured plugins, and enters the tick loop.

## Performance Considerations

- **Adjustment interval sizing**: The plugin execution interval must be long enough for scaling operations to complete. If `load_adjustment_interval_seconds` or `throughput_adjustment_interval_seconds` is shorter than the time to add/remove a worker (which includes pod scheduling, model loading, and registration), scaling decisions may observe an in-progress replica transition and hold until it completes.
- **Perf-model bootstrap quality**: Throughput-based scaling can start from worker self-benchmark data, AI Configurator interpolation, `profile_results_dir` files, or live FPM regression. Missing bootstrap data is allowed, but early decisions may hold until enough live FPM observations arrive.
- **Interpolation accuracy vs profiling cost**: Higher `prefillInterpolationGranularity` and `decodeInterpolationGranularity` in the profiler sweep produce more accurate bootstrap data but increase profiling time linearly. Default granularity (16 prefill, 6 decode) balances accuracy with profiling duration.
- **Predictor warm-up period**: All predictors need observation history before making reliable forecasts. ARIMA and Prophet need multiple adjustment intervals of data. Kalman starts forecasting after `kalman_min_points` observations. During warm-up, the planner uses the constant predictor as fallback.

## Load-Based Scaling

The load-based mode uses ForwardPassMetrics (FPM) from the Dynamo event plane to make SLA-aware scaling decisions without requiring profiling data or the KV Router.

### Metrics

Each engine emits per-iteration `ForwardPassMetrics` via ZMQ -> FpmEventRelay -> event plane. The planner subscribes via `FpmEventSubscriber` with automatic engine discovery and MDC-based lifecycle tracking. Key fields used:
- **wall_time**: per-iteration execution time (regression target)
- **scheduled_requests.sum_prefill_tokens**: prefill regression input
- **scheduled_requests.sum_decode_kv_tokens**: decode regression input
- **queued_requests**: queued prefill/decode load for TTFT/ITL simulation
- **num_decode_only_passes** and **num_mixed_passes**: cumulative counts of completed decode passes without and with prefill work, per worker and data-parallel rank, for the `expected` aggregated ITL estimate. The vLLM publisher and the Rust publisher (mocker and TensorRT-LLM) set them. SGLang frames and older workers leave them `null`. Each publisher counts a pass before it can drop the frame, so a dropped frame still adds to the totals of the next frame.
- Heartbeats (wall_time=0) are not added as regression observations, but they update moving averages and their `queued_requests` still count as queued load.

A worker with several data-parallel ranks publishes one frame per rank, and the frames of one engine iteration reach the planner at slightly different times. On each load tick the planner reads every rank at the newest `iteration_id` that all ranks of the worker have reported, and each rank's latest frame when there is none.

The vLLM scheduler suppresses empty heartbeats while requests remain in its running or waiting queues, a scheduled batch still awaits output processing, or the parent scheduler reports pending connector work. This includes finished requests retained for connector cleanup and pending KV or encoder-cache pushes. Nonempty heartbeats carry the latest queue snapshot. The scheduler reuses completed-pass snapshots and limits extra queue scans to once per heartbeat interval, plus when an empty snapshot first gains waiting work. That transition scan ensures a new long pass reports waiting load; later steps reuse it. Counts can lag changes between snapshots. All mutable queue traversal stays on the scheduler thread.

This is a partial fix for scheduler-visible work. It does not establish EngineCore idleness across input-queue work, data-parallel dummy execution, or independent timing and result lifecycles. Suppressing a new empty heartbeat does not invalidate an idle frame already cached by Planner. Those lifecycles, cached-frame handling, and the Rust publisher's own heartbeat need follow-up work. Heartbeats do not prove end-to-end autoscaling correctness.

The Rust publisher, which the mocker and TensorRT-LLM workers use, sends an empty heartbeat after one second without a pass, also during a pass that takes longer. TensorRT-LLM 1.4.0rc5 and later exports its own heartbeat once per second, only while every attention-DP rank is idle. When a TensorRT-LLM worker receives the first one, the Rust publisher stops its own heartbeat. One case remains: while the engine reports queued work for some ranks and sends nothing for a rank without work, the Rust publisher keeps that rank's heartbeat.

### Diagnostics

Each tick, the scaling state machine fills `TickDiagnostics` with intermediate decision data—estimated latencies, predicted load, per-engine RPS, and decision reasons—via internal `_diag_*` fields. The adapter layer reads this from `PlannerEffects.diagnostics` and:

- Sets Prometheus gauges (e.g. `dynamo_planner_estimated_ttft_ms` and related estimates)
- Records enum metrics for load-scaling decision reasons (`dynamo_planner_load_scaling_decision`)
- Feeds `DiagnosticsRecorder`, which accumulates per-tick snapshots and emits Plotly-based HTML reports on a schedule

Per-engine FPM queue depths from `_collect_fpm()` are exported as labeled Prometheus gauges.

### Regression Models

The regression from FPM observations to forward-pass time is AISimulate's `fpm_regression`
estimator. `PlannerEnginePerfModel` in `components/src/dynamo/planner/core/perf_model/` builds one
estimator for each worker type and tunes it with the observed FPMs. From its forward-pass
estimates the Planner derives TTFT by simulating chunked prefill scheduling (chunks of
`max_num_batched_tokens`), ITL for the total decode load, and the capacity of one engine.

### Scaling Decisions

- **Prefill/Decode**: Scale up if ALL engines' estimated TTFT/ITL > SLA; scale down if ALL < SLA * sensitivity
- **Agg**: Scale up if (ALL TTFT > SLA) OR (ALL ITL > SLA); scale down if (ALL TTFT < SLA * sensitivity) AND (ALL ITL < SLA * sensitivity)
- Only scales by +/-1 per interval (non-blocking with pending-desired guard: metrics continue to be observed while scaling is in progress, but no new scaling action is issued until the previous one completes)

### Scale-Down Gates and Cooldown

Four optional fields gate the decisions above. Each is off by default, works on its own, and needs no enabling switch; with all four at their defaults the load loop decides exactly as described in [Scaling Decisions](#scaling-decisions). When at least one is set, the gates run on every load tick, under every `optimization_target`, between the raw per-pool decision and the endpoint floor, throughput lower bound, and GPU budget.

In this section, `G` is the GPU count of the ready fleet across the pools of the mode, and `g` is the GPU count of one replica of the pool being decided. A pool is idle when every fresh FPM observation of the pool is idle, which is the condition of the SLA-mode idle scale-down; under any other `optimization_target` no pool counts as idle for the gates.

The gates judge the target that a pool would get. A request is a reduction when it removes ready replicas, or when it is at or below the ready count while replicas of the pool are still starting: that target gives the starting replicas up. Both kinds meet the gates.

A reduction of a pool is checked in this order. The first gate that applies holds the pool and sets the decision reason:

1. **In-flight veto** (`load_scale_down_min_completion_ratio`). Hold when at least 20 requests arrived in the request-flow window and the completions are fewer than `ratio × arrivals`: in-flight work is still growing, so the fleet has not seen its steady-state load. Reason: `scale_down_refused_inflight_growing`. An idle pool is exempt; the veto holds a reduction of every other pool.
2. **Spacing** (`load_scale_down_spacing_request_factor`). Hold when the last load-based scale-down of this pool was less than `min(factor × mean request duration, 600 s)` ago. Reason: `scale_down_spacing`. An idle pool is exempt.
3. **Hold** (`load_scale_down_hold_share_ticks`). Hold until the pool has requested a reduction on `floor(k × G / g)` consecutive load ticks, where `k` is the field value. Reason: `scale_down_pending_consecutive`. An idle pool is exempt. The count starts over when the veto or the spacing holds the pool, on a tick without a reduction request, when any pool changes, and on a tick where the pool was not evaluated (for example no FPM data, or scaling in progress). The hold grows with fleet size because one replica is a smaller share of a larger fleet: keeping it a few ticks longer costs little, and removing it on one noisy latency estimate can cost many requests their SLA. A result of 0 or 1 adds no delay.

The **cooldown** (`load_scale_cooldown_seconds`) then applies to whatever change is left, scale-ups and idle scale-downs included: hold while less than the configured time has passed since the last change that load-based scaling emitted for this pool. Reason: `scale_cooldown`. Each pool has its own cooldown, so in a disaggregated deployment a change of one pool does not hold the other. While an earlier change is still rolling out, load-based scaling emits no scale-up for either pool and no raise to the endpoint floor or the throughput lower bound, with or without the cooldown. Where the environment reports the replicas that are still starting, it can still scale a pool down or give those replicas up; otherwise it decides nothing (`scaling_in_progress`).

A held pool gets no decision on that tick: its replica count stays, and replicas that are still starting keep starting. The endpoint floor and the throughput lower bound still apply to a held pool, so a raise to either is not held; it is a change, and it restarts the pool's cooldown. One path differs: an aggregated deployment under an `optimization_target` other than `sla` applies the endpoint floor and the GPU budget only together with a load decision, so a held tick delays them as well, unless managed allocation publishes the hold.

The gate's reason becomes the load decision reason of the tick. In a disaggregated deployment each pool also has its own reason: a held pool reports its gate on a tick where the other pool changes, while the aggregate reason reports the change. When different gates hold the two pools, the aggregate reason is the prefill pool's. With Global Planner managed allocation (`global_planner_managed_allocation`), a held tick is published like the Planner's other holds, as a decision at the current replica count; nothing is published while a replica of the deployment is still starting.

An emitted change resets the hold counts, starts the spacing clock of each pool it shrinks, and starts the cooldown of each pool that load-based scaling changes (a feedforward step-down starts none). A change is measured against the ready replicas plus the ones still starting. When the environment applies none of a change, the cooldown that the change started is cancelled; the spacing clock and the hold count are not given back. Managed allocation is the exception, because a held tick is published there as a hold at the current count and would replace the scale-down demand. When the Global Planner has granted none of a scale-down by the next load tick, with nothing starting or draining, the hold counts and the spacing clocks return to their values before that scale-down, so the Planner publishes the scale-down again on every tick that still asks for it. A tick that stops asking for it publishes the hold and resets the hold count. A load tick that cannot evaluate the pool, for example because its ForwardPassMetrics are missing, also resets the hold count, so the following ticks hold the scale-down again for one hold period. A scale-down that is granted for one pool only is not given back.

The in-flight veto and the spacing read the request flow: the requests that arrived and completed in an interval, and the mean duration of completed requests (a moving mean over roughly the last 200 completions). The host supplies the flow with the tick:

- Offline replay supplies it on every tick, from the traffic statistics of that tick. The request duration is the mean TTFT plus the mean output length times the mean ITL.
- A live Planner supplies it on throughput ticks, from the same Prometheus traffic pull that feeds throughput-based scaling. When the veto or the spacing is set, the pull adds one query for the completed requests. With the `frontend` source, arrivals are the increase of `dynamo_frontend_requests_started_total`, completions the increase of `dynamo_frontend_requests_total` in every status, and the duration the mean of `dynamo_frontend_request_duration_seconds`, each over the throughput interval. With the `router` source, the counts come from `dynamo_component_router_requests_started_total` and `dynamo_component_router_requests_total`, and the duration from `dynamo_component_request_duration_seconds` in the Planner's namespace. A completions query that fails or returns nothing leaves that tick without a flow and does not fail the traffic pull. The flow needs the two counts only: an interval in which requests arrived and none completed has a flow, although its latency averages are undefined and the pull yields no traffic observation. A live Planner with `enable_throughput_scaling: false` has no flow.

The flow window is the last 60 seconds, or one reporting interval when the host reports less often, and the reports that end inside it are summed. With a throughput interval of 60 seconds or more, a live veto therefore compares the arrivals and completions of the last throughput interval and keeps that result until the next throughput tick. With a shorter interval the window holds several reports (three at 20 seconds), and the veto compares their sums. When no report ends inside the window, the latest report alone is the flow while it is younger than twice its own interval, so one late report does not switch the veto off. After that the flow is unknown.

Both gates fail open. With an unknown flow, or with fewer than 20 arrivals, the veto does not apply. Without a known request duration, the spacing does not apply. When either field is set and no flow has arrived after `max(300 s, 2 × throughput_adjustment_interval_seconds)` of Planner time, the Planner logs one warning. A flow without a request duration counts as a flow: the spacing is then off without a warning. The warning covers a flow that never arrived; when reports stop later, the veto goes off without one, and the last known request duration stays in use.

The four fields are read at startup. When a runtime update turns load scaling on, the gate state (cooldown, hold counts, spacing clocks, request flow) starts over.

### Co-existence with Throughput-Based Scaling

When both modes are enabled, `throughput_mode` selects how the replica count sized by throughput-based scaling acts on load ticks.

With the default, `floor`, throughput-based scaling (longer interval) sets a lower bound on replicas while load-based scaling (shorter interval) handles real-time adjustments above that floor. With `feedforward`, the bound applies only on some load ticks, and the same sizing also serves as a scale-down target; see [Feedforward Mode](#feedforward-mode).

A load tick runs these steps in order: the raw latency decision per pool, the [gates](#scale-down-gates-and-cooldown), the feedforward step-down, the drop of scale-ups while replicas are still starting, the throughput lower bound, the endpoint floor, and the GPU budget.

### Feedforward Mode

With `throughput_mode: feedforward`, load-based scaling keeps the replica level, and the count sized by throughput-based scaling applies only to changes. The mode requires `optimization_target: sla`, both scaling loops, and `mode` `disagg` or `agg`. Its pools are the prefill and decode pools of a disaggregated deployment, or the single pool of an aggregated one.

At each throughput tick the Planner stores two values for each pool it sizes: the lower bound, as in floor mode, and a scale-down target, `max(ceil(demand_rps / (throughput_target_utilization × per-worker capacity)), 1, min_endpoint)`. Both come from the same sizing; the bound is additionally limited by `max_throughput_scaling_replicas` and the GPU budget at the throughput tick. With zero demand the target is `max(1, min_endpoint)`.

A pool without a recent sizing reads a neutral state: the lower bound `max(1, min_endpoint)` and no scale-down target. That happens in three cases:

- The throughput tick did not size the pool, because the perf model has no capacity answer for it (`model_not_ready`) or because the answer misses the SLA with `throughput_require_eligible_capacity` (`capacity_misses_sla`). The other pool of a disaggregated deployment is sized as usual.
- The throughput tick ran but sized nothing, because it had no prediction or a traffic window of zero length. Every pool goes neutral at once, and no pool counts as having a demand rise.
- The last throughput tick that sized is more than two throughput intervals old. Every pool goes neutral in the same way.

A neutral pool follows load-based scaling alone until the next throughput tick sizes it. No bound exists before the first throughput tick either, so a raise only ever goes to a bound that a throughput tick of the last two intervals sized. Floor mode keeps its stored bound in the last two cases.

Two rules decide when the stored values are used:

1. **Lift.** The lower bound raises a pool on a load tick only when one of these holds:
   - The pool's load decision, after the gates above, is a scale-up above both its ready count and its endpoint floor. The latency check triggers the change and the model sizes it. A raise to `min_endpoint` is not such a scale-up: a pool below its endpoint floor goes to the floor on that tick, even when the latency check also asks for more, and the next scale-up is lifted.
   - The demand of the last throughput tick rose by at least one replica's share: `demand × n >= mean × (n + 1)`, where `n` is the pool's ready replica count at that tick and `mean` is the mean demand of the earlier throughput ticks in the reference window, `max(300 s, 5 × throughput_adjustment_interval_seconds)`. The test needs at least four earlier ticks in the window and a nonzero demand, and its result stands until the next throughput tick. The factor `(n + 1) / n` is the integer grain of the pool: a pool of one replica needs the demand to double, and a pool of ten needs a rise of 10 percent. In a large pool the share is small, so ordinary variation of the demand can pass the test. A throughput tick that does not run, or that sizes nothing, adds no entry to the window: at the default interval the test is then false for the next four throughput ticks.
2. **Decode residence**, for the decode pool of a disaggregated deployment. The pool is neither lifted nor stepped down unless `mean output length × itl_ms / 1000`, the time in seconds that a request stays in the pool at the ITL target, is at most `throughput_adjustment_interval_seconds`. The output length is the predicted OSL of the last throughput tick that saw output; before the first such tick the pool stays out of the mode. A request that stays in the decode pool longer than the window over which the arrival rate was measured makes that rate a poor measure of the decode load.

The prefill pool and the aggregated pool have the lift rule only.

**Idle-only step-down.** On a load tick, a pool whose ready replica count `n` is above `max(target, lower bound, n - max_throughput_scaling_replicas)` steps down to that value in one decision, when all of these hold:

- Every engine of every pool of the deployment reports an idle FPM on this tick. A pool without fresh FPMs counts as busy.
- The pool has no replicas pending, starting, or draining.
- Load-based scaling has not asked for more replicas of the pool since the target was sized.
- The pool's load decision on this tick, after the gates, is not a scale-up.
- For the decode pool of a disaggregated deployment, the residence rule passes.

The arrival rate behind the target says nothing about requests that are still in flight, so the step runs only on an idle deployment. It skips the cooldown, the hold, and the spacing, which guard against a single noisy latency estimate; the target comes from sized demand. A step reports `throughput_scale_down` for its pool and starts no cooldown for it, but it does start the pool's spacing clock. A lift is an ordinary change of load-based scaling: it reports `scale_up` and starts the pool's cooldown.

The step differs from the SLA-mode idle scale-down in two ways: it requires the whole deployment to be idle, not one pool, and it can remove up to `max_throughput_scaling_replicas` replicas in one decision instead of one. Idleness is read from FPM heartbeats, with the limits described under [Metrics](#metrics): a publisher that emits empty heartbeats while its engine works can make a busy engine read as idle.

`throughput_mode` is fixed at startup. The runtime configuration API rejects an update that turns a scaling loop off under `feedforward`, and retune rejects or drops a scaling policy that does.

### Aggregated Mode

In aggregated mode (`mode: agg`), engines handle both prefill and decode via chunked prefill. The planner builds one perf model for the `aggregated` worker type, tunes it with the observed FPMs, and derives both TTFT and ITL from its forward-pass estimates. Scale up if either prefill or decode signals overload; scale down only if both signal underload.

`load_agg_itl_estimate` selects the ITL estimate that the decode check compares with the ITL target:

- `worst_case` (default): the duration of a decode pass that also carries prefill work. A decode pass that carries no prefill work is estimated with the average prefill work of recent passes, so every pass is priced as a mixed pass.
- `expected`: the pass-weighted mean duration of decode passes with and without prefill work. It estimates the mean inter-token latency across requests; the mean of one request can differ, because a request takes part in only some passes:

  ```text
  expected ITL = (1 - s) * T_decode_only + s * T_mixed
  ```

  `T_decode_only` and `T_mixed` are the estimated durations of a pass without and with prefill work. `s` is the share of the decode passes that also carried prefill, counted by the engines over the last 24 load ticks that read a forward pass. A tick that reads none does not advance the window, so after a gap the window can hold older counts. Each FPM carries the cumulative `num_decode_only_passes` and `num_mixed_passes` of its rank, and the Planner takes the change of these totals between load ticks, so it does not have to read every frame. Workers with several data-parallel ranks add no counts. Their ranks step together, so a step in which one rank decodes while another only prefills is a mixed pass for the worker, but each rank counts only its own passes: the decoding rank counts that step as decode-only. A pool of such workers therefore gets `worst_case`. A rank's first totals, and totals lower than the previous ones after a publisher restart, only set a new baseline. `T_mixed` is priced with the mean prefill work of the mixed passes sampled on those load ticks, the last completed pass of each engine per tick. Only load ticks count: when the performance model is rebuilt, for example after an engine limit changes, the window starts empty. The scale-down check scales `s` by the consolidation factor, because each remaining replica takes more prefill work. The `worst_case` estimate does not scale its prefill work, so in a pool of few replicas the `expected` estimate of this check can be the higher of the two. The estimate falls back to `worst_case` while no counted decode pass is in the window, or while the performance model has no positive estimate of a duration that the formula needs. These conditions apply to the whole pool. Workers that do not count passes, such as SGLang workers and workers of older releases, add no counts, so a pool that also has counting single-rank workers uses their counts. A pool with no counting single-rank worker, and offline replay, get `worst_case`.

<a id="retune-experimental-simulation-only"></a>

## Burst Scaling (Experimental)

`burst_scaling` adds opt-in rules to both scaling loops. They read the frontend's Prometheus
series through one signal layer, `LiveSignals`, which a live Planner and replay fill from different
sources. With every option off, the rules below are not evaluated and no series is read.

### Signals

The rules use only what a deployment's Prometheus holds for the frontend, per model:

| Series | Used as |
|---|---|
| `dynamo_frontend_requests_started_total` | Request rate over a window; rolling peak of that rate |
| `dynamo_frontend_time_to_first_token_seconds` (buckets) | Share of requests with a TTFT above a bucket edge |
| `dynamo_frontend_inter_token_latency_seconds` (`_sum`, `_count`) | Mean ITL |
| `dynamo_frontend_input_sequence_tokens` (buckets, `_sum`, `_count`), `dynamo_frontend_output_sequence_tokens` (`_sum`, `_count`) | Mean request shape; share of requests above an input length |

Time is cut into scrape intervals. A window is a whole number of scrapes that ends at the newest
scrape that is `signals.lag_scrapes` old, and a rule sees per-scrape increments: nothing finer, no
per-request timestamps or latencies. A request rate needs two scrapes and a histogram share three,
which the config validation enforces for every enabled option.

- **Live.** Each tick, the Planner sends one range query for the raw cumulative series at the
  scrape grid, computes the increments per series with counter resets taken into account, and sums
  them over the frontend pods. The first read backfills `signals.backfill_seconds`. A series adds
  only what it gained since its previous sample: its first sample sets the level, so a frontend
  that is older than the Prometheus history does not enter as one burst, and an increase across
  missing scrapes is spread evenly over them. Bucket edges come from the `le` labels; a pod whose
  edges differ from the majority is left out of that histogram, counts included, with a warning.
  The series are fed up to the newest scrape that holds a sample of the model. When a query fails
  or returns no sample of the model, the clock still advances, and once the newest data is older
  than `signals.max_staleness_seconds` every rule that reads the series stands down. A utilization
  that `sla_feedback` calibrated stays in force meanwhile and is not updated.
- **Replay.** The replay adapter emulates the same series from the simulator: request counts and
  output lengths from each tick's traffic, and TTFT, ITL, and input-length histograms from the
  completion feedback of the replay telemetry, binned at the frontend's default bucket edges and
  delayed by the same lag. Replay learns of a request when it completes, and dates its TTFT and
  input length at its first token, where the frontend observes both. A request that decodes for
  longer than a window plus the scrape lag therefore enters a scrape that the window no longer
  covers: with the default 20-second `observed_latency_window_seconds`, the TTFT of a request
  that decodes for more than 25 seconds never reaches `observed_latency` in replay, while a live
  Planner sees it one scrape after the first token.

The signal layer keeps the scrapes of the longest window a rule reads, and at least one hour.

### Throughput Loop

- **`peak_demand`** replaces the demand in [Step 4](#step-4-proposal-and-lower-bound) by
  max(predicted demand, peak of the rolling short-window request rate). The prediction is
  unchanged.
- **`sla_feedback`** replaces `throughput_target_utilization` in the replica formula by a
  calibrated value. Each throughput tick lowers it by a factor when the observed TTFT miss share
  or mean ITL is above its threshold, and raises it by a step after consecutive good ticks. A tick
  during which replicas were still starting does not lower it, and by default it never rises above
  the configured utilization.

### Load Loop

The load loop's [scaling decision](#scaling-decisions) has two points that the options replace:

| Decision | Without options | With options |
|---|---|---|
| Scale up? | Every engine's estimate is above the target | That, or `observed_latency` fires |
| Scale down allowed? | Yes, subject to the [gates](#scale-down-gates-and-cooldown) | `scale_down_floor`: only if one replica fewer still serves the recent peak rate |

The per-replica capacity is the modeled capacity times `sizing_utilization`, and no more than a
learned capacity that is in force. The modeled capacity is the rate the last throughput tick sized
the pool with; when the throughput loop has not sized the pool, it is the performance model's rate
for the mean request shape of the last `request_shape_window_seconds`. When no rate meets the SLA
for that shape and `throughput_require_eligible_capacity` is set, there is no modeled capacity:
`scale_down_floor` then relies on a learned capacity alone, and the upper bound of
`observed_latency` does not apply.

The feedforward step-down of [`throughput_mode: feedforward`](#feedforward-mode) is subject to
`scale_down_floor` too: its target is raised to the smallest pool that still serves the recent
peak rate.

`observed_latency` evaluates the pool that serves the latency: TTFT for the prefill pool (or the
aggregated pool), ITL for the decode pool (or the aggregated pool). When no engine reports an
estimate, the observed latency alone decides the scale-up. It does not fire until the window it
reads starts after the pool's ready count last changed: one window plus the scrape lag, and
longer while the Prometheus reader is behind. Its guards:

- **Feasibility.** `estimate_idle_prefill_time` asks the performance model for the prefill time of
  one request on an idle engine. The rule evaluates it at the bucket edges of the input-length
  histogram over the window of the TTFT miss share; the frontend observes a request's input length
  and TTFT together, so both histograms hold the same requests. Above the first edge at which that
  time reaches the TTFT bound, no pool size meets the target, and the share of requests above that
  edge is subtracted from the miss share. When the mean input length is itself that long, misses
  are counted above the first TTFT bucket edge at or above idle prefill time + `ttft_ms`. The
  verdict is reused for 30 seconds.
- **Learned capacity.** A trigger at `n` ready replicas records `margin × peak rate / n` per pool
  for `learned_capacity_hold_seconds`. `scale_down_floor` uses the smaller of the modeled capacity
  and the lowest recorded rate whose hold has not ended; a later, higher rate does not extend the
  hold of a lower one.
- **Effect check.** A trigger whose scale-up the load decision emits records its excess over the
  threshold; one that a cooldown, a starting replica, or the GPU budget holds records nothing.
  When the added replicas serve, an excess that dropped by less than `effect_check_gain` at an
  unchanged request rate is a strike; `effect_check_strikes` strikes disable the trigger for that
  pool and latency. A settled window with too few requests to judge ends the episode: the recorded
  excess is dropped and the strikes start over.
- **Upper bound.** The trigger stops at `ceil(peak rate / (modeled capacity ×
  observed_latency_min_utilization))` replicas.

Replay records what the rules computed on a tick under `burst_scaling` in that tick's record:
the peak demand, the calibrated utilization, the trigger's observed values (`observed_ttft`,
`observed_itl`), and a refused scale-down.

## Retune (Experimental)

With `retune.executor: local`, the default, retune runs only in
planner-in-the-loop offline replay, and a live Planner rejects it at startup. With
`executor: dgdr`, a live Planner on Kubernetes retunes three KV router knobs, and with scaling
its own Planner fields, through DGDR v1beta2 Requests; it is for development clusters only. See
[Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md).

Retune periodically replays the last window of recorded traffic against a grid of router and
Planner parameters and applies the best point. The [Configure Planner guide](planner-guide.md#periodic-retune-experimental)
covers the concept, the
[`retune` reference](../../../../reference/components/planner-configuration.mdx#retune-experimental)
the fields, [Simulate Retune](aisimulate-planner-replay.mdx#simulate-retune-experimental) how to
run it in replay, and
[Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md)
how to run it on a live deployment. This section describes the mechanics of replay retune,
executor `local`.

### Engine Integration

Retune lives in the Planner engine (`OrchestratorEngineAdapter`), not in a plugin, for two reasons:

- A sweep runs for minutes to hours. A live plugin must answer within the pipeline's deadlines:
  5 seconds per call (`request_timeout_seconds` of the plugin transport) and 30 seconds per tick
  (`scheduling.tick_max_duration_seconds`). The engine instead launches the sweep in one tick and
  collects the result in a later tick, outside those deadlines.
- Retune's timing must behave the same in replay and live. In replay the sweep runs while virtual
  time is frozen; live, it runs in the background while wall-clock time moves on. Only the engine
  holds the clock abstraction (`VirtualClock` in replay, `WallClock` live).

- `OrchestratorEngineAdapter` builds a `RetuneController` only when `config.retune` is set. The
  constructor runs the checks that need the router bindings, the worker capabilities, or the full
  candidate set, and fails engine construction on any error, except that it drops Planner grid
  points that do not fit the deployment (see [Candidates and the Sweep](#candidates-and-the-sweep)).
- The adapter's `initial_tick(start_s)` anchors the window schedule at the Planner start `s0`, which
  is 0 in replay. The first tick fires one `scheduling.scale_interval_seconds` later.
- Every tick, after the plugin pipeline, the controller records the ready worker counts, harvests a
  finished sweep, and launches the sweep of a window that has come due. It returns
  `PlannerEffects.router_parameters`, the complete desired `/router_policy` parameter map per worker
  type, and `PlannerEffects.retune_decisions`, which carry the `planner_changes` for the host to
  apply. Router parameters are level-triggered desired state: the host applies the difference.
- In retune-only mode, `retune` set with both scaling flags explicitly `false`, the adapter returns
  no `scale_to`. The [`retune` field](../../../../reference/components/planner-configuration.mdx#retune-experimental)
  lists what else that mode turns off.
- The live runtime base, `NativePlannerBase`, raises
  `planner.retune is replay-only with executor 'local'; use executor: dgdr` at construction when
  `retune.executor` is `local`. With `dgdr`, it starts the live retune supervisor of
  [Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md) instead.

### Windows

With `T` = `interval_seconds` and `G` = `grace_seconds`, window `k` covers Planner time
`[s0 + kT, s0 + (k+1)T)`, and its sweep launches at `L_k = s0 + (k+1)T + G`, which is also the
window's censoring cutoff. Replay maps Planner time `s` to trace time as the first trace arrival
plus `s × 1000 × arrival_speedup_ratio` milliseconds.

The window reader reads `dynamo.request.trace.v1` files:

- It keeps only `request_end` rows. Tool, `router_selection`, and `request_payload` rows are
  dropped, and `agent_context` is stripped, so the window replays open-loop.
- A request's arrival is `request_received_ms`, or `event_time_unix_ms` minus `total_time_ms`. Its
  completion is `request_received_ms` plus `total_time_ms` when both are present, otherwise
  `event_time_unix_ms`.
- A request belongs to the window when it arrived in the window and completed at or before `L_k`.
  In replay, completion comes from the latency recorded in the trace, not from the simulation.
- A repeated `request_id` keeps its first row. A malformed line or gzip stream fails the sweep, as
  it fails the replay itself.
- The sweep logs each window's non-zero row counts at INFO: `request_end` rows without
  `output_tokens` (dropped), `censored`, `duplicate`, rows without `total_time_ms`, which cannot be
  censored (`censor_unavailable`), rows whose `agent_context` was stripped, and `history_requests`.
  An empty window logs its counts too, so the log shows why it was empty.

Each candidate replay starts from the ready worker counts recorded at the window start. If no count
was recorded or a role had no ready worker then, the decision is `failed`.

### Candidates and the Sweep

`retune.router` and `retune.planner` use the AISimulate recommendation syntax of the Dynamo router
and Planner adapters. `planner/retune/domains.py` expands them into a grid keyed by live names:
PATCH `/router_policy` parameters and `PlannerConfig` fields. The router grid is a Cartesian product;
the Planner grid is a list of points, because a scaling policy is one correlated choice of its four
fields. Each Planner point is made canonical: fields that its own scaling modes make inactive, such
as `load_scaling_down_sensitivity` without load scaling or `max_throughput_scaling_replicas` without
throughput scaling, take the running value, and equal points are kept once. Points that turn both
modes off, order the intervals wrongly, or use an interval `scheduling.scale_interval_seconds` does
not divide are dropped. The candidate set is the router grid times the Planner points, plus the
startup point and the current point, at most `max_candidates` + 2 points in a canonical order.

When the Planner starts, the controller validates each Planner grid point and each load-predictor
candidate once against the startup configuration, not their product. A grid point that fails
`PlannerConfig` validation or does not fit the deployment's worker capabilities is dropped, and one
warning reports how many points were dropped, with an example and its error. Engine construction
fails only when some value of a searched Planner knob other than a scaling-policy field fits in no
remaining point, or when a load-predictor candidate is invalid.
Before an `applied` decision changes Planner fields, the controller checks the combination the host
will apply against the live configuration again; if it no longer validates or fits, the decision is
`failed`.

`run_sweep` runs on the controller's single sweep thread and does no trace I/O itself. It starts
up to `max_parallel` worker processes with the `spawn` method, at niceness 10, and feeds each one
task at a time over its own pipe:

1. A read task writes the window to a temporary sweep directory. When the inner Planner or a
   candidate scales on throughput, it also reads the history before the window once and buckets it
   twice at each throughput interval in use: ending at the window end, with the window, for the
   pre-sweep and a predictor swap, and ending at the window start as the predictor warmup of an
   inner Planner at that interval.
2. With a searched load predictor, one pre-sweep task per predictor candidate runs, as described
   below.
3. One `dynamo.replay.run_trace_replay` per distinct candidate replays the window file with
   `trace_format="dynamo"`, the pinned engine, and the candidate's router parameters. Candidates
   that resolve to the same configuration share one replay.
4. For each throughput interval at which a candidate would need a new load predictor (the
   pre-sweep winner changes it, the interval differs from the current one, or the candidate turns
   throughput scaling on), one more task prepares that predictor on the swap's warmup observations
   at that interval, as the host will (see [Predictor Swap](#predictor-swap)). These tasks are
   queued ahead of the candidate replays, so a long ARIMA or Prophet fit overlaps them.

Every candidate replay, the current point's included, runs with the canonical router seed and
ordinal request ids, so all candidates of a window see common random numbers. Its result does not
depend on host speed: a replayed Planner tick runs to completion, without the live tick deadline. A
candidate that changes no routing or scaling decision scores exactly the current point; a candidate
that changes decisions is still compared on one sample path of the window. Nor does the result
depend on which sweep worker process replays the candidate, including with an inner Planner that
uses `optimization_target: sla`. The outer replay keeps its default, non-deterministic routing.

Without scaling, a candidate replay keeps the replica counts fixed. With scaling, it runs an inner
Planner: the current configuration with the candidate's Planner fields, scaling policy included,
retune disabled, no diagnostics report, and, with throughput scaling, the history buckets of its
own throughput interval that end at the window start as its predictor warmup. Every inner Planner,
the current point's included, starts at the window start with a freshly warmed predictor, so a
candidate is not credited for re-warming the predictor; the host re-warms the running one only when
the applied point needs a new predictor. A worker that dies fails only its task and is replaced. At
`timeout_seconds` of wall-clock time every worker is killed and the decision is `timeout`; closing
the controller kills them the same way. Workers keep their temporary files, such as Prophet's model
files, in the sweep directory, which is removed when the sweep ends.

### Load-Predictor Pre-Sweep

The load predictor is never a grid dimension. With `optimization_target: sla` and throughput
scaling in some candidate, the sweep buckets the history and window traffic at each throughput
interval in use, and runs the pre-sweep once per interval. Each predictor candidate observes the history buckets, then forecasts each bucket of the
window one step ahead and observes it. Its loss is the mean over window buckets of a weighted
forecast error: input tokens and output tokens 40% each, average input and output length 10% each.
A candidate therefore costs three forecasts per window bucket however long the history is. The lowest loss wins, the earliest candidate on ties, and a candidate
whose forecast fails cannot win.

Every candidate that scales on throughput, except the current point, then uses the predictor
fields of the winner at its own interval; the current point keeps the current predictor. The
decision records the result in `predictor_presweep`: one summary with `interval_seconds`, or
`{"by_interval": {...}}` with candidates at several intervals.

### Scoring and Outcomes

Each candidate is scored on `retune.objective`, by default SLA-good output tokens per second of the
window per GPU. The score is AISimulate's `objective_value` for the target that the
[objective](../../../../reference/components/planner-configuration.mdx#objectives) maps to, in the
metric's own units, rescaled for the Goodput objectives only:

```text
Goodput, GoodputPerGPU:   score = objective_value(summary, target) × duration_ms / (window_s × 1000)
other objectives:         score = objective_value(summary, target)
```

A candidate replay runs until every request of the window completes, so every candidate produces
the same output tokens, and its `duration_ms` is the window plus a drain after the last arrival that
differs by candidate. The rescaling follows from that:

- **Goodput and GoodputPerGPU** count only SLA-good tokens, so the SLA already penalizes a candidate
  that falls behind. Dividing by the replay's duration would penalize its longer drain a second
  time, and the drain is an artifact of cutting the trace at the window end: live traffic keeps
  arriving. Rescaling to the fixed window length `window_s` puts every candidate on one time base:
  SLA-good tokens per window second (per average GPU).
- **Throughput and ThroughputPerGPU** are not rescaled. Over the window, both would equal the
  offered load for every candidate (per GPU too, with fixed replicas), so every candidate would tie.
  Over the replay's duration, they rank the candidate that finishes the window's tokens sooner,
  which is how more serving capacity shows when the window backs up.
- **ThroughputPerUser, TTFT, and E2ELatency** are per-request means, which the duration does not
  enter.

The score fails closed. A replay that lacks an input of the objective fails that candidate instead
of scoring zero, which would tie every candidate, or infinity: for example, a Goodput objective
without `goodput_output_throughput_tok_s`, a per-GPU or Goodput objective with a non-positive
`gpu_hours` or `duration_ms`, or `TTFT` or `E2ELatency` without samples. Only the Goodput
objectives use the scoring SLA. The current point is re-scored on every window, so every comparison
is paired on the same window file and the same random numbers.

Candidates rank best first, highest score for a maximized objective and lowest for `TTFT` and
`E2ELatency`, with ties going to the current point and then to the canonical order. The best
candidate is applied only when it beats the current score by more than `min_improvement_percentage`
/ 100 × the current score (above it for a maximized objective, below it for a minimized one) and it
changes a router parameter or a Planner field. A zero current score therefore needs any strict
gain, and a zero latency is never beaten. Each decision has one outcome:

| Outcome | Meaning |
|---|---|
| `applied` | The best candidate replaces the current point |
| `kept` | No candidate cleared the threshold, the window was empty, or the best candidate equals the current configuration |
| `advisory` | The Planner runs with `advisory: true` and the decision would be `applied`: it records the chosen point and the `planner_changes` it recommends, and nothing changes. A decision that would fail, such as a predictor swap without enough warmup, is `failed` |
| `busy` | The window came due while a sweep was in flight and was skipped |
| `stale` | A searched parameter changed while the sweep ran |
| `timeout` | The sweep exceeded `timeout_seconds` |
| `failed` | The sweep failed (its read, the current point's replay, or an unexpected error), a predictor swap could not be warmed, no ready worker counts were recorded at the window start, or the Planner changes it would apply no longer validate or fit the deployment |

### Decision Timing

With `D` = `decision_latency_seconds` and `Δ` = `scheduling.scale_interval_seconds`, a sweep
launched at tick time `t` is ready at `t + max(D, Δ)`, and the decision lands on the first tick at
or after that time at which the sweep is done, never in the launch tick. With `measured`, `D` is
the modeled sweep time that the
[`decision_latency_seconds` field](../../../../reference/components/planner-configuration.mdx#retune-experimental)
defines.

Under a `VirtualClock`, the replay host, the controller waits for the sweep inside the launch tick,
so virtual time does not advance while the sweep runs, and a measured `D` is known at launch. The
replay then continues on the old parameters until the decision tick. A wall-clock host would poll
the sweep on later ticks instead.

The validation rules keep `D` and `timeout_seconds` within `interval_seconds`, so at most one sweep
is in flight. Router parameters change at the decision tick. The host applies `planner_changes`
after the tick, so Planner fields take effect from the next tick.

### Predictor Swap

A decision needs a new load predictor when it changes a predictor field, changes
`throughput_adjustment_interval_seconds` (the predictor's step and the bucket length of its
history), or turns throughput scaling on. It then carries the history and window observations,
bucketed at the new interval, that warm the new predictor (`predictor_warmup`). The sweep prepares
that predictor on those observations in a worker process, beside the candidate replays, the way the
host will, so the Planner tick never fits a predictor. A scaling-policy change re-registers the
builtin plugins of the running engine: a mode turned on starts its plugins one interval later, as at
startup, and turning throughput scaling off drops the last throughput targets that floor load
scaling. If that traffic is too short for it, for example in the first
window of a replay without earlier history, the decision is `failed` and nothing changes. The
warmup ends at the window end, and the new predictor takes over after the decision tick, so the
traffic of the grace period and the decision latency, `G + max(D, Δ)`, is not in its history.

### Replay Integration

`run_trace_replay` derives the retune inputs from its own arguments: a `RetuneEngineSpec` that pins
the outer replay's engine arguments, router mode and configuration, and performance-model settings;
the trace paths; the first trace arrival as the time origin; and, when the Planner scales on
throughput, `load_predictor_warmup_trace` as extra history. That history must be a Dynamo request
trace that ends at or before the first replayed request; without throughput scaling it is not read.

`ReplayPlannerAdapter` (`planner/offline/replay_adapter.py`) hosts the engine in replay:

- It passes `router_parameters` to the Rust replay in each tick's decision. The replay patches the
  difference into each replay router's policy at that tick's virtual time. A patch changes the
  policy's scores only, while a candidate replay starts its router with the candidate's parameters.
  Retune therefore does not search `host_cache_hit_weight` and `disk_cache_hit_weight`: the startup
  router configuration also uses them to count cached tokens, which a patch leaves unchanged.
- It applies the `planner_changes` of `applied` decisions through `apply_runtime_configuration`,
  warming a new load predictor from the decision's observations.
- With `advisory: true`, it hands the Rust replay no scaling targets and no router parameters, so
  the deployment keeps its starting replicas and router parameters, and it records the
  recommendations in `PlannerReplayDetails.recommended_scaling_events`. It never sets the pending
  scaling targets, so the Planner sees its starting replicas as the expected counts. The controller
  records a decision that would apply as `advisory` before it changes its desired router map or
  pending Planner changes, so the next sweep searches from the deployed point; the adapter fails
  the replay if an `applied` decision arrives anyway. The inner Planner of the candidate replays
  (with load-based or throughput-based scaling) always runs with `advisory: false` and batch
  scheduling off.
- It keeps every decision for `PlannerReplayDetails.retune_events`, a list, possibly empty, whenever
  `retune` is set, and `None` otherwise. With tick capture, each tick record also holds
  `router_policies`, the replay router's revision and parameters before the tick's update. Tick
  `effects` have the same keys with or without retune; the desired router map is in
  `runtime_decision.router_parameters`.

The AISimulate Planner adapter (`planner/simulation/provider.py`) passes `planner.retune` through to
`PlannerConfig` and fills the scoring SLA from `evaluation.sla`. For live retune with scaling, it
also reads `planner.retune_sweep` in `aisimulate recommend`: the live Planner's scaling fields
(`base`), the Planner points to search (`points`) and the history warm-up by throughput interval
(`warmup`). Each candidate replays `base` with its point applied, warmed with the rows of its own
interval, which `DynamoReplayRunner` hands to `run_trace_replay`; its concrete config is the
section narrowed to that point, which `aisimulate predict` replays again. `dynamo.replay` (`run_trace_replay`,
and `prepare_planner_replay` for synthetic traffic) rejects traffic that is not an open-loop Dynamo
request trace, and its error names the AISimulate setting.

## Known Limitations

1. **Adjustment interval vs scaling latency**: If a plugin interval is shorter than the time to scale, later ticks may observe an in-progress transition and hold rather than stacking new replica changes.
2. **Average-based prediction**: Throughput-based scaling uses average ISL/OSL, which may not represent bimodal or heavy-tailed distributions well.
3. **Local Planner scope**: Each local Planner instance directly manages one DGD. Use GlobalPlanner for shared GPU budgets and coordination across multiple DGDs.
4. **Burst scaling is experimental**: the options are validated in replay; on a live Planner only unit tests cover the Prometheus reader. They cannot be combined with retune or changed at runtime. See [Burst Scaling](#burst-scaling-experimental).
5. **Retune is experimental**: executor `local` runs only in simulation; see the retune [limitations](aisimulate-planner-replay.mdx#limitations). Executor `dgdr` runs on a live Planner with the limitations in [Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md#limitations).

## Future Work

- Distribution-aware interpolation (beyond mean ISL/OSL)
- Adaptive adjustment interval based on observed scaling latency
- Live retune of Planner parameters, with load or throughput scaling, and of the router knobs
  that a DGDR v1beta2 Request cannot express

## Background

Throughput-based scaling exists because real demand changes over time, so static provisioning is either over- or under-sized. Public production traces such as the [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) show this variation and are a common input for evaluating autoscaling policies.

## File Map


| File / package | Purpose |
| --------------- | ------- |
| `components/src/dynamo/planner/core/base.py` | Runtime I/O loop: gathers observations and applies scaling effects. |
| `components/src/dynamo/planner/core/state_machine.py` | Shared builtin scaling state used by local planner plugins. |
| `components/src/dynamo/planner/core/load_scaling.py` | FPM-driven load scaling algorithm. |
| `components/src/dynamo/planner/core/throughput_scaling.py` | Prediction-driven throughput scaling algorithm. |
| `components/src/dynamo/planner/plugins/builtins/` | Builtin plugins that expose the local planner algorithms to the pipeline. |
| `components/src/dynamo/planner/plugins/orchestrator/` | PREDICT -> PROPOSE -> RECONCILE -> CONSTRAIN pipeline driver and engine adapter. |
| `components/src/dynamo/planner/plugins/proto/v1/` | Public gRPC/proto plugin API. |
| `components/src/dynamo/planner/monitoring/` | Prometheus, diagnostics reports, live dashboard, and worker metadata. |
| `components/src/dynamo/planner/connectors/` | K8s, virtual, global-planner, and remote connector implementations. |
| `components/src/dynamo/planner/config/` | PlannerConfig schema, defaults, backend component names, and profiling bootstrap specs. |
| `components/src/dynamo/planner/core/burst_scaling.py` | `burst_scaling` rules: the decision hooks of both loops and the guards of the observed-latency trigger. |
| `components/src/dynamo/planner/core/live_signals.py` | Scrape-binned request counters and histograms, and the window queries the rules use. |
| `components/src/dynamo/planner/monitoring/burst_signals.py` | Live feeder of the signal layer: one Prometheus range query per tick. |
| `components/src/dynamo/planner/offline/replay_signals.py` | Replay feeder of the signal layer: the same series emulated from the simulator. |
| `components/src/dynamo/planner/retune/controller.py` | `RetuneController`: window schedule, candidate checks, sweep launch and harvest, and scoring decisions. |
| `components/src/dynamo/planner/retune/sweep.py` | Sweep worker processes, candidate replays, scoring, and the load-predictor pre-sweep. |
| `components/src/dynamo/planner/retune/window.py` | Request-trace window and history reader for sweeps. |
| `components/src/dynamo/planner/retune/domains.py` | Expansion of `retune.router` and `retune.planner` into the candidate grid. |
| `components/src/dynamo/planner/retune/live/` | Live retune (`executor: dgdr`): deployment rules, window cuts, DGDR v1beta2 sweeps, leadership and state Leases, router actuation, and clean-up. |
| `components/src/dynamo/planner/offline/replay_adapter.py` | Replay host: tick records, scaling events, router parameter updates, and retune actuation. |
| `components/src/dynamo/planner/simulation/` | AISimulate Planner adapter: the `planner` section of `aisimulate predict` and `recommend`. |
| `components/src/dynamo/router/simulation/config.py` | AISimulate router section schemas, including `retune.router`. |
| `components/src/dynamo/aisimulate/domains.py` | Shared search-domain helpers for AISimulate sections and retune. |
