---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Tune the Planner
subtitle: Pick the right Planner optimization target and scaling knobs for your workload, and validate the choice before it scales GPUs.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";
import { TableCodeStyles } from "@/components/TableCodeStyles";

<DeploymentPathSwitch />

<TableCodeStyles />

Use this guide after [Get Started with Planner](planner-get-started.mdx) when you
have specific latency targets or need to change how aggressively the deployment
scales. Keep the default policy until observed queues, latency, or GPU use give
you a reason to change it.

For latency-sensitive workloads without numeric targets, `optimization_target: latency` scales up earlier. For explicit response-start and token-latency targets,
follow the SLA workflow below. For custom thresholds and all supported choices,
see [Choose a Planner Mode](../../developer-guide/knowledge-base/modular-components/planner/choose-planner-mode.md).

<Steps toc={true}>
<Step title="Choose an optimization target" id="choose-an-optimization-target">
Use `optimization_target: sla` when you have a target for Time To First Token
(TTFT), how long a response takes to start, and Inter-Token Latency (ITL), the time
between generated tokens. Set both values in milliseconds under
`spec.features.planner` in a new DynamoGraphDeploymentRequest (DGDR).

Planner uses performance-model estimates to recommend capacity. A target is not
a guarantee for every request or a particular latency percentile. Measure the
observed request latency and the fraction of requests meeting your requirements
when validating the configuration.

The default `throughput` target and the `latency` and `load` targets use engine
load thresholds. They ignore `ttft_ms`, `itl_ms`, and the two scaling-method
switches below. Select `sla` before setting those fields.

</Step>
<Step title="Tune SLA mode: throughput vs. load scaling" id="tune-sla-mode-throughput-vs-load-scaling">
Start with both predictive sizing and reactive load correction enabled. The
predictive method provides baseline capacity; the reactive method responds to
bursts above that baseline.

```yaml
spec:
  features:
    planner:
      mode: disagg
      backend: vllm
      optimization_target: sla
      enable_throughput_scaling: true
      enable_load_scaling: true
      ttft_ms: 500.0
      itl_ms: 50.0
      pre_deployment_sweeping_mode: rapid
```

| Method | Input and role | Default cadence |
|---|---|---|
| Throughput-based (`enable_throughput_scaling`) | Forecast traffic and estimate capacity needed for the latency targets | 180 seconds |
| Load-based (`enable_load_scaling`) | Read current engine load and correct short-term overload | 5 seconds |

When both methods are enabled, the reactive interval must be shorter than the
predictive interval. At least one method must be enabled. Under `sla`, predictive sizing is on and reactive
correction is off by default; the example explicitly enables both.

<Note>
The `throughput` optimization target uses queue and KV-utilization thresholds.
The similarly named `enable_throughput_scaling` switch enables predictive sizing
only under `sla`. See the
[target and method selection guide](../../developer-guide/knowledge-base/modular-components/planner/choose-planner-mode.md#choose-scaling-methods-for-an-sla)
when changing either setting.
</Note>

### Warm up the performance model

SLA mode relies on a performance model to translate latency targets into replica counts. How fast it becomes accurate depends on `pre_deployment_sweeping_mode`:

| Value | What it does | Cost |
|---|---|---|
| `rapid` (default) | Generates bootstrap data with AIC simulation | ~30s, no GPUs |
| `thorough` | Benchmarks candidate configs on real GPUs | 2–4h, real GPUs |
| `none` | Skips bootstrap; the model warms from live traffic | Free, but slower to converge |

Use `rapid` for most cases. Reach for `thorough` when you need measured accuracy for a production deployment or your hardware isn't covered by AIC. With `none`, the Planner still starts, but throughput decisions report `model_not_ready` until enough live metrics accumulate — acceptable when load-based scaling is carrying real-time response and you're comfortable with a slower warmup.

<Note>
Reaching SLA mode through a DGDR is the fastest path because the profiler generates this bootstrap data for you. See [Auto Deploy with DGDR — Enable the Planner](auto-deploy-with-dgdr.md#enable-the-planner-for-runtime-autoscaling) for the profiling workflow.
</Note>

The `rapid` profiler and the Planner's AISim performance model need AISim performance tables. The first process in each Pod downloads about 250 MiB of them from Hugging Face, so a new Planner Pod needs Hugging Face access or a cache that already holds them. Without either, the Planner exits with `MissingDataError`. To keep one cache for the profiler and the Planner across Pod restarts, or to pre-seed it for a cluster without Hugging Face access, see [Auto Deploy with DGDR — Cache AISim performance data](auto-deploy-with-dgdr.md#cache-aisim-performance-data).

</Step>
<Step title="Set the guardrails" id="set-the-guardrails">
Whatever target you choose, a few knobs bound what the Planner is allowed to do. Set these before you let it scale unattended:

| Field | Default | What it protects |
|---|---|---|
| `min_endpoint` | `1` | Replica floor for aggregated mode, the same floor for prefill and decode in disaggregated mode, or the active role in single-component mode when its role-specific field is `null`. |
| `prefill_min_endpoint` | `null` | Prefill replica floor for disaggregated or prefill-only mode; replaces the prefill value from `min_endpoint` when set. |
| `decode_min_endpoint` | `null` | Decode replica floor for disaggregated or decode-only mode; replaces the decode value from `min_endpoint` when set. |
| `max_gpu_budget` | `8` | Ceiling on total GPUs the Planner may allocate. Your cost cap — scaling never exceeds it. |
| `load_scaling_down_sensitivity` | `80` | How eagerly SLA-mode load-based scaling removes replicas (100 = aggressive). Lower it to scale down less often; 0 blocks model-based scale-down, but a fully idle pool still shrinks one replica at a time to its endpoint floor (minimum 1). Ignored unless `optimization_target` is `sla`. |

The endpoint floors and `load_scaling_down_sensitivity` matter most because scale-down terminates a worker **without draining in-flight requests**. To reduce the blast radius, set each component floor above its steady-state requirement and, with `optimization_target: sla`, lower `load_scaling_down_sensitivity` so model-based scale-down fires less often. The floors are what keep capacity on an idle pool: when every worker is idle, the Planner removes replicas whatever the sensitivity. See [scale-down limitations](../../developer-guide/knowledge-base/modular-components/planner/planner-operations.md#general) for the full caveat. To delay or block scale-downs by symptom instead, see [When to tune the scaling knobs](#when-to-tune-the-scaling-knobs).

</Step>
<Step title="Validate before you scale for real" id="validate-before-you-scale-for-real">
Before letting a new configuration move GPUs, run it in **advisory mode**. The Planner observes traffic, computes recommended replica counts, logs them, and exports them as metrics — but never actually scales or otherwise changes the deployment.

```yaml
spec:
  features:
    planner:
      optimization_target: sla
      enable_throughput_scaling: true
      ttft_ms: 500.0
      itl_ms: 50.0
      advisory: true
```

Compare the recommended counts with actual replicas in the
[diagnostics reports](../../developer-guide/knowledge-base/modular-components/planner/planner-operations.md#html-diagnostics-reports).
The `dynamo_planner_predicted_num_prefill_replicas` and
`dynamo_planner_predicted_num_decode_replicas` metrics also expose the
recommendations. Check these over representative traffic before enabling
actuation.

Before creating the final deployment with `advisory: false`, set its replica
floors and GPU budget, then validate scale-up and scale-down on a development
workload.

<Note>
Choose advisory mode before submitting a DGDR. Its spec becomes immutable when
profiling starts, and a DGD generated in advisory mode does not enable worker
scaling adapters. To try applied scaling after evaluating an advisory deployment,
create a separate non-advisory DGDR with a different name and an available GPU
budget. Changing the completed DGDR's Planner fields does not reconfigure its
running deployment.
</Note>

To replay a recorded trace through the same configuration offline, see [Simulate Planner Decisions with AISimulate](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx). With `advisory: true` the replay also keeps the replicas fixed and only reports the recommendations; set `advisory: false` in the replay to simulate the scaling.

</Step>
</Steps>

<a id="two-levels-of-tuning"></a>

## When to tune the scaling knobs

Eight optional fields adjust load-based scaling and throughput-based scaling once the setup above is running. Every default is the off setting: a configuration that sets none of them scales exactly as a Planner without these fields. The defaults are conservative on purpose, so leave a field alone until you see its symptom.

To tune one:

1. Find the symptom in the table below and confirm it with the signal under the field's **How to see it**.
2. Set that one field to its starting value. The starting values are mild; move further only when the symptom remains.
3. Check the change in advisory mode or replay, as in [Validate before you scale for real](#validate-before-you-scale-for-real). To replay these fields, pass them in the `PlannerConfig` of the `dynamo.replay` Python API ([Run from Python](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#run-from-python)); the `planner` section of an AISimulate config does not accept them. Advisory mode, live or in a replay with `advisory: true`, never shows the cooldown, because a change that is not executed gives its cooldown back; the hold and the spacing start over after each recommended scale-down, so the recommendation repeats once per hold or spacing period. Check these three fields in a replay that applies its decisions.
4. Change one field at a time.

The Planner reads all eight fields at startup. The runtime configuration API rejects them and retune does not search them, so a new value takes effect when the Planner restarts with the new config.

### Where to look

To find a symptom, watch three sources:

- **Decision reasons.** `dynamo_planner_load_scaling_decision` and `dynamo_planner_throughput_scaling_decision` are Enum gauges. The series with value `1` names the reason for the latest decision of each loop. A disaggregated deployment also has one reason per pool; the Load Scaling Decisions and Throughput Scaling Decisions plots of the [diagnostics reports](../../developer-guide/knowledge-base/modular-components/planner/planner-operations.md#html-diagnostics-reports) show them.
- **Replica counts.** `dynamo_planner_num_prefill_replicas` and `dynamo_planner_num_decode_replicas`. Aggregated workers are counted as decode replicas.
- **Latency against target.** `dynamo_planner_estimated_ttft_ms` and `dynamo_planner_estimated_itl_ms` (what load-based scaling decides on), `dynamo_planner_observed_ttft_ms` and `dynamo_planner_observed_itl_ms` (measured, refreshed on throughput ticks), and `dynamo_planner_sla_target_ttft_ms` and `dynamo_planner_sla_target_itl_ms`.

The fields add five reasons to `dynamo_planner_load_scaling_decision` (`scale_cooldown`, `scale_down_pending_consecutive`, `scale_down_refused_inflight_growing`, `scale_down_spacing`, and `throughput_scale_down`) and one to `dynamo_planner_throughput_scaling_decision` (`capacity_misses_sla`). A Planner that sets none of the fields never reports them. Use the other reasons (`scale_up`, `scale_down`, `scale_down_capped_by_throughput`, `gpu_budget_guard_hold`, `set_lower_bound`) to find the symptom, and these six to confirm that a field is acting.

| Symptom | Field | Start with | Needs in a live deployment |
|---|---|---|---|
| Replica count moves up and down every minute or two | `load_scale_cooldown_seconds` | `60` | Load-based scaling |
| A large fleet drops a replica on one low latency estimate | `load_scale_down_hold_share_ticks` | `0.25` | Load-based scaling |
| A pool loses several replicas faster than requests finish | `load_scale_down_spacing_request_factor` | `0.5` | Throughput scaling on, a request duration from the metrics source |
| Replicas are removed while traffic ramps up | `load_scale_down_min_completion_ratio` | `0.5` | Throughput scaling on |
| An aggregated fleet sits at the GPU ceiling with measured ITL well under target | `load_agg_itl_estimate` | `expected` | Load-based scaling, `mode: agg` |
| Latency is over target at the replica count that throughput scaling sizes | `throughput_target_utilization` | `0.85` | Throughput scaling |
| Throughput scaling sizes from a capacity that misses the SLA | `throughput_require_eligible_capacity` | `true` | Throughput scaling |
| The throughput floor holds replicas that load-based scaling would release | `throughput_mode` | `feedforward` | Both loops, a reliable idle signal from the engines |

The cooldown and the hold act under every `optimization_target`. In a live Planner the other fields take effect only under `optimization_target: sla`: the veto and the spacing need throughput ticks, `load_agg_itl_estimate` changes the SLA-mode latency check, and the `throughput_*` fields need throughput-based scaling.

### Load-based scaling changes direction too often

Three fields slow load-based scaling down. The cooldown acts on every change; the hold and the spacing act on scale-downs only. Each pool has its own cooldown: in a disaggregated deployment a change of the prefill pool does not hold the decode pool. Giving up a replica that is still starting counts as a scale-down for all three. Under `optimization_target: sla`, the hold and the spacing exempt a pool whose engines are all idle; the cooldown does not.

A tick that one of these fields holds reports that field's reason and changes nothing. When the Global Planner runs managed allocation, the Planner publishes such a tick as a hold at the current replica count, the same as `no_change`, unless a replica of the deployment is still starting.

Under managed allocation a scale-down that the Global Planner has not granted yet stays published. When none of it is granted by the next load tick, the hold, the spacing and the cooldown go back to where they were before it, and the Planner publishes the scale-down again on every tick that still asks for it. The three fields start over once the Global Planner grants the scale-down, in full or for one pool.

**`load_scale_cooldown_seconds`**

- **Symptom:** load-based scaling adds a replica and removes it again, or the reverse, every minute or two.
- **How to see it:** `dynamo_planner_load_scaling_decision` alternates between `scale_up` and `scale_down` while the replica gauges move by one in each direction. Once the field is set, held ticks report `scale_cooldown`.
- **Start with:** `60`.
- **Cost:** the cooldown also delays scale-ups. A burst that arrives inside it waits until it ends, so latency can stay over target for up to that long. A raise to an endpoint floor or to the throughput floor is not held. One case differs: an aggregated deployment under an `optimization_target` other than `sla` applies its endpoint floor and GPU budget only together with a load decision, so a held tick delays them as well, unless the Global Planner runs managed allocation.
- **Do not use it when:** traffic steps up faster than the cooldown and no spare capacity (an endpoint floor or a throughput floor) absorbs the step. If only the scale-downs come too early, use the hold or the spacing instead.
- **Needs:** load-based scaling only. Works in a Planner without throughput scaling.

**`load_scale_down_hold_share_ticks`**

- **Symptom:** on a fleet of many replicas, one load tick with a low latency estimate removes a replica, and a later tick adds it back.
- **How to see it:** single `scale_down` ticks followed within a few ticks by `scale_up`, while `dynamo_planner_estimated_ttft_ms` or `dynamo_planner_estimated_itl_ms` moves around the scale-down threshold. Once the field is set, waiting ticks report `scale_down_pending_consecutive`.
- **Start with:** `0.25`. A scale-down then needs `floor(0.25 × G / g)` consecutive load ticks, where `G` is the GPU count of the ready fleet and `g` the GPU count of one replica of the pool. For 16 one-GPU replicas that is four consecutive ticks, which delays the scale-down by 15 seconds at the default `load_adjustment_interval_seconds` of `5`. A result of 0 or 1 adds no delay, so at `0.25` a fleet of fewer than eight such replicas is not held.
- **Cost:** each real scale-down happens that many ticks later, which costs the GPU time of one replica for the wait.
- **Do not use it when:** the fleet is small. The hold then computes to no delay.
- **Needs:** the ForwardPassMetrics and replica counts that load-based scaling already reads. Works in a Planner without throughput scaling.

**`load_scale_down_spacing_request_factor`**

- **Symptom:** a pool loses several replicas within one request lifetime, and latency rises soon after. After a removal, the remaining replicas reach their new load only as running requests turn over, so a second removal inside that time is decided on a load that has not settled.
- **How to see it:** several `scale_down` decisions for one pool closer together than `dynamo_planner_observed_request_duration_seconds`, followed by `scale_up`. Once the field is set, blocked ticks report `scale_down_spacing`.
- **Start with:** `0.5`, which keeps scale-downs of a pool at least half a mean request duration apart. The spacing never exceeds 600 seconds.
- **Cost:** after a real drop in traffic, a pool that must shed several replicas takes one spacing per replica to get there.
- **Do not use it when:** the spacing would be shorter than one load tick, because it then never blocks, or when the mean request duration is not available (see [Request flow in a live deployment](#request-flow-in-a-live-deployment)).
- **Needs:** the mean request duration from the request flow: throughput-based scaling on. The `frontend` metrics source measures the duration end to end; see below for the `router` source. Check that `dynamo_planner_observed_request_duration_seconds` is above 0 before you rely on the spacing.

### Replicas are removed while traffic ramps up

**`load_scale_down_min_completion_ratio`**

- **Symptom:** load-based scaling removes replicas while more requests arrive than finish. The latency estimate still reflects the lighter load from before the ramp, so the scale-down is followed by a scale-up or by latency over target.
- **How to see it:** `scale_down` decisions while `dynamo_planner_observed_requests_per_second` rises from one throughput tick to the next, or while `rate(dynamo_frontend_requests_started_total[1m])` stays above `rate(dynamo_frontend_requests_total[1m])` and `dynamo_frontend_active_requests` grows. Once the field is set, blocked ticks report `scale_down_refused_inflight_growing`.
- **Start with:** `0.5`, which blocks scale-downs while fewer than half as many requests completed as arrived.
- **Cost:** capacity stays up through a ramp, and for about one request duration after a step up, until completions catch up with arrivals. In a disaggregated deployment that has used up its GPU budget, the veto also holds a pool that would have to shrink before the other pool can grow.
- **Do not use it when:** traffic is low. The veto needs at least 20 arrivals in its window and otherwise never applies. It also does nothing without the request flow. Like the hold and the spacing, the veto exempts a pool whose engines are all idle under `optimization_target: sla`.
- **Needs:** arrivals and completions from the request flow: throughput-based scaling on, with either metrics source.

#### Request flow in a live deployment

The in-flight veto and the spacing read the request flow: the requests that arrived and completed over an interval, and the mean request duration. A live Planner collects the flow with the Prometheus traffic pull of throughput-based scaling, once per `throughput_adjustment_interval_seconds`, from the source that `throughput_metrics_source` selects. The pull issues one more query, for the completions, only when one of the two fields is set:

| Value | `frontend` (default) | `router` |
|---|---|---|
| Arrivals | `dynamo_frontend_requests_started_total` | `dynamo_component_router_requests_started_total` |
| Completions | `dynamo_frontend_requests_total`, every status | `dynamo_component_router_requests_total` |
| Mean request duration | `dynamo_frontend_request_duration_seconds` | `dynamo_component_request_duration_seconds` in the Planner's namespace |

That has these consequences:

- **Both fields are inert when throughput scaling is off.** A Planner with `enable_throughput_scaling: false`, which includes every `optimization_target` other than `sla`, has no request flow. The fields are accepted and do nothing. The Planner logs one warning that names both fields once it has run without a flow for 300 seconds or two throughput intervals, whichever is longer.
- **The veto works at the throughput cadence.** It compares the arrivals and completions of the last throughput interval, or of the last 60 seconds when the interval is shorter, and keeps that result until the next throughput tick. It cannot see a ramp that starts and ends inside one interval. A shorter `throughput_adjustment_interval_seconds` gives a fresher result.
- **Both gates fail open.** A tick whose arrivals or completions query fails or returns nothing reports no flow. A frontend creates the completions series of a model with the first request that completes, so until then there is no flow. After that, an interval in which requests arrived and none completed still reports its flow. The veto keeps the last report for up to two throughput intervals and is off after that until the next report. Until a request duration is known, there is no spacing; once known, the last value stays in use. The warning above is logged only for a Planner that never received a flow, not when reports stop later.
- **The router source measures the duration per component.** With `throughput_metrics_source: router`, the request duration is the mean handling time of the components in the Planner's namespace, not the end-to-end time at the frontend. When that series has no data, the spacing stays off, and the Planner logs no warning because arrivals and completions do arrive. The veto does not depend on the duration.
- **The veto needs the started-requests counter.** When the started-requests series of the selected source has no data (`dynamo_frontend_requests_started_total` for the model, or `dynamo_component_router_requests_started_total`), the Planner counts completions as arrivals, and the veto never applies.

Offline replay supplies the flow on every tick, so a replay shows the gates acting at the load cadence. A live Planner with a long throughput interval reacts more coarsely than the replay of the same configuration. Replay also supplies the flow under an `optimization_target` other than `sla`, where a live Planner has none: the veto and the spacing act in such a replay and not in the deployment.

### An aggregated fleet sits at the GPU ceiling

**`load_agg_itl_estimate`**

- **Symptom:** an aggregated deployment (`mode: agg`) scales up to `max_gpu_budget` and stays there, although the measured ITL is well under `itl_ms`.
- **How to see it:** `dynamo_planner_estimated_itl_ms` is above `dynamo_planner_sla_target_itl_ms` while `dynamo_planner_observed_itl_ms`, or the frontend histogram `dynamo_frontend_inter_token_latency_seconds`, is well under it. `dynamo_planner_load_scaling_decision` reports `scale_up` until the fleet reaches the budget, then `gpu_budget_guard_hold`.
- **Start with:** `expected`, and only for this symptom.
- **Cost:** the default prices every decode pass as if it also carried a typical prefill. `expected` estimates the mean over passes with and without prefill, so the Planner scales up later and, in most pools, scales down sooner. In a pool of few replicas the scale-down check can be stricter than with the default, because `expected` counts the extra prefill work that each remaining replica takes. Tokens that land on a pass with prefill still take longer than the mean, so tail ITL can exceed the estimate. On average the estimate is at or below the mean ITL. It gets closer as runs of passes with prefill get longer, for example when prompts are prefilled over several passes. When each pass with prefill is followed by a pass without, it is lower, so the Planner scales down sooner than the measured ITL justifies.
- **Do not use it when:** the measured ITL is at or over target, or your objective is a tail ITL. The field has no effect outside `mode: agg`.
- **Needs:** ForwardPassMetrics only. The estimate uses the decode passes sampled over the last 24 load ticks and falls back to the default until one is sampled.

### Throughput sizing is off

**`throughput_target_utilization`**

- **Symptom:** the replica count that throughput scaling sizes is too small. Latency is over target at that count, and load-based scaling, if enabled, keeps adding replicas above the floor.
- **How to see it:** `dynamo_planner_observed_ttft_ms` or `dynamo_planner_observed_itl_ms` is over its target while the pool runs the replica count that throughput scaling sized. The Planner log prints the demand, the per-replica capacity, and the resulting count of each pool on every throughput tick; the utilization is not in that line, and the count is `ceil(demand / (utilization × capacity))`. With both loops on, `dynamo_planner_load_scaling_decision` reports `scale_up` soon after each throughput tick.
- **Start with:** `0.85`.
- **Cost:** throughput scaling sizes for `1 / 0.85` of the demand, up to 18 percent more replicas before rounding to whole replicas.
- **Do not use it when:** load-based scaling already absorbs the shortfall and the GPU budget is the tighter constraint. A value above `1.0`, up to `2.0`, plans fewer replicas than the model asks for; use one only when measurements show that the model underestimates the engine.
- **Needs:** throughput-based scaling. No new data.

**`throughput_require_eligible_capacity`**

- **Symptom:** the performance model reports that no operating point meets the SLA, and throughput scaling still sizes the pool from that capacity.
- **How to see it:** the Planner log shows `Prefill TTFT SLA not met`, `Decode ITL SLA not met`, or `Agg SLA not fully met` on throughput ticks while `dynamo_planner_throughput_scaling_decision` reports `set_lower_bound` or `scale`.
- **Start with:** `true`. A tick that does not size a pool for this reason reports `capacity_misses_sla`.
- **Cost:** while the estimate misses the SLA, throughput scaling gives the pool nothing. With load-based scaling on, the pool has no throughput floor, so load-based scaling can scale it down to its endpoint floor. With throughput scaling alone, the pool stays at its current count. The other pool of a disaggregated deployment is still sized. An estimate that sits at the SLA boundary can pass on one throughput tick and miss on the next, so the floor can come and go.
- **Do not use it when:** you rely on the throughput floor to keep capacity through quiet periods, or you run throughput scaling alone with targets that the hardware cannot meet and still want a best-effort size.
- **Needs:** throughput-based scaling. No new data.

### The throughput floor fights load-based scaling

**`throughput_mode`**

- **Symptom:** with both loops on, the floor from throughput scaling holds replicas that load-based scaling wants to release, so an error in the modeled capacity becomes standing over-provisioning.
- **How to see it:** `dynamo_planner_load_scaling_decision` reports `scale_down_capped_by_throughput` for long stretches while the observed TTFT and ITL are well under target.
- **Start with:** `feedforward`. Load-based scaling then keeps the replica level, and the sized count acts in three cases only. It sizes a scale-up that the latency check of load-based scaling asks for. It raises a pool when demand rises by at least one replica's share over its recent mean. It is a scale-down target on load ticks where every engine of the deployment is idle; such a step reports `throughput_scale_down`.
- **Cost:** there is no standing floor. A slow ramp never passes the demand test, so capacity for it arrives only after load-based scaling reacts. The idle step-down can remove up to `max_throughput_scaling_replicas` replicas in one decision and skips the cooldown, the hold, and the spacing. A sizing is used for two throughput intervals at most: when throughput ticks stop sizing a pool, the pool follows load-based scaling alone until the next sized tick.
- **Do not use it when:** `mode` is `prefill` or `decode`, `optimization_target` is not `sla`, or one of the two loops is off (the Planner rejects each of these), or the backend's ForwardPassMetrics publisher can report idle while the engine works (see below). In `disagg` mode, check the output length first: the decode pool takes part only while mean output length times `itl_ms` is at most one throughput interval. Otherwise the decode pool gets neither the raise nor the step-down and follows load-based scaling alone.
- **Needs:** both scaling loops, a throughput interval short enough to see a rise, and engine idleness from ForwardPassMetrics.

Two of these needs deserve a closer look before you enable the mode.

**Throughput interval.** The demand test compares one throughput tick with the mean of the earlier ticks in a window of 300 seconds or five throughput intervals, whichever is longer, and needs at least four of them. With the default interval of 180 seconds the first comparison happens on the fifth throughput tick, and a rise shorter than one interval is averaged away. A skipped throughput tick, for example one without traffic data, leaves a gap in the window: at the default interval the test stays off for the next four ticks. Shorten `throughput_adjustment_interval_seconds` until one interval is shorter than the rises you want sized. Two limits apply: `load_adjustment_interval_seconds` must stay shorter than the throughput interval, and in `disagg` mode a shorter interval lowers the output length up to which the decode pool takes part. With `itl_ms: 50`, an interval of 30 seconds admits a mean output of up to 600 tokens.

**Engine idleness.** The step-down runs only on a load tick where every engine of every pool reports an idle ForwardPassMetrics frame, and a pool with missing or stale frames counts as busy. vLLM suppresses empty heartbeats while its scheduler has work, which is a partial guarantee: it does not cover requests still in the engine's input queue, and an idle frame that the Planner already holds stays in use (see [Metrics](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#metrics)). Publishers of other backends can emit an empty heartbeat while the engine works: the publisher that TensorRT-LLM and the mocker use sends one after a second without a completed forward pass, so a long pass can read as idle. On such a backend a busy fleet can be stepped down, and because the Planner terminates workers without draining them, requests on the removed workers fail. Keep `throughput_mode: floor` there. On vLLM, weigh the remaining cases against a step that removes up to `max_throughput_scaling_replicas` replicas at once.

<Warning>
Run `feedforward` in advisory mode or in replay before it scales a live deployment. A replay takes the field through the `PlannerConfig` of the `dynamo.replay` Python API ([Run from Python](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#run-from-python)). Unlike the other fields in this section, it changes how the two scaling loops combine, and it can remove several replicas in one decision.
</Warning>

### Starting values together

This example sets the conservative starting value of each numeric field. Use it as a reference for the syntax, and add the fields one at a time.

```yaml
spec:
  features:
    planner:
      optimization_target: sla
      enable_throughput_scaling: true
      enable_load_scaling: true
      load_scale_cooldown_seconds: 60
      load_scale_down_hold_share_ticks: 0.25
      load_scale_down_spacing_request_factor: 0.5
      load_scale_down_min_completion_ratio: 0.5
      throughput_target_utilization: 0.85
```

For the type, range, and validation rule of each field, see the [Planner Configuration reference](../../reference/components/planner-configuration.mdx#load-based-scaling). For the decision rules behind them, see [Scale-Down Gates and Cooldown](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#scale-down-gates-and-cooldown) and [Feedforward Mode](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#feedforward-mode).

## Go deeper

This page covers the knobs most workloads touch. For everything it skips:

| Topic | Where |
|---|---|
| Every PlannerConfig field, default, and validation rule | [Planner Configuration reference](../../reference/components/planner-configuration.mdx) |
| Load predictor tuning (ARIMA, Prophet, Kalman) | [Planner Examples](../../developer-guide/knowledge-base/modular-components/planner/planner-examples.md#custom-load-predictors) |
| DGDR `features.planner` passthrough and field reference | [DGDR Reference — Planner](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#planner) |
| Copy-ready DGDR manifests | [DGDR Templates](../../recipes/kubernetes-templates/dgdr.mdx) |
| Multi-DGD coordination and shared GPU budgets | [Global Planner Guide](../../developer-guide/knowledge-base/modular-components/planner/global-planner-guide.md) |
| Type, range, and validation rules of every Planner field | [Planner Configuration reference](../../reference/components/planner-configuration.mdx) |
| Architecture and algorithm internals | [Planner Design](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md) |
| Check that scaling works, and the metrics to watch | [Verify and Monitor the Planner](../../developer-guide/knowledge-base/modular-components/planner/verify-and-monitor-the-planner.mdx) |
| The Planner does not scale, or scales at the wrong load | [Troubleshoot the Planner](../../developer-guide/knowledge-base/modular-components/planner/troubleshoot-the-planner.mdx) |
