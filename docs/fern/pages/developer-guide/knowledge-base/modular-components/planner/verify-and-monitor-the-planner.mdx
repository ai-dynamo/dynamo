---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify and Monitor the Planner
subtitle: Confirm that the Planner sees your workers, makes scaling decisions and changes replica counts, then watch it with its metrics
---

Use this page after you enable the Planner on a DynamoGraphDeployment (DGD), and again after any change to its configuration. You check four things in order: the Planner is running, it receives load from every worker, it makes decisions, and its decisions reach the replica counts. If a check fails, the same step names the entry in [Troubleshoot the Planner](troubleshoot-the-planner.mdx).

To enable the Planner, see [Auto Deploy with DGDR](../../../../kubernetes/auto-deployment/auto-deploy-with-dgdr.md) or add a Planner component to a DGD as in [Planner Examples](planner-examples.md#direct-deployments-without-profiling-configmaps). To choose its settings, see [Choose a Planner Mode](choose-planner-mode.md).

## Before You Start

- A running DGD with a Planner component, in namespace `$NAMESPACE`.
- Workers that run in process: `python3 -m dynamo.vllm`, `dynamo.sglang`, `dynamo.trtllm` or `dynamo.mocker`. The operator sets `DYN_FORWARDPASS_METRIC_PORT` on every worker, which turns on the forward pass metrics (FPM) that load-based scaling reads. [Sidecar engines](../../concepts/system-architecture/sidecar-backends.mdx) do not support the Planner yet.
- Each worker component you want scaled sets `scalingAdapter: {}`, so the Planner writes replica counts through a DynamoGraphDeploymentScalingAdapter (DGDSA). Without an adapter, the Planner patches `replicas` on the DGD. See [Scale Worker Replicas](../orchestration/scale-worker-replicas.mdx).
- For `optimization_target: sla` with throughput-based scaling, a Prometheus server that scrapes the frontend. The other targets do not need Prometheus.

## Verify the Planner

<Steps>
<Step title="Find the Planner pod">

```bash
kubectl get pods -n "$NAMESPACE" -l nvidia.com/dynamo-component-type=planner
```

The pod is `Running` and `1/1` ready. The readiness probe reads `/health` on the system port, which turns healthy after the Planner registers with Dynamo, a few seconds after it finishes startup.

</Step>
<Step title="Check that it found every worker">

```bash
kubectl logs -n "$NAMESPACE" <planner-pod> -c main | grep -E "WorkerInfo|FPM tracker started|ADVISORY"
```

```text
Built prefill WorkerInfo from MDC: k8s_name=prefill, component=prefill, endpoint=generate, model=Qwen/Qwen3-0.6B, max_kv_tokens=1048576, max_num_seqs(max_bs)=256, max_num_batched_tokens=8192, context_length=8192
Built decode WorkerInfo from MDC: k8s_name=decode, component=backend, endpoint=generate, model=Qwen/Qwen3-0.6B, max_kv_tokens=16384, max_num_seqs(max_bs)=256, max_num_batched_tokens=8192, context_length=8192
FPM tracker started for <dynamo-namespace>.prefill.generate
FPM tracker started for <dynamo-namespace>.backend.generate
```

- One `WorkerInfo` line per worker role (prefill and decode in disaggregated mode, one in aggregated mode). The values come from the model card each worker publishes. `context_length=0` or a missing `max_kv_tokens` means a load-based check is skipped; see [Missing Engine Metadata](troubleshoot-the-planner.mdx#missing-engine-metadata).
- One `FPM tracker started` line per role means the Planner subscribed to forward pass metrics.
- A line that starts with `[ADVISORY]` means `advisory: true`: the Planner computes decisions but never changes the deployment.

With no profiling data and no `get_perf_metrics` endpoint on the workers, the Planner logs `No pre-deployment data for prefill; perf model will rely on native AIC or live FPM tuning`. That is expected for the `throughput`, `latency` and `load` targets, which do not use a performance model.

</Step>
<Step title="Read the decision log">

The Planner writes one summary line per decision tick:

```bash
kubectl logs -n "$NAMESPACE" <planner-pod> -c main -f | grep -E "\[summary\]|Updating"
```

At idle:

```text
[summary] HOLD | current: prefill=1 decode=1 | recommended: prefill=- decode=- (delta: +0 / +0) | load_reason=no_change throughput_reason=n/a | est_ttft=0.0ms est_itl=0.0ms
```

Under load, a scale-up writes the new count and logs both lines:

```text
Updating decode component decode from 1 to desired replica count 2
[summary] SCALE_UP | current: prefill=1 decode=1 | recommended: prefill=1 decode=2 (delta: +0 / +1) | load_reason=scale_up throughput_reason=n/a | est_ttft=0.0ms est_itl=0.0ms
```

- `current` is the worker count the Planner observes; `recommended` is its target, or `-` when it holds.
- `load_reason` and `throughput_reason` say why each scaling method decided what it did. `n/a` means the method did not run on that tick: throughput-based scaling runs only with `optimization_target: sla`, on its own longer interval. The [reason table](#scaling-decision-reasons) lists every value.
- `Updating ... component` is the write to Kubernetes. A `SCALE_UP` or `SCALE_DOWN` summary without it means the Planner is in advisory mode or the connector refused the write; see [The Planner Recommends but Nothing Changes](troubleshoot-the-planner.mdx#the-planner-recommends-but-nothing-changes).

Load-based scaling moves one replica per decision. After a write, the next ticks usually report `scaling_in_progress` or `worker_count_mismatch` until the new worker is ready and publishing FPM.

</Step>
<Step title="Confirm the change reached the deployment">

```bash
kubectl get dgdsa -n "$NAMESPACE"
kubectl get dgd <dgd> -n "$NAMESPACE" -o jsonpath='{.status.components.decode.readyReplicas}/{.status.components.decode.replicas}{"\n"}'
```

```text
NAME                   DGD            COMPONENT   REPLICAS   AGE
planner-demo-decode    planner-demo   decode      2          2m
planner-demo-prefill   planner-demo   prefill     1          2m
```

The adapter's `REPLICAS` changes first, then the DGD component, then the ready count once the new worker passes its readiness probe. To follow the change down to the pods, see [Scale Worker Replicas](../orchestration/scale-worker-replicas.mdx#scale-a-component-by-hand).

</Step>
</Steps>

To check a new configuration against real traffic before it moves GPUs, run it with `advisory: true` first. The summary lines and the `dynamo_planner_predicted_*` metrics show what the Planner would do, and the DGDSA replica counts stay where they are. See [Validate before you scale for real](../../../../kubernetes/auto-deployment/dynamo-planner.mdx#validate-before-you-scale-for-real).

## Monitor the Planner

The operator sets `PLANNER_PROMETHEUS_PORT=9085` on the Planner container and names that port `metrics`. When the platform chart creates its PodMonitors, the `dynamo-planner` PodMonitor scrapes it; see [Observability](../../../../kubernetes/operations/observability.mdx). To read the metrics directly:

```bash
kubectl port-forward -n "$NAMESPACE" pod/<planner-pod> 9085:9085
curl -s localhost:9085/metrics | grep -E "^dynamo_planner_(num_|predicted_num|load_scaling_decision|throughput_scaling_decision|signal_unavailable)" | grep -v " 0.0$"
```

```text
dynamo_planner_num_prefill_replicas 1.0
dynamo_planner_num_decode_replicas 2.0
dynamo_planner_predicted_num_prefill_replicas 1.0
dynamo_planner_predicted_num_decode_replicas 2.0
dynamo_planner_load_scaling_decision{dynamo_planner_load_scaling_decision="scaling_in_progress"} 1.0
```

| Metric | Use it to |
|---|---|
| `dynamo_planner_num_prefill_replicas`, `dynamo_planner_num_decode_replicas` | See the ready worker counts the Planner observes |
| `dynamo_planner_predicted_num_prefill_replicas`, `dynamo_planner_predicted_num_decode_replicas` | See its latest recommendation. In advisory mode, compare these with the current counts |
| `dynamo_planner_load_scaling_decision`, `dynamo_planner_throughput_scaling_decision` | See why the last decision of each method went the way it did. The state with value `1` is the [reason](#scaling-decision-reasons) |
| `dynamo_planner_signal_unavailable{component,signal}` | Alert on missing inputs. `1` means the input was missing on its latest observation |
| `dynamo_planner_degraded_signals_total{component,signal}` | Count episodes where an input stayed missing for three observations in a row |
| `dynamo_planner_constrain_capped_total{source,sub_component_type}` | See how often a constrain plugin capped a target |
| `dynamo_planner_gpu_hours` | Track cumulative GPU hours of the deployment |

Exported series cover more: observed and predicted traffic, estimated TTFT and ITL, per-engine queue depths and the plugin pipeline. For the full list, the Grafana dashboard and the HTML diagnostics reports, see [Monitoring](overview.md#monitoring) and the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx).

The Planner also serves a live diagnostics dashboard on port `8080` by default (`live_dashboard_port`); see [HTML diagnostics reports](overview.md#html-diagnostics-reports).

### Alert on Missing Inputs

`dynamo_planner_signal_unavailable` is the signal to alert on. Its `signal` label names the input:

| `signal` | Missing input |
|---|---|
| `fpm` | No forward pass metrics from a component that has ready workers |
| `stale_fpm`, `invalid_fpm`, `worker_join_failure` | FPM arrived but is too old, malformed, or from a worker the Planner could not match to discovery |
| `load_inputs`, `throughput_inputs` | Worker metadata the scaling method needs, such as `context_length` or KV capacity |
| `traffic` (component `fleet`) | Prometheus traffic metrics for throughput-based scaling |
| `accept_length` | Speculative decoding accept length, when speculative decoding is configured |

After three missing observations in a row the Planner logs `Planner degraded signal: component=<component> signal=<signal>`, and `Planner signal recovered` when the input returns. For the rules, see [Unavailable Scaling Inputs](planner-guide.md#unavailable-scaling-inputs).

## Scaling Decision Reasons

The `load_reason` and `throughput_reason` fields of the summary line and the two decision metrics share these values.

| Reason | Method | Meaning |
|---|---|---|
| `scale_up`, `scale_down`, `scale` | Load, load, throughput | The method proposed a change |
| `no_change` | Both | Load is between the thresholds, or the throughput target equals the current count |
| `set_lower_bound` | Throughput | Throughput-based scaling set the floor that load-based scaling works above |
| `scale_down_capped_by_throughput` | Load | Load-based scaling wanted fewer replicas than the throughput floor allows |
| `scale_down_refused_consolidation` | Load | With `optimization_target: sla`, the Planner predicted that the remaining workers would miss the SLA after a scale-down, and kept the replica |
| `scaling_in_progress` | Load | A replica change or rollout has not settled. The Planner observes and waits |
| `worker_count_mismatch` | Load | FPM does not cover every ready worker yet, for example right after a scale-up |
| `no_fpm_data` | Load | No forward pass metrics arrived |
| `missing_engine_metadata` | Both | A worker did not publish metadata the method needs |
| `insufficient_data`, `model_not_ready` | Load, throughput | The SLA performance model is still warming up |
| `no_traffic_data`, `predict_failed` | Throughput | Prometheus traffic is missing, or the load predictor failed |
| `gpu_budget_guard_hold` | Both | The target would leave the GPU budget band (`min_gpu_budget`, `max_gpu_budget`), so the Planner kept the current count |
| `gpu_budget_reconcile` | Both | The current allocation is outside the budget band, for example after you changed a floor or budget, so the Planner moved it back into the band |
| `reconcile_clamped_to_floor`, `reconcile_clamped_to_ceiling` | Load | The merged target was raised to a floor or lowered to a ceiling |
| `override_by_user_plugin`, `rejected_by_plugin`, `held_over` | Both | An external plugin replaced, rejected or held the proposal |
| `circuit_open` | Throughput | A plugin's circuit breaker is open |
| `disabled`, `unset` | Both | The method is off, or has not run yet |

## Related Topics

- [Troubleshoot the Planner](troubleshoot-the-planner.mdx)
- [Tune the Planner](../../../../kubernetes/auto-deployment/dynamo-planner.mdx)
- [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx)
- [Scale Worker Replicas](../orchestration/scale-worker-replicas.mdx)
