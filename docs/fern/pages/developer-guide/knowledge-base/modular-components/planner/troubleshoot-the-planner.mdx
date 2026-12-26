---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot the Planner
subtitle: Start from the symptom - a Planner that never scales, scales too late or too often, recommends without acting, or does not start
---

Find the symptom in the table, then open its entry. Most entries start from the Planner's decision log, which states on every tick what it decided and why:

```bash
kubectl get pods -n "$NAMESPACE" -l nvidia.com/dynamo-component-type=planner
kubectl logs -n "$NAMESPACE" <planner-pod> -c main | grep -E "\[summary\]|Updating|WARN|ERROR" | tail -30
```

```text
[summary] HOLD | current: prefill=1 decode=1 | recommended: prefill=- decode=- (delta: +0 / +0) | load_reason=missing_engine_metadata throughput_reason=n/a | est_ttft=0.0ms est_itl=0.0ms
```

`load_reason` and `throughput_reason` name the check that stopped or shaped the decision. [Verify and Monitor the Planner](verify-and-monitor-the-planner.mdx#scaling-decision-reasons) lists every reason; the same values are on the `dynamo_planner_load_scaling_decision` and `dynamo_planner_throughput_scaling_decision` metrics.

| Symptom | Entry |
| --- | --- |
| The Planner pod does not start, or restarts | [The Planner does not start](#the-planner-does-not-start) |
| `load_reason=no_fpm_data`, or `signal_unavailable{signal="fpm"}` is `1` | [No forward pass metrics](#no-forward-pass-metrics) |
| `load_reason=missing_engine_metadata`, or `signal_unavailable{signal="load_inputs"}` is `1` | [Missing engine metadata](#missing-engine-metadata) |
| `throughput_reason=no_traffic_data`, or `Error getting avg request count; demand is UNKNOWN` | [No traffic data from Prometheus](#no-traffic-data-from-prometheus) |
| `throughput_reason=model_not_ready` or `load_reason=insufficient_data` | [The performance model is not ready](#the-performance-model-is-not-ready) |
| `load_reason=scaling_in_progress` for many ticks | [The Planner waits for the deployment to settle](#the-planner-waits-for-the-deployment-to-settle) |
| `load_reason=gpu_budget_guard_hold` | [The GPU budget holds the count](#the-gpu-budget-holds-the-count) |
| `SCALE_UP` or `SCALE_DOWN` in the summary, but replica counts do not change | [The Planner recommends but nothing changes](#the-planner-recommends-but-nothing-changes) |
| The Planner scales too late, too early or back and forth | [Scaling happens at the wrong load](#scaling-happens-at-the-wrong-load) |
| Requests fail when the Planner scales down | [Requests fail during scale-down](#requests-fail-during-scale-down) |
| An external plugin never runs | [An external plugin is rejected](#an-external-plugin-is-rejected) |
| The Planner stops logging and stops scaling | [The Planner hangs](#the-planner-hangs) |
| Profiling fails before the Planner starts | [Profiler troubleshooting](../profiler/profiler-guide.md#troubleshooting) |

![Each Planner tick runs a chain of checks. Inputs present? If not, the Planner holds with no_fpm_data, no_traffic_data or missing_engine_metadata, and signal_unavailable is 1. Deployment settled? If not, it holds with scaling_in_progress or worker_count_mismatch. The scaling method then proposes a target. Fits floors, budget and plugin caps? If not, the target is clamped, with gpu_budget_guard_hold, reconcile_clamped_to_floor or a rise in constrain_capped_total. Advisory mode? If yes, the recommendation is logged and exported but not applied. DGD Ready? If not, the connector logs that the deployment is not ready and it is ignoring this scaling. Otherwise the Planner writes the replica count to the scaling adapter, or to the DGD, and the Dynamo Operator reconciles the pods.](../../../../../assets/img/planner-scaling-checks.svg)

## The Planner Does Not Start

<AccordionGroup>
<Accordion title="ModuleNotFoundError for a Planner dependency">

Since Dynamo 1.1.0 the backend runtime images, such as `vllm-runtime`, no longer ship the Planner's dependencies, such as `kubernetes_asyncio`, `pmdarima` and `prophet`. Run the Planner component on the dedicated image, `nvcr.io/nvidia/ai-dynamo/dynamo-planner:<version>`, as in `examples/backends/vllm/deploy/disagg_planner.yaml`.

</Accordion>
<Accordion title="The Planner exits with a configuration error">

The Planner validates its configuration at startup and exits on an unknown field or an invalid combination, for example replica floors whose GPUs exceed `max_gpu_budget`, or `retune` with the default `executor: local` on a live Planner. Read the first error in `kubectl logs --previous`, then check the field in the [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx#validation-rules).

</Accordion>
</AccordionGroup>

## No Forward Pass Metrics

Load-based scaling, which every target except an `sla` target with only throughput-based scaling uses, reads forward pass metrics (FPM) from each worker over the event plane. With none, the Planner logs `No FPM data for either prefill or decode, skipping` and holds.

<AccordionGroup>
<Accordion title="Check that the Planner subscribed and the workers publish">

```bash
kubectl logs -n "$NAMESPACE" <planner-pod> -c main | grep -E "FPM tracker started|FPM (prefill|decode|agg) engine"
```

`FPM tracker started for <namespace>.<component>.generate` appears once per worker role. While workers run, the Planner logs one `FPM <role> engine <id>:dp<rank>: wall_time=...` line per engine and tick. Tracker lines with no engine lines mean the workers do not publish.

</Accordion>
<Accordion title="The worker does not publish FPM">

On Kubernetes the operator sets `DYN_FORWARDPASS_METRIC_PORT` on every worker. Outside Kubernetes, set it yourself. Per engine:

- **vLLM**: Dynamo injects its `InstrumentedScheduler`. If you pass your own `--scheduler-cls`, the worker logs `... but scheduler_cls is already '<class>'. InstrumentedScheduler will NOT be injected` and publishes nothing; subclass `InstrumentedScheduler` instead.
- **SGLang**: needs SGLang 0.5.13 or later; see the [SGLang FPM section](../backends/observability.mdx#forward-pass-metrics-fpm).
- **TensorRT-LLM**: see the FPM requirements in [Current Limitations](overview.md#current-limitations).

[Sidecar engines](../../concepts/system-architecture/sidecar-backends.mdx) do not support the Planner yet.

</Accordion>
<Accordion title="signal is stale_fpm, invalid_fpm or worker_join_failure">

FPM arrives but cannot be used: samples are older than three load-adjustment intervals, a payload is malformed or uses an unsupported schema version, or the sending worker is missing from discovery. The Planner logs the worker IDs it excluded. See [Unavailable Scaling Inputs](planner-guide.md#unavailable-scaling-inputs).

</Accordion>
</AccordionGroup>

## Missing Engine Metadata

The scaling methods compare load with capacity that each worker publishes in its model card: `context_length` for prefill, `max_kv_tokens` for decode, batching limits for SLA estimates. When a value is missing, the Planner skips that check and reports `missing_engine_metadata`:

```text
WARN load_scaling._prefill_easy_decision: context_length not available, skipping easy prefill scaling
WARN signal_health._record: Planner degraded signal: component=prefill signal=load_inputs unavailable for 3 consecutive observations
```

Check what each worker published in the `Built <role> WorkerInfo from MDC` lines at startup. A `context_length=0` means the worker did not report a maximum sequence length; set it explicitly on the worker (for example `--max-model-len` for vLLM and the mocker) and restart the worker. For TensorRT-LLM, decode scaling also needs `total_kv_blocks` and `kv_cache_block_size`; see [Current Limitations](overview.md#current-limitations). The other role keeps scaling while one role reports missing metadata.

## No Traffic Data from Prometheus

Only throughput-based scaling, which runs with `optimization_target: sla`, reads Prometheus. When the query fails, the Planner logs the error and treats demand as unknown, not zero:

```text
ERROR traffic_metrics.get_avg_request_count: Error getting avg request count; demand is UNKNOWN
INFO prometheus_traffic_provider.collect_traffic: Metrics contain None or NaN values, skipping
WARN signal_health._record: Planner degraded signal: component=fleet signal=traffic unavailable for 3 consecutive observations
```

<AccordionGroup>
<Accordion title="The Planner cannot reach Prometheus">

The Planner queries `PROMETHEUS_ENDPOINT`, which defaults to `http://prometheus-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090`. A `NameResolutionError` or `Connection refused` in the error means that address is wrong for your cluster. Set it for every component the operator manages with the platform chart value `dynamo-operator.dynamo.metrics.prometheusEndpoint`, or set the `PROMETHEUS_ENDPOINT` environment variable on the Planner container.

</Accordion>
<Accordion title="Prometheus has no frontend series">

The Planner reads `dynamo_frontend_*` series by default. If Prometheus does not scrape the frontend, the queries return nothing. Check that the `dynamo-frontend` PodMonitor exists and that its target is up; see [Observability](../../../../kubernetes/operations/observability.mdx). In a Global Planner deployment, set `throughput_metrics_source: router` so each pool Planner reads its own router's series; see [Prometheus Metrics](overview.md#prometheus-metrics).

</Accordion>
</AccordionGroup>

## The Performance Model Is Not Ready

With `optimization_target: sla`, the Planner needs a performance model before it can turn TTFT and ITL targets into replica counts. With `pre_deployment_sweeping_mode: none`, no profiling data and no `get_perf_metrics` endpoint on the workers, it starts cold:

```text
WARN adapters._log_missing_pre_deployment_data: No pre-deployment data for decode; perf model will rely on native AIC or live FPM tuning when available
```

Until native AISim estimates are available or enough live FPM has accumulated (`load_min_observations`, default 5), throughput-based decisions report `model_not_ready` and load-based decisions `insufficient_data`. Send traffic to warm it, or start with bootstrap data: set `pre_deployment_sweeping_mode: rapid` in the DGDR, or point `profile_results_dir` at profiler output. See [Warm up the performance model](../../../../kubernetes/auto-deployment/dynamo-planner.mdx#warm-up-the-performance-model).

## The Planner Waits for the Deployment to Settle

The Planner does not stack a new change on one that has not finished. It holds with `scaling_in_progress` while a replica change, a rollout or a startup is in progress.

<AccordionGroup>
<Accordion title="A rollout is in progress">

```text
INFO kubernetes._worker_counts_from_snapshot: <dgd>: treating runtime counts as unstable: rollingUpdate.phase=InProgress
```

A spec change on the DGD started a rollout. The Planner resumes when it finishes. If the rollout does not finish, for example because a new pod stays `Pending`, fix the rollout first; see [A rollout does not finish](../orchestration/troubleshoot-orchestration.mdx#a-rollout-does-not-finish).

</Accordion>
<Accordion title="A new worker does not become ready">

After a scale-up, the Planner waits for the new worker to become ready and publish FPM. A worker that stays `Pending` (no free GPUs, a quota, a node selector) or crash-loops keeps the Planner waiting. Check the pods of the component:

```bash
kubectl get pods -n "$NAMESPACE"
kubectl describe pod -n "$NAMESPACE" <pending-pod>
```

Lower `max_gpu_budget` to what the cluster can schedule, so the Planner does not ask for workers that cannot start.

</Accordion>
<Accordion title="The adjustment interval is shorter than worker startup">

A worker that takes minutes to load its model spans many 5-second load-scaling ticks. The Planner holds through them; this is expected. See [Performance Considerations](planner-design.md#performance-considerations).

</Accordion>
<Accordion title="The connector logs that the deployment is not ready">

```text
Deployment <dgd> is not ready, ignoring this scaling: <reason>
```

The decision was made, but the DGD's `Ready` condition is `False` for a reason other than the frontend, so the connector did not write it. Read the DGD's conditions and fix the component that is not ready:

```bash
kubectl get dgd <dgd> -n "$NAMESPACE" -o jsonpath='{.status.state}{"\n"}{range .status.conditions[*]}{.type}={.status} {.reason}: {.message}{"\n"}{end}'
```

A DGD that is unready only because of its frontend does not block worker scaling.

</Accordion>
</AccordionGroup>

## The GPU Budget Holds the Count

```text
WARN state_machine._apply_disagg_scaling_budget: GPU budget load policy gpu_budget_guard_hold: current=(1P + 3D = 4), proposed=(1P + 4D = 5), final=(1P + 3D = 4), band=[min=-1, max=4]
```

The proposed allocation needs more GPUs than `max_gpu_budget` (default `8`), counted as replicas times GPUs per worker across all roles. Raise `max_gpu_budget` in the Planner configuration, or change it on the running Planner, without a restart, through the [runtime endpoint API](planner-guide.md#runtime-minimum-endpoint-api):

```bash
kubectl port-forward -n "$NAMESPACE" pod/<planner-pod> 9086:9086
curl --request PATCH http://127.0.0.1:9086/v1/min-endpoints \
  --header 'Content-Type: application/json' \
  --data '{"max_gpu_budget": 8}'
```

A runtime change is lost when the Planner restarts. Put the value in the configuration as well.

## The Planner Recommends but Nothing Changes

The summary says `SCALE_UP` or `SCALE_DOWN`, or `dynamo_planner_predicted_num_*_replicas` differs from the current count, but the DGDSA replica count stays the same.

<AccordionGroup>
<Accordion title="Advisory mode is on">

The Planner logged `[ADVISORY] Planner started in advisory mode; scaling decisions will be logged but NOT executed` at startup. This is the intended behavior of `advisory: true`. Remove it, or set it to `false`, to let the Planner scale.

</Accordion>
<Accordion title="A plugin capped the target">

The summary shows `load_reason=scale_up` with `HOLD` when a constrain-stage plugin limited the target. `dynamo_planner_constrain_capped_total{source="<plugin-id>"}` increases on each capped tick. Check the plugin's ceilings; see [Write a Planner Plugin](write-a-planner-plugin.mdx).

</Accordion>
<Accordion title="The connector stopped submitting">

If a scaling submission lost its acknowledgement and a later submission failed, the Planner stops automatic submission so it cannot duplicate an action. Check the DGD's desired and ready replica counts, then restart the Planner pod. See the warning in [Runtime Minimum Endpoint API](planner-guide.md#runtime-minimum-endpoint-api).

</Accordion>
<Accordion title="Something else sets the replica count">

Only one owner may set a component's replicas. An HPA or KEDA `ScaledObject` on the same DGDSA, or manual `kubectl scale` commands, and the Planner overwrite each other's writes. Remove the other owner. See [Scale Worker Replicas](../orchestration/scale-worker-replicas.mdx#drive-the-adapter-with-an-autoscaler).

</Accordion>
</AccordionGroup>

## Scaling Happens at the Wrong Load

The `throughput` and `latency` targets compare each engine's load with fixed thresholds. Scale-up needs one engine over the scale-up threshold; scale-down needs every engine of the role under the scale-down threshold, and removes one replica at a time.

| Role | Load measure | `throughput` up / down | `latency` up / down |
|---|---|---|---|
| Prefill | Queued prefill tokens ÷ `context_length` | 1.0 / 0.1 | 0.1 / 0 |
| Decode and aggregated | (Scheduled + queued KV tokens) ÷ `max_kv_tokens` | 1.0 / 0.6 | 0.4 / 0.1 |

The log line for each decision names the threshold that fired, for example `Easy decode: engine(s) above scale-up threshold (1.0), scaling up to 3` or `Easy decode: all engines below scale-down threshold (0.6), -> 2`.

- **Scales up too late.** Switch to `latency`, or to `load` and set the thresholds yourself. `load` needs both thresholds for each role your mode scales: `prefill_scale_up_queue_tokens` and `prefill_scale_down_queue_tokens` for prefill, and `decode_scale_up_kv_rate` and `decode_scale_down_kv_rate` (a percentage from 0 to 100) for decode and aggregated workers. Each scale-up value must be greater than its scale-down value, or the Planner refuses the config.
- **Scales down while traffic is still steady.** After a scale-up, load spreads over more workers, and each one can fall under the scale-down threshold. Raise the endpoint floors, or use `load` with a lower `decode_scale_down_kv_rate`. With `sla`, lower `load_scaling_down_sensitivity`.
- **Does not scale prefill at all.** Check for [missing engine metadata](#missing-engine-metadata): without `context_length` the prefill check is skipped.

## Requests Fail During Scale-Down

The Planner removes a worker without draining its in-flight requests, and in disaggregated serving a decode worker waiting for a KV transfer from a removed prefill worker can fail too. Set replica floors (`min_endpoint`, `prefill_min_endpoint`, `decode_min_endpoint`) above the steady-state need, and with `sla` lower `load_scaling_down_sensitivity`. See [Current Limitations](overview.md#current-limitations) and [Set the guardrails](../../../../kubernetes/auto-deployment/dynamo-planner.mdx#set-the-guardrails).

## An External Plugin Is Rejected

```text
WARN server.register: register rejected plugin_id=<id> reason=transport_build_failed detail=make_transport_for_endpoint(plugin_id='<id>', endpoint='grpc://127.0.0.1:9099'): plaintext grpc:// requires allow_insecure_grpc=True; ...
WARN engine_adapter._wire_external_plugins_from_config: external plugin bootstrap: accepted=0 failed=1 ...
```

A `grpc://` plugin endpoint is plaintext, and the Planner refuses plaintext channels unless `plugin_registration.transport.allow_insecure_grpc` is `true`. A rejected plugin does not stop the Planner; it runs without it. See [Write a Planner Plugin](write-a-planner-plugin.mdx#register-the-plugin).

## The Planner Hangs

The Planner's Kubernetes API calls have no request timeout. If the API server accepts a connection and never answers, the Planner's loop, including the runtime endpoint API, blocks with no error. If the decision log stops while the pod stays `Running`, restart the Planner pod. Tracked in [#15759](https://github.com/ai-dynamo/dynamo/issues/15759).

## Related Topics

- [Verify and Monitor the Planner](verify-and-monitor-the-planner.mdx)
- [Planner Guide](planner-guide.md)
- [Troubleshoot Orchestration](../orchestration/troubleshoot-orchestration.mdx#scaling-does-not-take-effect)
- [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx)
