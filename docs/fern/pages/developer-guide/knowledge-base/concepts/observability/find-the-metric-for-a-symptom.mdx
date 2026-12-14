---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Find the Metric for a Symptom
subtitle: Start from what you see, such as failing requests or a slow first token, and find the metric and query that locate the cause
---

Start from the symptom a client or a dashboard shows you. Each section below names the metric to check first, a PromQL query to run, what the result means, and where to look next. The queries use only Dynamo's own metrics, so they work with every engine and in sidecar mode. For the full definition of a metric, look it up in the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx); for its labels, see [Metric Labels](../../../../reference/observability/metric-labels.mdx).

The queries assume Prometheus scrapes the frontend and the workers: [on Kubernetes](../../../../kubernetes/operations/observability.mdx#view-metrics-and-dashboards) the operator sets this up, and [locally](../../../../cli/operations/observability.mdx#view-metrics-and-dashboards) the supplied Prometheus configuration does. Run them in the Prometheus or Grafana query editor.

| Symptom | Check first |
|---|---|
| [Requests fail with 404 or 503](#requests-fail-with-404-or-503) | `dynamo_frontend_model_ready`, `dynamo_frontend_router_workers` |
| [Requests fail with another error](#requests-fail-with-another-error) | `dynamo_frontend_failures_total`, `dynamo_component_errors_total` |
| [Requests are rejected with 529](#requests-are-rejected-with-529) | `dynamo_frontend_requests_total{error_type="overload"}` |
| [The first token is slow](#the-first-token-is-slow) | `dynamo_frontend_stage_duration_seconds` |
| [Tokens after the first are slow](#tokens-after-the-first-are-slow) | `dynamo_frontend_inter_token_latency_seconds`, per-worker load |
| [Some workers are busier than others](#some-workers-are-busier-than-others) | `dynamo_frontend_worker_active_requests` |
| [Prefix cache reuse is low](#prefix-cache-reuse-is-low) | The KV cache reuse counters |
| [Requests restart or stop mid-stream](#requests-restart-or-stop-mid-stream) | `dynamo_frontend_model_migration_total`, cancellations |
| [The frontend itself is slow](#the-frontend-itself-is-slow) | `dynamo_frontend_event_loop_delay_seconds` |
| [A metric or panel is empty](#a-metric-or-panel-is-empty) | `up`, `dynamo_metrics_merge_conflicts_total` |

## Requests Fail with 404 or 503

A 503 means the frontend knows the model but has no worker it can route to. A 404 means the frontend has no model by that name, which also happens after the last worker of a model exits and the frontend removes the model.

Check whether each frontend can serve the model:

```promql
dynamo_frontend_model_ready
```

| Result | Meaning |
|---|---|
| `1` | At least one complete serving topology is available. |
| `0` | The model is registered, but no complete topology is routable, for example a disaggregated model with decode workers but no prefill worker. |
| No series for the model | The frontend has not registered the model, or has removed it. When every worker of an aggregated model exits, the series disappears without passing through `0`. |

Then see what the frontend knows about the workers:

```promql
# Discovered, available, pending, and excluded workers per model and role
dynamo_frontend_router_workers

# Workers the frontend discovered but does not route to, with the reason
dynamo_frontend_router_worker_state{state!="available"} == 1
```

A `reason` of `initializing` means the worker is still starting; `checksum_mismatch` means it serves the model with a different configuration from the workers the frontend admitted first. The [Router Worker Inventory](../../../../reference/observability/metrics-catalog.mdx#router-worker-inventory) table lists every reason.

Most of these rejections are missing from the per-model request counter, so per-model error rates do not show the outage:

- A 503 is counted in `dynamo_frontend_failures_total` as `class="Unavailable"`, `reason="backend.unavailable"`. Only some of them also appear in `dynamo_frontend_requests_total`, with `error_type="unavailable"`.
- A 404 for a model the frontend no longer has is counted in neither metric.

```promql
sum by (class, reason) (rate(dynamo_frontend_failures_total{class="Unavailable"}[5m]))
```

A dashboard that computes the success rate from `dynamo_frontend_requests_total` shows a traffic drop during such an outage, not errors. Alert on the readiness series and on `dynamo_frontend_failures_total` instead; see [Set Up Alerts](set-up-alerts.mdx).

Next: check the worker pods or processes, and their logs; see [Follow a Request Through the Logs](follow-a-request-through-the-logs.mdx). On Kubernetes, [Troubleshoot Orchestration](../../modular-components/orchestration/troubleshoot-orchestration.mdx) covers pods that do not start.

## Requests Fail with Another Error

Read the failures by class and reason. Cancellations by the client are not counted here:

```promql
sum by (class, reason) (rate(dynamo_frontend_failures_total[5m]))
```

| `class` | Usually means |
|---|---|
| `InvalidRequest`, `NotFound`, `PayloadTooLarge`, `UnsupportedMedia` | The client sent something the model or endpoint does not accept |
| `Unavailable` | No worker could take the request, or a worker disconnected |
| `CapacityExhausted` | Dynamo shed load; see [Requests Are Rejected with 529](#requests-are-rejected-with-529) |
| `DeadlineExceeded` | A worker accepted the request but stopped responding in time |
| `Internal`, `BackendProtocol` | A failure inside Dynamo or the engine |

For a worker-side failure, find the stage that failed on each worker:

```promql
sum by (instance, error_type) (rate(dynamo_component_errors_total[5m]))
```

`error_type="generate"` is the engine's own `generate()` failing. `publish_response` also rises when clients disconnect, so read it next to the cancellation counters. [Component error types](../../../../reference/observability/metric-labels.mdx#component-error-types) defines each value. The engine's log on that worker has the error message.

## Requests Are Rejected with 529

HTTP 529 is Dynamo shedding load. Find which layer rejected the request:

```promql
# All overload rejections, per model
sum by (model) (rate(dynamo_frontend_requests_total{error_type="overload"}[5m]))

# The frontend found every worker busy (busy thresholds)
sum by (model) (rate(dynamo_frontend_model_rejection_total[5m]))

# The KV router's queue rejected the request
sum by (reason) (rate(dynamo_frontend_router_admission_rejected_total[5m]))

# The worker's own admission gate or its TCP work queue rejected it
sum by (instance) (rate(dynamo_backend_admission_rejection_total[5m]))
sum by (instance) (rate(dynamo_work_handler_enqueue_rejected_total[5m]))
```

Frontend rejections follow the busy thresholds you set, such as `--active-decode-blocks-threshold`, or a worker reporting itself overloaded. They are load shedding working as configured: the deployment needs more workers, or the thresholds are too low. See [Request Rejection](../../../../kubernetes/fault-tolerance/request-rejection.md) and [Admission Control Architecture](../fault-tolerance/admission-control-architecture.md).

## The First Token Is Slow

Time to first token (TTFT) is the sum of the time the request spends in each part of its path. The frontend splits it into stages, so check them before looking at the workers.

![A request crosses the frontend's three stages, preprocess, route and dispatch, then the worker's work queue and the engine, which queues and prefills it. dynamo_frontend_time_to_first_token_seconds covers the whole path. dynamo_frontend_stage_duration_seconds splits it into preprocess, route, and transport_roundtrip, which runs from dispatch to the worker's first response. dynamo_work_handler_network_transit_seconds covers the send and the worker's work queue. The queue gauges are dynamo_frontend_router_queue_pending_requests in the route stage, dynamo_work_handler_queue_depth on the worker, and the engine's own waiting-request metric.](../../../../../assets/img/observability-ttft-breakdown.svg)

```promql
# p95 TTFT per model
histogram_quantile(0.95, sum by (model, le) (rate(dynamo_frontend_time_to_first_token_seconds_bucket[5m])))

# p95 time per frontend stage
histogram_quantile(0.95, sum by (stage, le) (rate(dynamo_frontend_stage_duration_seconds_bucket[5m])))
```

The stage that dominates decides where to look:

- **`preprocess`**: chat template and tokenization on the frontend. Check `dynamo_frontend_tokenize_seconds` and `dynamo_frontend_template_seconds`. Long prompts and slow tokenizers show up here. With `--dyn-chat-processor vllm` or `sglang`, chat requests skip Dynamo's preprocessor and record no `preprocess` stage.
- **`route`**: worker selection, including time parked in the KV router's queue. Check `dynamo_frontend_router_queue_pending_requests`: a rising queue means every worker is above the router's queue threshold, so add workers. If the queue is empty, check the routing decision itself with `dynamo_router_overhead_total_ms`.
- **`transport_roundtrip`**: from dispatch to the worker's first response, so it includes the worker's queues and the prefill. Continue on the worker.

On the worker, separate waiting from computing:

```promql
# Time from the frontend's send until a worker handler picks the request up
histogram_quantile(0.95, sum by (le) (rate(dynamo_work_handler_network_transit_seconds_bucket[5m])))

# Requests waiting in each worker's TCP work queue
dynamo_work_handler_queue_depth

# Prefill tokens the router has booked on each worker
dynamo_frontend_worker_active_prefill_tokens
```

A high network transit time with a non-empty work queue means the worker's handler pool is full. If it is low, the time is spent inside the engine: in its own scheduler queue, or in prefill. Compare the engine's waiting-request gauge, such as `vllm:num_requests_waiting` or `sglang:num_queue_reqs` (see [Metrics Comparison](../../../../reference/observability/metrics-comparison.md)), with the prefill tokens booked per worker. A long queue with few booked tokens per worker points to too few workers; a short queue with many booked tokens points to long prompts, which disaggregated serving or a larger prefill pool addresses.

In disaggregated serving, TTFT also includes moving the KV cache to the decode worker. The [disaggregated serving dashboard](https://github.com/ai-dynamo/dynamo/blob/main/deploy/observability/grafana-disagg-dashboard-configmap.yaml) puts prefill time and TTFT side by side; [Monitor NIXL Transfers](../../modular-components/nixl/monitor-nixl-transfers.mdx) has the transfer metrics.

## Tokens After the First Are Slow

Inter-token latency (ITL) depends on how many requests each worker decodes at once and how full its KV cache is.

```promql
# p95 ITL per model
histogram_quantile(0.95, sum by (model, le) (rate(dynamo_frontend_inter_token_latency_seconds_bucket[5m])))

# Requests each worker is decoding, as the router sees it
sum by (worker_id) (dynamo_frontend_worker_active_requests{request_phase="decode"})

# KV cache usage per worker, 0 to 1
dynamo_component_gpu_cache_usage_percent
```

ITL rises with the decode batch size. A KV cache near full makes the engine preempt running requests, which also slows tokens; vLLM counts this in `vllm:num_preemptions_total`. When the KV router is in use, `dynamo_frontend_worker_active_decode_blocks` shows the decode KV blocks the router has booked per worker. TensorRT-LLM workers update `dynamo_component_gpu_cache_usage_percent` only with `--publish-metrics` or forward-pass metrics.

## Some Workers Are Busier Than Others

```promql
sum by (worker_id, worker_type) (dynamo_frontend_worker_active_requests)
```

With the KV router, some imbalance is expected: the router sends a request to the worker that already holds its prefix, which trades balance for less prefill. If the imbalance hurts latency in disaggregated serving, see how often the router sent a prefill request to a worker without the best overlap, and how many blocks of overlap it gave up on average:

```promql
sum(rate(dynamo_component_router_overlap_blocks_lost_count[10m]))
sum(rate(dynamo_component_router_overlap_blocks_lost_sum[10m])) / sum(rate(dynamo_component_router_overlap_blocks_lost_count[10m]))
```

These series are recorded only by a router that routes to prefill workers, so they stay at zero in aggregated serving; there, compare the per-worker load above with `dynamo_component_router_kv_hit_rate`.

[Tune the router](../../modular-components/router/configuration-and-tuning.md) to change that tradeoff. With a non-KV router mode, the `dynamo_frontend_worker_active_*` gauges have no series; use the worker's own `dynamo_component_inflight_requests` instead.

## Prefix Cache Reuse Is Low

The KV router records how many prompt tokens could have been reused, how many it expected to reuse on the worker it chose, and how many the worker reported reusing:

```promql
# Share of the best available match the router actually used
sum(rate(dynamo_component_router_kv_selected_cached_prefix_tokens_total[10m]))
/
sum(rate(dynamo_component_router_kv_best_eligible_cached_prefix_tokens_total[10m]))

# Share of the router's expectation the worker reported reusing
sum(rate(dynamo_component_router_kv_worker_reused_tokens_total[10m]))
/
sum(rate(dynamo_component_router_kv_selected_cached_prefix_tokens_total[10m]))
```

A low first ratio means the router chose workers without the best prefix, usually because of load. A low second ratio means the router's view of the workers' caches is out of date: check that the router receives KV events from the workers (`dynamo_component_kv_cache_events_applied` increases) and see [KV-Cache Reuse Telemetry](../../../../reference/observability/metrics-catalog.mdx#kv-cache-reuse-telemetry) for the cases where the numbers differ by design. If both are high but reuse is still low, the traffic has little shared prefix.

## Requests Restart or Stop Mid-Stream

```promql
# Requests moved to another worker after a worker failed
sum by (model, migration_type) (increase(dynamo_frontend_model_migration_total[10m]))

# Requests the client or the frontend cancelled
sum by (model) (rate(dynamo_frontend_model_cancellation_total[5m]))
```

Migrations mean workers are failing or being removed while they serve requests; check the worker logs and restarts. Without `--migration-limit` set, the frontend does not migrate, and those requests fail instead. See [Request Migration](../../../../kubernetes/fault-tolerance/request-migration.md).

## The Frontend Itself Is Slow

If every stage looks fast but clients still wait, check the frontend's async runtime:

```promql
histogram_quantile(0.99, sum by (instance, le) (rate(dynamo_frontend_event_loop_delay_seconds_bucket[5m])))
```

The histogram measures how late a 10 ms timer fires on the frontend's async runtime; higher values mean the runtime is overloaded. Give the frontend more CPU or run more frontend replicas, and check `dynamo_tokio_global_queue_depth` for tasks waiting to run.

## A Metric or Panel Is Empty

1. Check that Prometheus reaches the process: `up{job=~".*dynamo.*"}`. A worker without `DYN_SYSTEM_PORT` exposes no metrics at all.
2. Send a request. Most labeled metrics get their first series from the first matching request, so an idle deployment shows empty families.
3. Check that no metric family was dropped: `dynamo_metrics_merge_conflicts_total` above zero means two registrations of one name conflicted and Dynamo left one out of `/metrics`.
4. Check that the metric applies to the configuration. The [availability matrix](../../../../reference/observability/metrics-catalog.mdx#availability-by-configuration) shows which router metrics exist in each router mode.

On Kubernetes, [Troubleshoot Collection](../../../../kubernetes/operations/observability.mdx#troubleshoot-collection) covers monitors and dashboards that Prometheus or Grafana does not pick up.

## Related Topics

- [Set Up Alerts](set-up-alerts.mdx): alerting rules built on these metrics
- [Follow a Request Through the Logs](follow-a-request-through-the-logs.mdx): the log side of the same investigation
- [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx): every metric, its labels, and when it is populated
