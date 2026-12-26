---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Observability Overview
subtitle: What each Dynamo process reports, the question each signal answers, and where to start
---

Observability tells you whether a Dynamo deployment is serving, how fast, and where a slow or failed request spent its time. Every Dynamo process reports on itself: the frontend reports what clients experience, the router reports its choices, and each worker reports its queue and its engine. Prometheus, an OpenTelemetry collector, and your log pipeline gather the signals, and the dashboards in the repository put them side by side.

Install the collection stack once: [on Kubernetes](../../../../kubernetes/installation/observability.md) or [on a local machine](../../../../cli/installation/observability.mdx). Then use the Operations pages to turn signals on per deployment: [Observability on Kubernetes](../../../../kubernetes/operations/observability.mdx) or [Observe a Local Deployment](../../../../cli/operations/observability.mdx). This section explains what the signals mean and how to use them.

## What Each Signal Answers

| Signal | Answers | Turned on by | Collected by |
|---|---|---|---|
| Metrics | Is the model serving? How fast? Where is the queue? | On by default on the frontend; `DYN_SYSTEM_PORT` on workers and standalone routers (the operator sets it) | Prometheus scrapes `/metrics` |
| Health endpoints | Is this process alive? Can it take traffic? | Always on the frontend; `DYN_SYSTEM_PORT` on workers | Kubernetes probes or your supervisor |
| Logs | What did this process do with this request? | Always on (standard error); `DYN_LOGGING_CONSOLE_FORMAT=jsonl` for structured fields | `kubectl logs`, or Loki through a collector |
| Distributed traces | Which components did one request cross, and how long did each take? | `OTEL_EXPORT_ENABLED=true` and an OTLP endpoint | An OpenTelemetry collector, then Tempo |
| Forward Pass Metrics (FPM) traces | What did the engine scheduler do on each forward pass? | `DYN_FPM_TRACE=1` or `--fpm-trace` | Rotating gzip JSONL files |
| Request traces | What did each request ask for and get, for replay? | `DYN_REQUEST_TRACE=1` | Files, NATS, standard error, or OTLP logs |

[Observability Architecture](../observability-architecture.md) explains how each signal travels: metrics are pulled, traces and logs are pushed, and the frontend starts the trace that every other component joins.

## What Each Process Exposes

| Process | Metrics | Health | Logs |
|---|---|---|---|
| Frontend | `/metrics` on the HTTP port (`8000`): client-facing latency, errors, model readiness, and the embedded router's metrics | `/live`, `/health` on the HTTP port | One `request received` and one `request completed` line per request, with time to first token and the chosen worker |
| Worker, engine in-process | `/metrics` on `DYN_SYSTEM_PORT` (`9090` under the operator): Dynamo's worker metrics plus the engine's own metrics, with Dynamo labels added | `/live`, `/health` on `DYN_SYSTEM_PORT` | Dynamo's lines and the engine's lines, in one stream |
| Worker, engine in a sidecar | Dynamo's worker metrics on the sidecar's `DYN_SYSTEM_PORT`. The engine's own metrics, where the engine serves them, stay on the engine's port | `/live`, `/health` on the sidecar's `DYN_SYSTEM_PORT` | Two streams: on Kubernetes the Dynamo sidecar is the `runtime` container and the engine runs in `main` |
| Standalone router | `/metrics` on `DYN_SYSTEM_PORT` | `/live`, `/health` on `DYN_SYSTEM_PORT` | |
| Planner | `/metrics` on its own port (`9085` under the operator) | | |
| Kubernetes operator | `/metrics`, scraped through the `ServiceMonitor` the Helm chart creates | | |
| NIXL | Its own exporter, one port per agent (`19090` under the operator) | | |

Under the operator, every component is scraped without extra configuration: the platform chart creates one `PodMonitor` per component type and the operator labels the pods. Those monitors scrape Dynamo's ports. They have no endpoint for a sidecar engine's own metrics port, so engine metrics from a sidecar worker need a scrape target of your own. [In-Process and Sidecar Engines](../system-architecture/sidecar-backends.mdx) lists what else differs in sidecar mode.

Dynamo's own metric names do not change with the engine. Dashboards and alerts built on `dynamo_frontend_*` and `dynamo_component_*` keep working when you switch between vLLM, SGLang, and TensorRT-LLM, or between an in-process engine and a sidecar. The [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx) lists every metric by the process that exposes it.

## Dashboards in the Repository

| Dashboard | Shows | Kubernetes ConfigMap | Local stack file |
|---|---|---|---|
| Dynamo | Per-model frontend latency and errors, KV router state, worker request rate | [`grafana-dynamo-dashboard-configmap.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/deploy/observability/grafana-dynamo-dashboard-configmap.yaml) | [`dynamo.json`](https://github.com/ai-dynamo/dynamo/blob/main/dev/observability/grafana_dashboards/dynamo.json) |
| Disaggregated serving | Time to first token beside prefill time, KV cache, GPU, and NIXL transfer bandwidth | [`grafana-disagg-dashboard-configmap.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/deploy/observability/grafana-disagg-dashboard-configmap.yaml) | [`disagg-dashboard.json`](https://github.com/ai-dynamo/dynamo/blob/main/dev/observability/grafana_dashboards/disagg-dashboard.json) |
| Planner | Worker counts and GPU hours, observed traffic, and the planner's predictions | [`grafana-planner-dashboard-configmap.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/deploy/observability/grafana-planner-dashboard-configmap.yaml) | |
| Operator | Reconcile rate and errors, webhook latency and denials, resources by state | [`grafana-operator-dashboard-configmap.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/deploy/observability/grafana-operator-dashboard-configmap.yaml) | [`dynamo-operator.json`](https://github.com/ai-dynamo/dynamo/blob/main/dev/observability/grafana_dashboards/dynamo-operator.json) |
| Logs | Log lines filtered by deployment and component type | [`logging-dashboard.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/deploy/observability/logging/grafana/logging-dashboard.yaml) | [`temp-loki.json`](https://github.com/ai-dynamo/dynamo/blob/main/dev/observability/grafana_dashboards/temp-loki.json) |
| GPU (DCGM) | GPU utilization and memory | | [`dcgm-metrics.json`](https://github.com/ai-dynamo/dynamo/blob/main/dev/observability/grafana_dashboards/dcgm-metrics.json) |
| SGLang | SGLang engine and HiCache metrics | | [`sglang.json`](https://github.com/ai-dynamo/dynamo/blob/main/dev/observability/grafana_dashboards/sglang.json) |

[Load the Dynamo dashboards](../../../../kubernetes/operations/observability.mdx#load-the-dynamo-dashboards) on Kubernetes; the local stack provisions its dashboards when it starts.

## In This Section

<CardGroup cols={2}>
  <Card title="Observability Architecture" href="../observability-architecture.md">
    How metrics, traces, logs, and health checks travel, and how one request's trace and log lines are tied together.
  </Card>
  <Card title="Find the Metric for a Symptom" href="find-the-metric-for-a-symptom.mdx">
    Start from what you see, such as slow first tokens or failing requests, and get the metric and query that locate the cause.
  </Card>
  <Card title="Follow a Request Through the Logs" href="follow-a-request-through-the-logs.mdx">
    Find one request in the frontend's and the worker's logs, with or without a log backend.
  </Card>
  <Card title="Set Up Alerts" href="set-up-alerts.mdx">
    Prometheus alerting rules for an unservable model, failing requests, overload, and slow tokens.
  </Card>
</CardGroup>

## Related Topics

- [Engine Observability](../../modular-components/backends/observability.mdx): the engine metrics and traces each engine adds
- [Monitor NIXL Transfers](../../modular-components/nixl/monitor-nixl-transfers.mdx): KV transfer metrics in disaggregated serving
- [Health Checks](../../../../reference/observability/health-checks.mdx): endpoint responses and active worker checks
- [Environment Variables](../../../../reference/observability/environment-variables.mdx): every observability setting
- [Profile with Nsight Operator](../../../../kubernetes/operations/nsight-operator-profiling.mdx) and [NVTX Profiling](../../../../reference/observability/nvtx-profiling.md): GPU-level timelines
