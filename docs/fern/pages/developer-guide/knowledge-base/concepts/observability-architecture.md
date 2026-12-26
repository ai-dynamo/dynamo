---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Observability Architecture
subtitle: Signal transport, request correlation, and active worker health checks
---

Dynamo uses different transport models for metrics and OpenTelemetry signals. It also separates
passive HTTP status endpoints from active worker checks. This design keeps local and Kubernetes
workflows consistent while allowing each signal to use its native collection model.

## Signal Paths

![Each Dynamo process (frontend, workers, standalone routers) exposes Prometheus metrics on /metrics, and Prometheus scrapes them (pull). Dynamo processes push traces and logs as OTLP to an OpenTelemetry Collector, which sends traces to Tempo and logs to Loki. Grafana queries Prometheus, Tempo and Loki.](../../../../assets/img/concepts-observability-signal-paths.svg)

Metrics use a pull model: each Dynamo process exposes Prometheus text format, and Prometheus scrapes
the endpoint. The frontend exposes metrics on its HTTP port. Workers and standalone routers expose
them through the system-status server when `DYN_SYSTEM_PORT` is enabled.

Traces and logs use a push model. Each participating process exports OTLP records to a collector.
`OTEL_EXPORT_ENABLED` turns on both signals, and `OTEL_TRACES_EXPORTER` and `OTEL_LOGS_EXPORTER` can
export or suppress each one separately. Logs carry trace context either way: in logs-only mode the
`trace_id` still groups a request's logs, but no trace with that ID is exported, so it does not open
in Tempo. The collector can route the records to different backends, such as Tempo and Loki. See
[Environment Variables](../../../reference/observability/environment-variables.mdx#opentelemetry-traces-and-logs).

## Trace and Log Correlation

The frontend creates the root `http-request` span for an incoming HTTP request. Dynamo propagates the
trace context over its internal transports, and receiving components create child `handle_payload`
spans. The router adds a routing span around each dispatch: `kv_router.route_request` with
`--router-mode kv`, or `router.route_request` otherwise. A disaggregated request has one for the
prefill leg and one for the decode leg, and each worker's `handle_payload` span is a child of the
routing span that reached it. Backends can add their own spans below that.

![The frontend creates the root http-request span. For each leg of a disaggregated request the frontend's router creates a routing span, kv_router.route_request with --router-mode kv or router.route_request otherwise, one for the prefill leg and one for the decode leg. The trace context travels with the request, and the prefill worker and the decode worker each create a handle_payload span as a child of the routing span that reached them.](../../../../assets/img/concepts-observability-trace-spans.svg)

The exact child spans depend on the backend and deployment mode; users should treat span names as
diagnostic structure rather than a stable public API.

If a caller supplies `x-request-id`, Dynamo propagates it with the trace context. Structured log
events emitted inside a request span can therefore include three correlation keys:

- `x_request_id` for the caller's application-level identifier
- `trace_id` for the complete distributed request
- `span_id` for the component-local operation

This is why JSONL logging is required for reliable log-to-trace correlation: the identifiers remain
separate fields instead of being embedded in formatted text.

When `DYN_NVTX=1`, request-scoped NVTX ranges in Nsight Systems have static stage names and carry a
64-bit key derived from the same request id in their payload. That request id is the `<id>` in the
response id `chatcmpl-<id>`, without the prefix, and spans carry it as `request_id`. Each process
also emits a `dynamo.request rid=<id>` identity mark that maps the key back to the request id, trace
id, and `x-request-id`, so a request found in a trace can also be found in an `nsys` report. See
[NVTX Profiling](../../../reference/observability/nvtx-profiling.md).

## Forward Pass Metrics Persistence

Forward Pass Metrics (FPM) tracing branches from the Rust publication path after Dynamo has
validated and normalized the backend payload. The branch is additive: the event-plane publisher
continues independently of the local persistence consumer.

![vLLM and SGLang workers send forward pass metrics through a relay, and TensorRT-LLM and the mocker publish them directly; both reach the Rust FPM publisher, which validates and normalizes each payload. The publisher sends it to the event plane and, independently, to a bounded trace queue that drops records instead of blocking. The capture mode decides what is written: sampled keeps the latest changed record per key each interval, full keeps every valid payload. A per-producer writer stores the records as gzip JSONL.](../../../../assets/img/concepts-observability-fpm-persistence.svg)

The trace queue is bounded and producer enqueueing is nonblocking. When persistence falls behind,
Dynamo drops trace records instead of delaying inference or event-plane publication. `sampled` mode
coalesces records by `(namespace, component, worker_id, dp_rank)` and writes only changed counters at
the configured interval. `full` mode preserves every accepted payload, including idle heartbeats.

A writer owns one producer-specific file sequence. Rotation uses uncompressed JSONL bytes, retention
applies independently to each producer, and graceful shutdown flushes accepted pending records. These
properties make the files useful for analysis but not equivalent to a durable event log.

## Request Trace Fan-Out

Request tracing separates record creation from destination selection. The frontend creates
`request_end` and optional `request_payload` rows, while a harness can inject tool events through
ZMQ. Dynamo normalizes the rows before sending each one to every configured sink.

![The frontend creates request_end and optional request_payload records from each request's lifecycle, and a harness can add tool events over ZMQ. Dynamo normalizes them into one request trace record and sends each record to every configured sink: files (JSONL or JSONL.GZ), NATS, an OTLP LogRecord, or stderr.](../../../../assets/img/concepts-observability-request-trace.svg)

The OTLP request-trace sink uses the logs protocol and endpoint resolution rules but does not depend
on the runtime log stream. Selecting `stderr` while configuring an OTLP endpoint does not export the
row; the sink list must include `otel`. Header capture is applied only to payload rows and stores
unredacted allowlisted values.

## Active Worker Health Checks

HTTP `/live` and `/health` endpoints are passive: they report current process and runtime state when
an external system queries them. For LLM workers, active canary checks send a minimal inference
request through an idle worker endpoint, following the lifecycle below. vLLM-Omni workers use a
different default; see
[vLLM-Omni Health Checks](../../../reference/observability/health-checks.mdx#vllm-omni-health-checks).

1. **Observe successful activity.** A response chunk without an error, or a clean end of stream,
   marks the endpoint ready and resets its idle timer. Neither counts once the request is cancelled,
   because the backend replies to a cancel even when its engine is stuck, so that reply doesn't show
   engine progress.
2. **Wait for the endpoint to become idle.** If no successful activity arrives for
   `DYN_CANARY_WAIT_TIME`, the endpoint's timer expires.
3. **Send the backend canary payload.** Dynamo sends the backend's minimal health-check payload
   through the registered endpoint.
   [Unified backends](../../advanced-customizations/writing-custom-backends/writing-unified-backends.md)
   can override that payload with
   `DYN_HEALTH_CHECK_PAYLOAD`.
4. **Apply the result.** The runtime marks the endpoint `ready` when the first response has no error.
   A failed request, an empty stream, an error in the first response, or no first response within
   `DYN_HEALTH_CHECK_REQUEST_TIMEOUT` marks the endpoint `notready`. On workers that publish
   forward-pass metrics, each completed engine forward pass restarts that timeout, up to 10 minutes
   in total, so a canary waiting behind a long prefill does not fail while the engine makes
   progress.

At startup the canary is also the readiness gate. An endpoint with a canary payload starts
`notready`, and Dynamo sends the first canary as soon as the endpoint registers instead of waiting
for the idle timer. A failed canary is retried after one second, and the retry interval doubles
after each further failure, up to `DYN_CANARY_WAIT_TIME`. Each canary finishes before the next is sent.

Normal traffic suppresses unnecessary canaries because response activity shows engine progress;
it does not establish completion of every request or successful client delivery. Active checks are
disabled by default. Set `DYN_HEALTH_CHECK_ENABLED=true` where this extra failure-detection path is
required.

## Related Documentation

- [Observability Overview](observability/overview.mdx)
- [Observe a Local Deployment](../../../cli/operations/observability.mdx)
- [Observe a Local Deployment](../../../cli/operations/observability.mdx#check-deployment-health)
- [Local Observability Stack Reference](../../../reference/observability/local-stack.mdx)
- [Health Check Reference](../../../reference/observability/health-checks.mdx)
- [Logging Reference](../../../reference/observability/logging.mdx)
- [Forward Pass Metrics Trace Reference](../../../reference/observability/forward-pass-metrics-traces.mdx)
- [Request Trace Reference](../../../reference/observability/request-traces.mdx)
