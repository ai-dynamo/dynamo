---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Follow a Request Through the Logs
subtitle: Find one request in the frontend's log, learn which worker served it, and find it in that worker's log
---

Every request leaves a line in the frontend's log when it arrives and another when it completes, and a matching pair in the log of the worker that served it. This page shows how to find those lines for one request, with `grep` or `kubectl logs` and no log backend. If you export traces and logs to Tempo and Loki, search by the same request ID there instead; see [Inspect Traces and Exported Logs](../../../../cli/operations/observability.mdx#inspect-traces-and-exported-logs).

## Where Each Component Writes Its Log

Every Dynamo process writes its log to standard error, in readable text by default.

| Component | Running locally | On Kubernetes |
|---|---|---|
| Frontend | The `python -m dynamo.frontend` process | The `main` container of the frontend pod |
| Worker, engine in-process | The worker process; Dynamo's lines and the engine's lines are interleaved | The `main` container of the worker pod |
| Worker, engine in a sidecar | The Dynamo sidecar process and the engine process write separate logs | Dynamo's lines in the `runtime` container, the engine's lines in `main` |

On Kubernetes, select a deployment's pods by role with the labels the operator adds:

```bash
# All frontend pods of a DynamoGraphDeployment
kubectl logs -n <namespace> -l nvidia.com/dynamo-graph-deployment-name=<dgd-name>,nvidia.com/dynamo-component-type=frontend --prefix

# All worker pods: aggregated, prefill, and decode
kubectl logs -n <namespace> -l 'nvidia.com/dynamo-graph-deployment-name=<dgd-name>,nvidia.com/dynamo-component-type in (worker,prefill,decode)' --prefix
```

## Find a Request

<Steps toc={true}>
<Step title="Send or identify the request" id="send-the-request">

Set an `x-request-id` header on the request. Dynamo records it as `x_request_id` on every frontend log line for that request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-request-id: docs-trace-001' \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "hi"}],
    "max_completion_tokens": 8
  }'
```

For a request that already happened without the header, start from its time and model in the frontend log.

</Step>
<Step title="Find it in the frontend log" id="find-it-in-the-frontend-log">

Search the frontend log for the caller's ID:

```bash
grep 'x_request_id="docs-trace-001"' frontend.log
```

On Kubernetes, pipe the frontend pods' logs from the command above into the same `grep`.

The `request completed` line summarizes the request:

```text
2026-11-29T04:17:52.601127Z  INFO http-request: dynamo_http_server::metrics: request completed request_id=bd755102-fba3-4ed7-9fb2-95a302f48eaf model=Qwen/Qwen3-0.6B endpoint=chat_completions request_type=unary status=success elapsed_ms=1111 method=POST uri=/v1/chat/completions version=HTTP/1.1 x_request_id="docs-trace-001" request_id=a2f16d1e-9666-4e44-9b69-c73979349771 model="Qwen/Qwen3-0.6B" input_tokens=9 output_tokens=8 image_count=0 video_count=0 audio_count=0 ttft_ms="437.40" avg_itl_ms="96.10" prefill_worker_id=7587899229132254535 decode_worker_id=7587899229132254535 request.outcome="success"
```

Note three fields:

- The first `request_id` (`bd755102-...`) is the ID Dynamo sends to the worker. The worker logs it, not `x_request_id`.
- `prefill_worker_id` and `decode_worker_id` name the worker that served each phase. In aggregated serving they are the same worker.
- `ttft_ms`, `avg_itl_ms`, and `elapsed_ms` give this request's latency, to compare with the percentiles on the dashboard.

With the KV router, a `Selected worker` line between `request received` and `request completed` shows the routing decision, and a `route request completed` line records the `overlap_blocks` the router expected the worker to reuse.

</Step>
<Step title="Find it in the worker log" id="find-it-in-the-worker-log">

Search the worker logs for Dynamo's request ID:

```bash
grep 'request_id=bd755102-fba3-4ed7-9fb2-95a302f48eaf' worker*.log
```

The worker that served the request logs when it received and finished it:

```text
2026-11-29T04:17:51.498806Z  INFO handle_payload: dynamo_runtime::pipeline::network::ingress::push_handler: request received request_id=bd755102-fba3-4ed7-9fb2-95a302f48eaf otel.kind="server" request_id="bd755102-fba3-4ed7-9fb2-95a302f48eaf" component="backend" endpoint="generate" namespace="dynamo" instance_id=7587899229132254535
2026-11-29T04:17:52.600354Z  INFO handle_payload: dynamo_runtime::pipeline::network::ingress::push_handler: request completed request_id=bd755102-fba3-4ed7-9fb2-95a302f48eaf otel.kind="server" request_id="bd755102-fba3-4ed7-9fb2-95a302f48eaf" component="backend" endpoint="generate" namespace="dynamo" instance_id=7587899229132254535
```

`instance_id` matches the frontend's worker ID. Engine errors for the request appear in the same log between these two lines, or, for a sidecar worker, in the engine container's log at the same time.

</Step>
</Steps>

## Match a Worker ID to Its Metrics

The logs print worker IDs in decimal, and so do the frontend's `dynamo_frontend_worker_*` gauges. The worker's own metrics carry the same ID in hexadecimal in their `worker_id` label. Convert the ID from the log to find that worker's series:

```bash
printf '%x\n' 7587899229132254535
```

```text
694da2257fe36d47
```

Then query, for example, `dynamo_component_inflight_requests{worker_id="694da2257fe36d47"}`. On Kubernetes, the pod name in the `kubectl logs --prefix` output tells you which pod served the request.

## Get More Detail from One Component

Raise the level for one component without flooding the others. Set `DYN_LOG` on that process only, with a per-target override:

```bash
export DYN_LOG='info,dynamo_runtime::system_status_server=trace'
```

On Kubernetes, set it on one component; see [Override a component log level](../../../../kubernetes/operations/observability.mdx#override-component-log-level). The engine keeps its own log level setting, such as `VLLM_LOGGING_LEVEL`; the [Logging Reference](../../../../reference/observability/logging.mdx#backend-engine-controls) lists them.

For filtering with tools, switch to JSON lines with `DYN_LOGGING_CONSOLE_FORMAT=jsonl`. Each field, including `x_request_id`, `trace_id`, and `span_id`, then becomes a JSON key; see [Output Formats](../../../../reference/observability/logging.mdx#output-formats).

## Related Topics

- [Find the Metric for a Symptom](find-the-metric-for-a-symptom.mdx): start from a metric instead of a request
- [Observability Architecture](../observability-architecture.md#trace-and-log-correlation): how the request ID travels with the trace
- [Logging Reference](../../../../reference/observability/logging.mdx): formats, levels, and fields
