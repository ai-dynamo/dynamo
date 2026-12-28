---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify and Monitor the Frontend
subtitle: Check that the frontend is up and serving each model, then watch its request, latency and error metrics
---

The frontend answers three questions on its HTTP port: is the process up (`/live`, `/health`), is a model servable (`/v1/models`, `/v1/models/<model>/ready`), and how are requests doing (`/metrics`). The commands below use port 8000; use your `--http-port`, or port-forward the Frontend Service on Kubernetes (`kubectl port-forward svc/<deployment-name>-frontend 8000:8000`).

## Verify the Frontend

<Steps>
<Step title="Check the process">

```bash
curl -s localhost:8000/live
curl -s localhost:8000/health
```

```json
{"status":"live","message":"Service is live"}
{"status":"healthy","stage":"ready"}
```

Both return `200` as soon as the HTTP server runs, **even when no worker is registered**. They tell you the process is up, not that a model can be served. During shutdown `/health` returns `503` first, so a load balancer stops sending traffic while admitted requests finish. To list what the frontend discovers, add `?instances=true`: the reply lists every endpoint, such as `dyn://qwen3.backend.generate`, and every worker instance.

</Step>
<Step title="Check that each model is served">

```bash
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/models/Qwen/Qwen3-0.6B/ready
```

```json
{"model":"Qwen/Qwen3-0.6B","ready":true,"namespaces":{"qwen3":{"ready":true,"worker_types":{"aggregated":{"workers":1,"needs":[]}},"present":["aggregated"],"missing_worker_types":[]}}}
```

| Status | Meaning |
|---|---|
| `200` | The model can be served: its workers, including both prefill and decode in a disaggregated deployment, are registered. |
| `503` | The model is known, but a required worker type is missing or not ready. `missing_worker_types` names it. |
| `404` | No worker has registered this model name. |

To make a Kubernetes readiness probe wait for a model, see [Check and Customize Health Probes](../../../../kubernetes/operations/observability.mdx#check-and-customize-health-probes).

</Step>
<Step title="Send a test request">

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"hi"}],"max_tokens":8,
       "nvext":{"extra_fields":["worker_id"]}}'
```

The response carries `nvext.worker_id`, with the IDs of the prefill and decode workers that served it (the same worker in an aggregated deployment). If the request fails, see [Troubleshoot the Frontend](troubleshoot-the-frontend.mdx).

</Step>
</Steps>

## Monitor the Frontend

The frontend serves Prometheus metrics at `/metrics` on its HTTP port. With `--kserve-grpc-server`, they move to `--grpc-metrics-port` (default `8788`). Per-model series carry a `model` label; a request for a model the frontend does not know is counted under `model="unknown_model"`.

```bash
curl -s localhost:8000/metrics | grep '^dynamo_frontend_requests_total'
```

```text
dynamo_frontend_requests_total{endpoint="chat_completions",error_type="",model="Qwen/Qwen3-0.6B",request_type="unary",status="success"} 1
dynamo_frontend_requests_total{endpoint="chat_completions",error_type="not_found",model="unknown_model",request_type="unary",status="error"} 1
dynamo_frontend_requests_total{endpoint="chat_completions",error_type="validation",model="Qwen/Qwen3-0.6B",request_type="unary",status="error"} 2
```

Start with these series. The [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx) has all of them.

| Question | Metric |
|---|---|
| Can the model be served right now? | `dynamo_frontend_model_ready` (`1` or `0`) |
| How many workers serve it? | `dynamo_frontend_router_workers`, by `state` (`available`, `pending`, `excluded`) and `target_namespace` |
| How many requests succeed or fail, and why? | `dynamo_frontend_requests_total`, by `status` and `error_type` |
| How much load is in flight? | `dynamo_frontend_active_requests`, `dynamo_frontend_queued_requests` |
| How fast is it? | `dynamo_frontend_time_to_first_token_seconds`, `dynamo_frontend_inter_token_latency_seconds`, `dynamo_frontend_request_duration_seconds` |
| Is the frontend itself the bottleneck? | `dynamo_frontend_stage_duration_seconds` (`preprocess`, `route`, `transport_roundtrip`), `dynamo_frontend_tokenize_seconds`, `dynamo_frontend_template_seconds` |
| Are clients giving up? | `dynamo_frontend_model_cancellation_total` |
| Are requests rejected for overload? | `dynamo_frontend_model_rejection_total` |

Useful queries:

```text
# Error rate by model and cause
sum by (model, error_type) (rate(dynamo_frontend_requests_total{status="error"}[5m]))

# p95 time to first token by model
histogram_quantile(0.95, sum by (model, le) (rate(dynamo_frontend_time_to_first_token_seconds_bucket[5m])))

# Share of request time spent in the frontend's preprocessing
sum(rate(dynamo_frontend_stage_duration_seconds_sum{stage="preprocess"}[5m]))
  / sum(rate(dynamo_frontend_request_duration_seconds_sum[5m]))
```

`dynamo_frontend_requests_total` does not count a request rejected because no ready worker serves its model or route. Alert on `dynamo_frontend_model_ready == 0` as well as on the error rate. Tracked in [#19669](https://github.com/ai-dynamo/dynamo/issues/19669).

To change the latency histogram buckets or the `dynamo_frontend` prefix, see [Monitoring](../../../../reference/components/frontend-configuration.mdx#monitoring) in the configuration reference.

## Dashboards and Probes

- Local: [Observability for the CLI](../../../../cli/operations/observability.mdx) starts Prometheus and Grafana with the Dynamo dashboard.
- Kubernetes: [Observability](../../../../kubernetes/operations/observability.mdx) loads the dashboards and sets up health probes.
- Health endpoint reference: [Health Checks](../../../../reference/observability/health-checks.mdx).
