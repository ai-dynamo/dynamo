---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify a Worker Registered
subtitle: Check that an engine worker is up, registered with discovery, and receiving requests from the frontend
---

A worker is ready to serve when three things are true: its engine has loaded the model, the worker has registered its endpoint in discovery, and the frontend has added it to the model's workers. These checks work the same for vLLM, SGLang, and TensorRT-LLM, and for in-process and [sidecar](../../concepts/system-architecture/sidecar-backends.mdx) engines. If a check fails, see [Troubleshoot Worker Startup](troubleshoot-worker-startup.mdx).

## Check From the Frontend

<Steps>
<Step title="List the models">

The frontend lists a model once at least one worker for it has registered:

```bash
curl -s localhost:8000/v1/models
```

```json
{"object":"list","data":[{"id":"Qwen/Qwen3-0.6B","object":"model","created":1795925328,"owned_by":"nvidia","context_window":4096}]}
```

An empty `data` list means no worker for any model has registered with this frontend.

</Step>
<Step title="Count the workers per model">

The frontend's `/metrics` endpoint, on its HTTP port, counts the workers it routes to. `state="available"` is the number that can take requests now; `worker_type` separates prefill and decode workers in a disaggregated deployment:

```bash
curl -s localhost:8000/metrics | grep '^dynamo_frontend_router_workers.*available'
```

```text
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="available",target_component="backend",target_endpoint="generate",target_namespace="dynamo",worker_type="decode"} 1
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="available",target_component="prefill",target_endpoint="generate",target_namespace="dynamo",worker_type="prefill"} 1
```

An aggregated worker counts as `worker_type="decode"`. Compare the count with the number of workers you started.

</Step>
<Step title="Send a request">

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

A completion with `usage` counts confirms the whole path from frontend to engine.

</Step>
</Steps>

## Check the Worker

Each worker serves health endpoints on its system port. On Kubernetes, the operator sets `DYN_SYSTEM_PORT=9090` and points the pod's probes at `/health` (readiness) and `/live` (liveness); in a sidecar pod the probes go on the `runtime` container. On a local deployment, the server runs only when you set `DYN_SYSTEM_PORT`; the sidecar launch scripts set it to `8081`.

```bash
curl -s localhost:9090/health
```

An in-process worker lists the endpoints it registered:

```json
{"status":"ready","uptime":{"secs":162,"nanos":354274609},"endpoints":{"get_perf_metrics":"ready","clear_kv_blocks":"ready","generate":"ready"}}
```

A sidecar reports `{"status":"ready"}`.

The worker's log shows the registration. Look for the endpoint it serves; a prefill worker registers under its own component:

```text
INFO dynamo_runtime::pipeline::network::ingress::shared_tcp_endpoint: Registered endpoint 'dynamo.backend.generate' with shared TCP server on 10.53.67.22:42785
INFO dynamo_runtime::pipeline::network::ingress::shared_tcp_endpoint: Registered endpoint 'dynamo.prefill.generate' with shared TCP server on 10.53.67.22:39945
```

A sidecar first logs that it reached the engine, with the mode it registered in:

```text
INFO dynamo_vllm_sidecar::engine: vLLM gRPC services are ready endpoint=http://127.0.0.1:30001 connections=32 model=Qwen/Qwen3-0.6B served_model_name=Qwen/Qwen3-0.6B mode=agg
```

## Check on Kubernetes

The DynamoGraphDeployment (DGD) reports `READY True` when every component has its ready replicas:

```bash
kubectl get dgd -n <namespace>
kubectl get dgd <dgd-name> -n <namespace> -o jsonpath='{.status.components}'
```

For an in-process worker, the component status includes the `servedModelName` it registered. For a sidecar worker the operator leaves `servedModelName` empty, so use the frontend checks above. See [Dynamo Sidecar Mode](../../../../reference/kubernetes-api/dynamo-component-deployment.mdx#dynamo-sidecar-mode).

To run the frontend checks against a cluster, forward the frontend Service:

```bash
kubectl port-forward -n <namespace> svc/<dgd-name>-frontend 8000:8000
```

To read a worker's health endpoint, forward its system port: `kubectl port-forward -n <namespace> <worker-pod> 9090:9090`.

## Check KV Events for KV Routing

With `--router-mode kv`, the router also needs each worker's KV events. The frontend's `/metrics` counts the event sources it receives from, which should equal the number of workers:

```bash
curl -s localhost:8000/metrics | grep 'router_kv_zmq_ingress_sources.*active'
```

```text
dynamo_component_router_kv_zmq_ingress_sources{dynamo_component="backend",dynamo_namespace="dynamo",state="active",worker_id="62d35401561d8fc1"} 2
```

Send the same prompt of a few hundred tokens twice. The second response reports cached prompt tokens in `usage.prompt_tokens_details.cached_tokens` when the engine returns them. For the router's own view, see [Verify and Monitor the Router](../router/verify-and-monitor-the-router.mdx).

## Related

- [Engine Observability](observability.mdx): the metrics every worker exposes.
- [Troubleshoot Worker Startup](troubleshoot-worker-startup.mdx): what to do when a check fails.
