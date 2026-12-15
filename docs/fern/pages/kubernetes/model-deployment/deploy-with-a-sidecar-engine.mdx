---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Deploy with a Sidecar Engine
subtitle: Serve a model on Kubernetes with a stock vLLM, SGLang, or TensorRT-LLM server and a Dynamo sidecar, aggregated, with KV routing, or disaggregated
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

This guide deploys a DynamoGraphDeployment (DGD) whose workers run the engine's own server image, with a CPU-only Dynamo sidecar in the same pod. The frontend, routing, and disaggregated serving work as with an in-process worker. For how sidecars work and what they support, see [Sidecar Engines](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx). To run the same topologies on one machine, see [Deploy with a Sidecar Engine locally](../../cli/model-deployment/deploy-with-a-sidecar-engine.mdx).

The manifests are in the repository under `lib/sidecar/<engine>/deploy/`. Each worker pod has two containers: the engine as `main`, and the sidecar as an init container named `runtime` with `restartPolicy: Always`.

## Before You Begin

- A Kubernetes 1.29 or later cluster, for native sidecar containers.
- The Dynamo Platform installed, with an operator that supports the sidecar layout ([Dynamo Sidecar Mode](../../reference/kubernetes-api/dynamo-component-deployment.mdx#dynamo-sidecar-mode)).
- One GPU per worker. The KV routing examples run two workers; the disaggregated examples run a prefill and a decode worker.
- For disaggregated serving with vLLM and SGLang: RDMA devices (`rdma/ib`) on the nodes. The pods add the `IPC_LOCK` capability and shared memory.
- A local checkout of the Dynamo repository, for the manifests.

## Deploy

<Steps toc={true}>
<Step title="Choose the images">

Each manifest names its images with a `<tag>` placeholder. Set the Dynamo images (`nvcr.io/nvidia/ai-dynamo/dynamo-frontend` and `dynamo-sidecar`) to the Dynamo release that matches your checkout, and the engine image to a release that meets the [protocol version requirements](../../reference/general/compatibility.mdx#sidecar-protocol-versions).

<Tabs>
<Tab title="vLLM">

The engine image is `vllm/vllm-openai`. The manifests start the engine with `vllm serve`, which runs the `vllm-rs` gRPC server from vLLM v0.32.0; on an older release, use `vllm-rs serve` with the same arguments.

</Tab>
<Tab title="SGLang">

The engine image is `lmsysorg/sglang`, v0.5.23 or later, which has the Rust gRPC server.

</Tab>
<Tab title="TensorRT-LLM">

The engine image is `nvcr.io/nvidia/tensorrt-llm/release`; the manifests are validated with `1.4.0rc6.dev202612040007`. `agg.yaml` and `disagg.yaml` run the sidecar as `python3 -m dynamo.trtllm.sidecar`, so their `runtime` container uses `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:<tag>`. The KV router and multinode manifests use `dynamo-sidecar`.

</Tab>
</Tabs>

</Step>
<Step title="Create the Hugging Face token Secret">

The SGLang and TensorRT-LLM manifests read `HF_TOKEN` from a Secret named `hf-token-secret`. SGLang marks it optional, so it is needed only for gated or private models:

```bash
kubectl create secret generic hf-token-secret -n <namespace> \
  --from-literal=HF_TOKEN=<your-hf-token>
```

</Step>
<Step title="Apply a manifest">

Pick a topology below and apply its manifest. Each one creates a DGD with a frontend and its workers.

</Step>
</Steps>

### Aggregated

One worker serves the whole request.

<Tabs>
<Tab title="vLLM">

```bash
kubectl apply -n <namespace> -f lib/sidecar/vllm/deploy/agg.yaml
```

DGD name: `vllm-sidecar-agg`.

</Tab>
<Tab title="SGLang">

```bash
kubectl apply -n <namespace> -f lib/sidecar/sglang/deploy/agg.yaml
```

DGD name: `sglang-sidecar-agg`.

</Tab>
<Tab title="TensorRT-LLM">

```bash
kubectl apply -n <namespace> -f lib/sidecar/trtllm/deploy/agg.yaml
```

DGD name: `trtllm-sidecar-agg`. The manifest also creates a ConfigMap with the engine settings.

</Tab>
</Tabs>

### With KV Routing

Two workers, and the frontend routes each request to the worker that already holds its prefix. The frontend runs with `DYN_ROUTER_MODE=kv`, and each engine publishes KV events that its sidecar forwards to the router.

<Tabs>
<Tab title="vLLM">

The vLLM directory has no KV routing manifest; make three changes to `agg.yaml`:

1. On the frontend's `main` container, add the environment variable `DYN_ROUTER_MODE=kv`.
2. Set the worker's `replicas` to `2`.
3. Turn on KV events in the engine. Append these entries to the worker `main` container's `args`, after `--reasoning-parser none`:

```yaml
          - --block-size
          - '64'
          - --kv-events-config
          - '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20080","replay_endpoint":"tcp://*:20180","enable_kv_cache_events":true}'
```

</Tab>
<Tab title="SGLang">

```bash
kubectl apply -n <namespace> -f lib/sidecar/sglang/deploy/agg_kv_router.yaml
```

DGD name: `sglang-sidecar-agg-kv-router`. The engine binds `0.0.0.0` and adds `--page-size 16` and `--kv-events-config`.

</Tab>
<Tab title="TensorRT-LLM">

```bash
kubectl apply -n <namespace> -f lib/sidecar/trtllm/deploy/agg_kv_router.yaml
```

DGD name: `trtllm-sidecar-agg-kv-router`. The engine adds `--openengine-enable-load-metrics`, and its ConfigMap turns on block reuse and KV events.

</Tab>
</Tabs>

### Disaggregated

A prefill worker and a decode worker, and the engines move the KV cache between them. For vLLM and TensorRT-LLM, `--disaggregation-mode prefill` or `decode` on the sidecar sets each worker's role; for SGLang the flag goes on the engine, and the sidecar takes no role flag.

<Tabs>
<Tab title="vLLM">

```bash
kubectl apply -n <namespace> -f lib/sidecar/vllm/deploy/disagg.yaml
```

DGD name: `vllm-sidecar-disagg`. The engines use `NixlConnector` and request one `rdma/ib` device each. The manifest sets `UCX_NET_DEVICES=mlx5_0:1` and `UCX_IB_ADDR_TYPE=eth`; tune the UCX variables for your fabric, see [Configure NIXL for Your Engine](../../developer-guide/knowledge-base/modular-components/nixl/configure-nixl.mdx).

</Tab>
<Tab title="SGLang">

```bash
kubectl apply -n <namespace> -f lib/sidecar/sglang/deploy/disagg.yaml
```

DGD name: `sglang-sidecar-disagg`. SGLang binds the pod network so the decode worker can reach the prefill worker's bootstrap server, and transfers with NIXL. Keep the model, served model name, and tensor parallelism the same on both workers.

</Tab>
<Tab title="TensorRT-LLM">

```bash
kubectl apply -n <namespace> -f lib/sidecar/trtllm/deploy/disagg.yaml
```

DGD name: `trtllm-sidecar-disagg`. Both engines get `cache_transceiver_config` from their ConfigMaps. The example was validated with both workers on one node, using NIXL over TCP and CUDA IPC without `rdma/ib`; on an RDMA fabric, add `rdma/ib: "1"` to each engine's limits and requests.

</Tab>
</Tabs>

Multinode examples, with one engine across two nodes, are `multinode_tp.yaml` and `multinode_dp.yaml` in each engine's `deploy/` directory.

## Verify

<Steps>
<Step title="Wait for the DGD">

```bash
kubectl get dgd -n <namespace>
```

The DGD reports `READY True` and `BACKEND` shows the engine. Worker pods show `2/2` when both the engine and the sidecar are ready. Loading the model can take several minutes.

</Step>
<Step title="Send a request">

```bash
kubectl port-forward -n <namespace> svc/<dgd-name>-frontend 8000:8000
```

In a second terminal:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

</Step>
<Step title="Check the topology">

The frontend's metrics show the workers it routes to. A disaggregated DGD has one prefill and one decode worker available:

```bash
curl -s localhost:8000/metrics | grep '^dynamo_frontend_router_workers.*available'
```

For KV routing, the router receives KV events from both workers:

```bash
curl -s localhost:8000/metrics | grep 'router_kv_zmq_ingress_sources.*active'
```

```text
dynamo_component_router_kv_zmq_ingress_sources{...,state="active",...} 2
```

More checks are in [Verify a Worker Registered](../../developer-guide/knowledge-base/modular-components/backends/verify-a-worker.mdx).

</Step>
</Steps>

## Clean Up

```bash
kubectl delete -n <namespace> -f <manifest>.yaml
```

## Troubleshooting

If a worker pod stays at `1/2` or its `runtime` container restarts, read `kubectl logs <worker-pod> -c runtime --previous` and see [Troubleshoot Worker Startup](../../developer-guide/knowledge-base/modular-components/backends/troubleshoot-worker-startup.mdx).

## Related

- [Sidecar Engines](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx): support matrix, architecture, and topologies.
- [Migrate to Sidecar Backends](migrate-to-sidecar-backends.md): convert an in-process DGD, and where each flag goes.
- [Move an Engine to a Sidecar](../../developer-guide/knowledge-base/modular-components/backends/move-to-a-sidecar.mdx): the same change, step by step.
- [Deploy with a DynamoGraphDeployment](deploy-with-dgd.md): the DGD structure.
