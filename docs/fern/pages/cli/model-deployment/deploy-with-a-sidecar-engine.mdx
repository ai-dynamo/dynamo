---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Deploy with a Sidecar Engine
subtitle: Serve a model on one machine with a stock vLLM, SGLang, or TensorRT-LLM server and a Dynamo sidecar, aggregated, with KV routing, or disaggregated
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

This guide runs the engine's own server with a Dynamo sidecar beside it, plus the Dynamo frontend, on one GPU machine. Each launch script starts all the processes for one topology. For how sidecars work and what they support, see [Sidecar Engines](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx). To deploy the same topologies on Kubernetes, see [Deploy with a Sidecar Engine on Kubernetes](../../kubernetes/model-deployment/deploy-with-a-sidecar-engine.mdx).

## Before You Begin

- One NVIDIA GPU for aggregated serving, two for KV routing or disaggregated serving.
- One Python environment with `ai-dynamo` and the engine installed. The scripts run the frontend, the engine, and the sidecar from it. The Dynamo runtime containers (`vllm-runtime`, `sglang-runtime`, `tensorrtllm-runtime`) have both; see [Install Dynamo](../installation/install-dynamo.mdx). The engine must have a gRPC server that matches the sidecar ([Engine Requirements](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx#engine-requirements)).
- A checkout of the Dynamo repository. Run the commands from its root.

The scripts use file-based discovery, so you do not need etcd or NATS on a single machine:

```bash
export DYN_DISCOVERY_BACKEND=file
```

## Launch

Pick a topology and run its script. The script prints a banner, starts the frontend on port 8000, the engines, and their sidecars, and stops them all when you press Ctrl+C. Each script serves `Qwen/Qwen3-0.6B` by default; pass `--model <name>` to change it. Other options after the script name go to the engine.

### Aggregated

One engine on GPU 0 serves the whole request.

<Tabs>
<Tab title="vLLM">

```bash
./lib/sidecar/vllm/launch/agg.sh
```

</Tab>
<Tab title="SGLang">

```bash
./lib/sidecar/sglang/launch/agg.sh
```

The script starts SGLang with `SGLANG_RUST_SERVER=1`.

</Tab>
<Tab title="TensorRT-LLM">

```bash
./lib/sidecar/trtllm/launch/agg.sh
```

</Tab>
</Tabs>

### With KV Routing

Two engines on GPUs 0 and 1, each with a sidecar. The frontend runs with `--router-mode kv`, and each engine publishes KV events that its sidecar forwards to the router.

<Tabs>
<Tab title="vLLM">

```bash
./lib/sidecar/vllm/launch/agg_kv_router.sh
```

</Tab>
<Tab title="SGLang">

```bash
./lib/sidecar/sglang/launch/agg_kv_router.sh
```

</Tab>
<Tab title="TensorRT-LLM">

```bash
./lib/sidecar/trtllm/launch/agg_kv_router.sh
```

The engines run with OpenEngine load metrics and publish one ZMQ event source per worker.

</Tab>
</Tabs>

### Disaggregated

A prefill engine and a decode engine on GPUs 0 and 1, which move the KV cache between them with NIXL.

<Tabs>
<Tab title="vLLM">

```bash
./lib/sidecar/vllm/launch/disagg.sh
```

The decode engine is on GPU 0 and the prefill engine on GPU 1; set `VLLM_DECODE_GPU` and `VLLM_PREFILL_GPU` to change them.

</Tab>
<Tab title="SGLang">

```bash
./lib/sidecar/sglang/launch/disagg.sh
```

Set `SGLANG_PREFILL_GPU` and `SGLANG_DECODE_GPU` to change the GPUs.

</Tab>
<Tab title="TensorRT-LLM">

```bash
./lib/sidecar/trtllm/launch/disagg.sh
```

Both engines get a NIXL cache transceiver. Set `TRTLLM_PREFILL_GPU` and `TRTLLM_DECODE_GPU` to change the GPUs.

</Tab>
</Tabs>

More topologies, such as LoRA and multimodal for vLLM and multinode for SGLang, are in each engine's `launch/` directory. Run any script with `--help` for its options and environment variables.

## Verify

<Steps>
<Step title="Wait for the model">

While the engine loads, each sidecar logs `sidecar gRPC connection attempt failed; retrying` every 30 seconds. When the engine is up, the sidecar registers and the frontend lists the model:

```bash
curl -s localhost:8000/v1/models
```

```json
{"object":"list","data":[{"id":"Qwen/Qwen3-0.6B","object":"model","created":1795925564,"owned_by":"nvidia","context_window":4096}]}
```

</Step>
<Step title="Send a request">

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

</Step>
<Step title="Check the topology">

For disaggregated serving, the frontend has one prefill and one decode worker available:

```bash
curl -s localhost:8000/metrics | grep '^dynamo_frontend_router_workers.*available'
```

```text
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="available",target_component="backend",target_endpoint="generate",target_namespace="dynamo",worker_type="decode"} 1
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="available",target_component="prefill",target_endpoint="generate",target_namespace="dynamo",worker_type="prefill"} 1
```

For KV routing, the router receives KV events from both engines, and a repeated prompt of a few hundred tokens reports cached tokens:

```bash
curl -s localhost:8000/metrics | grep 'router_kv_zmq_ingress_sources.*active'
```

```text
dynamo_component_router_kv_zmq_ingress_sources{dynamo_component="backend",dynamo_namespace="dynamo",state="active",worker_id="62d35401561d8fc1"} 2
```

Each sidecar also serves `/health` on its system port, `8081` for the first worker and `8082` for the second. More checks are in [Verify a Worker Registered](../../developer-guide/knowledge-base/modular-components/backends/verify-a-worker.mdx).

</Step>
</Steps>

## Troubleshooting

If the script prints `WARNING: dynamo-<engine>-sidecar not found; falling back to python3 -m dynamo.<engine>.sidecar`, it is using the sidecar module from the `ai-dynamo` wheel, which works the same. For a sidecar that exits or never registers, see [Troubleshoot Worker Startup](../../developer-guide/knowledge-base/modular-components/backends/troubleshoot-worker-startup.mdx).

## Related

- [Sidecar Engines](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx): support matrix, architecture, and topologies.
- [Deployment Guide](introduction.mdx): the in-process local deployment.
- [Move an Engine to a Sidecar](../../developer-guide/knowledge-base/modular-components/backends/move-to-a-sidecar.mdx)
