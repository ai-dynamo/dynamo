---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: How Components Connect
subtitle: The interfaces between Dynamo components, and which components you can use on their own
---

You can use Dynamo in two ways. Run it as a whole, with the frontend, router, workers, and planner deployed together: start with [Deployment](../../../../kubernetes/model-deployment/deploy-with-dgd.md). Or adopt one component, such as the KV router, NIXL, or AISim, inside a stack you already run. This page is for the second path: it lists what each component consumes and produces, over which interface, and what it needs from the rest of Dynamo.

![Each line is an interface you must provide if you replace or drop the component at one end. Clients call the frontend over the OpenAI or Anthropic compatible HTTP API. Backend workers register their endpoints and model card with discovery (etcd or Kubernetes), which the frontend watches. Workers fetch model files from Model Express when MODEL_EXPRESS_URL is set. The frontend and its router call backend workers over the request plane (TCP by default, or NATS), sending the tokenized request, routing hints and NIXL transfer metadata. Workers publish KV events and forward pass metrics on the event plane (ZMQ by default, or NATS); the router consumes KV events and the planner consumes forward pass metrics. The frontend exposes Prometheus metrics that the planner reads. The planner writes replica targets through the DynamoGraphDeployment or its scaling adapter, or through the virtual connector outside Kubernetes. Orchestration (the Dynamo Operator and Grove, Kubernetes only) turns them into worker pods. Simulation (AISim and DynoSim) produces parallelism and replica counts that you put into the deployment.](../../../../../assets/img/concepts-how-components-connect.svg)

## Interfaces

Each row is a component on the [overview diagram](../../overview.md). If you replace a component, your replacement must provide the interfaces in its row.

| Component | Consumes | Produces | Needs from the rest of Dynamo |
| --- | --- | --- | --- |
| **Frontend** | HTTP requests (OpenAI- and Anthropic-compatible API, port 8000); model cards from discovery | Tokenized requests to workers over the request plane; Prometheus metrics | Workers registered in discovery with a model card |
| **Router** | Tokenized requests; KV events from the event plane; worker membership from discovery | A worker choice, then the request on the request plane; for KVCR, a hint naming the peer that holds the blocks | Workers that publish KV events (or `--no-router-kv-events`) |
| **Backend workers** | Tokenized requests over the request plane; transfer details from the prefill leg in disaggregated mode | Token streams; KV events and forward pass metrics on the event plane; endpoint and model card registration; health endpoints | Discovery and a request plane; an engine (vLLM, SGLang, or TensorRT-LLM) |
| **KV Cache Management** | KV blocks leaving GPU memory; fetch hints from the router (KVCR) | Blocks in host, disk, or shared tiers; KV events for every tier, so the router can credit them | The engine's KV connector; for KVCR, the KV router and NIXL |
| **NIXL** | Transfer descriptors (memory addresses on the source and destination) | Data moved between GPU memory, host memory, and storage, through plug-in backends such as UCX and GPUDirect Storage | Nothing; the backend's KV connector calls it |
| **Model Express** | Model download requests from workers (`MODEL_EXPRESS_URL`) | Model files from a shared cache | Nothing; Dynamo falls back to a direct download without it |
| **Planner** | Frontend metrics from Prometheus; forward pass metrics from the event plane; your SLO targets | Replica targets per worker pool | Dynamo frontend and workers that emit those metrics; a connector to apply targets |
| **Orchestration** (Dynamo Operator, Grove) | `DynamoGraphDeployment` resources and replica targets | Pods; Grove gang-schedules and places multinode workers | Kubernetes |
| **Simulation** (AISim, DynoSim) | Model, GPU system, backend, SLA, and traffic or traces | Parallelism and replica counts; simulated latency and throughput | Nothing to run; you apply the result to a deployment |

## Use a Component on Its Own

| Component | Use without the rest of Dynamo? | Minimum you need | Start here |
| --- | --- | --- | --- |
| **Frontend** | With non-Dynamo engines, through a sidecar (**Experimental.**) | Frontend, a stock vLLM, SGLang, or TensorRT-LLM server, and a Dynamo sidecar beside it | [In-Process and Sidecar Engines](sidecar-backends.mdx) |
| **Router** | Partly. The KV indexer and worker selection run as separate HTTP services that external runtimes, such as Ray, can call | `python -m dynamo.indexer` (subscribes to workers' ZMQ KV events) or `python -m dynamo.select_service` | [Standalone KV Indexer](../../modular-components/router/standalone-indexer.md), [Standalone Selection Service](../../modular-components/router/standalone-selection.md) |
| **Router** in Gateway API | Yes, with stock vLLM workers and no Dynamo Operator (**Experimental.**, not in a published release yet) | A Gateway API Inference Extension (GAIE) gateway and the Dynamo Endpoint Picker Plugin | [Using GAIE with vanilla vLLM](../../../../kubernetes/kv-aware-routing/vanilla-vllm-onramp.mdx) |
| **Router** as a Dynamo service | No; it routes to Dynamo workers without the HTTP frontend | Dynamo runtime and workers | [Standalone Router](../../../../local/kv-aware-routing/standalone-router.md) |
| **Backend workers** | No. Without Dynamo, run the engine directly | | |
| **KV Cache Management** | Engine-native offloading and external managers such as LMCache, FlexKV, and Mooncake are engine features. KVCR needs Dynamo | For KVCR: the KV router and Dynamo workers | [KV Cache Management](../../kv-offload/overview.md) |
| **NIXL** | Yes; it is a separate library | NIXL | [NIXL repository](https://github.com/ai-dynamo/nixl) |
| **Model Express** | Yes; it is a separate project | A Model Express server and client | [Model Express repository](https://github.com/ai-dynamo/modelexpress) |
| **Planner** | No; it reads metrics only Dynamo's frontend and workers emit. Outside Kubernetes, the virtual connector hands decisions to your own tooling | Dynamo frontend and workers | [Planner](../../modular-components/planner/overview.md) |
| **Orchestration** | Grove, yes: it is a separate Kubernetes project. The Dynamo Operator deploys Dynamo components | Kubernetes, Grove, and a scheduler such as KAI Scheduler | [Grove repository](https://github.com/ai-dynamo/grove) |
| **Simulation** | AISim (formerly AIConfigurator), yes: it is a separate package | Python and the `aisim` package | [AISimulate repository](https://github.com/ai-dynamo/aisimulate) |

## Related Topics

- [Runtime and Communication Planes](architecture.md): the discovery, request, and event planes in detail
- [Life of a Request](life-of-a-request.md)
- [Control Loops](control-loops.md)
