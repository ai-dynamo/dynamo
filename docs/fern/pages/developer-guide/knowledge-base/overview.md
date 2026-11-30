---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: How Dynamo Works
subtitle: Serve inference at scale at the Pareto frontier. Run the whole system, or use the parts you need.
sidebar-title: Overview
layout: overview
---

import { DynamoOverview } from "@/components/DynamoOverview";

Dynamo is an open-source project for serving inference at scale at the Pareto frontier: the most throughput for a given latency target. It covers every layer between your accelerators and your users.

You can use Dynamo in two ways:

- **Run the whole system.** The parts work together, on one machine or a Kubernetes cluster. We recommend this path.
- **Take the parts you need.** Several parts, such as the router, NIXL, Model Express, and the simulators, also work without the rest of Dynamo. Each section's overview says whether and how.

| | Run the whole system | Take one part |
| --- | --- | --- |
| What you get | Routing, KV cache reuse, disaggregation, autoscaling, and fault handling that work together | One capability in front of or beside what you already run |
| What you adopt | Dynamo workers, the frontend, and discovery; on Kubernetes, the Dynamo Operator | Only that part and what its overview lists |
| Choose it when | You are deploying a model to serve at scale | You already run inference servers and need one specific capability |

## The System

<DynamoOverview />

Select a box in the diagram to open that part's section.

A request enters through the **Frontend**. The **Router** sends it to the worker with the best mix of low load and reusable KV cache. **Inference engines** (vLLM, SGLang, TensorRT-LLM, or your own) run the model, in process or as a sidecar. **KV Cache Management** reuses KV cache across accelerator memory, host memory, and storage, **NIXL** moves it between accelerators and nodes, and **Model Loading and Fast Startup** gets new workers serving quickly. The **Planner** adds and removes workers to meet your Time To First Token (TTFT) and Inter-Token Latency (ITL) targets, and **Orchestration** runs them on Kubernetes with the Dynamo Operator and Grove, the scheduler that places a multi-pod deployment as one unit. Before you deploy, **Simulation** finds a configuration that fits your workload and hardware.

You do not have to make every choice yourself: on Kubernetes, a [DynamoGraphDeploymentRequest (DGDR)](../../kubernetes/auto-deployment/auto-deploy-with-dgdr.md) takes your model, workload, and latency targets and generates the deployment, including the engine.

## The Parts

Each card opens a section of this tab, in sidebar order.

<CardGroup cols={2}>
  <Card title="Concepts" icon="lightbulb" href="concepts/overview.md">
    The ideas the parts share: the life of a request, control loops, and the runtime planes.
  </Card>
  <Card title="Frontend" icon="door-open" href="modular-components/frontend/overview.md">
    The OpenAI-compatible HTTP entry point: preprocessing, tokenization, and tool-call and reasoning parsing.
  </Card>
  <Card title="Router" icon="route" href="modular-components/router/overview.md">
    How a worker is chosen for each request, and how to configure, extend, and run the router.
  </Card>
  <Card title="Engines" icon="server" href="modular-components/backends/overview.md">
    Run vLLM, SGLang, TensorRT-LLM, or your own engine, in process or as a sidecar, with disaggregation, multimodal, and speculative decoding.
  </Card>
  <Card title="KV Cache Management" icon="memory" href="kv-offload/overview.md">
    Reuse KV cache across accelerator memory, host memory, and storage, and fetch it from other workers.
  </Card>
  <Card title="NIXL" icon="right-left" href="modular-components/nixl/overview.mdx">
    The transfer library that moves KV blocks and other data between workers.
  </Card>
  <Card title="Model Loading and Fast Startup" icon="download" href="modular-components/model-express/fast-startup-overview.mdx">
    Download the model once, load weights faster, and restore initialized workers with Model Express, GPU Memory Service, and Dynamo Snapshot.
  </Card>
  <Card title="Planner and Profiler" icon="chart-line" href="modular-components/planner-and-profiler.md">
    Profile engine performance, then scale prefill and decode workers to meet TTFT and ITL targets.
  </Card>
  <Card title="Orchestration" icon="sitemap" href="modular-components/orchestration/overview.mdx">
    How the Dynamo Operator and Grove place and scale workers on Kubernetes.
  </Card>
  <Card title="Simulation" icon="flask" href="concepts/simulation/overview.md">
    Simulate a deployment and sweep configurations without GPUs.
  </Card>
  <Card title="Fault Tolerance" icon="shield-halved" href="concepts/fault-tolerance/overview.md">
    How Dynamo keeps serving through worker failures, shutdowns, disconnects, and overload.
  </Card>
  <Card title="Observability" icon="chart-line" href="concepts/observability/overview.mdx">
    What each process reports and how to use metrics, logs, and traces.
  </Card>
  <Card title="Advanced" icon="code" href="concepts/system-architecture/advanced-overview.md">
    How the components connect, and where to extend each part, including bringing your own engine.
  </Card>
</CardGroup>

To run observability and fault handling on a deployment, see [Observability](../../kubernetes/operations/observability.mdx) and [Fault Tolerance](../../kubernetes/fault-tolerance/introduction.md) in Operations. To simulate with DynoSim directly, see [DynoSim](../../cli/operations/simulation-with-dynosim/overview.md).

## Deploy It

To run the whole system, start in the Deployment tab. It takes you from an empty cluster, or one machine, to a running model, and then adds features such as KV-aware routing, disaggregated serving, and KV cache offloading one at a time.

<CardGroup cols={2}>
  <Card title="Deploy on Kubernetes" icon="rocket" href="../../kubernetes/getting-started/quickstart.mdx">
    Install the platform and serve a model on a Kubernetes cluster.
  </Card>
  <Card title="Run locally" icon="laptop" href="../../cli/getting-started/quickstart.mdx">
    Run Dynamo on one machine, with or without containers.
  </Card>
</CardGroup>
