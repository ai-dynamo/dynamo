---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Model Deployment
subtitle: Create and configure a DynamoGraphDeployment to serve a model on Kubernetes.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

A **DynamoGraphDeployment (DGD)** is the Kubernetes entry point for serving a model
with Dynamo. It defines the frontend and model workers, their images and resources,
and how requests flow through the inference graph. When you apply a DGD, the Dynamo
operator creates and manages the underlying Kubernetes workloads and services.

The DGD is the deployment artifact that ultimately serves traffic, regardless of
whether you start from a tuned manifest, copy a template, generate one, or write the
resource directly.

## Create a DGD

Choose the starting point that best matches your model, hardware, and desired level
of control.

<CardGroup cols={2}>
  <Card title="Start from a Recipe" icon="regular book-open" href="../../recipes/model-recipes/overview.mdx">
    Use a tuned DGD manifest when a recipe matches your model, backend, GPU, and serving topology.
  </Card>
  <Card title="Copy a Backend Template" icon="regular copy" href="../../recipes/kubernetes-templates/dgd/vllm.mdx">
    Start from an aggregated, disaggregated, or multinode manifest for [vLLM](../../recipes/kubernetes-templates/dgd/vllm.mdx), [SGLang](../../recipes/kubernetes-templates/dgd/sglang.mdx), or [TensorRT-LLM](../../recipes/kubernetes-templates/dgd/tensorrt-llm.mdx).
  </Card>
  <Card title="Auto Deployment" icon="regular wand-magic-sparkles" href="../auto-deployment/overview.mdx">
    Learn when to use DGDR and how the Profiler and Planner generate and operate a DGD, or [generate a DGD with AISim](../auto-deployment/aisimulate-dgd.mdx) from an offline recommendation.
  </Card>
  <Card title="Write a DGD Directly" icon="regular pen-to-square" href="deploy-with-dgd.md">
    Define components, parallelism, replicas, and Kubernetes settings for full control over the deployment.
  </Card>
</CardGroup>

To run each worker as a sidecar beside a stock engine image, see [Sidecar Backends](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx). To convert an existing DGD, see [Migrate to Sidecar Backends](migrate-to-sidecar-backends.md).

## Choose a Deployment Topology

Start with aggregated serving when one worker can handle both prompt processing and
token generation. For more demanding models and workloads, use these guides to split,
size, or distribute the deployment.

<CardGroup cols={3}>
  <Card title="Disaggregated Serving" icon="regular arrows-split-up-and-left" href="../disaggregated-serving/overview.md">
    Run prefill and decode in separate worker pools so you can size and scale each phase independently.
  </Card>
  <Card title="Size with AIConfigurator" icon="regular ruler-combined" href="../disaggregated-serving/sizing-with-aiconfigurator.mdx">
    Evaluate parallelism and replica configurations against your hardware and latency target.
  </Card>
  <Card title="Multinode Orchestration" icon="regular network-wired" href="../installation/multinode-orchestration.md">
    Install a gang scheduler for workers that span Kubernetes nodes.
  </Card>
</CardGroup>

## Run the Engine as a Sidecar

By default the engine runs inside the Dynamo worker. To run a stock vLLM, SGLang, or
TensorRT-LLM server instead, with Dynamo beside it in a sidecar,
see [Deploy with a Sidecar Engine](deploy-with-a-sidecar-engine.mdx). To compare the two,
see [In-Process and Sidecar Engines](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx).
