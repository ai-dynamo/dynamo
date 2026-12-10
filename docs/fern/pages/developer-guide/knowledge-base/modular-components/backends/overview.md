---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Engines
subtitle: Dynamo runs vLLM, SGLang, TensorRT-LLM, or your own engine, and adds routing, scaling, and KV cache management around it
---

An engine runs the model. Dynamo runs vLLM, SGLang, TensorRT-LLM, or an engine you connect yourself, and adds everything around it: routing, disaggregated serving, KV cache management, autoscaling, and model loading. You keep the engine's own arguments.

You can let Dynamo pick the engine, or pick it yourself:

- **Let Dynamo pick.** On Kubernetes, a DynamoGraphDeploymentRequest (DGDR) with `backend: auto` (the default) picks the engine along with the rest of the configuration, such as parallelism and the number of workers. See [Let a DGDR Choose](choose-an-engine.mdx#let-a-dgdr-choose).
- **Pick one yourself**, based on your model and the features you need. See [Choose an Engine](choose-an-engine.mdx).

Changing between in-process engines later does not change how you route, scale, or monitor the deployment. Moving to a sidecar engine keeps routing the same, but sidecars do not support the Planner yet and have more limited observability; see [In-Process and Sidecar Engines](../../concepts/system-architecture/sidecar-backends.mdx).

An engine worker is an inference engine wrapped so the rest of Dynamo can use it: it registers with discovery, takes tokenized requests from the router, streams tokens back, and publishes KV events and load metrics.

## Start Here

Work through the section in this order:

1. **Run an engine.** Each engine runs in-process inside the Dynamo worker (the default, with every Dynamo feature) or as a stock server beside a CPU-only Dynamo sidecar (**Experimental.**). See [In-Process and Sidecar Engines](../../concepts/system-architecture/sidecar-backends.mdx).
2. **Choose an engine, or let a DGDR choose it.** See [Choose an Engine](choose-an-engine.mdx).
3. **Open your engine's page** for installation, a quick start, and its feature support: [vLLM](vllm/overview.md), [SGLang](sglang/overview.md), or [TensorRT-LLM](tensorrt-llm/overview.md).
4. **Add the features you need.** Each feature has one page with a tab per engine (below).

To run a sidecar, see [Deploy with a Sidecar Engine](../../../../kubernetes/model-deployment/deploy-with-a-sidecar-engine.mdx) on Kubernetes or [locally](../../../../local/model-deployment/deploy-with-a-sidecar-engine.mdx).

## Run an Engine

| Task | Page |
| --- | --- |
| Pick an engine, or let a DGDR pick | [Choose an Engine](choose-an-engine.mdx) |
| Move a deployment to another engine, keeping the frontend and routing | [Switch Engines](switch-engines.mdx) |

## Sidecar Engines

A sidecar engine is a stock vLLM, SGLang, or TensorRT-LLM server running beside a CPU-only Dynamo sidecar (**Experimental.**).

| Task | Page |
| --- | --- |
| Compare in-process and sidecar engines | [In-Process and Sidecar Engines](../../concepts/system-architecture/sidecar-backends.mdx) |
| Replace an in-process worker with a sidecar | [Move an Engine to a Sidecar](move-to-a-sidecar.mdx) |
| Deploy a sidecar engine | [On Kubernetes](../../../../kubernetes/model-deployment/deploy-with-a-sidecar-engine.mdx) or [locally](../../../../local/model-deployment/deploy-with-a-sidecar-engine.mdx) |

## Engine Guides

| Task | Page |
| --- | --- |
| Install vLLM, run a quick start, and check its feature support | [vLLM](vllm/overview.md) |
| Install SGLang, run a quick start, and check its feature support | [SGLang](sglang/overview.md) |
| Install TensorRT-LLM, run a quick start, and check its feature support | [TensorRT-LLM](tensorrt-llm/overview.md) |

## Features

| Feature | What it gives you | Page |
| --- | --- | --- |
| Disaggregation | Prefill and decode on separate workers, with the KV cache moved between them | [Disaggregation](disaggregation.mdx) |
| Conditional disaggregation | Selected requests run local prefill and decode on decode workers | [Conditional Disaggregation](../../../advanced-customizations/conditional-disaggregation.md) |
| Multimodal | Image, video, and audio inputs, encoder workers, and multimodal KV routing | [Multimodal](multimodal.mdx) |
| Speculative decoding | Draft models such as EAGLE3, through the engine's own support | [Speculative Decoding](../../../additional-resources/speculative-decoding/overview.mdx) |
| KV cache offloading | Each engine's own offloading (vLLM connectors, SGLang HiCache) and how the KV router works with it | [Engine KV Cache Offloading](kv-cache-offloading.mdx) |
| Observability | The same Dynamo worker metrics for every engine, next to the engine's own | [Engine Observability](observability.mdx) |
| Your own engine | Connect an engine Dynamo does not ship | [Bring Your Own Engine](../../../advanced-customizations/writing-custom-backends/custom-backend-overview.md) |

Which features each engine supports, such as disaggregated serving, KV-aware routing, and multimodal, is in [Feature Support](../../../../reference/general/compatibility.mdx#feature-support).

## Verify and Troubleshoot

| Task | Page |
| --- | --- |
| Check that a worker is up and registered | [Verify a Worker Registered](verify-a-worker.mdx) |
| Fix a worker that does not start or register | [Troubleshoot Worker Startup](troubleshoot-worker-startup.mdx) |

## Bring Your Own Engine

Before writing code, check whether a [sidecar](../../concepts/system-architecture/sidecar-backends.mdx) already covers your engine. To connect an engine Dynamo does not ship, write a worker: see [Bring Your Own Engine](../../../advanced-customizations/writing-custom-backends/custom-backend-overview.md).

## Other Engines

Triton serves non-LLM models (TensorRT, ONNX Runtime, PyTorch, Python) over KServe gRPC: see [Triton](triton/overview.md). Mocker simulates an engine without GPUs, for testing and simulation: see [Mocker](mocker/mocker-engine-architecture.md).

## Advanced: Use It Without the Rest of Dynamo

An engine worker exists to connect an engine to Dynamo, so it has no standalone use: without Dynamo, run the engine directly. To run a stock engine server with the Dynamo frontend and router, use a [sidecar](../../concepts/system-architecture/sidecar-backends.mdx). For the interfaces a worker must provide, see [How Components Connect](../../concepts/system-architecture/how-components-connect.md).
