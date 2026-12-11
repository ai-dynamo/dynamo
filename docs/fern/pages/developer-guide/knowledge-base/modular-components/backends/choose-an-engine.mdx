---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Choose an Engine
subtitle: Let a DynamoGraphDeploymentRequest pick the engine that meets your targets, or pick vLLM, SGLang, or TensorRT-LLM yourself
---

You can let Dynamo pick the engine, or pick it yourself. Dynamo runs the same frontend, routing, and KV cache management around every engine, so the choice is about the model and the features you need, not about the rest of the deployment. You can change it later with [Switch Engines](switch-engines.mdx).

- **Let Dynamo pick.** On Kubernetes, a DynamoGraphDeploymentRequest (DGDR) picks the engine along with the rest of the configuration. `backend: auto` is the default, so a DGDR that does not name an engine already does this. See [Let a DGDR Choose](#let-a-dgdr-choose).
- **Pick one yourself.** See [Choose It Yourself](#choose-it-yourself).

## Let a DGDR Choose

On Kubernetes, a DGDR's `backend` field accepts `auto`, `vllm`, `sglang`, or `trtllm`, and `auto` is the default.

```yaml
spec:
  model: Qwen/Qwen3-0.6B
  backend: auto
```

With `backend: auto` and the default `rapid` search strategy, the profiler uses AISim (formerly AIConfigurator) to simulate configurations for each engine it supports on your model and GPU, and the DGD it generates uses the engine of the best configuration. It picks vLLM instead in two cases:

- AISim supports none of the engines for your model and GPU, so the profiler falls back to a configuration sized from memory alone.
- The DGDR enables the Planner, so the profiler sizes a deployment for autoscaling.

The `thorough` search strategy, which benchmarks configurations on real GPUs, rejects `backend: auto`: set a concrete engine. To write a DGDR, see [Auto Deploy with DGDR](../../../../kubernetes/auto-deployment/auto-deploy-with-dgdr.md); for how the profiler searches and picks, see the [Profiler Guide](../profiler/profiler-guide.md#search-strategies).

## Choose It Yourself

| Engine | Use it for | Start here |
| --- | --- | --- |
| **vLLM** | vLLM models and features, including KV connectors such as LMCache and FlexKV | [vLLM](vllm/overview.md) |
| **SGLang** | SGLang models and features, including HiCache with Mooncake for shared KV cache | [SGLang](sglang/overview.md) |
| **TensorRT-LLM** | TensorRT-LLM models and features | [TensorRT-LLM](tensorrt-llm/overview.md) |
| **Triton** | Non-LLM models (TensorRT, ONNX Runtime, PyTorch, Python) served over KServe gRPC | [Triton](triton/overview.md) |
| **Mocker** | Testing and simulation without GPUs | [Mocker](mocker/mocker-engine-architecture.md) |

Which Dynamo features each engine supports, such as disaggregated serving, KV-aware routing, multimodal input, and speculative decoding, and how those features combine, is in [Feature Support](../../../../reference/general/compatibility.mdx#feature-support). Check it for the features you need before you choose.

Each engine runs in-process inside the Dynamo worker by default, or as a stock server beside a Dynamo sidecar. See [In-Process and Sidecar Engines](../../concepts/system-architecture/sidecar-backends.mdx).

## Next Steps

- Run the engine you chose: its page under Engines in the sidebar, or [Deploy a Model](../../../../kubernetes/model-deployment/deploy-with-dgd.md) on Kubernetes.
- Change engines later without touching the frontend: [Switch Engines](switch-engines.mdx).
- Add the features you need: [Disaggregation](disaggregation.mdx), [Multimodal](multimodal.mdx), [Speculative Decoding](../../../additional-resources/speculative-decoding/overview.mdx).
