---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: vLLM
---

Dynamo vLLM integrates [vLLM](https://github.com/vllm-project/vllm) engines into Dynamo's distributed runtime, enabling disaggregated serving, KV-aware routing, and request cancellation while maintaining full compatibility with vLLM's native engine arguments. Dynamo leverages vLLM's native KV cache events, NIXL-based transfer mechanisms, and metric reporting to enable KV-aware routing and P/D disaggregation.

## Features in Dynamo

Each feature page covers every engine; open its vLLM tab. For every flag Dynamo adds, see the [Reference Guide](reference-guide.md).

| Feature | What it gives you | Page |
| --- | --- | --- |
| Disaggregation | Prefill and decode on separate workers | [Disaggregation](../disaggregation.mdx) |
| Multimodal | Image and video inputs; audio is experimental | [Multimodal](../multimodal.mdx) |
| Speculative decoding | Draft models through the engine's own support | [Speculative Decoding](../../../../additional-resources/speculative-decoding/overview.mdx) |
| KV cache offloading | Keep KV cache in host memory or storage | [Engine KV Cache Offloading](../kv-cache-offloading.mdx) |
| Observability | Dynamo worker metrics next to the engine's own | [Engine Observability](../observability.mdx) |

Guides that apply only to vLLM:

| Feature | What it gives you | Page |
| --- | --- | --- |
| vLLM-Omni disaggregated serving | Split vLLM-Omni pipeline stages across workers | [vLLM-Omni Disaggregated Serving](vllm-omni-disaggregated-serving.md) |
| Chat processor | vLLM's tokenizer, chat templates, and parsers in the frontend, in place of the default preprocessor | [Chat Processor](chat-processor.md) |

Which features combine with which is in the [Feature Support Matrix](#feature-support-matrix) below.

## Run as a Sidecar

**Experimental.** The sidecar path runs the Dynamo worker outside vLLM and connects
through vLLM's native gRPC API. It keeps vLLM's native server and argument
surface while separating Dynamo and engine dependencies. See
[In-Process and Sidecar Engines](../../../concepts/system-architecture/sidecar-backends.mdx) for current readiness and launch examples.

## Installation

### Install Latest Release

We recommend using [uv](https://github.com/astral-sh/uv) to install:

```bash
uv venv --python 3.12 --seed
uv pip install "ai-dynamo[vllm]"
```

This installs Dynamo with the compatible vLLM version.

---

### Container

We have public images available on [NGC Catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/collections/ai-dynamo/artifacts):

```bash
docker pull nvcr.io/nvidia/ai-dynamo/vllm-runtime:<version>
./container/run.sh -it --framework VLLM --image nvcr.io/nvidia/ai-dynamo/vllm-runtime:<version>
```

<Accordion title="Build from source">

```bash
python container/render.py --framework vllm --output-short-filename
docker build -f container/rendered.Dockerfile -t dynamo:latest-vllm .
```

```bash
./container/run.sh -it --framework VLLM [--mount-workspace]
```

</Accordion>

### Development Setup

For development, use the [devcontainer](https://github.com/ai-dynamo/dynamo/tree/main/.devcontainer) which has all dependencies pre-installed.

## Feature Support Matrix

| Feature | Status | Notes |
|---------|--------|-------|
| [**Disaggregated Serving**](../../../concepts/system-architecture/disaggregated-serving.md) | ✅ | Prefill/decode separation with NIXL KV transfer |
| [**KV-Aware Routing**](../../router/overview.md) | ✅ | |
| [**SLA-Based Planner**](../../planner/planner-guide.md) | ✅ | |
| [**LMCache**](../../../../../cli/kv-cache-offloading/overview.mdx) | ✅ | CUDA 12.9 and arm64/aarch64 containers may require building LMCache from source |
| [**FlexKV**](../../../../../cli/kv-cache-offloading/overview.mdx) | ✅ | Requires a separate FlexKV build |
| [**Multimodal Support**](../multimodal.mdx) | ✅ | Image, video, and audio input; generation via vLLM-Omni |
| [**Observability**](../observability.mdx) | ✅ | Metrics and monitoring |
| **WideEP** | ✅ | Support for DeepEP |
| **DP Rank Routing** | ✅ | [Hybrid load balancing](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/?h=external+dp#hybrid-load-balancing) via external DP rank control |
| [**LoRA**](../../../../../cli/operations/lora-adapters.md) | ✅ | Dynamic loading/unloading from `file://`, `s3://`, and `hf://` sources; adapter-aware KV routing |
| **GB200 Support** | ✅ | Container functional on main |

> [!NOTE]
> vLLM LoRA support applies to generative workers. `--enable-lora` cannot be combined with `--endpoint-types realtime` or `--classify-worker`; embedding and other pooling workers do not expose the LoRA lifecycle endpoints.

## Feature Interactions

vLLM offers the broadest feature coverage in Dynamo, with full support for disaggregated serving, KV-aware routing, LoRA adapters, and multimodal inference including video and audio. The matrix below shows which feature pairs are validated to work together.

**Legend:** ✅ Supported &nbsp;|&nbsp; 🚧 Work in Progress / Experimental / Limited

| Feature | Disaggregated Serving | KV-Aware Routing | SLA-Based Planner | Multimodal | Request Migration | Request Cancellation | LoRA | Tool Calling | Speculative Decoding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Disaggregated Serving** | — | | | | | | | | |
| **KV-Aware Routing** | ✅ | — | | | | | | | |
| **SLA-Based Planner** | ✅ | ✅ | — | | | | | | |
| **Multimodal** | ✅ | ✅<sup>1</sup> | — | — | | | | | |
| **Request Migration** | ✅ | ✅ | ✅ | ✅ | — | | | | |
| **Request Cancellation** | ✅ | ✅ | ✅ | ✅ | ✅ | — | | | |
| **LoRA** | ✅ | ✅<sup>2</sup> | — | — | ✅ | ✅ | — | | |
| **Tool Calling** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — | |
| **Speculative Decoding** | ✅ | ✅ | — | — | ✅ | ✅ | — | ✅ | — |

> **Notes:**
> 1. **Multimodal + KV-Aware Routing**: Image-aware KV routing is supported in the documented vLLM paths. The default Rust frontend path supports model families handled by `llm-multimodal`; the Python chat-processor path delegates to vLLM's multimodal processor. ([Source](../../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md))
> 2. **KV-Aware LoRA Routing**: vLLM supports routing requests based on LoRA adapter affinity.
> 3. **Audio Support**: vLLM supports audio models like Qwen2-Audio (experimental). ([Source](../multimodal.mdx))
> 4. **Video Support**: vLLM supports video input with frame sampling. ([Source](../multimodal.mdx))
> 5. **Speculative Decoding**: Eagle3 support documented. ([Source](../../../../additional-resources/speculative-decoding/overview.mdx))

## Quick Start

Start infrastructure services for local development:

```bash
docker compose -f dev/docker-compose.yml up -d
```

Launch an aggregated serving deployment:

```bash
cd $DYNAMO_HOME/examples/backends/vllm
bash launch/agg.sh
```

> **Running launch scripts standalone.** The `launch/*.sh` scripts expect etcd and NATS to be reachable on localhost. Bring them up first (run from the repo root, or use the absolute path shown):
>
> ```bash
> docker compose -f "$DYNAMO_HOME/dev/docker-compose.yml" up -d
> ```
>
> Then run the launch script. Without these, workers register but the frontend cannot discover them and requests hang.

## Next Steps

- **[Reference Guide](reference-guide.md)**: Configuration, arguments, and operational details
- **[Examples](../../../../../recipes/cli-templates/vllm.mdx)**: Local deployment launch scripts
- **[KV Cache Offloading](../kv-cache-offloading.mdx)**: LMCache and FlexKV integrations
- **[Observability](../observability.mdx)**: Metrics and monitoring
- **[vLLM-Omni](../../../../../use-cases/diffusion/overview.md#install-the-backend)**: Image, video, and speech generation
- **[Kubernetes Deployment](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/vllm/deploy/README.md)**: Kubernetes deployment guide
- **[vLLM Documentation](https://docs.vllm.ai/en/stable/)**: Upstream vLLM serve arguments
