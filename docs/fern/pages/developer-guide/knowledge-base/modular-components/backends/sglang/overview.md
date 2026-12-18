---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: SGLang
subtitle: SGLang engines run in Dynamo's distributed runtime with disaggregated serving, KV-aware routing, and request cancellation.
---

## Use the Latest Release

We recommend using the [latest stable release](https://github.com/ai-dynamo/dynamo/releases/latest) of Dynamo to avoid breaking changes.

---

Dynamo SGLang integrates [SGLang](https://github.com/sgl-project/sglang) engines into Dynamo's distributed runtime, enabling disaggregated serving, KV-aware routing, and request cancellation while maintaining full compatibility with SGLang's native engine arguments. It supports LLM inference, embedding models, multimodal vision models, and diffusion-based generation (LLM, image, video).

## Features in Dynamo

Each feature page covers every engine; open its SGLang tab. For every flag Dynamo adds, see the [Reference Guide](reference-guide.md).

| Feature | What it gives you | Page |
| --- | --- | --- |
| Disaggregation | Prefill and decode on separate workers | [Disaggregation](../disaggregation.mdx) |
| Multimodal | Image and video inputs | [Multimodal](../multimodal.mdx) |
| Speculative decoding | Draft models through the engine's own support | [Speculative Decoding](../../../../additional-resources/speculative-decoding/overview.mdx) |
| KV cache offloading | Keep KV cache in host memory or storage | [Engine KV Cache Offloading](../kv-cache-offloading.mdx) |
| Observability | Dynamo worker metrics next to the engine's own | [Engine Observability](../observability.mdx) |

Guides that apply only to SGLang:

| Feature | What it gives you | Page |
| --- | --- | --- |
| Chat processor | SGLang's tokenizer, chat templates, and parsers in the frontend, in place of the default preprocessor | [Chat Processor](chat-processor.md) |
| Agents | Priority scheduling and session identity for multi-turn agentic serving | [Agents on SGLang](agents-on-sglang.md) |

Which features combine with which is in the [Feature Support Matrix](#feature-support-matrix) below.

## Run as a Sidecar

The sidecar path runs the Dynamo worker outside SGLang and
connects to SGLang's Rust server (`SGLANG_RUST_SERVER=1`) over native gRPC. It
keeps SGLang's argument surface while separating Dynamo and engine dependencies. See
[In-Process and Sidecar Engines](../../../concepts/system-architecture/sidecar-backends.mdx) for current readiness and launch examples.

## Prerequisites

- **CUDA toolkit headers** for bare-metal builds (e.g. `nvcc`, `cuda_runtime.h`). See [CUDA Requirements](../../../../../cli/installation/install-dynamo.mdx#system-requirements). Not required when running the pre-built `sglang-runtime` container.
- **`HF_TOKEN`** for gated models. Export it on every node that pulls the model weights, and accept the model license on the Hugging Face model page before launch:

  ```bash
  export HF_TOKEN=hf_...
  ```

## Installation

### Install Latest Release

We recommend using [uv](https://github.com/astral-sh/uv) to install:

```bash
uv venv --python 3.12 --seed
uv pip install --prerelease=allow "ai-dynamo[sglang]"
```

This installs the latest stable release of Dynamo with the compatible SGLang version.

### Install for Development

<Accordion title="Development installation in a virtual environment (recommended)">
Requires Rust and the CUDA toolkit (`nvcc`).

```bash
# install dynamo
uv venv --python 3.12 --seed
uv pip install 'maturin[patchelf]' nixl
cd $DYNAMO_HOME/lib/bindings/python
maturin develop --uv
cd $DYNAMO_HOME
uv pip install -e .
# install sglang
git clone https://github.com/sgl-project/sglang.git
# you can optionally checkout any sglang branch
cd sglang && uv pip install -e "python"
```

[Maturin](https://github.com/PyO3/maturin) is the Rust-Python bindings build tool. The `patchelf` extra lets maturin patch native extension library paths during the build.

This is the ideal way for agents to develop. You can provide the path to both repos and the virtual environment and have it rerun these commands as it makes changes
</Accordion>

### Docker

Two paths are supported. Pick the one that matches how you plan to develop.

> [!NOTE]
> The CUDA `runtime` build target excludes `easydict`. If a model's remote Python code imports it, add `easydict` to a custom image before loading that model with `--trust-remote-code`.

#### Pre-built Dynamo SGLang container (recommended)

Pull and launch the published `sglang-runtime` image from NGC. See [release artifacts](../../../../../reference/general/release-artifacts.mdx) for the current tag and CUDA variants.

```bash
docker run --gpus all -it --rm \
    --network host --shm-size=10G \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --ulimit nofile=65536:65536 \
    --cap-add CAP_SYS_PTRACE --ipc host \
    -v $HOME/.cache/huggingface:/home/dynamo/.cache/huggingface \
    nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.7.1
```

Mount the host Hugging Face cache (`-v $HOME/.cache/huggingface:/home/dynamo/.cache/huggingface`) so each container restart doesn't re-download model weights. The container runs as user `dynamo` (UID 1000), which is why the in-container path is `/home/dynamo/.cache/huggingface`.

#### Build from source inside upstream SGLang container

Pull and launch the upstream SGLang image, then build Dynamo from source inside it:

```bash
docker run --gpus all -it --rm \
    --network host --shm-size=10G \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --ulimit nofile=65536:65536 \
    --ipc host \
    lmsysorg/sglang:v{sglang_version}
```

Install build dependencies and Rust inside the container:

```bash
apt-get update -qq && apt-get install -y -qq \
    build-essential libclang-dev curl git > /dev/null 2>&1

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

pip install maturin[patchelf]
```

Clone and build Dynamo:

```bash
cd /sgl-workspace/
git clone https://github.com/ai-dynamo/dynamo.git
cd dynamo

cd lib/bindings/python/
maturin build -o /tmp
pip install /tmp/ai_dynamo_runtime*.whl

cd /sgl-workspace/dynamo/
pip install -e .
```

## Feature Support Matrix

| Feature | Status | Notes |
|---------|--------|-------|
| [**Disaggregated Serving**](../../../concepts/system-architecture/disaggregated-serving.md) | ✅ | Prefill/decode separation with NIXL KV transfer |
| [**KV-Aware Routing**](../../router/overview.md) | ✅ | |
| [**SLA-Based Planner**](../../planner/planner-guide.md) | ✅ | |
| [**Multimodal Support**](../multimodal.mdx) | ✅ | Image and video via EPD, EP/D, E/PD, and E/P/D patterns |
| [**Diffusion Models**](../../../../../use-cases/diffusion/workflows/text-to-image.md) | ✅ | LLM diffusion, image, and video generation |
| [**Request Cancellation**](../../../concepts/fault-tolerance/request-cancellation-architecture.md) | ✅ | Aggregated full; disaggregated decode-only |
| [**LoRA**](../../../../../cli/operations/lora-adapters.md) | 🚧 | **Experimental.** Dynamic loading and aggregated serving are validated; unloading is implemented but not end-to-end tested; disaggregated serving is not end-to-end validated |
| [**Graceful Shutdown**](../../../../../kubernetes/fault-tolerance/graceful-shutdown.md) | ✅ | Discovery unregister + grace period |
| [**Observability**](../observability.mdx) | ✅ | Metrics, tracing, and Grafana dashboards |

## Feature Interactions

SGLang is optimized for high-throughput serving with fast primitives, providing robust support for disaggregated serving, KV-aware routing, and request migration. The matrix below shows which feature pairs are validated to work together.

**Legend:** ✅ Supported &nbsp;|&nbsp; 🚧 Work in Progress / Experimental / Limited

| Feature | Disaggregated Serving | KV-Aware Routing | SLA-Based Planner | Multimodal | Request Migration | Request Cancellation | LoRA | Tool Calling | Speculative Decoding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Disaggregated Serving** | — | | | | | | | | |
| **KV-Aware Routing** | ✅ | — | | | | | | | |
| **SLA-Based Planner** | ✅ | ✅ | — | | | | | | |
| **Multimodal** | ✅<sup>2</sup> | ✅<sup>1</sup> | — | — | | | | | |
| **Request Migration** | ✅ | ✅ | ✅ | ✅ | — | | | | |
| **Request Cancellation** | 🚧<sup>3</sup> | ✅ | ✅ | 🚧 | ✅ | — | | | |
| **LoRA** | 🚧<sup>4</sup> | 🚧<sup>4</sup> | — | 🚧 | 🚧 | 🚧 | — | | |
| **Tool Calling** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🚧 | — | |
| **Speculative Decoding** | ✅ | ✅ | — | — | ✅ | — | 🚧 | ✅ | — |

> **Notes:**
> 1. **Multimodal + KV-Aware Routing**: Media-aware routing requires matching legacy routing tokens or the [routing-label and request-namespace prerequisites](../multimodal.mdx#routing-labels). Wide-token builds lacking the complete interface exclude media blocks from predicted overlap; on engines that scope the whole request by media, the leading text cannot match either. Requests still run with this routing fallback. See [SGLang Multimodal KV Routing](../multimodal.mdx#multimodal-kv-routing) for build requirements and supported models.
> 2. **Multimodal Patterns**: Supports aggregated **EPD**, native disaggregated **EP/D** (prefill encodes, decode reprocesses the media metadata), and encode-worker **E/PD** and **E/P/D** patterns. ([Source](../multimodal.mdx))
> 3. **Request Cancellation**: Cancellation during the remote prefill phase is not supported in disaggregated mode. ([Source](../../../concepts/fault-tolerance/request-cancellation-architecture.md))
> 4. **LoRA**: Dynamic adapter loading, discovery, and aggregated inference have pre-merge end-to-end coverage. Unloading is implemented but not exercised by an end-to-end test. Prefill/decode registration has unit coverage, but disaggregated LoRA and feature pairings such as KV-aware routing have not been validated end to end. ([Source](../../../../../cli/operations/lora-adapters.md))
> 5. **Speculative Decoding**: EAGLE3 support documented. ([Source](../../../../additional-resources/speculative-decoding/overview.mdx))

## Quick Start

### Python / CLI Deployment

Start infrastructure services for local development:

```bash
docker compose -f dev/docker-compose.yml up -d
```


Launch an aggregated serving deployment:

```bash
cd $DYNAMO_HOME/examples/backends/sglang
./launch/agg.sh
```

Verify the deployment:

```bash
curl localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Explain why Roger Federer is considered one of the greatest tennis players of all time"}],
    "stream": true,
    "max_tokens": 30
  }'
```
### Disaggregated Serving

Launch a disaggregated Qwen3-0.6B deployment (smallest model, useful for plumbing validation):

```bash
cd $DYNAMO_HOME/examples/backends/sglang
./launch/disagg.sh
```

> **Performance caveat:** Qwen3-0.6B is small enough that the disaggregated pathway is dominated by transport overhead and will often look slower than aggregated. Use it for plumbing validation, not benchmarks. Switch to Qwen3-32B-FP8 or larger for realistic disagg numbers.

### Thinking Token Budgets

Send a root-level `thinking_token_budget` on chat or Responses requests to limit reasoning tokens. Dynamo forwards it to SGLang's `sampling_params.custom_params.thinking_budget`; it does not configure a custom logit processor. Omit the field to keep the engine default. A budget is optional with `--enable-strict-thinking`, and a request that disables thinking ignores the budget.

Start token-generation workers with `--enable-strict-thinking` and a compatible `--reasoning-parser` (for example, `qwen3`). The parser must support SGLang's strict-thinking token filter, either through excluded tokens or a non-negative `SGLANG_MAX_THINK_TOKENS` engine default. Keep tokenizer initialization enabled; `--skip-tokenizer-init` is incompatible with this feature. Apply these settings to both prefill and decode workers in a disaggregated deployment. Diffusion workers do not support thinking token budgets.

> [!WARNING]
> The multimodal launch scripts `agg_vision.sh`, `multimodal_epd.sh`, and `multimodal_disagg.sh` currently use `--skip-tokenizer-init`. Their defaults cannot enforce thinking token budgets. Removing that flag and configuring strict thinking with a compatible reasoning parser are prerequisites; budget enforcement with those multimodal examples has not been validated end to end.

### Multi-Node TP

SGLang supports multi-node tensor parallelism via the native `--dist-init-addr`, `--nnodes`, and `--node-rank` flags. See [SGLang server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments) for the canonical reference; the same flags work with `python -m dynamo.sglang`. For a Kubernetes deployment example, see [`disagg-multinode.yaml`](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/sglang/deploy/disagg-multinode.yaml).

### Kubernetes Deployment

You can deploy SGLang with Dynamo on Kubernetes using a `DynamoGraphDeployment`. For more details, see the [SGLang Kubernetes Deployment Guide](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/sglang/deploy).

## Next Steps

- **[Reference Guide](reference-guide.md)**: Worker types, architecture, and configuration
- **[Examples](../../../../../recipes/cli-templates/sglang.mdx)**: Local deployment launch scripts
- **[Disaggregation](../disaggregation.mdx)**: P/D architecture and KV transfer details
- **Diffusion**: [image](../../../../../use-cases/diffusion/workflows/text-to-image.md), [video](../../../../../use-cases/diffusion/workflows/text-to-video.md), and [language](../../../../../use-cases/diffusion/workflows/text-to-text-llm-diffusion.md) diffusion models
- **[Observability](../observability.mdx)**: Metrics, tracing, and Grafana dashboards
- **[Deploying SGLang with Dynamo on Kubernetes](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/sglang/deploy)**: Kubernetes deployment guide
