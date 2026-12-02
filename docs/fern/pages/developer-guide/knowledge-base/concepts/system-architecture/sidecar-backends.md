---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Sidecar Backends
subtitle: Run Dynamo beside a stock inference engine through its native gRPC API.
---

A Dynamo sidecar runs beside the inference engine process. It registers the
engine with Dynamo discovery, forwards engine events into the Dynamo event
plane, and serves requests from the Dynamo frontend by calling the engine's
native gRPC API.

## Backend Support Matrix

**Legend:** Supported = available through the sidecar; Limited = available with restrictions; Engine-configured = enabled in the native engine; No = unavailable. See the linked backend support notes for details.

| Capability | [vLLM](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/SUPPORT_NOTES.md#vllm) | [SGLang](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/SUPPORT_NOTES.md#sglang) | [TensorRT-LLM](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/SUPPORT_NOTES.md#tensorrt-llm) |
|---|---|---|---|
| Text generation, streaming, and cancellation | Supported | Supported | Supported |
| Tool calling through the Dynamo frontend | Supported | Supported | Supported |
| Disaggregated prefill/decode serving | Supported | Supported | Supported |
| KV-aware routing | Supported | Supported | Supported |
| Multimodal input | Supported: image, video, audio | Supported: image, video, audio | Images, video, and engine-advertised audio |
| Separate multimodal encoder workers | Supported | No | Experimental: images, requires a compatible native encoder build |
| LoRA adapters | Supported | No | No |
| Structured output and logprobs | Supported | Supported | Supported: no prompt logprobs |
| Embedding endpoints | No | No | No |
| Runtime weight updates and sleep/wake controls | Limited | No | No |

### Deployment

| Capability | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| Kubernetes single-node deployment | Supported | Supported | Supported |
| Kubernetes multinode deployment | Supported | Supported | Supported |

### Operations and Recovery

| Capability | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| Observability: metrics, logs, and tracing | Limited | Limited | Limited |
| SLA-based planner and autoscaling | No | No | No |
| Native engine cache offloading | Engine-configured | Engine-configured | Engine-configured |
| GPU Memory Service (GMS) | Requires separate integration | Requires separate integration | Requires separate integration |
| Checkpoint/restore | Requires separate integration | Requires separate integration | Requires separate integration |
| Shadow-engine failover | Requires separate integration | Requires separate integration | Requires separate integration |
| In-flight request migration | Supported: opt-in token replay | Supported: opt-in token replay | Supported: opt-in token replay |
| Graceful shutdown and draining | Limited: bounded drain | Limited: bounded drain | Limited: bounded drain |
| Speculative decoding | Engine-configured | Engine-configured | Engine-configured |

For engine-version requirements and launch examples, see [vLLM](../../modular-components/backends/vllm/sidecar.md), [SGLang](../../modular-components/backends/sglang/sidecar.md), and [TensorRT-LLM](../../modular-components/backends/tensorrt-llm/sidecar.md).

### Protocol Versions

Each sidecar talks to its engine through a public, versioned gRPC contract:

| Engine | Engine gRPC server | Proto package | Rust crate |
|---|---|---|---|
| vLLM | `vllm-rs` | `vllm` (`Inference`, `Control`) | [`vllm-proto`](https://crates.io/crates/vllm-proto) |
| SGLang | Rust server (`SGLANG_RUST_SERVER=1`) | `sglang.api.v1` | [`sglang-api-types`](https://crates.io/crates/sglang-api-types) |
| TensorRT-LLM | OpenEngine | `openengine.v1` | None yet; Dynamo vendors the `.proto` files from [OpenEngine v0.1.0](https://github.com/ai-dynamo/openengine/tree/b5f2bd93721f7b888d3e2440679e0ae7012939d1/proto/openengine/v1) |

The proto crates are versioned independently of engine releases and follow
[semantic versioning](https://semver.org/). Because protobuf ignores unknown
fields, a sidecar can serve an engine on an older or newer proto version. A
feature added in a newer proto works only when both sides have it; the vLLM
sidecar reads the engine's `ServerInfo.proto_version` and rejects a request
that needs a newer schema than the engine reports, for example
`max_thinking_tokens`, which needs `vllm-proto` 0.6.0 or later.

Proto version built into each Dynamo sidecar:

| Dynamo | vLLM sidecar | SGLang sidecar | TensorRT-LLM sidecar |
|---|---|---|---|
| `main` (1.8.0 in development) | `vllm-proto` 0.6.0 | `sglang-api-types` 0.1.1 (`sglang.api.v1`) | OpenEngine v0.1.0 |
| 1.7.0 | `vllm-proto` 0.6.0 | Vendored `sglang.runtime.v1` | OpenEngine v0.1.0 |
| 1.6.0 to 1.6.2 | `vllm-proto` 0.3.0 | Vendored `sglang.runtime.v1` | OpenEngine v0.1.0 |

Proto version served by each engine release:

| vLLM | `vllm-proto` |
|---|---|
| v0.34.0 | 0.7.0 (not yet published to crates.io) |
| v0.33.0 | 0.6.0 |
| v0.32.0 | 0.5.0 |
| v0.31.0 | 0.4.0 |
| v0.30.0 | 0.2.0 |

| SGLang | API |
|---|---|
| `lmsysorg/sglang:dev` | `sglang.api.v1`, `sglang-api-types` 0.1.1 |
| v0.5.23 | `sglang.api.v1`, `sglang-api-types` 0.1.0 |
| v0.5.16 to v0.5.22 | `sglang.runtime.v1` (Dynamo 1.7.0 and earlier sidecars) |

| TensorRT-LLM | API |
|---|---|
| `1.4.0a0` nightlies | OpenEngine v0.1.0; KV-aware routing needs `1.4.0a0.dev202610180820` or later |

## Architecture

![Dynamo Sidecar architecture. A client sends OpenAI-compatible HTTP to the Dynamo Frontend, which tokenizes, routes, and sends token IDs over the request plane to the Dynamo Sidecar.](../../../../../assets/img/sidecar-architecture.svg)

The frontend and router discover sidecars and send requests to them over the
Dynamo request plane. Each sidecar converts requests to the engine's native gRPC
API and streams responses back.

## Responsibilities

| Layer | Responsibility |
|---|---|
| Dynamo frontend and router | OpenAI-compatible API, preprocessing, and routing to sidecars |
| Dynamo sidecar | Engine registration and discovery, request forwarding over native gRPC, and event forwarding |
| Inference engine | Native gRPC request serving, scheduling, sampling, token generation, KV cache, and GPU execution |

## Container Packaging

The sidecar Dockerfile builds all four engine-specific sidecar executables into
one CPU-only image. Deployments select an engine by setting the container
`command`:

| Engine | Container command |
|---|---|
| vLLM | `dynamo-vllm-sidecar` |
| SGLang | `dynamo-sglang-sidecar` |
| TensorRT-LLM | `dynamo-trtllm-sidecar` |
| LPX | `dynamo-lpx-sidecar` |

The image's default entrypoint, `dynamo-sidecar`, maps the short names `vllm`,
`sglang`, `trtllm`, and `lpx` onto those executables. It is a convenience for ad-hoc
`docker run`; the deployment manifests override it with `command`. The inference
engine remains in a separate GPU container, so the sidecar image does not
include vLLM, SGLang, TensorRT-LLM, LPX engines, CUDA, or engine-specific Python
dependencies. The image runs as the non-root `dynamo` user with numeric user ID
`1000` and declares port `9090` for Dynamo system endpoints, so Kubernetes can
enforce `runAsNonRoot`.

The sidecar image is published to NGC for each release, starting with 1.6.0:

```bash
docker pull nvcr.io/nvidia/ai-dynamo/dynamo-sidecar:<version>  # 1.6.0 or later
```

To build it from source instead, run from the repository root with the
[sidecar Dockerfile](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/Dockerfile):

```bash
docker build -f lib/sidecar/Dockerfile -t dynamo-sidecar:1.6.0-dev .
```

## Pod Layout

The engine and sidecar share one worker pod. The engine is the `main`
container; the sidecar is a
[native sidecar](https://kubernetes.io/docs/concepts/workloads/pods/sidecar-containers/):
an init container named `runtime` with `restartPolicy: Always`, which requires
Kubernetes 1.29 or later. The two connect over loopback or a Unix socket.

```yaml
podTemplate:
  spec:
    initContainers:
    - name: runtime
      image: nvcr.io/nvidia/ai-dynamo/dynamo-sidecar:<version>
      command: [dynamo-vllm-sidecar]
      args: [--grpc-endpoint, 127.0.0.1:30001]
      restartPolicy: Always
    containers:
    - name: main
      image: vllm/vllm-openai:<version>
```

For deployment examples, see the
[SGLang guide](../../modular-components/backends/sglang/sidecar.md#deploy-on-kubernetes),
the [vLLM guide](../../modular-components/backends/vllm/sidecar.md#deploy-on-kubernetes),
and the [TensorRT-LLM guide](../../modular-components/backends/tensorrt-llm/sidecar.md#deploy-on-kubernetes).

## Migrating from In-Process Backends

An in-process worker runs the engine inside Dynamo's Python process
(`python3 -m dynamo.vllm`, `dynamo.sglang`, or `dynamo.trtllm`) in a Dynamo
runtime image. A sidecar worker runs the stock engine image unchanged, with the
CPU-only sidecar beside it. The frontend, router, and discovery work the same
way. Before you switch, check the [support matrix](#backend-support-matrix):
the SLA planner, GMS, checkpoint/restore, and embeddings are not available
through the sidecar.

### Requirements

| Component | Requirement |
|---|---|
| Dynamo operator and platform chart | 1.6.0 or later; 1.7.0 or later for multinode TP and DP |
| Dynamo frontend and sidecar images | `dynamo-frontend` and `dynamo-sidecar`, 1.6.0 or later |
| Kubernetes | 1.29 or later, for native sidecar containers |
| vLLM | An image whose `vllm-rs` serves `vllm-proto` 0.6.0 or later (v0.33.0 or later) |
| SGLang | v0.5.23 or later with `SGLANG_RUST_SERVER=1`; the Dynamo 1.7.0 sidecar needs v0.5.16 or later |
| TensorRT-LLM | A `1.4.0a0` nightly with OpenEngine gRPC; see [Protocol Versions](#protocol-versions) |

### DGD Changes

| Field | In-process | Sidecar |
|---|---|---|
| `spec.backendFramework` | Optional | `vllm`, `sglang`, or `trtllm` |
| Frontend image | `<engine>-runtime` | `dynamo-frontend` |
| Worker `main` image | `nvcr.io/nvidia/ai-dynamo/<engine>-runtime` | Upstream engine image: `vllm/vllm-openai`, `lmsysorg/sglang`, or `nvcr.io/nvidia/tensorrt-llm/release` |
| Worker `main` command | `python3 -m dynamo.<engine> ...` | The engine's native server with gRPC enabled (below) |
| Worker init container | None | `runtime`: `dynamo-sidecar` image, `command: [dynamo-<engine>-sidecar]`, `restartPolicy: Always` |
| Worker health probes | Dynamo system endpoint | gRPC probes on the engine's gRPC port, on `main` |

The container names `main` and `runtime` turn on the operator's sidecar
handling. Engine commands, with gRPC on port 30001:

| Engine | `main` command |
|---|---|
| vLLM | `vllm-rs serve <model> --grpc-port 30001 --reasoning-parser none` |
| SGLang | `python3 -m sglang.launch_server --model-path <model> --grpc-port 30001`, with `SGLANG_RUST_SERVER=1` set |
| TensorRT-LLM | `python3 -m tensorrt_llm.commands.serve <model> --grpc --grpc-protocol openengine --port 30001` |

### Where Flags Go

In-process workers take engine and Dynamo flags on one command line. With a
sidecar, they split across three containers:

| Setting | Goes on | Examples |
|---|---|---|
| Model, parallelism, memory, quantization, speculative decoding, cache offloading | Engine (`main`), in its native CLI | `--tensor-parallel-size`, `--tp-size`, `--max_seq_len`, `--extra_llm_api_options` |
| KV transfer for disaggregated serving | Engine | vLLM `--kv-transfer-config`; SGLang `--disaggregation-mode` and `--disaggregation-transfer-backend`; TensorRT-LLM `cache_transceiver_config` in `--extra_llm_api_options` |
| KV event publishing for KV-aware routing | Engine | vLLM and SGLang `--kv-events-config`; TensorRT-LLM `kv_events_config` in `--extra_llm_api_options` |
| Engine endpoint and gRPC transport | Sidecar (`runtime`) | `--grpc-endpoint`, `--grpc-connections` |
| Disaggregation role | Sidecar, for vLLM and TensorRT-LLM; SGLang reads it from the engine | `--disaggregation-mode prefill` or `decode` |
| Tool-call and reasoning parsers, namespace, endpoint types | Sidecar, as flags or `DYN_*` variables | `--dyn-tool-call-parser`, `--dyn-reasoning-parser`, `--endpoint-types` |
| Routing and request migration | Frontend | `DYN_ROUTER_MODE=kv`, `--migration-limit` |

Dynamo parses tool calls and reasoning in the frontend. With vLLM, keep the
engine's parser off (`--reasoning-parser none`) and set the Dynamo parser on
the sidecar.

## Topologies

Each engine page shows its single-node TP, multi-node TP, and multi-node DP
topologies:
[vLLM](../../modular-components/backends/vllm/sidecar.md#topologies),
[SGLang](../../modular-components/backends/sglang/sidecar.md#topologies),
[TensorRT-LLM](../../modular-components/backends/tensorrt-llm/sidecar.md#topologies).
