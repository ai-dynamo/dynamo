---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Migrate to Sidecar Backends
subtitle: Move a DynamoGraphDeployment from in-process workers to a stock engine with a Dynamo sidecar.
---

An in-process worker runs the engine inside Dynamo's Python process (`python3 -m dynamo.vllm`, `dynamo.sglang`, or `dynamo.trtllm`) in a Dynamo runtime image. A [sidecar worker](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.md) runs the stock engine image unchanged, with the CPU-only Dynamo sidecar beside it. The frontend, router, and discovery work the same way.

Before you switch, check the [sidecar support matrix](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.md#backend-support-matrix) for the features your deployment uses.

## Requirements

| Component | Requirement |
|---|---|
| Dynamo operator and platform chart | 1.6.0 or later; 1.7.0 or later for multinode TP and DP |
| Dynamo frontend and sidecar images | `dynamo-frontend` and `dynamo-sidecar`, 1.6.0 or later |
| Kubernetes | 1.29 or later, for native sidecar containers |
| vLLM | Any release whose `vllm-rs` serves `vllm-proto` 0.1.0 or later. Multinode DP needs 0.3.0 (vLLM v0.31.0 or later), and some request controls need 0.6.0; see [Sidecar Protocol Versions](../../reference/general/compatibility.mdx#sidecar-protocol-versions) |
| SGLang | v0.5.23 or later, started with `SGLANG_RUST_SERVER=1`, requires the `main` (1.8.0 or later) `dynamo-sidecar`. Earlier SGLang releases (v0.5.16 to v0.5.22) serve the `sglang.runtime.v1` gRPC API, which the 1.6.x and 1.7.x sidecars used; it is deprecated, and `sglang.api.v1` is a breaking change from it |
| TensorRT-LLM | A 1.4.0 release candidate or nightly with OpenEngine gRPC; KV-aware routing needs `1.4.0a0.dev202610180820` or later |

The sidecar and engine each speak a versioned gRPC contract. For the proto version built into each Dynamo release and links to each engine's release notes, see [Sidecar Protocol Versions](../../reference/general/compatibility.mdx#sidecar-protocol-versions).

The example manifests pull the Dynamo images from `nvcr.io/nvidia/ai-dynamo` and leave every image tag as `<tag>`. Set the Dynamo images to a Dynamo release and the engine image to a release that meets the requirements above.

## DGD Changes

| Field | In-process | Sidecar |
|---|---|---|
| `spec.backendFramework` | Optional | `vllm`, `sglang`, or `trtllm` |
| Frontend image | `<engine>-runtime` | `dynamo-frontend` |
| Worker `main` image | `nvcr.io/nvidia/ai-dynamo/<engine>-runtime` | Upstream engine image: `vllm/vllm-openai`, `lmsysorg/sglang`, or `nvcr.io/nvidia/tensorrt-llm/release` |
| Worker `main` command | `python3 -m dynamo.<engine> ...` | The engine's native server with gRPC enabled (below) |
| Worker init container | None | `runtime`: `dynamo-sidecar` image, `command: [dynamo-<engine>-sidecar]`, `restartPolicy: Always` |
| Worker health probes | Dynamo system endpoint | Probes on `main` against the engine's gRPC health: `grpc` probes for vLLM and multinode TensorRT-LLM (`liveness`/`inference`); `exec` probes that call the engine's health RPC for SGLang and single-node TensorRT-LLM (see the example manifests) |

The container names `main` and `runtime` turn on the operator's sidecar handling.

Engine commands, with gRPC on port 30001:

| Engine | `main` command |
|---|---|
| vLLM | `vllm serve <model> --grpc-port 30001`, with `VLLM_USE_RUST_FRONTEND=1` set |
| SGLang | `python3 -m sglang.launch_server --model-path <model> --grpc-port 30001 --incremental-streaming-output`, with `SGLANG_RUST_SERVER=1` set |
| TensorRT-LLM | `python3 -m tensorrt_llm.commands.serve <model> --grpc --grpc-protocol openengine --port 30001` |

`vllm serve` starts the `vllm-rs` gRPC server from vLLM v0.32.0; on an older release, run `vllm-rs serve` with the same flags. The SGLang sidecar refuses to register an engine started without `--incremental-streaming-output`. If requests set `max_thinking_tokens`, also start SGLang with `--enable-strict-thinking`; without it, the engine rejects those requests.

## Where Flags Go

In-process workers take engine and Dynamo flags on one command line. With a sidecar, they split across three containers:

| Setting | Goes on | Examples |
|---|---|---|
| Model, parallelism, memory, quantization, speculative decoding, cache offloading | Engine (`main`), in its native CLI | `--tensor-parallel-size`, `--tp-size`, `--max_seq_len`, `--extra_llm_api_options` |
| Model metadata for TensorRT-LLM | Sidecar (`runtime`), required for TensorRT-LLM | `--model-path` (required), `--context-length` (when engine omits `--max_seq_len`) |
| KV transfer for disaggregated serving | Engine | vLLM `--kv-transfer-config`; SGLang `--disaggregation-mode` and `--disaggregation-transfer-backend`; TensorRT-LLM `cache_transceiver_config` in `--extra_llm_api_options` |
| KV event publishing for KV-aware routing | Engine | vLLM and SGLang `--kv-events-config`; TensorRT-LLM `kv_events_config` in `--extra_llm_api_options` |
| Engine endpoint and gRPC transport | Sidecar (`runtime`) | `--grpc-endpoint`, `--grpc-connections` |
| Disaggregation role | Sidecar, for vLLM and TensorRT-LLM; SGLang reads it from the engine | `--disaggregation-mode prefill` or `decode` |
| Tool-call and reasoning parsers, namespace, endpoint types | Sidecar, as flags or `DYN_*` variables | `--dyn-tool-call-parser`, `--dyn-reasoning-parser`, `--endpoint-types` |
| Routing and request migration | Frontend | `DYN_ROUTER_MODE=kv`, `--migration-limit` |

Dynamo parses tool calls and reasoning in the frontend. With vLLM, pass `--reasoning-parser none` on the engine only for non-reasoning setups (when `--dyn-reasoning-parser` is not set) or on engines predating `vllm-proto` 0.6.0. On `vllm-proto` 0.6.0 or later (vLLM v0.33.0+) with a reasoning model, pair `--dyn-reasoning-parser` on the sidecar with vLLM's reasoning parser (leave its default `auto` or pass `--reasoning-parser <name>`) so tool and structured-output grammars wait for reasoning to end and `max_thinking_tokens` is accepted.

## Examples

Each engine's deployment manifests cover aggregated, disaggregated, and multinode serving: [vLLM](../../developer-guide/knowledge-base/modular-components/backends/vllm/sidecar.md#deploy-on-kubernetes), [SGLang](../../developer-guide/knowledge-base/modular-components/backends/sglang/sidecar.md#deploy-on-kubernetes), and [TensorRT-LLM](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/sidecar.md#deploy-on-kubernetes).
