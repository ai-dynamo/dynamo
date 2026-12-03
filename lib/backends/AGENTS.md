<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Backend crates: Agent Guide

Each crate here holds what Dynamo knows about one engine: the engine that talks to it, and its `/generate` format when it has one.

| Path | Crate | Contents |
|------|-------|----------|
| `sglang/` | `dynamo-sglang` | `SglangEngine` for SGLang's native gRPC server, and SGLang's `/generate` format |
| `vllm/` | `dynamo-vllm` | `VllmEngine` for vLLM's native gRPC server, and vLLM's `/generate` format |
| `trtllm/` | `dynamo-trtllm` | `TrtllmEngine` for TensorRT-LLM's OpenEngine gRPC server, and `TrtllmNode` for a multi-node engine's leader and followers |
| `lpx/` | `dynamo-lpx` | `LpxEngine` for the LPX engines' OpenEngine gRPC servers |
| `openengine/` | `dynamo-openengine` | The vendored OpenEngine (`openengine.v1`) contract and its generated types, which `dynamo-trtllm`, `dynamo-lpx` and the TensorRT-LLM Mocker server share |
| `triton/` | `dynamo-triton` | Engines for NVIDIA Triton Inference Server's KServe v2 gRPC and HTTP APIs: `TritonModelEngine` for tensor models, and the classify and embeddings engines |

The engine is the code that translates between Dynamo and the engine's native API: discovery, transport, and request and response conversion. The sidecar crate in `lib/sidecar/<engine>` holds the command line and the launcher, and hosts the engine in a Dynamo worker.

- **Engine changes go here, not in the sidecar crate.** A caller builds the engine with `connect(options)`. A new engine setting is a field of the crate's options type. Its sidecar flag goes in `lib/sidecar/<engine>/src/args.rs`, and `engine_options()` maps it.
- **Follow the sidecar guide.** [`lib/sidecar/AGENTS.md`](../sidecar/AGENTS.md) has the rules for engine code and for unit, integration and end-to-end tests. Integration tests stay in `lib/sidecar/testkit/tests/`.
- **Do not use `clap` or depend on an engine's sidecar crate (`dynamo-<engine>-sidecar`).** `dynamo-sidecar-common` is the shared transport and is fine. The options are typed so that a caller other than the sidecar can build the engine.
