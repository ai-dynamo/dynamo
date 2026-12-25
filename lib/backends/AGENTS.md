<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Backend crates: Agent Guide

Each engine crate here holds what Dynamo knows about one engine: the engine that talks to it, and its `/generate` format when it has one. `common/` is the shared worker runtime every engine is hosted in, not an engine crate.

| Path | Crate | Contents |
|------|-------|----------|
| `common/` | `dynamo-backend-common` | The `LLMEngine` contract, `Worker`, and the worker-side services (admission gate, first token, KV publisher). Its own rules are in [`common/AGENTS.md`](common/AGENTS.md); the rules below apply to the engine crates only. |
| `plugins/` | `dynamo-engine-plugins`, `dynamo-engine-catalog` | The engine types Dynamo ships, and the catalog slot a custom image replaces. Read [`plugins/AGENTS.md`](plugins/AGENTS.md) to add an engine as a plugin. |
| `sglang/` | `dynamo-sglang` | `SglangEngine` for SGLang's native gRPC server, `SglangVideoEngine` for SGLang's diffusion HTTP server (`/v1/videos`), their engine plugins (`plugin`), which a direct-mode frontend and the SGLang sidecar build them through, and SGLang's `/generate` format |
| `vllm/` | `dynamo-vllm` | `VllmEngine` for vLLM's native gRPC server, its engine plugin (`plugin`), which the vLLM sidecar builds it through, and vLLM's `/generate` format |
| `trtllm/` | `dynamo-trtllm` | `TrtllmEngine` for TensorRT-LLM's OpenEngine gRPC server, `TrtllmNode` for a multi-node engine's leader and followers, and its engine plugin (`plugin`), which the TensorRT-LLM sidecar builds a node through |
| `lpx/` | `dynamo-lpx` | `LpxEngine` for the LPX engines' OpenEngine gRPC servers, and its engine plugin (`plugin`), which the LPX sidecar builds it through |
| `robot-policy/` | `dynamo-robot-policy` | Experimental. `PolicyReplica`, a `FrameEngine` for one gRPC policy scheduler (`robotics.scheduler.v1.PolicyScheduler`), its engine plugin (`plugin`), which a direct-mode frontend builds it through, and its OpenPI frame translation |
| `triton/` | `dynamo-triton` | Engines for NVIDIA Triton Inference Server's KServe v2 gRPC and HTTP APIs: `TritonModelEngine` for tensor models, the classify and embeddings engines, and its engine plugin (`plugin`), which the Triton sidecar builds one engine per model through |

In an engine crate, the engine is the code that translates between Dynamo and the engine's native API: discovery, transport, and request and response conversion. The sidecar crate in `lib/sidecar/<engine>` holds the command line and the launcher, and hosts the engine in a Dynamo worker.

- **Engine changes go here, not in the sidecar crate.** A caller builds the engine with `connect(options)`. A new engine setting is a field of the crate's options type. Its sidecar flag goes in `lib/sidecar/<engine>/src/args.rs`, and `engine_options()` maps it. The sidecar builds the engine through the crate's plugin, so the setting is also a field of `<Engine>Parameters` in `src/plugin.rs`: `from_options` reads it and `apply` or `into_options` writes it back. Both destructure every field, so a setting that the parameters do not carry does not compile, and each plugin's `parameters_carry_every_sidecar_setting_*` test checks the value.
- **Follow the sidecar guide.** [`lib/sidecar/AGENTS.md`](../sidecar/AGENTS.md) has the rules for engine code and for unit, integration and end-to-end tests. Integration tests stay in `lib/sidecar/testkit/tests/`.
- **Of the shared crates, depend on `dynamo-backend-common` only: no `clap`, no `dynamo-sidecar-common`, no engine's sidecar crate (`dynamo-<engine>-sidecar`).** The engine connection (endpoints, gRPC channel pool, gRPC status mapping, `Struct` <-> JSON) is `dynamo_backend_common::transport`. The options are typed so that a caller other than the sidecar, such as the frontend in direct mode, can build the engine.
