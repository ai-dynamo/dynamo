// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's SGLang integration.
//!
//! [`SglangEngine`] implements [`dynamo_backend_common::LLMEngine`] by proxying
//! inference to an out-of-process SGLang engine over
//! `sglang.api.v1.SglangService`, the native gRPC contract of SGLang's Rust
//! server (`SGLANG_RUST_SERVER=1`). Model identity, disaggregation role,
//! parallelism, KV block sizing, and context length are discovered from the
//! engine's gRPC metadata RPCs. [`SglangEngine::connect`] builds it from typed
//! [`SglangEngineOptions`]; the SGLang sidecar hosts it in a Dynamo worker, and
//! a frontend in direct mode hosts it in-process.
//!
//! SGLang's Rust server runs one listener per data-parallel group leader. One
//! engine serves every listener of its node and owns their DP ranks. A request
//! runs on the listener of the rank it names, and requests that name none take
//! the node's listeners in turn.
//!
//! [`generate_format`] is SGLang's native `/generate` format, Dynamo's default
//! client-facing `/generate` format.
//!
//! The crate never depends on the SGLang engine. It uses `sglang-api-types`,
//! `dynamo-backend-common`, `dynamo-llm`, `dynamo-runtime`, `tonic`, and tokio.

pub mod client;
mod discovery;
pub mod engine;
pub mod generate_format;
mod listeners;
mod native_http;
mod node;

/// SGLang's `sglang.api.v1` types from the `sglang-api-types` crate, re-exported
/// for the Mocker server.
#[doc(hidden)]
pub mod proto;
mod protocol;

/// The transport types of [`SglangEngineOptions`].
pub use dynamo_sidecar_common::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{
    BootstrapHostFallback, DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES, SglangEngine, SglangEngineOptions,
};
