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
//! [`SglangEngineOptions`]; the SGLang sidecar hosts it in a Dynamo worker.
//! [`plugin::register`] registers it as the `sglang` engine type, which a
//! frontend that dials SGLang itself resolves from the engine plugin
//! registry and builds with no sidecar.
//!
//! SGLang's Rust server runs one listener per data-parallel group leader. One
//! engine serves every listener of its node and owns their DP ranks. A request
//! runs on the listener of the rank it names, and requests that name none take
//! the node's listeners in turn.
//!
//! With the encode role, the engine instead serves SGLang's native HTTP
//! encoder, which has no gRPC API: it starts the request's `/encode` calls and
//! hands the language worker a descriptor of them. An aggregated language
//! worker with `route_to_encoder` forwards that descriptor to SGLang, which
//! then receives the embeddings from the encoder itself.
//!
//! [`SglangVideoEngine`] serves SGLang's diffusion HTTP server (`sglang serve --model-type
//! diffusion`), which has no gRPC API, as a video worker over its `/v1/videos` job API. It is
//! the `sglang-video` engine type.
//!
//! [`generate_format`] is SGLang's native `/generate` format, Dynamo's default
//! client-facing `/generate` format.
//!
//! The crate never depends on the SGLang engine.

mod client;
mod discovery;
mod encoder;
mod engine;
pub mod generate_format;
mod listeners;
mod native_http;
mod node;
pub mod plugin;

/// SGLang's `sglang.api.v1` types from the `sglang-api-types` crate, re-exported
/// for the Mocker server.
#[doc(hidden)]
pub mod proto;
mod protocol;
mod video;

/// The transport types of [`SglangEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{
    BootstrapHostFallback, DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES, SglangEncoderOptions, SglangEngine,
    SglangEngineOptions,
};
pub use video::{SglangVideoEngine, SglangVideoOptions, VideoTiming};
