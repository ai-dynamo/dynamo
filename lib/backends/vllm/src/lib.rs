// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's vLLM integration.
//!
//! [`VllmEngine`] implements [`dynamo_backend_common::LLMEngine`] by proxying
//! inference to an out-of-process vLLM engine over vLLM's released native gRPC
//! API. Model identity, parallelism, and capabilities are discovered from the
//! engine's gRPC metadata RPCs. [`VllmEngine::connect`] builds it from typed
//! [`VllmEngineOptions`]; the vLLM sidecar hosts it in a Dynamo worker.
//!
//! [`generate_format`] is vLLM's token-in/token-out
//! `POST /inference/v1/generate` format.

mod client;
mod convert;
mod engine;
pub mod generate_format;
mod lora;
mod model;
pub mod plugin;

/// vLLM's gRPC types from the `vllm-proto` crate, re-exported for the Mocker
/// server.
#[doc(hidden)]
pub use vllm_proto as proto;

/// The transport types of [`VllmEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig, HttpEndpoint};
pub use engine::{
    VllmEngine, VllmEngineOptions, VllmMooncakeStoreConfig, parse_vllm_mooncake_store_config,
};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod test_fixtures;
