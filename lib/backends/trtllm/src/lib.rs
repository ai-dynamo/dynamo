// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's TensorRT-LLM integration.
//!
//! [`TrtllmEngine`] implements [`dynamo_backend_common::LLMEngine`] by proxying
//! inference to an out-of-process TensorRT-LLM engine over its OpenEngine
//! (`openengine.v1`) gRPC API. [`TrtllmEngine::connect`] builds it from typed
//! [`TrtllmEngineOptions`]; the TensorRT-LLM sidecar hosts it in a Dynamo
//! worker.
//!
//! A multi-node engine has one leader, which serves inference, and followers,
//! which only relay their node's KV events. [`TrtllmNode::connect`] asks the
//! engine which one an endpoint is.
//!
//! The crate never depends on TensorRT-LLM.

mod client;
mod convert;
/// Disaggregation wire contract, shared with the Mocker server so the two do
/// not carry separate copies of the same keys.
#[doc(hidden)]
pub mod disagg;
mod encoder_handoff;
mod engine;
mod headless;
mod model;
mod node;

/// Generated OpenEngine gRPC types, exposed for the Mocker server until
/// `openengine.v1` is published as a standalone protocol crate.
#[doc(hidden)]
pub mod proto;

/// The `Generate` call, exposed for the LPX engine, which sends the same
/// `openengine.v1` request.
#[doc(hidden)]
pub use client::generate_stream;
/// The transport types of [`TrtllmEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{TrtllmEngine, TrtllmEngineOptions};
pub use headless::TrtllmFollower;
pub use node::TrtllmNode;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod test_fixtures;
