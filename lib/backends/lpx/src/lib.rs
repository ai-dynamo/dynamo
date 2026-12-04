// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's LPX integration.
//!
//! [`LpxEngine`] implements [`dynamo_backend_common::LLMEngine`] for the LPX
//! engines' OpenEngine (`openengine.v1`) gRPC servers.
//! [`LpxEngine::connect`] builds it from typed [`LpxEngineOptions`]; the LPX
//! sidecar hosts it in a Dynamo worker.
//!
//! A hybrid GPU+LPU engine serves two roles: aggregated, and the decode half
//! of prefill/decode disaggregation, where a vLLM worker runs prefill and the
//! engine pulls its KV cache over NIXL. An LPU-only engine serves aggregated
//! requests.
//!
//! [`DraftEngine`] is a different role: it registers a mesh as the draft of a
//! speculative decoding verifier, which Dynamo sends no request.

mod client;
mod convert;
mod draft;
mod engine;
mod handoff;
mod load;
mod model;

/// The generated `openengine.v1` types, reused from the TensorRT-LLM engine crate.
///
/// Both engines speak the same vendored contract, and one set of generated
/// types lets the TensorRT-LLM Mocker server stand in for the LPX engines in
/// tests without conversions. Move to a standalone `openengine` protocol crate
/// once one exists.
pub(crate) use dynamo_trtllm::proto as pb;

pub use draft::{DraftEngine, DraftEngineOptions};
pub use dynamo_backend_common::DraftEndpoint;
/// The transport types of [`LpxEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{LpxEngine, LpxEngineOptions};

#[cfg(test)]
mod tests;
