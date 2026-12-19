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

mod client;
mod convert;
mod engine;
mod handoff;
mod load;
mod model;
pub mod plugin;

pub(crate) use dynamo_openengine::proto as pb;

/// The transport types of [`LpxEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{LpxEngine, LpxEngineOptions};

#[cfg(test)]
mod tests;
