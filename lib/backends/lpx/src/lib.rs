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
//! [`DraftSessionEngine`] serves a different role and uses no OpenEngine
//! server: it is the session adapter of a draft decoder in disaggregated
//! speculative decoding. [`DraftPrefillEngine`] registers a draft prefill
//! server of the same deployment as a prefill worker, and serves no request.

mod client;
mod convert;
mod draft_decoder;
mod draft_prefill;
mod draft_session;
mod engine;
mod handoff;
mod load;
mod model;
pub mod plugin;
mod prefilled_relay;

/// The `openengine.v1` types, reused from the TensorRT-LLM engine crate, which
/// re-exports them from the `openengine` crate.
///
/// Both engines speak the same contract, and one set of generated types lets
/// the TensorRT-LLM Mocker server stand in for the LPX engines in tests
/// without conversions.
pub(crate) use dynamo_trtllm::proto as pb;

pub use draft_prefill::{DraftPrefillEngine, DraftPrefillOptions};
pub use draft_session::{DraftSessionEngine, DraftSessionOptions};
/// The transport types of [`LpxEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{LpxEngine, LpxEngineOptions};

#[cfg(test)]
mod tests;
