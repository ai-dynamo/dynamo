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
//! # Guided decoding
//!
//! LPX logs the guide modes from model discovery at startup. Restart the
//! worker after a capability change. For split serving, the prefill engine
//! must also support the guide.
//!
//! Send a nonempty list of literal choices or request JSON object mode.
//! The frontend sends the same value for object mode and the exact
//! schema `{"type":"object"}`. LPX sends both as a JSON object constraint.
//! LPX rejects other schemas, regex, grammars and structural tags, even
//! if the engine advertises them. Omit the choice list for object mode.
//! LPX rejects an explicit `backend` (even `""`), `whitespace_pattern` and
//! `ebnf_full_assistant=true`.
//!
//! OpenEngine cannot use `require_reasoning` to delay a guide. A Qwen3
//! response can start with JSON. For a direct answer, include
//! `"chat_template_kwargs": {"enable_thinking": false}` in the chat request.

mod client;
mod convert;
mod engine;
mod handoff;
mod load;
mod model;
pub mod plugin;

/// The `openengine.v1` types, reused from the TensorRT-LLM engine crate, which
/// re-exports them from the `openengine` crate.
///
/// Both engines speak the same contract, and one set of generated types lets
/// the TensorRT-LLM Mocker server stand in for the LPX engines in tests
/// without conversions.
pub(crate) use dynamo_trtllm::proto as pb;

/// The transport types of [`LpxEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{LpxEngine, LpxEngineOptions};

#[cfg(test)]
mod tests;
