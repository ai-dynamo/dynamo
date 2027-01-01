// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
//! LPX logs support for JSON objects at startup. Restart the worker after
//! a capability change. For split serving, prefill must also support the guide.
//!
//! Use `response_format: {"type":"json_object"}` in chat. Dynamo sends the
//! same value for object mode and the exact schema `{"type":"object"}`.
//! LPX accepts only this object value. It rejects serialized schemas,
//! additional keys, choices, regex, grammars and structural tags.
//! Omit `backend` (even `""`), `whitespace_pattern` and `ebnf_full_assistant=true`.
//!
//! Use one guide per request. In chat without tools, a top-level
//! `guided_json` takes precedence over a named `response_format` schema.
//! If the first field requests any object, even `{}` is valid. LPX sees
//! only the selected constraint. GPT-OSS chat can wrap the object in a
//! Harmony structural tag. LPX rejects the tag to preserve its semantics.
//!
//! The mask applies from the first token. For a direct answer on Qwen3,
//! include `"chat_template_kwargs": {"enable_thinking": false}`.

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
