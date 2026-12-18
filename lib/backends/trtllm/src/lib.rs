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
pub mod plugin;

/// OpenEngine's gRPC types from the `openengine` crate, re-exported for the
/// LPX engine and the Mocker server.
#[doc(hidden)]
pub use openengine::v1 as proto;

/// OpenEngine schema releases validated for encoder routing. EPD startup
/// accepts a server only if its `GetServerInfo.schema_release` is listed here.
///
/// Entries are literals, so an `openengine` crate bump does not change what
/// EPD accepts. Add a release only after a TensorRT-LLM build reporting it has
/// run encoder routing, and make the same edit to the launcher's copy in
/// `lib/sidecar/trtllm/launch/disagg_multimodal_e_pd.sh`. The entry is the
/// legacy Buf module commit of OpenEngine v0.2.0; servers built on v0.2.1 or
/// newer report a 40-character OpenEngine Git commit.
#[doc(hidden)]
pub const TESTED_SCHEMA_RELEASES: [&str; 1] = ["b7001e32713d4b8abc70d49dd1be6113"];

/// Rejects an engine whose schema release is not in [`TESTED_SCHEMA_RELEASES`],
/// naming both sides so the operator can see which build to change.
pub(crate) fn check_schema_release(reported: &str) -> Result<(), String> {
    if TESTED_SCHEMA_RELEASES.contains(&reported) {
        return Ok(());
    }
    Err(format!(
        "encoder routing requires the pinned OpenEngine schema release: the engine reports \
         {reported:?}, tested releases are {TESTED_SCHEMA_RELEASES:?}"
    ))
}

/// The `Generate` call, exposed for the LPX engine, which sends the same
/// `openengine.v1` request.
#[doc(hidden)]
pub use client::generate_stream;
/// The transport types of [`TrtllmEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
pub use engine::{DEFAULT_DECODE_CANCEL_DRAIN_TIMEOUT_SECS, TrtllmEngine, TrtllmEngineOptions};
pub use headless::TrtllmFollower;
pub use node::TrtllmNode;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod test_fixtures;
