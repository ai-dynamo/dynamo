// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The connection to an engine's native gRPC or HTTP server: endpoints,
//! the gRPC channel pool, `Struct` <-> JSON conversion and gRPC status mapping.

use std::num::{NonZeroU64, NonZeroUsize};
use std::time::Duration;

use crate::DynamoError;
use crate::error::invalid_argument;

mod endpoint;
#[cfg(feature = "tonic-v14")]
mod health;
mod json;
mod packed_ids;
mod pool;
mod prompt_codec;
mod status;

#[cfg(feature = "tonic-v14")]
pub mod v14 {
    use prost_v14 as prost;
    use tonic_v14 as tonic;

    pub use super::health::{NotServing, wait_until_serving};
    pub use super::status::status_to_dynamo_v14 as status_to_dynamo;
    pub use super::status::{
        is_broken_stream_v14 as is_broken_stream,
        stream_status_to_dynamo_v14 as stream_status_to_dynamo,
    };

    // Keep connection policy identical across Tonic versions.
    include!("transport/pool.rs");

    // The generate codec for this tonic and prost.
    mod prompt_codec {
        use prost_v14 as prost;
        use tonic_v14 as tonic;

        include!("transport/prompt_codec.rs");
    }
    pub use prompt_codec::{PromptField, encode_prompt_request, generate_stream};
}

pub use endpoint::{GrpcEndpoint, HttpEndpoint};
pub use json::{json_to_struct, struct_to_json};
#[cfg(feature = "tonic-v14")]
pub use json::{json_to_struct_v14, struct_to_json_v14};
pub use pool::{
    DEFAULT_MAX_GRPC_MESSAGE_SIZE, GrpcChannelPool, format_error_chain, lazy_channel,
    response_status, startup_deadline,
};
pub use prompt_codec::{PromptField, encode_prompt_request, generate_stream};
pub use status::{
    cancelled, is_broken_stream, protocol_error, status_to_dynamo, stream_status_to_dynamo,
};

// A tonic encode failure can reset the stream and look like a disconnected
// worker. Reject oversized requests before opening the RPC.
fn check_encoded_size(size: usize, limit: usize) -> Result<(), String> {
    if size > limit {
        return Err(format!(
            "request of {size} bytes exceeds the {limit}-byte limit"
        ));
    }
    Ok(())
}

const DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS: u64 = 30;
const DEFAULT_GRPC_CONNECTIONS: NonZeroUsize = NonZeroUsize::new(32).unwrap();
const DEFAULT_GRPC_RETRY_INTERVAL_SECS: u64 = 1;
const DEFAULT_GRPC_STARTUP_DEADLINE_SECS: u64 = 1800;

/// As an engine plugin's parameters it deserializes with every key optional (a missing one keeps
/// the default) and the durations in whole seconds (`connect_attempt_timeout_secs`), as the
/// sidecars' flags are. Like the flags, it refuses a zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GrpcTransportConfig {
    /// Serialized engine message limit in either direction, including Triton HTTP bodies.
    pub max_message_size_bytes: NonZeroUsize,
    pub connections: NonZeroUsize,
    #[serde(
        rename = "connect_attempt_timeout_secs",
        deserialize_with = "whole_seconds"
    )]
    pub connect_attempt_timeout: Duration,
    #[serde(rename = "retry_interval_secs", deserialize_with = "whole_seconds")]
    pub retry_interval: Duration,
    #[serde(rename = "startup_deadline_secs", deserialize_with = "whole_seconds")]
    pub startup_deadline: Duration,
}

fn whole_seconds<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
    let seconds: NonZeroU64 = serde::Deserialize::deserialize(deserializer)?;
    Ok(Duration::from_secs(seconds.get()))
}

impl GrpcTransportConfig {
    /// Reject a zero retry interval, connect-attempt timeout or startup
    /// deadline, which the sidecar's flags and plugin parameters cannot
    /// produce and a typed caller can; and a startup deadline the clock cannot
    /// represent. A zero retry interval would retry without a pause until the
    /// startup deadline. A zero connect-attempt timeout leaves each TCP
    /// connect a race against an immediate timer, and is also the engines'
    /// Abort and health-watch timeout.
    pub fn validate(&self) -> Result<(), DynamoError> {
        for (field, value) in [
            ("retry_interval", self.retry_interval),
            ("connect_attempt_timeout", self.connect_attempt_timeout),
            ("startup_deadline", self.startup_deadline),
        ] {
            if value.is_zero() {
                return Err(invalid_argument(format!(
                    "`transport.{field}` must be greater than zero"
                )));
            }
        }
        startup_deadline(self.startup_deadline)?;
        Ok(())
    }
}

impl Default for GrpcTransportConfig {
    fn default() -> Self {
        Self {
            max_message_size_bytes: dynamo_runtime::config::env_config::max_request_size()
                .unwrap_or(NonZeroUsize::new(DEFAULT_MAX_GRPC_MESSAGE_SIZE).unwrap()),
            connections: DEFAULT_GRPC_CONNECTIONS,
            connect_attempt_timeout: Duration::from_secs(DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS),
            retry_interval: Duration::from_secs(DEFAULT_GRPC_RETRY_INTERVAL_SECS),
            startup_deadline: Duration::from_secs(DEFAULT_GRPC_STARTUP_DEADLINE_SECS),
        }
    }
}

#[cfg(test)]
mod tests;
