// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The connection to an engine's native gRPC or HTTP server: endpoints,
//! the gRPC channel pool, `Struct` <-> JSON conversion and gRPC status mapping.

use std::num::NonZeroUsize;
use std::time::Duration;

use crate::DynamoError;
use crate::error::invalid_argument;

mod endpoint;
mod json;
mod packed_ids;
mod pool;
mod prompt_codec;
mod status;

#[cfg(feature = "tonic-v14")]
pub mod v14 {
    use tonic_v14 as tonic;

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
    startup_deadline,
};
pub use prompt_codec::{PromptField, encode_prompt_request, generate_stream};
pub use status::{
    cancelled, is_broken_stream, protocol_error, status_to_dynamo, stream_status_to_dynamo,
};

const DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS: u64 = 30;
const DEFAULT_GRPC_CONNECTIONS: NonZeroUsize = NonZeroUsize::new(32).unwrap();
const DEFAULT_GRPC_RETRY_INTERVAL_SECS: u64 = 1;
const DEFAULT_GRPC_STARTUP_DEADLINE_SECS: u64 = 1800;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrpcTransportConfig {
    pub connections: NonZeroUsize,
    pub connect_attempt_timeout: Duration,
    pub retry_interval: Duration,
    pub startup_deadline: Duration,
}

impl GrpcTransportConfig {
    /// Reject a zero retry interval, connect-attempt timeout or startup
    /// deadline, which the sidecar's flags cannot produce and a typed caller
    /// can; and a startup deadline the clock cannot represent. A zero retry
    /// interval would retry without a pause until the startup deadline. A zero
    /// connect-attempt timeout leaves each TCP connect a race against an
    /// immediate timer, and is also the engines' Abort and health-watch
    /// timeout.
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
            connections: DEFAULT_GRPC_CONNECTIONS,
            connect_attempt_timeout: Duration::from_secs(DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS),
            retry_interval: Duration::from_secs(DEFAULT_GRPC_RETRY_INTERVAL_SECS),
            startup_deadline: Duration::from_secs(DEFAULT_GRPC_STARTUP_DEADLINE_SECS),
        }
    }
}

/// [`GrpcTransportConfig`] as an engine plugin's parameters: a sidecar passes its transport
/// flags through its plugin with it. A field left unset keeps the default. As registry
/// parameters the durations are whole seconds (`connect_attempt_timeout_secs`), as the sidecars'
/// flags are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrpcTransportParameters {
    #[serde(default)]
    pub connections: Option<NonZeroUsize>,
    #[serde(
        default,
        rename = "connect_attempt_timeout_secs",
        deserialize_with = "whole_seconds"
    )]
    pub connect_attempt_timeout: Option<Duration>,
    #[serde(
        default,
        rename = "retry_interval_secs",
        deserialize_with = "whole_seconds"
    )]
    pub retry_interval: Option<Duration>,
    #[serde(
        default,
        rename = "startup_deadline_secs",
        deserialize_with = "whole_seconds"
    )]
    pub startup_deadline: Option<Duration>,
}

fn whole_seconds<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Duration>, D::Error> {
    let seconds: Option<u64> = serde::Deserialize::deserialize(deserializer)?;
    Ok(seconds.map(Duration::from_secs))
}

impl GrpcTransportParameters {
    /// Every setting of `config`, exactly: a typed caller's sub-second duration is kept.
    pub fn from_config(config: &GrpcTransportConfig) -> Self {
        // Exhaustive, so a new setting fails to compile until it is carried.
        let GrpcTransportConfig {
            connections,
            connect_attempt_timeout,
            retry_interval,
            startup_deadline,
        } = *config;
        Self {
            connections: Some(connections),
            connect_attempt_timeout: Some(connect_attempt_timeout),
            retry_interval: Some(retry_interval),
            startup_deadline: Some(startup_deadline),
        }
    }

    /// Overwrite the fields of `config` that are set here.
    pub fn apply(self, config: &mut GrpcTransportConfig) {
        // Exhaustive, so a new parameter fails to compile until it is applied.
        let Self {
            connections,
            connect_attempt_timeout,
            retry_interval,
            startup_deadline,
        } = self;
        if let Some(connections) = connections {
            config.connections = connections;
        }
        if let Some(timeout) = connect_attempt_timeout {
            config.connect_attempt_timeout = timeout;
        }
        if let Some(interval) = retry_interval {
            config.retry_interval = interval;
        }
        if let Some(deadline) = startup_deadline {
            config.startup_deadline = deadline;
        }
    }
}

#[cfg(test)]
mod tests;
