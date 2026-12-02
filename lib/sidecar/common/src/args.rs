// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroUsize;
use std::time::Duration;

use clap::Args;
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::{CommonArgs, DynamoError};
use dynamo_runtime::pipeline::network::get_tcp_max_message_size;

use crate::{DEFAULT_MAX_GRPC_MESSAGE_SIZE, GrpcEndpoint};

const DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS: u64 = 30;
const DEFAULT_GRPC_CONNECTIONS: NonZeroUsize = NonZeroUsize::new(32).unwrap();
const DEFAULT_GRPC_RETRY_INTERVAL_SECS: u64 = 1;
const DEFAULT_GRPC_STARTUP_DEADLINE_SECS: u64 = 1800;

/// The gRPC message cap when `--grpc-max-message-size-bytes` is not set: at
/// least [`DEFAULT_MAX_GRPC_MESSAGE_SIZE`], and never below the request-plane
/// cap (`DYN_TCP_MAX_MESSAGE_SIZE`), so that any request the worker accepts
/// can be forwarded to the engine without a second setting.
fn default_max_message_size() -> usize {
    max_message_size_for(get_tcp_max_message_size())
}

fn max_message_size_for(request_plane_max: usize) -> usize {
    DEFAULT_MAX_GRPC_MESSAGE_SIZE.max(request_plane_max)
}

fn parse_grpc_endpoint(raw: &str) -> Result<GrpcEndpoint, String> {
    GrpcEndpoint::parse(raw, "--grpc-endpoint").map_err(|error| error.to_string())
}

/// CLI flags shared by gRPC sidecars.
#[derive(Args, Clone, Debug)]
pub struct GrpcTransportArgs {
    /// Number of parallel sidecar gRPC connections. Each HTTP/2 connection
    /// serializes all of its streams' per-message work behind one lock, so
    /// spreading high request concurrency over more connections keeps that
    /// lock from being contended.
    #[arg(
        long = "grpc-connections",
        env = "DYN_SIDECAR_GRPC_CONNECTIONS",
        default_value_t = DEFAULT_GRPC_CONNECTIONS
    )]
    pub grpc_connections: NonZeroUsize,

    /// Maximum duration of one sidecar gRPC connection attempt.
    #[arg(
        long = "grpc-connect-attempt-timeout-secs",
        env = "DYN_SIDECAR_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS",
        default_value_t = DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grpc_connect_attempt_timeout_secs: u64,

    /// Delay between sidecar gRPC connection attempts.
    #[arg(
        long = "grpc-retry-interval-secs",
        env = "DYN_SIDECAR_GRPC_RETRY_INTERVAL_SECS",
        default_value_t = DEFAULT_GRPC_RETRY_INTERVAL_SECS,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grpc_retry_interval_secs: u64,

    /// Maximum duration for each sidecar gRPC startup phase.
    #[arg(
        long = "grpc-startup-deadline-secs",
        env = "DYN_SIDECAR_GRPC_STARTUP_DEADLINE_SECS",
        default_value_t = DEFAULT_GRPC_STARTUP_DEADLINE_SECS,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grpc_startup_deadline_secs: u64,

    /// Maximum size in bytes of one gRPC message sent to or received from the
    /// engine. A request carrying inline (base64) media must fit in one
    /// message. Defaults to the larger of 64 MiB and the request-plane cap
    /// (`DYN_TCP_MAX_MESSAGE_SIZE`), so raising that one cap is enough.
    #[arg(
        long = "grpc-max-message-size-bytes",
        env = "DYN_SIDECAR_GRPC_MAX_MESSAGE_SIZE_BYTES",
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grpc_max_message_size_bytes: Option<u64>,
}

impl GrpcTransportArgs {
    pub fn config(&self) -> GrpcTransportConfig {
        GrpcTransportConfig {
            connections: self.grpc_connections,
            connect_attempt_timeout: Duration::from_secs(self.grpc_connect_attempt_timeout_secs),
            retry_interval: Duration::from_secs(self.grpc_retry_interval_secs),
            startup_deadline: Duration::from_secs(self.grpc_startup_deadline_secs),
            max_message_size: self
                .grpc_max_message_size_bytes
                .map_or_else(default_max_message_size, |bytes| {
                    usize::try_from(bytes).unwrap_or(usize::MAX)
                }),
        }
    }
}

/// Standard worker and gRPC transport flags for a sidecar executable.
#[derive(Args, Clone, Debug)]
pub struct SidecarArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// Engine gRPC endpoint as `host:port`, a plaintext gRPC/HTTP URL, or
    /// `unix:///ABSOLUTE/PATH` for a Unix socket.
    #[arg(
        long,
        env = "DYN_SIDECAR_GRPC_ENDPOINT",
        value_parser = parse_grpc_endpoint
    )]
    pub grpc_endpoint: GrpcEndpoint,

    #[command(flatten)]
    pub grpc: GrpcTransportArgs,
}

#[derive(Clone, Copy, Debug)]
pub struct GrpcTransportConfig {
    pub connections: NonZeroUsize,
    pub connect_attempt_timeout: Duration,
    pub retry_interval: Duration,
    pub startup_deadline: Duration,
    /// Maximum gRPC message size, in bytes, in either direction.
    pub max_message_size: usize,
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
        if self.max_message_size == 0 {
            return Err(invalid_argument(
                "`transport.max_message_size` must be greater than zero",
            ));
        }
        crate::startup_deadline(self.startup_deadline)?;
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
            max_message_size: default_max_message_size(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use clap::Parser;

    use super::{GrpcTransportConfig, SidecarArgs, max_message_size_for};

    #[derive(Parser)]
    struct TestArgs {
        #[command(flatten)]
        sidecar: SidecarArgs,
    }

    #[test]
    fn a_zero_value_is_rejected() {
        GrpcTransportConfig::default().validate().unwrap();
        let zero = Duration::ZERO;
        let defaults = GrpcTransportConfig::default();
        for (field, config) in [
            (
                "retry_interval",
                GrpcTransportConfig {
                    retry_interval: zero,
                    ..defaults
                },
            ),
            (
                "connect_attempt_timeout",
                GrpcTransportConfig {
                    connect_attempt_timeout: zero,
                    ..defaults
                },
            ),
            (
                "startup_deadline",
                GrpcTransportConfig {
                    startup_deadline: zero,
                    ..defaults
                },
            ),
            (
                "max_message_size",
                GrpcTransportConfig {
                    max_message_size: 0,
                    ..defaults
                },
            ),
        ] {
            let error = config.validate().unwrap_err();
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
    }

    #[test]
    fn parses_defaults_and_overrides() {
        let defaults = TestArgs::try_parse_from(["test", "--grpc-endpoint", "127.0.0.1:50051"])
            .expect("parse defaults");
        let config = defaults.sidecar.grpc.config();
        assert_eq!(config.connections.get(), 32);
        assert_eq!(config.connect_attempt_timeout, Duration::from_secs(30));
        assert_eq!(config.retry_interval, Duration::from_secs(1));
        assert_eq!(config.startup_deadline, Duration::from_secs(1800));
        assert_eq!(config.max_message_size, 64 * 1024 * 1024);

        let overrides = TestArgs::try_parse_from([
            "test",
            "--grpc-endpoint",
            "127.0.0.1:50051",
            "--grpc-connections",
            "2",
            "--grpc-connect-attempt-timeout-secs",
            "7",
            "--grpc-retry-interval-secs",
            "3",
            "--grpc-startup-deadline-secs",
            "11",
            "--grpc-max-message-size-bytes",
            "268435456",
        ])
        .expect("parse overrides");
        let config = overrides.sidecar.grpc.config();
        assert_eq!(config.connections.get(), 2);
        assert_eq!(config.connect_attempt_timeout, Duration::from_secs(7));
        assert_eq!(config.retry_interval, Duration::from_secs(3));
        assert_eq!(config.startup_deadline, Duration::from_secs(11));
        assert_eq!(config.max_message_size, 256 * 1024 * 1024);
    }

    #[test]
    fn default_message_size_follows_a_larger_request_plane_cap() {
        const MIB: usize = 1024 * 1024;
        assert_eq!(max_message_size_for(32 * MIB), 64 * MIB);
        assert_eq!(max_message_size_for(300 * MIB), 300 * MIB);
    }

    #[test]
    fn rejects_zero_values() {
        for flag in [
            "--grpc-connections",
            "--grpc-connect-attempt-timeout-secs",
            "--grpc-retry-interval-secs",
            "--grpc-startup-deadline-secs",
            "--grpc-max-message-size-bytes",
        ] {
            assert!(
                TestArgs::try_parse_from(
                    ["test", "--grpc-endpoint", "127.0.0.1:50051", flag, "0",]
                )
                .is_err()
            );
        }
    }
}
