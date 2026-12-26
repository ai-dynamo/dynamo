// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line flags for a gRPC sidecar: [`GrpcTransportArgs`] and
//! [`SidecarArgs`], which flattens the worker flags
//! ([`dynamo_backend_common::CommonArgs`]) with the engine endpoint and the
//! transport settings.

use std::num::NonZeroUsize;
use std::time::Duration;

use clap::Args;
use dynamo_backend_common::CommonArgs;
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};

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
        default_value_t = GrpcTransportConfig::default().connections
    )]
    pub grpc_connections: NonZeroUsize,

    /// Maximum duration of one sidecar gRPC connection attempt.
    #[arg(
        long = "grpc-connect-attempt-timeout-secs",
        env = "DYN_SIDECAR_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS",
        default_value_t = GrpcTransportConfig::default().connect_attempt_timeout.as_secs(),
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grpc_connect_attempt_timeout_secs: u64,

    /// Delay between sidecar gRPC connection attempts.
    #[arg(
        long = "grpc-retry-interval-secs",
        env = "DYN_SIDECAR_GRPC_RETRY_INTERVAL_SECS",
        default_value_t = GrpcTransportConfig::default().retry_interval.as_secs(),
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grpc_retry_interval_secs: u64,

    /// Maximum duration for each sidecar gRPC startup phase.
    #[arg(
        long = "grpc-startup-deadline-secs",
        env = "DYN_SIDECAR_GRPC_STARTUP_DEADLINE_SECS",
        default_value_t = GrpcTransportConfig::default().startup_deadline.as_secs(),
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub grpc_startup_deadline_secs: u64,

    /// Per-message byte limit in both directions, including Triton HTTP bodies.
    /// Overrides DYN_MAX_REQUEST_SIZE_MB. The engine default is 64 MiB.
    #[arg(
        long = "grpc-max-message-size-bytes",
        env = dynamo_runtime::config::environment_names::request_plane::DYN_SIDECAR_GRPC_MAX_MESSAGE_SIZE_BYTES,
    )]
    pub grpc_max_message_size_bytes: Option<NonZeroUsize>,
}

impl GrpcTransportArgs {
    pub fn config(&self) -> GrpcTransportConfig {
        GrpcTransportConfig {
            max_message_size_bytes: self
                .grpc_max_message_size_bytes
                .unwrap_or_else(|| GrpcTransportConfig::default().max_message_size_bytes),
            connections: self.grpc_connections,
            connect_attempt_timeout: Duration::from_secs(self.grpc_connect_attempt_timeout_secs),
            retry_interval: Duration::from_secs(self.grpc_retry_interval_secs),
            startup_deadline: Duration::from_secs(self.grpc_startup_deadline_secs),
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use clap::Parser;

    use super::{GrpcTransportConfig, SidecarArgs};

    #[derive(Parser)]
    struct TestArgs {
        #[command(flatten)]
        sidecar: SidecarArgs,
    }

    #[test]
    fn message_size_precedence() {
        use dynamo_runtime::config::environment_names::request_plane::{
            DYN_MAX_REQUEST_SIZE_MB, DYN_SIDECAR_GRPC_MAX_MESSAGE_SIZE_BYTES,
            DYN_TCP_MAX_MESSAGE_SIZE,
        };
        let parse = |extra: &[&str]| {
            TestArgs::try_parse_from(
                ["test", "--grpc-endpoint", "127.0.0.1:50051"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
            .unwrap()
            .sidecar
            .grpc
            .config()
            .max_message_size_bytes
            .get()
        };
        for (shared, grpc, expected) in [
            (None, None, 64 * 1024 * 1024),
            (Some("128"), None, 128 * 1024 * 1024),
            (Some("128"), Some("4096"), 4096),
        ] {
            temp_env::with_vars(
                [
                    (DYN_MAX_REQUEST_SIZE_MB, shared),
                    (DYN_TCP_MAX_MESSAGE_SIZE, Some("268435456")),
                    (DYN_SIDECAR_GRPC_MAX_MESSAGE_SIZE_BYTES, grpc),
                ],
                || {
                    assert_eq!(parse(&[]), expected);
                    assert_eq!(parse(&["--grpc-max-message-size-bytes", "8192"]), 8192);
                },
            );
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
        // The flags are whole seconds, so each default must survive `as_secs()`.
        let expected = GrpcTransportConfig::default();
        assert_eq!(config.connections, expected.connections);
        assert_eq!(
            config.connect_attempt_timeout,
            expected.connect_attempt_timeout
        );
        assert_eq!(config.retry_interval, expected.retry_interval);
        assert_eq!(config.startup_deadline, expected.startup_deadline);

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
        ])
        .expect("parse overrides");
        let config = overrides.sidecar.grpc.config();
        assert_eq!(config.connections.get(), 2);
        assert_eq!(config.connect_attempt_timeout, Duration::from_secs(7));
        assert_eq!(config.retry_interval, Duration::from_secs(3));
        assert_eq!(config.startup_deadline, Duration::from_secs(11));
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
