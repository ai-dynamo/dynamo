// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line flags for a gRPC sidecar: [`GrpcTransportArgs`] and
//! [`SidecarArgs`], which flattens the worker flags
//! ([`dynamo_backend_common::CommonArgs`]) with the engine endpoint and the
//! transport settings.

use std::num::{NonZeroU32, NonZeroUsize};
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
}

impl GrpcTransportArgs {
    pub fn config(&self) -> GrpcTransportConfig {
        GrpcTransportConfig {
            connections: self.grpc_connections,
            connect_attempt_timeout: Duration::from_secs(self.grpc_connect_attempt_timeout_secs),
            retry_interval: Duration::from_secs(self.grpc_retry_interval_secs),
            startup_deadline: Duration::from_secs(self.grpc_startup_deadline_secs),
        }
    }
}

/// The worker output-token ceiling, for sidecars whose engine applies it.
#[derive(Args, Clone, Debug)]
pub struct OutputTokenLimitArgs {
    /// Worker-side output token ceiling. Smaller client budgets are honored;
    /// larger or omitted budgets are clamped to it. A native SGLang `/generate`
    /// request with no `max_new_tokens` keeps SGLang's default unless the
    /// ceiling is lower; set `SGLANG_MAX_NEW_TOKENS_LIMIT` on the SGLang server
    /// to bound it.
    /// Disabled by default.
    #[arg(long = "max-output-tokens", env = "DYN_OUTPUT_TOKEN_LIMIT")]
    pub max_output_tokens: Option<NonZeroU32>,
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
