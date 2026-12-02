// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line flags: [`CommonArgs`], which every Rust backend needs, and
//! [`GrpcTransportArgs`] and [`SidecarArgs`], which a gRPC sidecar adds.
//!
//! `CommonArgs` flag names match the Python runtime's `WorkerConfig` knobs so
//! operators see the same CLI surface across Rust and Python backends. A
//! binary extends these with its own `clap` `Args` using `#[command(flatten)]`.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use clap::Args;
use dynamo_backend_common::structural_tag::{
    StructuralTagFlag, parse_structural_tag, resolve_structural_tag,
};
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
use dynamo_backend_common::{DisaggregationMode, RuntimeConfig, WorkerConfig};
use dynamo_model_card::local_model::runtime_config::StructuralTagConfig;

/// CLI flags that every Rust backend needs. Flatten these into your engine's
/// `Args` struct:
///
/// ```ignore
/// #[derive(clap::Parser)]
/// struct EngineArgs {
///     #[clap(flatten)]
///     common: CommonArgs,
///
///     #[arg(long, default_value = "sample-model")]
///     model_name: String,
/// }
/// ```
#[derive(Args, Clone, Debug)]
pub struct CommonArgs {
    #[command(flatten)]
    pub runtime: RuntimeConfig,

    /// Dynamo namespace for discovery routing. `DYN_NAMESPACE_WORKER_SUFFIX`
    /// is appended as `-{suffix}` unless it is empty or already present.
    #[arg(
        long,
        default_value = "dynamo",
        env = "DYN_NAMESPACE",
        value_parser = parse_worker_namespace
    )]
    pub namespace: String,

    /// Component name within the namespace.
    #[arg(long, default_value = "backend", env = "DYN_COMPONENT")]
    pub component: String,

    /// Endpoint name exposed by this worker.
    #[arg(long, default_value = "generate", env = "DYN_ENDPOINT")]
    pub endpoint: String,

    /// Comma-separated list of supported endpoint types
    /// (`chat`, `completions`, `embeddings`, ...).
    #[arg(long, default_value = "chat,completions", env = "DYN_ENDPOINT_TYPES")]
    pub endpoint_types: String,

    /// Optional path to a custom Jinja chat template, used instead of the
    /// template shipped with the model.
    #[arg(long, env = "DYN_CUSTOM_JINJA_TEMPLATE")]
    pub custom_jinja_template: Option<PathBuf>,

    /// Dynamo frontend tool-call parser name for this model.
    #[arg(long = "dyn-tool-call-parser", env = "DYN_TOOL_CALL_PARSER")]
    pub dyn_tool_call_parser: Option<String>,

    /// Dynamo frontend reasoning parser name for this model.
    #[arg(long = "dyn-reasoning-parser", env = "DYN_REASONING_PARSER")]
    pub dyn_reasoning_parser: Option<String>,

    /// Exclude tools from the chat template when tool_choice is none.
    #[arg(
        long = "exclude-tools-when-tool-choice-none",
        env = "DYN_EXCLUDE_TOOLS_WHEN_TOOL_CHOICE_NONE",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub exclude_tools_when_tool_choice_none: bool,

    /// Structural-tag guided decoding for tool calls: `true`, `false`, or a JSON object.
    #[arg(
        long = "dyn-structural-tag",
        env = "DYN_STRUCTURAL_TAG",
        num_args = 0..=1,
        default_missing_value = "true",
        value_parser = parse_structural_tag
    )]
    pub dyn_structural_tag: Option<StructuralTagFlag>,

    /// Disaggregation role: `agg` (default), `prefill`, `decode`, or `encode`.
    /// Prefill workers register with `ModelType::empty()` and
    /// `WorkerType::Prefill` regardless of `endpoint_types`; decode and encode
    /// workers do not advertise a local KV indexer. Encode workers register as
    /// `WorkerType::Encode` and are not exposed on the public chat/completions
    /// surface.
    #[arg(
        long,
        value_enum,
        default_value_t = DisaggregationMode::Aggregated,
        env = "DYN_DISAGGREGATION_MODE",
    )]
    pub disaggregation_mode: DisaggregationMode,

    /// Declare an upstream Encode peer in this worker's topology `needs`.
    /// Meaningful only on `--disaggregation-mode agg` and `prefill`.
    /// Setting it on `decode` or `encode` is rejected at startup.
    ///
    /// Scope: Rust backends consuming `CommonArgs` via clap. Python
    /// backends populate this from their own runtime config -- the Python
    /// shim does not read this env var.
    #[arg(long, default_value_t = false, env = "DYN_ROUTE_TO_ENCODER")]
    pub route_to_encoder: bool,

    /// Publish this worker's engine control/update routes on the RL request-plane endpoint.
    #[arg(long, default_value_t = false, env = "DYN_ENABLE_RL")]
    pub enable_rl: bool,
}

impl CommonArgs {
    /// The worker settings these arguments carry. A backend adds what its
    /// engine reports (model, served name, role-specific settings) on top.
    ///
    /// `structural_tag` is not set. Its default depends on the backend, so
    /// the caller takes `dyn_structural_tag`, or resolves it with
    /// [`Self::structural_tag`], before this call consumes the arguments.
    pub fn worker_config(self) -> WorkerConfig {
        WorkerConfig {
            runtime: self.runtime,
            namespace: self.namespace,
            component: self.component,
            endpoint: self.endpoint,
            endpoint_types: self.endpoint_types,
            custom_jinja_template: self.custom_jinja_template,
            reasoning_parser: self.dyn_reasoning_parser,
            tool_call_parser: self.dyn_tool_call_parser,
            exclude_tools_when_tool_choice_none: self.exclude_tools_when_tool_choice_none,
            disaggregation_mode: self.disaggregation_mode,
            route_to_encoder: self.route_to_encoder,
            enable_rl: self.enable_rl,
            ..Default::default()
        }
    }

    /// The flag's value, or the always-on policy when unset and `on_by_default`.
    pub fn structural_tag(&self, on_by_default: bool) -> Option<StructuralTagConfig> {
        resolve_structural_tag(self.dyn_structural_tag.as_ref(), on_by_default)
    }
}

fn parse_worker_namespace(namespace: &str) -> Result<String, std::convert::Infallible> {
    let Ok(suffix) = std::env::var("DYN_NAMESPACE_WORKER_SUFFIX") else {
        return Ok(namespace.to_owned());
    };
    if suffix.is_empty() {
        return Ok(namespace.to_owned());
    }
    let suffix = format!("-{suffix}");
    if namespace.ends_with(&suffix) {
        return Ok(namespace.to_owned());
    }
    Ok(format!("{namespace}{suffix}"))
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

    use super::{CommonArgs, GrpcTransportConfig, SidecarArgs};

    #[derive(Parser)]
    struct TestArgs {
        #[command(flatten)]
        sidecar: SidecarArgs,
    }

    #[derive(Parser)]
    struct CommonTestArgs {
        #[command(flatten)]
        common: CommonArgs,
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

    #[test]
    #[serial_test::serial]
    fn runtime_environment_values_remain_compatible() {
        temp_env::with_vars(
            [
                ("DYN_DISCOVERY_BACKEND", Some("mem")),
                ("DYN_REQUEST_PLANE", Some("TCP")),
                ("DYN_RESPONSE_PLANE", None),
                ("DYN_EVENT_PLANE", Some("")),
            ],
            || {
                let args = CommonTestArgs::try_parse_from(["test"]).unwrap();
                let config = args.common.runtime.to_distributed_config().unwrap();
                assert_eq!(
                    config.request_plane,
                    dynamo_runtime::distributed::RequestPlaneMode::Tcp
                );
                assert_eq!(
                    config.event_transport_kind,
                    dynamo_runtime::discovery::EventTransportKind::Zmq
                );
            },
        );
    }

    #[test]
    #[serial_test::serial]
    fn worker_config_carries_the_common_settings() {
        // Every flag that `worker_config` maps, at a value that is not its default.
        // The suffix would append to the namespace while the flags are parsed.
        let args = temp_env::with_vars([("DYN_NAMESPACE_WORKER_SUFFIX", None::<&str>)], || {
            CommonTestArgs::try_parse_from([
                "test",
                "--request-plane",
                "tcp",
                "--namespace",
                "ns",
                "--component",
                "custom",
                "--endpoint",
                "tokens",
                "--endpoint-types",
                "completions",
                "--custom-jinja-template",
                "template.jinja",
                "--dyn-tool-call-parser",
                "hermes",
                "--dyn-reasoning-parser",
                "qwen3",
                "--exclude-tools-when-tool-choice-none",
                "false",
                "--disaggregation-mode",
                "decode",
                "--route-to-encoder",
                "--enable-rl",
                // Not mapped: the backend resolves it.
                "--dyn-structural-tag",
            ])
            .unwrap()
        });
        assert!(args.common.structural_tag(false).is_some());
        let config = args.common.worker_config();
        assert!(config.structural_tag.is_none());
        assert_eq!(config.runtime.request_plane.as_deref(), Some("tcp"));
        assert_eq!(config.namespace, "ns");
        assert_eq!(config.component, "custom");
        assert_eq!(config.endpoint, "tokens");
        assert_eq!(config.endpoint_types, "completions");
        assert_eq!(
            config.custom_jinja_template.as_deref(),
            Some(std::path::Path::new("template.jinja"))
        );
        assert_eq!(config.tool_call_parser.as_deref(), Some("hermes"));
        assert_eq!(config.reasoning_parser.as_deref(), Some("qwen3"));
        assert!(!config.exclude_tools_when_tool_choice_none);
        assert!(config.disaggregation_mode.is_decode());
        assert!(config.route_to_encoder);
        assert!(config.enable_rl);
        // Engine-reported settings are the backend's to fill in.
        assert!(config.model_name.is_empty());
        assert!(config.served_model_name.is_none());
    }

    #[test]
    #[serial_test::serial]
    fn worker_suffix_is_applied_once_to_namespace() {
        for (namespace, suffix, argv, expected) in [
            (Some("dynamo"), Some("qa1"), &["test"][..], "dynamo-qa1"),
            (Some("dynamo-qa1"), Some("qa1"), &["test"][..], "dynamo-qa1"),
            (Some("dynamo"), Some(""), &["test"][..], "dynamo"),
            (Some("dynamo"), None, &["test"][..], "dynamo"),
            (None, Some("qa1"), &["test"][..], "dynamo-qa1"),
            (
                Some("ignored"),
                Some("qa1"),
                &["test", "--namespace", "cli"][..],
                "cli-qa1",
            ),
        ] {
            temp_env::with_vars(
                [
                    ("DYN_NAMESPACE", namespace),
                    ("DYN_NAMESPACE_WORKER_SUFFIX", suffix),
                ],
                || {
                    let args = CommonTestArgs::try_parse_from(argv).unwrap();
                    assert_eq!(args.common.namespace, expected);
                },
            );
        }
    }
}
