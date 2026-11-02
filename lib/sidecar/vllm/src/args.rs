// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::transport::HttpEndpoint;
use dynamo_sidecar_common::SidecarArgs;
use dynamo_vllm::{KvConnector as EngineKvConnector, VllmEngineOptions};

use std::num::NonZeroU32;

fn parse_http_endpoint(raw: &str) -> Result<HttpEndpoint, String> {
    HttpEndpoint::parse(raw, "--vllm-http-endpoint").map_err(|error| error.to_string())
}

/// The vLLM KV-transfer connector the engine runs (`--kv-transfer-config`'s
/// `kv_connector`).
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvConnector {
    #[default]
    #[value(name = "NixlConnector")]
    Nixl,
    #[value(name = "MooncakeConnector")]
    Mooncake,
}

/// vLLM's default VLLM_MOONCAKE_BOOTSTRAP_PORT.
pub(crate) const DEFAULT_MOONCAKE_BOOTSTRAP_PORT: u16 = 8998;

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-vllm-sidecar",
    about = "Run a Dynamo worker against vLLM's native gRPC service"
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Optional controller-routable vLLM HTTP base URL for RL compatibility operations.
    #[arg(
        long,
        env = "VLLM_HTTP_ENDPOINT",
        value_parser = parse_http_endpoint
    )]
    pub vllm_http_endpoint: Option<HttpEndpoint>,

    /// Optional total RL process world size for vLLM versions that omit it from gRPC metadata.
    ///
    /// The value includes tensor, pipeline, prefill-context, and data parallelism.
    #[arg(long, env = "DYN_VLLM_RL_WORLD_SIZE")]
    pub vllm_rl_world_size: Option<NonZeroU32>,

    /// The engine's KV-transfer connector.
    #[arg(
        long,
        env = "DYN_VLLM_KV_CONNECTOR",
        value_enum,
        default_value = "NixlConnector"
    )]
    pub kv_connector: KvConnector,

    /// Host the decode worker uses to reach this pod's Mooncake bootstrap
    /// server, typically injected from `status.podIP`. Required when a prefill
    /// worker runs `--kv-connector MooncakeConnector`.
    #[arg(long, env = "DYN_VLLM_MOONCAKE_BOOTSTRAP_HOST")]
    pub mooncake_bootstrap_host: Option<String>,

    /// Mooncake bootstrap server port. Shares the engine's
    /// VLLM_MOONCAKE_BOOTSTRAP_PORT variable.
    #[arg(
        long,
        env = "VLLM_MOONCAKE_BOOTSTRAP_PORT",
        default_value_t = DEFAULT_MOONCAKE_BOOTSTRAP_PORT
    )]
    pub mooncake_bootstrap_port: u16,
}

impl Args {
    /// The engine options these arguments describe.
    pub fn engine_options(self) -> VllmEngineOptions {
        let mut common = self.sidecar.common;
        VllmEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            http_endpoint: self.vllm_http_endpoint,
            rl_world_size: self.vllm_rl_world_size,
            structural_tag: common.dyn_structural_tag.take(),
            kv_connector: match self.kv_connector {
                KvConnector::Nixl => EngineKvConnector::Nixl,
                KvConnector::Mooncake => EngineKvConnector::Mooncake,
            },
            mooncake_bootstrap_host: self.mooncake_bootstrap_host,
            mooncake_bootstrap_port: self.mooncake_bootstrap_port,
            worker: common.worker_config(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use clap::Parser;
    use dynamo_backend_common::structural_tag::StructuralTagFlag;

    use super::*;

    #[test]
    fn engine_options_carry_every_argument() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:12345",
            "--grpc-connections",
            "3",
            "--grpc-connect-attempt-timeout-secs",
            "7",
            "--grpc-retry-interval-secs",
            "2",
            "--grpc-startup-deadline-secs",
            "11",
            "--vllm-http-endpoint",
            "http://worker.example:8120",
            "--vllm-rl-world-size",
            "4",
            "--dyn-structural-tag",
            "false",
            "--kv-connector",
            "MooncakeConnector",
            "--mooncake-bootstrap-host",
            "10.0.0.1",
            "--mooncake-bootstrap-port",
            "8999",
            "--request-plane",
            "tcp",
            "--namespace",
            "test-namespace",
            "--component",
            "custom-component",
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
        ])
        .unwrap()
        .engine_options();

        assert_eq!(options.endpoint.as_str(), "http://worker.example:12345");
        assert_eq!(options.transport.connections.get(), 3);
        assert_eq!(
            options.transport.connect_attempt_timeout,
            Duration::from_secs(7)
        );
        assert_eq!(options.transport.retry_interval, Duration::from_secs(2));
        assert_eq!(options.transport.startup_deadline, Duration::from_secs(11));
        assert_eq!(
            options.http_endpoint,
            Some(parse_http_endpoint("http://worker.example:8120").unwrap())
        );
        assert_eq!(options.rl_world_size, NonZeroU32::new(4));
        // An explicit `false`, which the engine must not turn back on.
        assert_eq!(options.structural_tag, Some(StructuralTagFlag(None)));
        assert_eq!(options.kv_connector, EngineKvConnector::Mooncake);
        assert_eq!(options.mooncake_bootstrap_host.as_deref(), Some("10.0.0.1"));
        assert_eq!(options.mooncake_bootstrap_port, 8999);

        let worker = options.worker;
        assert_eq!(worker.runtime.request_plane.as_deref(), Some("tcp"));
        // `DYN_NAMESPACE_WORKER_SUFFIX` would append to the namespace.
        assert!(worker.namespace.starts_with("test-namespace"));
        assert_eq!(worker.component, "custom-component");
        assert_eq!(worker.endpoint, "tokens");
        assert_eq!(worker.endpoint_types, "completions");
        assert_eq!(
            worker.custom_jinja_template.as_deref(),
            Some(Path::new("template.jinja"))
        );
        assert_eq!(worker.tool_call_parser.as_deref(), Some("hermes"));
        assert_eq!(worker.reasoning_parser.as_deref(), Some("qwen3"));
        assert!(!worker.exclude_tools_when_tool_choice_none);
        assert!(worker.disaggregation_mode.is_decode());
        assert!(worker.route_to_encoder);
        assert!(worker.enable_rl);
    }

    #[test]
    fn structural_tags_are_left_to_the_engine_when_the_flag_is_absent() {
        let options = Args::try_parse_from(["sidecar", "--grpc-endpoint", "worker.example:12345"])
            .unwrap()
            .engine_options();
        assert_eq!(options.structural_tag, None);
        assert_eq!(options.http_endpoint, None);
        assert_eq!(options.rl_world_size, None);
        assert_eq!(options.kv_connector, EngineKvConnector::Nixl);
        assert_eq!(options.mooncake_bootstrap_host, None);
        assert_eq!(options.mooncake_bootstrap_port, 8998);
    }
}
