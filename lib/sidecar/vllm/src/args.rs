// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroU32;

use clap::{CommandFactory, error::ErrorKind};
use dynamo_backend_common::{CommonArgs, ModelInput, WorkerConfig};
use dynamo_sidecar_common::{GrpcEndpoint, GrpcTransportArgs, HttpEndpoint, SidecarStartupError};
use dynamo_vllm::{AsrOptions, VllmEngineOptions};

fn parse_http_endpoint(raw: &str) -> Result<HttpEndpoint, String> {
    HttpEndpoint::parse(raw, "--vllm-http-endpoint").map_err(|error| error.to_string())
}

fn parse_grpc_endpoint(raw: &str) -> Result<GrpcEndpoint, String> {
    GrpcEndpoint::parse(raw, "--grpc-endpoint").map_err(|error| error.to_string())
}

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-vllm-sidecar",
    about = "Serve native vLLM endpoints over gRPC, or use --endpoint-types realtime for streaming transcription"
)]
pub struct Args {
    #[command(flatten)]
    common: CommonArgs,

    /// Native engine gRPC endpoint as host:port, a plaintext gRPC/HTTP URL, or unix:///ABSOLUTE/PATH.
    #[arg(long, env = "DYN_SIDECAR_GRPC_ENDPOINT", value_parser = parse_grpc_endpoint)]
    grpc_endpoint: Option<GrpcEndpoint>,

    #[command(flatten)]
    grpc: GrpcTransportArgs,

    /// Publish only this realtime model ID. By default, discover the base model and its aliases.
    #[arg(long)]
    model: Option<String>,

    /// vLLM HTTP base URL. Required for realtime, optional for RL compatibility operations.
    #[arg(long, env = "VLLM_HTTP_ENDPOINT", value_parser = parse_http_endpoint)]
    vllm_http_endpoint: Option<HttpEndpoint>,

    /// Optional total RL process world size for vLLM versions that omit it from gRPC metadata.
    ///
    /// The value includes tensor, pipeline, prefill-context, and data parallelism.
    #[arg(long, env = "DYN_VLLM_RL_WORLD_SIZE")]
    vllm_rl_world_size: Option<NonZeroU32>,
}

impl Args {
    pub(crate) fn is_realtime(&self) -> bool {
        self.common
            .endpoint_types
            .split(',')
            .any(|kind| kind.trim().eq_ignore_ascii_case("realtime"))
    }

    /// Build native engine options for a gRPC worker.
    pub fn native_engine_options(mut self) -> Result<VllmEngineOptions, SidecarStartupError> {
        if self.model.is_some() {
            return Err(Self::command()
                .error(
                    ErrorKind::ArgumentConflict,
                    "--model is only supported with --endpoint-types realtime",
                )
                .into());
        }
        let endpoint = self.grpc_endpoint.ok_or_else(|| {
            Self::command().error(
                ErrorKind::MissingRequiredArgument,
                "--grpc-endpoint is required for native vLLM endpoints",
            )
        })?;
        Ok(VllmEngineOptions {
            endpoint,
            transport: self.grpc.config(),
            http_endpoint: self.vllm_http_endpoint,
            rl_world_size: self.vllm_rl_world_size,
            structural_tag: self.common.dyn_structural_tag.take(),
            worker: self.common.worker_config(),
        })
    }

    pub(crate) fn realtime_options(
        self,
    ) -> Result<(AsrOptions, WorkerConfig), SidecarStartupError> {
        let mut config = self.common.worker_config();
        config.model_input = ModelInput::Text;
        config.enable_local_indexer = false;
        config.enable_kv_routing = false;
        config.validate_realtime()?;
        let options = AsrOptions {
            http_endpoint: self.vllm_http_endpoint.ok_or_else(|| {
                Self::command().error(
                    ErrorKind::MissingRequiredArgument,
                    "--endpoint-types realtime requires --vllm-http-endpoint",
                )
            })?,
            model: self.model,
        };
        options.validate()?;
        Ok((options, config))
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use clap::Parser;
    use dynamo_backend_common::args::StructuralTagFlag;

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
        .native_engine_options()
        .unwrap();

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
            .native_engine_options()
            .unwrap();
        assert_eq!(options.structural_tag, None);
        assert_eq!(options.http_endpoint, None);
        assert_eq!(options.rl_world_size, None);
    }

    #[test]
    fn zero_rl_world_size_is_rejected() {
        let error = <Args as clap::Parser>::try_parse_from([
            "dynamo-vllm-sidecar",
            "--grpc-endpoint",
            "http://127.0.0.1:1",
            "--vllm-http-endpoint",
            "http://worker:8120",
            "--enable-rl",
            "--vllm-rl-world-size",
            "0",
        ])
        .expect_err("configured world size must be positive");
        assert!(error.to_string().contains("--vllm-rl-world-size"));
    }

    fn parse(
        endpoint_types: &str,
        extra: &[&str],
    ) -> Result<(AsrOptions, WorkerConfig), SidecarStartupError> {
        let mut argv = vec![
            "dynamo-vllm-sidecar",
            "--endpoint-types",
            endpoint_types,
            "--vllm-http-endpoint",
            "http://127.0.0.1:8000",
        ];
        argv.extend_from_slice(extra);
        Args::try_parse_from(argv)?.realtime_options()
    }

    #[test]
    fn asr_registers_realtime_without_grpc_or_tokenization() {
        let (options, config) = parse(
            "realtime",
            &["--namespace", "audio", "--discovery-backend", "file"],
        )
        .unwrap();
        assert!(options.model.is_none());
        assert_eq!(config.namespace, "audio");
        assert_eq!(config.runtime.discovery_backend.as_deref(), Some("file"));
        assert_eq!(config.endpoint_types, "realtime");
        assert_eq!(config.model_input, ModelInput::Text);
        assert!(!config.enable_local_indexer);
        assert!(!config.enable_kv_routing);
        assert!(config.model_name.is_empty());
    }

    #[test]
    fn asr_rejects_non_realtime_worker_configuration_before_connecting() {
        for (types, extra) in [
            ("chat,realtime", &[][..]),
            ("realtime", &["--disaggregation-mode", "prefill"]),
            ("realtime", &["--route-to-encoder"]),
            ("realtime", &["--enable-rl"]),
        ] {
            assert!(parse(types, extra).is_err());
        }
    }

    #[test]
    fn asr_rejects_an_explicit_blank_model_before_connecting() {
        let error = parse("realtime", &["--model", " "]).unwrap_err();
        assert!(error.to_string().contains("nonempty served model"));
    }
}
