// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::NixlPushEndpoint;
use dynamo_backend_common::transport::HttpEndpoint;
use dynamo_sidecar_common::SidecarArgs;
use dynamo_vllm::VllmEngineOptions;

use std::num::NonZeroU32;

fn parse_http_endpoint(raw: &str) -> Result<HttpEndpoint, String> {
    HttpEndpoint::parse(raw, "--vllm-http-endpoint").map_err(|error| error.to_string())
}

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

    /// Engine ID of a prefill engine that runs vLLM's `NixlPushConnector`
    /// (`engine_id` in `--kv-transfer-config`).
    ///
    /// When set on a prefill worker, the sidecar publishes the engine's NIXL
    /// side-channel coordinates, and the frontend routes decode while prefill
    /// runs. vLLM does not report these values, so they must agree with the
    /// engine's configuration. When unset, the handoff is sequential.
    #[arg(
        long,
        env = "DYN_VLLM_NIXL_PUSH_ENGINE_ID",
        requires = "nixl_push_host"
    )]
    pub nixl_push_engine_id: Option<String>,

    /// NIXL side-channel host of the engine, as decode engines reach it.
    #[arg(long, env = "VLLM_NIXL_SIDE_CHANNEL_HOST")]
    pub nixl_push_host: Option<String>,

    /// NIXL side-channel port of the engine.
    #[arg(long, env = "VLLM_NIXL_SIDE_CHANNEL_PORT", default_value_t = 5600)]
    pub nixl_push_port: u16,

    /// Tensor-parallel size of the engine.
    #[arg(long, env = "DYN_VLLM_NIXL_PUSH_TP_SIZE", default_value_t = 1)]
    pub nixl_push_tensor_parallel_size: u32,

    /// Pipeline-parallel size of the engine.
    #[arg(long, env = "DYN_VLLM_NIXL_PUSH_PP_SIZE", default_value_t = 1)]
    pub nixl_push_pipeline_parallel_size: u32,
}

impl Args {
    /// The engine options these arguments describe.
    pub fn engine_options(self) -> VllmEngineOptions {
        let mut common = self.sidecar.common;
        // The host alone enables nothing: the engine container commonly has
        // `VLLM_NIXL_SIDE_CHANNEL_HOST` for the pull-mode connector also.
        let nixl_push =
            self.nixl_push_engine_id
                .zip(self.nixl_push_host)
                .map(|(engine_id, host)| NixlPushEndpoint {
                    engine_id,
                    host,
                    port: self.nixl_push_port,
                    tensor_parallel_size: self.nixl_push_tensor_parallel_size,
                    pipeline_parallel_size: self.nixl_push_pipeline_parallel_size,
                });
        VllmEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            http_endpoint: self.vllm_http_endpoint,
            rl_world_size: self.vllm_rl_world_size,
            structural_tag: common.dyn_structural_tag.take(),
            nixl_push,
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
        assert_eq!(options.nixl_push, None);
    }

    #[test]
    fn nixl_push_coordinates_need_an_engine_id_and_a_host() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:12345",
            "--disaggregation-mode",
            "prefill",
            "--nixl-push-engine-id",
            "prefill-0",
            "--nixl-push-host",
            "10.0.0.5",
            "--nixl-push-port",
            "5601",
            "--nixl-push-tensor-parallel-size",
            "4",
        ])
        .unwrap()
        .engine_options();
        assert_eq!(
            options.nixl_push,
            Some(NixlPushEndpoint {
                engine_id: "prefill-0".to_string(),
                host: "10.0.0.5".to_string(),
                port: 5601,
                tensor_parallel_size: 4,
                pipeline_parallel_size: 1,
            })
        );

        // The host alone, which the pull-mode connector uses also, publishes nothing.
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:12345",
            "--nixl-push-host",
            "10.0.0.5",
        ])
        .unwrap()
        .engine_options();
        assert_eq!(options.nixl_push, None);
    }
}
