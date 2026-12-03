// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::transport::HttpEndpoint;
use dynamo_sidecar_common::SidecarArgs;
use dynamo_vllm::{VllmEngineOptions, VllmMooncakeStoreConfig, parse_vllm_mooncake_store_config};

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

    /// Optional vLLM `MooncakeStoreConnector` layout metadata (inline JSON or `@path`)
    /// advertised in runtime config for Dynamo's shared KV cache router.
    #[arg(
        long,
        env = "DYN_VLLM_MOONCAKE_STORE_CONFIG",
        value_parser = parse_vllm_mooncake_store_config
    )]
    pub vllm_mooncake_store_config: Option<VllmMooncakeStoreConfig>,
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
            mooncake_store_config: self.vllm_mooncake_store_config,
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
        assert_eq!(options.mooncake_store_config, None);
    }

    #[test]
    fn mooncake_store_config_parses_inline_json_and_at_file() {
        let inline = r#"{"model_name":"Qwen3-0.6B","block_size":16,"tp_size":2,"kv_events_endpoint":"tcp://127.0.0.1:5557"}"#;
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:12345",
            "--vllm-mooncake-store-config",
            inline,
        ])
        .unwrap()
        .engine_options();
        let cfg = options.mooncake_store_config.expect("parsed inline config");
        assert_eq!(cfg.model_name, "Qwen3-0.6B");
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.tp_size, 2);
        assert_eq!(cfg.hash_algo, "sha256");
        assert_eq!(
            cfg.kv_events_endpoint.as_deref(),
            Some("tcp://127.0.0.1:5557")
        );

        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            file.path(),
            r#"{"model_name":"GLM-5.3","block_size":256,"hash_algo":"sha256_cbor","cache_prefix":"prod","key_layout":"logical_page","store_shard_count":1}"#,
        )
        .unwrap();
        let at_path = format!("@{}", file.path().display());
        let file_options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:12345",
            "--vllm-mooncake-store-config",
            &at_path,
        ])
        .unwrap()
        .engine_options();
        let file_cfg = file_options
            .mooncake_store_config
            .expect("parsed @path config");
        assert_eq!(file_cfg.model_name, "GLM-5.3");
        assert_eq!(file_cfg.block_size, 256);
        assert_eq!(file_cfg.hash_algo, "sha256_cbor");
        assert_eq!(file_cfg.cache_prefix, "prod");
        assert_eq!(file_cfg.key_layout.as_deref(), Some("logical_page"));
        assert_eq!(file_cfg.store_shard_count, Some(1));
    }

    #[test]
    fn mooncake_store_config_rejects_invalid_json_missing_file_and_bad_fields() {
        for bad in [
            "not-json",
            "@/nonexistent/mooncake_store.json",
            r#"{"model_name":"Qwen3-0.6B","block_size":0}"#,
            r#"{"model_name":"Qwen3-0.6B","block_size":16,"hash_algo":"xxhash"}"#,
            r#"{"model_name":"Qwen3-0.6B","block_size":16,"key_layout":"bogus"}"#,
            r#"{"model_name":"Qwen3-0.6B","block_size":16,"key_layout":"logical_page"}"#,
        ] {
            assert!(
                Args::try_parse_from([
                    "sidecar",
                    "--grpc-endpoint",
                    "worker.example:12345",
                    "--vllm-mooncake-store-config",
                    bad,
                ])
                .is_err(),
                "expected failure for {bad}"
            );
        }
    }
}
