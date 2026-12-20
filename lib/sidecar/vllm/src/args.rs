// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::transport::HttpEndpoint;
use dynamo_sidecar_common::SidecarArgs;
use dynamo_vllm::{VllmEngineOptions, VllmSpecDecodeOptions};

use std::num::NonZeroU32;

fn parse_http_endpoint(raw: &str) -> Result<HttpEndpoint, String> {
    HttpEndpoint::parse(raw, "--vllm-http-endpoint").map_err(|error| error.to_string())
}

fn parse_json_object(raw: &str) -> Result<serde_json::Value, String> {
    match serde_json::from_str(raw) {
        Ok(value @ serde_json::Value::Object(_)) => Ok(value),
        Ok(_) => Err("expected a JSON object".to_string()),
        Err(error) => Err(format!("invalid JSON: {error}")),
    }
}

/// Disaggregated speculative decoding: the card fields, the pairing taint, and where a
/// Topology B target decoder passes each session's descriptor to vLLM.
#[derive(clap::Args, Clone, Debug)]
pub struct SpecDecodeArgs {
    /// Speculative-decoding role published on the card: `target` on a target model's
    /// decoders, `draft` on a draft model's prefill workers.
    #[arg(long, env = "DYN_VLLM_MODEL_ROLE", value_parser = ["target", "draft"])]
    pub model_role: Option<String>,

    /// The draft model's name, published on a target model's decoders.
    #[arg(long, env = "DYN_VLLM_DRAFT_MODEL")]
    pub draft_model: Option<String>,

    /// The versioned speculative-decoding block published on the card, as a JSON object such
    /// as `{"version": 1, "order": "session"}`.
    #[arg(long, env = "DYN_VLLM_DISAGG_SPEC_DECODE", value_parser = parse_json_object)]
    pub disagg_spec_decode: Option<serde_json::Value>,

    /// The draft decoder this worker is paired with, published as the
    /// `dynamo.spec_decode/draft_decoder=<id>` taint. Fixed at registration. Required on a
    /// session target decoder.
    #[arg(long, env = "DYN_VLLM_SPEC_DECODE_DRAFT_DECODER")]
    pub spec_decode_draft_decoder: Option<String>,

    /// The `kv_transfer_params` key under which a session target decoder passes each request's
    /// session descriptor to vLLM, as the descriptor's JSON text, for the engine plugin to
    /// parse; a release request passes `{"release_only":true}` there. A request whose prefill
    /// handoff already has the key is refused. Defaults to `disagg_spec_decode`; must not be
    /// empty.
    #[arg(long, env = "DYN_VLLM_SPEC_DECODE_DESCRIPTOR_KEY")]
    pub spec_decode_descriptor_key: Option<String>,
}

impl SpecDecodeArgs {
    fn options(self) -> VllmSpecDecodeOptions {
        VllmSpecDecodeOptions {
            model_role: self.model_role,
            draft_model: self.draft_model,
            disagg_spec_decode: self.disagg_spec_decode,
            draft_decoder: self.spec_decode_draft_decoder,
            descriptor_key: self.spec_decode_descriptor_key,
        }
    }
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

    #[command(flatten)]
    pub spec_decode: SpecDecodeArgs,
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
            spec_decode: self.spec_decode.options(),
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
            "--model-role",
            "target",
            "--draft-model",
            "draft-model",
            "--disagg-spec-decode",
            r#"{"version": 1, "order": "session"}"#,
            "--spec-decode-draft-decoder",
            "dd-0",
            "--spec-decode-descriptor-key",
            "session_descriptor",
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
        assert_eq!(
            options.spec_decode,
            VllmSpecDecodeOptions {
                model_role: Some("target".into()),
                draft_model: Some("draft-model".into()),
                disagg_spec_decode: Some(serde_json::json!({"version": 1, "order": "session"})),
                draft_decoder: Some("dd-0".into()),
                descriptor_key: Some("session_descriptor".into()),
            }
        );
        options.validate().unwrap();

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
        assert_eq!(options.spec_decode, VllmSpecDecodeOptions::default());
    }

    #[test]
    fn spec_decode_flags_are_checked_at_startup() {
        let parse = |extra: &[&str]| {
            let mut argv = vec![
                "sidecar",
                "--grpc-endpoint",
                "worker.example:12345",
                "--disaggregation-mode",
                "decode",
            ];
            argv.extend_from_slice(extra);
            Args::try_parse_from(argv)
        };
        let error = parse(&["--model-role", "verifier"]).unwrap_err();
        assert!(error.to_string().contains("--model-role"), "{error}");
        let error = parse(&["--disagg-spec-decode", "[1]"]).unwrap_err();
        assert!(error.to_string().contains("JSON object"), "{error}");

        // A session target decoder starts without the descriptor key, and refuses an empty
        // one.
        let session = [
            "--model-role",
            "target",
            "--draft-model",
            "draft-model",
            "--disagg-spec-decode",
            r#"{"version": 1, "order": "session"}"#,
            "--spec-decode-draft-decoder",
            "dd-0",
        ];
        parse(&session)
            .unwrap()
            .engine_options()
            .validate()
            .unwrap();
        let mut empty_key = session.to_vec();
        empty_key.extend(["--spec-decode-descriptor-key", ""]);
        let error = parse(&empty_key)
            .unwrap()
            .engine_options()
            .validate()
            .unwrap_err();
        assert!(
            error.to_string().contains("--spec-decode-descriptor-key"),
            "{error}"
        );
    }
}
