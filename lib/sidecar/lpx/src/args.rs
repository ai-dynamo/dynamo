// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line arguments for the LPX sidecar.

use dynamo_backend_common::WorkerConfig;
use dynamo_lpx::LpxEngineOptions;
use dynamo_sidecar_common::SidecarArgs;

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-lpx-sidecar",
    about = "Run a Dynamo worker against an LPX engine's OpenEngine gRPC server",
    after_help = r#"LPX applies guides from the first token. For Hermes calls, use
--dyn-tool-call-parser hermes --dyn-structural-tag '{"scope":"always"}'.
With tags off, a named Hermes call can require a regex that LPX rejects.
For example, {"type":"object","properties":{},"additionalProperties":false}
selects a regex. Omitting parameters selects an open object schema."#
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Hugging Face model ID or local path used for tokenization and the chat
    /// template. The engine's own model paths are inside its container, so the
    /// sidecar cannot use them.
    #[arg(long)]
    pub model_path: String,

    /// The model name the engine must serve. The sidecar registers the name
    /// the engine reports and fails at startup when it differs from this one.
    /// Optional; it lets a runtime container written for the TensorRT-LLM
    /// sidecar, which takes this flag, keep its arguments.
    #[arg(long, env = "DYN_SERVED_MODEL_NAME")]
    pub served_model_name: Option<String>,

    /// Rank of this Pod in a multi-Pod engine; only rank 0 serves. On any
    /// other rank the sidecar stands by: it answers only the system health and
    /// live probes and never connects to the engine or to Dynamo.
    // Kubernetes resolves a rank bound to a missing Pod label to an empty
    // value. clap's u32 parser rejects it rather than applying the default,
    // which would give the engine a second serving rank 0.
    #[arg(long = "node-rank", env = "DYNAMO_RANK", default_value_t = 0)]
    pub node_rank: u32,
}

impl Args {
    /// The engine options these arguments describe. `--node-rank` is the
    /// sidecar's, not the engine's.
    pub fn engine_options(self) -> LpxEngineOptions {
        let common = self.sidecar.common;
        let structural_tag = common.structural_tag(false);
        LpxEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            model_path: self.model_path,
            served_model_name: self.served_model_name,
            worker: WorkerConfig {
                structural_tag,
                ..common.worker_config()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use clap::Parser;

    use super::*;

    #[test]
    fn engine_options_carry_every_argument() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:50051",
            "--grpc-connections",
            "3",
            "--grpc-connect-attempt-timeout-secs",
            "7",
            "--grpc-retry-interval-secs",
            "2",
            "--grpc-startup-deadline-secs",
            "11",
            "--model-path",
            "model-source",
            "--served-model-name",
            "served-model",
            "--dyn-structural-tag",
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

        assert_eq!(options.endpoint.as_str(), "http://worker.example:50051");
        assert_eq!(options.transport.connections.get(), 3);
        assert_eq!(
            options.transport.connect_attempt_timeout,
            Duration::from_secs(7)
        );
        assert_eq!(options.transport.retry_interval, Duration::from_secs(2));
        assert_eq!(options.transport.startup_deadline, Duration::from_secs(11));
        assert_eq!(options.model_path, "model-source");
        assert_eq!(options.served_model_name.as_deref(), Some("served-model"));

        let worker = options.worker;
        assert!(worker.structural_tag.is_some());
        assert!(worker.route_to_encoder);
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
        assert!(worker.enable_rl);
    }

    #[test]
    fn structural_tags_are_off_when_the_flag_is_absent() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:50051",
            "--model-path",
            "model-source",
        ])
        .unwrap()
        .engine_options();
        assert!(options.worker.structural_tag.is_none());
    }
}
