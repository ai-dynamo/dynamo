// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line arguments for the LPX sidecar.

use dynamo_backend_common::WorkerConfig;
use dynamo_lpx::{DraftEndpoint, DraftEngineOptions, LpxEngineOptions};
use dynamo_sidecar_common::SidecarArgs;

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-lpx-sidecar",
    about = "Run a Dynamo worker against an LPX engine's OpenEngine gRPC server"
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Hugging Face model ID or local path used for tokenization and the chat
    /// template. The engine's own model paths are inside its container, so the
    /// sidecar cannot use them. A draft worker has no use for it.
    #[arg(long, required_unless_present = "draft_session_endpoint")]
    pub model_path: Option<String>,

    /// The model name the engine must serve. The sidecar registers the name
    /// the engine reports and fails at startup when it differs from this one.
    /// Optional; it lets a runtime container written for the TensorRT-LLM
    /// sidecar, which takes this flag, keep its arguments.
    ///
    /// A draft worker needs it: it is the model that the draft's verifiers
    /// serve, by which the frontend pairs the draft with them.
    #[arg(long, env = "DYN_SERVED_MODEL_NAME")]
    pub served_model_name: Option<String>,

    /// `host:port` on which the engine accepts the draft sessions of a
    /// speculative decoding verifier. With `--disaggregation-mode draft`, the
    /// sidecar registers the engine as a draft worker and publishes this
    /// endpoint and `--draft-transport-endpoint`. It does not connect to
    /// `--grpc-endpoint` in that mode, and the engine gets no Dynamo request.
    #[arg(
        long,
        env = "DYN_DRAFT_SESSION_ENDPOINT",
        requires = "draft_transport_endpoint"
    )]
    pub draft_session_endpoint: Option<String>,

    /// `host:port` of the engine's token transport for draft sessions.
    #[arg(
        long,
        env = "DYN_DRAFT_TRANSPORT_ENDPOINT",
        requires = "draft_session_endpoint"
    )]
    pub draft_transport_endpoint: Option<String>,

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
        // Structural tags are off unless the flag turns them on, which the
        // engine then rejects.
        let structural_tag = common.structural_tag(false);
        LpxEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            // `validate` rejects an empty path.
            model_path: self.model_path.unwrap_or_default(),
            served_model_name: self.served_model_name,
            worker: WorkerConfig {
                structural_tag,
                ..common.worker_config()
            },
        }
    }

    /// The draft worker these arguments describe, when they select the draft
    /// role. `validate` rejects the role without its endpoints or its served
    /// model name.
    pub fn draft_options(&self) -> Option<DraftEngineOptions> {
        let common = &self.sidecar.common;
        if !common.disaggregation_mode.is_draft() {
            return None;
        }
        Some(DraftEngineOptions {
            served_model_name: self.served_model_name.clone().unwrap_or_default(),
            endpoint: DraftEndpoint {
                session_endpoint: self.draft_session_endpoint.clone().unwrap_or_default(),
                transport_endpoint: self.draft_transport_endpoint.clone().unwrap_or_default(),
            },
            worker: common.clone().worker_config(),
        })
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
        // The engine's `validate()` rejects these two; the flags still reach the options.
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
        assert_eq!(options.model_path, "model-source");
    }

    #[test]
    fn draft_mode_needs_no_model_path() {
        let args = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "127.0.0.1:1",
            "--disaggregation-mode",
            "draft",
            "--served-model-name",
            "verifier-model",
            "--draft-session-endpoint",
            "10.0.0.9:49121",
            "--draft-transport-endpoint",
            "10.0.0.9:49120",
        ])
        .unwrap();
        let options = args.draft_options().expect("draft options");
        options.validate().unwrap();
        assert_eq!(options.served_model_name, "verifier-model");
        assert_eq!(options.endpoint.session_endpoint, "10.0.0.9:49121");
        assert_eq!(options.endpoint.transport_endpoint, "10.0.0.9:49120");
        assert!(options.worker.disaggregation_mode.is_draft());
    }

    #[test]
    fn a_serving_mode_has_no_draft_options_and_needs_a_model_path() {
        let args = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:50051",
            "--model-path",
            "model-source",
        ])
        .unwrap();
        assert!(args.draft_options().is_none());

        let error = Args::try_parse_from(["sidecar", "--grpc-endpoint", "worker.example:50051"])
            .unwrap_err();
        assert!(error.to_string().contains("--model-path"), "{error}");
    }

    #[test]
    fn draft_mode_without_its_endpoints_is_rejected() {
        let args = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "127.0.0.1:1",
            "--model-path",
            "model-source",
            "--disaggregation-mode",
            "draft",
            "--served-model-name",
            "verifier-model",
        ])
        .unwrap();
        let error = args
            .draft_options()
            .expect("draft options")
            .validate()
            .unwrap_err();
        assert!(
            error.to_string().contains("draft session endpoint"),
            "{error}"
        );
    }
}
