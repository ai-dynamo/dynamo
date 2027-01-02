// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line arguments for the SGLang sidecar.

use std::num::NonZeroUsize;

use dynamo_sglang::{
    BootstrapHostFallback, DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES, SglangEncoderOptions,
    SglangEngineOptions,
};
use dynamo_sidecar_common::SidecarArgs;

/// Parsed sidecar arguments.
#[derive(clap::Parser, Debug, Clone)]
#[command(
    name = "dynamo-sglang-sidecar",
    about = "Dynamo sidecar for an out-of-process SGLang native gRPC server or HTTP encoder."
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Wait for controller approval of the observed SGLang weight version before discovery.
    #[arg(long, env = "DYN_SGLANG_CONTROLLER_MANAGED")]
    pub controller_managed: bool,

    // Older launchers pass this explicitly. Withdrawal is mandatory in managed mode.
    #[arg(long, hide = true, env = "DYN_SGLANG_UNREGISTER_ON_PAUSE",
          requires = "controller_managed", value_parser = ["true"])]
    pub unregister_on_pause: Option<String>,

    /// Reachable host that decode workers use to connect to this prefill node's
    /// SGLang disaggregation bootstrap port. By default this is derived from
    /// SGLang's concrete `host`, then `dist_init_addr`, then a routable local
    /// address. This is required when discovery exposes only loopback or
    /// wildcard addresses.
    #[arg(long, env = "SGLANG_DISAGGREGATION_BOOTSTRAP_HOST")]
    pub bootstrap_host: Option<String>,

    /// Model path of the native encoder, registered as this encode worker's
    /// model. Required with `--disaggregation-mode encode`, where
    /// `--grpc-endpoint` names the encoder's HTTP listener (`--port`) and the
    /// sidecar speaks no gRPC. Use the language workers' model path.
    #[arg(long, env = "SGLANG_ENCODER_MODEL_PATH")]
    pub encoder_model_path: Option<String>,

    /// Tokenizer path registered for the encode worker. Defaults to
    /// --encoder-model-path.
    #[arg(long, env = "SGLANG_ENCODER_TOKENIZER_PATH")]
    pub encoder_tokenizer_path: Option<String>,

    /// Served model name registered for the encode worker. Set it to the
    /// language workers' served model name when they have one.
    #[arg(long, env = "SGLANG_ENCODER_SERVED_MODEL_NAME")]
    pub encoder_served_model_name: Option<String>,

    /// HTTP address of this native encoder reachable from the language
    /// workers, as `host:port`. Defaults to --grpc-endpoint. Set it when the
    /// sidecar dials a local address.
    #[arg(long, env = "SGLANG_ENCODER_ADVERTISE_ENDPOINT")]
    pub encoder_advertise_endpoint: Option<String>,

    /// Maximum size, in bytes, of one event line in SGLang's native `/generate`
    /// stream. Each in-flight request may buffer up to this much.
    #[arg(
        long,
        env = "DYN_SGLANG_NATIVE_HTTP_MAX_EVENT_BYTES",
        default_value_t = DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES
    )]
    pub native_http_max_event_bytes: NonZeroUsize,
}

impl Args {
    /// The engine options these arguments describe.
    pub fn engine_options(self) -> SglangEngineOptions {
        let mut common = self.sidecar.common;
        let structural_tag = common.dyn_structural_tag.take();
        let mut worker = common.worker_config();
        worker.controller_managed = self.controller_managed;
        SglangEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            bootstrap_host: self.bootstrap_host,
            // The sidecar runs beside SGLang, so its own address is SGLang's.
            bootstrap_host_fallback: BootstrapHostFallback::LocalAddress,
            native_http_max_event_bytes: self.native_http_max_event_bytes,
            structural_tag,
            encoder: SglangEncoderOptions {
                model_path: self.encoder_model_path,
                tokenizer_path: self.encoder_tokenizer_path,
                served_model_name: self.encoder_served_model_name,
                advertise_endpoint: self.encoder_advertise_endpoint,
            },
            worker,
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
    fn managed_launcher_requires_withdrawal_on_pause() {
        let args = [
            "sidecar",
            "--grpc-endpoint",
            "http://localhost:30001",
            "--controller-managed",
            "--unregister-on-pause",
        ];
        let options = Args::try_parse_from(args.into_iter().chain(["true"]))
            .unwrap()
            .engine_options();
        assert!(options.worker.controller_managed);
        assert!(Args::try_parse_from(args.into_iter().chain(["false"])).is_err());
    }

    #[test]
    fn engine_options_carry_every_argument() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:30001",
            "--grpc-connections",
            "3",
            "--grpc-connect-attempt-timeout-secs",
            "7",
            "--grpc-retry-interval-secs",
            "2",
            "--grpc-startup-deadline-secs",
            "11",
            "--bootstrap-host",
            "prefill.example",
            "--native-http-max-event-bytes",
            "4096",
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

        assert_eq!(options.endpoint.as_str(), "http://worker.example:30001");
        assert_eq!(options.transport.connections.get(), 3);
        assert_eq!(
            options.transport.connect_attempt_timeout,
            Duration::from_secs(7)
        );
        assert_eq!(options.transport.retry_interval, Duration::from_secs(2));
        assert_eq!(options.transport.startup_deadline, Duration::from_secs(11));
        assert_eq!(options.bootstrap_host.as_deref(), Some("prefill.example"));
        assert_eq!(
            options.bootstrap_host_fallback,
            BootstrapHostFallback::LocalAddress
        );
        assert_eq!(options.native_http_max_event_bytes.get(), 4096);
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
    fn engine_options_carry_the_encoder_arguments() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "encoder.example:30002",
            "--disaggregation-mode",
            "encode",
            "--encoder-model-path",
            "native-model",
            "--encoder-tokenizer-path",
            "native-tokenizer",
            "--encoder-served-model-name",
            "chat-model",
            "--encoder-advertise-endpoint",
            "encoder.example:30002",
        ])
        .unwrap()
        .engine_options();

        assert!(options.worker.disaggregation_mode.is_encode());
        let encoder = &options.encoder;
        assert_eq!(encoder.model_path.as_deref(), Some("native-model"));
        assert_eq!(encoder.tokenizer_path.as_deref(), Some("native-tokenizer"));
        assert_eq!(encoder.served_model_name.as_deref(), Some("chat-model"));
        assert_eq!(
            encoder.advertise_endpoint.as_deref(),
            Some("encoder.example:30002")
        );
        options.validate().unwrap();
    }

    #[test]
    fn structural_tags_are_left_to_the_engine_when_the_flag_is_absent() {
        let options = Args::try_parse_from(["sidecar", "--grpc-endpoint", "worker.example:30001"])
            .unwrap()
            .engine_options();
        assert_eq!(options.structural_tag, None);
        assert_eq!(options.bootstrap_host, None);
        assert_eq!(options.encoder.model_path, None);
        assert_eq!(
            options.native_http_max_event_bytes,
            DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES
        );
    }
}
