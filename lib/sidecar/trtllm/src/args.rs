// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::{DynamoError, WorkerConfig};
use dynamo_sidecar_common::SidecarArgs;
use dynamo_trtllm::TrtllmEngineOptions;

/// The shared media policy's variable. It has no flag.
const ALLOW_REMOTE_URLS_ENV: &str = "DYN_MM_ALLOW_REMOTE_URLS";
/// TensorRT-LLM's decode-only benchmark switch, which `dynamo.trtllm` honors.
const GEN_ONLY_BENCHMARK_ENV: &str = "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY";

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-trtllm-sidecar",
    about = "Run a Dynamo worker against TensorRT-LLM's OpenEngine gRPC server"
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Hugging Face model ID or local path used for tokenization and templates.
    #[arg(long)]
    pub model_path: String,

    /// Deployment-level default thinking mode advertised to the Dynamo
    /// frontend's chat formatter.
    #[arg(
        long = "dyn-default-thinking-mode",
        env = "DYN_DEFAULT_THINKING_MODE",
        value_parser = ["enabled", "disabled"]
    )]
    pub default_thinking_mode: Option<String>,

    /// Shared secret for signed parent-session routing hints sent to OpenEngine.
    #[arg(
        long,
        env = "TRTLLM_SUBAGENT_AFFINITY_AUTH_KEY",
        hide_env_values = true
    )]
    pub subagent_affinity_auth_key: Option<String>,

    /// Model maximum sequence length (input + output). Used to register the
    /// context length and to derive a default `max_tokens` when a request omits
    /// one. A value supplied here takes precedence over the context length
    /// `Control.GetModelInfo` reports; that report is used only when this
    /// argument is omitted, and a disagreement is logged at WARN. Supply this
    /// whenever the engine was started without `--max_seq_len`, because
    /// TensorRT-LLM then leaves `max_context_length` unset and the sidecar has
    /// no window to register. With neither source, requests that omit
    /// `max_tokens` are rejected.
    #[arg(long, env = "TRTLLM_CONTEXT_LENGTH", value_parser = clap::value_parser!(u32).range(1..))]
    pub context_length: Option<u32>,
}

impl Args {
    /// The engine options these arguments and `DYN_MM_ALLOW_REMOTE_URLS`
    /// carry. Fails when the variable is not a boolean.
    pub fn engine_options(self) -> Result<TrtllmEngineOptions, DynamoError> {
        let allow_remote_urls = match std::env::var(ALLOW_REMOTE_URLS_ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(invalid_argument(format!(
                    "{ALLOW_REMOTE_URLS_ENV} must be valid UTF-8"
                )));
            }
        };
        let options = self.engine_options_with(allow_remote_urls.as_deref())?;
        reject_gen_only_benchmark(
            options.worker.disaggregation_mode.is_decode(),
            std::env::var(GEN_ONLY_BENCHMARK_ENV).ok().as_deref(),
        )?;
        Ok(options)
    }

    /// [`Args::engine_options`], with the value of `DYN_MM_ALLOW_REMOTE_URLS`
    /// passed in.
    fn engine_options_with(
        self,
        allow_remote_urls: Option<&str>,
    ) -> Result<TrtllmEngineOptions, DynamoError> {
        let mut common = self.sidecar.common;
        Ok(TrtllmEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            model_path: self.model_path,
            context_length: self.context_length,
            subagent_affinity_auth_key: self.subagent_affinity_auth_key,
            structural_tag: common.dyn_structural_tag.take(),
            allow_remote_media_urls: allow_remote_media_urls(allow_remote_urls)?,
            worker: WorkerConfig {
                default_thinking_mode: self.default_thinking_mode,
                ..common.worker_config()
            },
        })
    }
}

/// The engine skips the KV receive under this switch, but OpenEngine cannot carry the
/// placeholder handoff, so every decode request would silently run its own prefill.
fn reject_gen_only_benchmark(decode: bool, value: Option<&str>) -> Result<(), DynamoError> {
    if decode && value == Some("1") {
        return Err(invalid_argument(format!(
            "{GEN_ONLY_BENCHMARK_ENV}=1 is not supported by the TensorRT-LLM sidecar; \
             run the decode worker with `python3 -m dynamo.trtllm`"
        )));
    }
    Ok(())
}

/// Match the shared media policy's enabled default, rejecting invalid startup configuration.
fn allow_remote_media_urls(value: Option<&str>) -> Result<bool, DynamoError> {
    let Some(value) = value.filter(|value| !value.trim().is_empty()) else {
        return Ok(true);
    };
    dynamo_runtime::config::parse_bool(value)
        .map_err(|error| invalid_argument(format!("{ALLOW_REMOTE_URLS_ENV}: {error}")))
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
            "--context-length",
            "4096",
            "--subagent-affinity-auth-key",
            "secret",
            "--dyn-default-thinking-mode",
            "disabled",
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
        .engine_options_with(Some("0"))
        .unwrap();

        assert_eq!(options.endpoint.as_str(), "http://worker.example:50051");
        assert_eq!(options.transport.connections.get(), 3);
        assert_eq!(
            options.transport.connect_attempt_timeout,
            Duration::from_secs(7)
        );
        assert_eq!(options.transport.retry_interval, Duration::from_secs(2));
        assert_eq!(options.transport.startup_deadline, Duration::from_secs(11));
        assert_eq!(options.model_path, "model-source");
        assert_eq!(options.context_length, Some(4096));
        assert_eq!(
            options.subagent_affinity_auth_key.as_deref(),
            Some("secret")
        );
        // An explicit `false`, which the engine must not turn back on.
        assert_eq!(options.structural_tag, Some(StructuralTagFlag(None)));
        assert!(!options.allow_remote_media_urls);

        let worker = options.worker;
        assert_eq!(worker.default_thinking_mode.as_deref(), Some("disabled"));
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
        // The engine's `validate()` rejects it; the flag still reaches the options.
        assert!(worker.route_to_encoder);
        assert!(worker.enable_rl);
    }

    #[test]
    fn gen_only_benchmark_is_rejected_on_decode_only() {
        assert!(
            reject_gen_only_benchmark(true, Some("1"))
                .unwrap_err()
                .to_string()
                .contains(GEN_ONLY_BENCHMARK_ENV)
        );
        for (decode, value) in [(true, None), (true, Some("0")), (false, Some("1"))] {
            assert!(
                reject_gen_only_benchmark(decode, value).is_ok(),
                "{decode} {value:?}"
            );
        }
    }

    #[test]
    fn remote_url_policy_defaults_and_boolean_vocabulary() {
        for value in [
            None,
            Some(""),
            Some("  "),
            Some("1"),
            Some("TRUE"),
            Some(" on "),
            Some("yes"),
        ] {
            assert!(allow_remote_media_urls(value).unwrap(), "{value:?}");
        }
        for value in ["0", "FALSE", " off ", "no"] {
            assert!(!allow_remote_media_urls(Some(value)).unwrap(), "{value}");
        }
        assert!(
            allow_remote_media_urls(Some("invalid"))
                .unwrap_err()
                .to_string()
                .contains("DYN_MM_ALLOW_REMOTE_URLS")
        );
    }
}
