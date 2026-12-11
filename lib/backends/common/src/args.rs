// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`CommonArgs`], the worker command-line flags a Rust backend's binary
//! flattens. Flag names match the Python runtime's `WorkerConfig` knobs so
//! operators see the same CLI surface across Rust and Python backends. A
//! binary extends these with its own `clap` `Args` using `#[command(flatten)]`;
//! a gRPC sidecar takes them through `dynamo_sidecar_common::SidecarArgs`.

use std::path::PathBuf;

use clap::Args;
use dynamo_model_card::local_model::runtime_config::StructuralTagConfig;

use crate::failover::FailoverLock;
use crate::structural_tag::{StructuralTagFlag, parse_structural_tag, resolve_structural_tag};
use crate::{DisaggregationMode, RuntimeConfig, WorkerConfig};

/// The worker CLI flags. Flatten these into your engine's `Args` struct:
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

    /// Lock file of a shadow-engine failover group: engines that share GPUs
    /// contend for it, and only the holder serves. When set, the worker
    /// stands by after its engine starts. It puts the engine to sleep where
    /// the engine supports that, and registers once it holds the lock.
    #[arg(long, env = "FAILOVER_LOCK_PATH")]
    pub failover_lock_path: Option<PathBuf>,

    /// This engine's index in its failover group. The lock's holder writes
    /// `engine-<id>` into the lock file.
    #[arg(long, env = "ENGINE_ID", default_value = "0")]
    pub engine_id: String,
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
            failover_lock: self.failover_lock_path.map(|path| FailoverLock {
                path,
                engine_id: format!("engine-{}", self.engine_id),
            }),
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

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::CommonArgs;

    #[derive(Parser)]
    struct CommonTestArgs {
        #[command(flatten)]
        common: CommonArgs,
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

    /// The operator gives a failover engine the same two variables whether a
    /// Python backend or a sidecar reads them.
    #[test]
    #[serial_test::serial]
    fn failover_environment_names_the_lock_and_the_engine() {
        for (path, engine_id, expected) in [
            (None, Some("1"), None),
            (
                Some("/shared/failover.lock"),
                Some("1"),
                Some(("/shared/failover.lock", "engine-1")),
            ),
            (
                Some("/shared/failover.lock"),
                None,
                Some(("/shared/failover.lock", "engine-0")),
            ),
        ] {
            temp_env::with_vars(
                [("FAILOVER_LOCK_PATH", path), ("ENGINE_ID", engine_id)],
                || {
                    let args = CommonTestArgs::try_parse_from(["test"]).unwrap();
                    let lock = args.common.worker_config().failover_lock;
                    let lock = lock
                        .as_ref()
                        .map(|lock| (lock.path.to_str().unwrap(), lock.engine_id.as_str()));
                    assert_eq!(lock, expected);
                },
            );
        }
    }
}
