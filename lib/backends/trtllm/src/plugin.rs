// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TensorRT-LLM as an engine plugin: the `trtllm` engine type, for the sidecar host. The
//! TensorRT-LLM sidecar calls [`engine_factory`] with its command line as [`TrtllmParameters`].
//! A multi-node engine's leader builds an engine; a follower builds a node that relays its
//! node-local telemetry. Direct mode is not built for TensorRT-LLM.

use std::sync::Arc;

use dynamo_backend_common::error::backend_error;
use dynamo_backend_common::plugins::*;
use dynamo_backend_common::structural_tag::StructuralTagFlag;
use dynamo_backend_common::transport::GrpcTransportConfig;
use dynamo_backend_common::{BackendError, DisaggregationMode};
use futures::FutureExt;
use serde::Deserialize;

use crate::{GrpcEndpoint, TrtllmEngineOptions, TrtllmNode};

/// The engine type TensorRT-LLM registers as.
pub const ENGINE_TYPE: &str = "trtllm";

/// The TensorRT-LLM settings a host passes beyond the engine's address and its worker
/// configuration. The sidecar sets every field from its command line
/// ([`TrtllmParameters::from_options`]).
#[derive(Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrtllmParameters {
    #[serde(default)]
    pub transport: GrpcTransportConfig,
    /// Hugging Face model ID or local path for tokenization and templates.
    pub model_path: String,
    pub context_length: Option<u32>,
    /// Shared secret for signed parent-session routing hints.
    pub subagent_affinity_auth_key: Option<String>,
    pub structural_tag: Option<StructuralTagFlag>,
    /// Unset keeps the engine's default, which allows them.
    pub allow_remote_media_urls: Option<bool>,
    /// Marks a decode worker as the D of image E+P+D.
    #[serde(default)]
    pub epd_decode: bool,
}

impl TrtllmParameters {
    /// The parameters that rebuild `options` through the factory: every setting but the engine's
    /// address and the worker configuration, which the target carries.
    pub fn from_options(options: &TrtllmEngineOptions) -> Self {
        // Exhaustive, so a new option fails to compile until it is carried.
        let TrtllmEngineOptions {
            endpoint: _,
            transport,
            model_path,
            context_length,
            subagent_affinity_auth_key,
            structural_tag,
            allow_remote_media_urls,
            epd_decode,
            worker: _,
        } = options;
        Self {
            transport: *transport,
            model_path: model_path.clone(),
            context_length: *context_length,
            subagent_affinity_auth_key: subagent_affinity_auth_key.clone(),
            structural_tag: structural_tag.clone(),
            allow_remote_media_urls: Some(*allow_remote_media_urls),
            epd_decode: *epd_decode,
        }
    }

    fn into_options(self, endpoint: GrpcEndpoint) -> TrtllmEngineOptions {
        // Exhaustive, so a new parameter fails to compile until it is applied.
        let Self {
            transport,
            model_path,
            context_length,
            subagent_affinity_auth_key,
            structural_tag,
            allow_remote_media_urls,
            epd_decode,
        } = self;
        let mut options = TrtllmEngineOptions::new(endpoint, model_path);
        options.transport = transport;
        options.context_length = context_length;
        options.subagent_affinity_auth_key = subagent_affinity_auth_key;
        options.structural_tag = structural_tag;
        if let Some(allow) = allow_remote_media_urls {
            options.allow_remote_media_urls = allow;
        }
        options.epd_decode = epd_decode;
        options
    }

    /// What [`TrtllmEngineOptions::validate`] refuses, checked when the registry resolves the
    /// parameters and not only at connect. The direct host retries a factory's error on every
    /// probe, so only an error from the provider fails startup.
    fn validate(&self) -> Result<(), DynamoError> {
        let endpoint = GrpcEndpoint::parse(UNRESOLVED_ENGINE_URL, "--grpc-endpoint")?;
        let mut options = self.clone().into_options(endpoint);
        // The target brings the worker role, so `connect` checks `epd_decode` against it.
        if options.epd_decode {
            options.worker.disaggregation_mode = DisaggregationMode::Decode;
        }
        options.validate()
    }
}

/// Register the `trtllm` engine type for the sidecar host.
///
/// Nothing calls this yet. The TensorRT-LLM sidecar calls [`engine_factory`] itself, and the
/// shipped registry (`dynamo-engine-plugins`) lists only the engine types a host resolves by
/// name. Add this to it once TensorRT-LLM lists [`EngineHost::Direct`].
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| {
            let parameters: TrtllmParameters = parameters.deserialize()?;
            parameters.validate()?;
            Ok(engine_factory(parameters))
        }),
    )
}

/// Ask the node at each target what it is ([`TrtllmNode::connect`]): a leader builds its engine,
/// and a follower builds a node whose task relays its node-local telemetry until shutdown.
pub fn engine_factory(parameters: TrtllmParameters) -> EngineFactory {
    Arc::new(move |target: EngineTarget| {
        let parameters = parameters.clone();
        async move {
            let endpoint = GrpcEndpoint::parse(&target.url, "--grpc-endpoint")?;
            let mut options = parameters.into_options(endpoint);
            options.worker = target.worker;
            Ok(match TrtllmNode::connect(options).await? {
                TrtllmNode::Leader(engine, config) => {
                    EngineBuild::one(EngineKind::Llm(Arc::new(engine)), config)
                }
                TrtllmNode::Follower(follower) => {
                    EngineBuild::Node(Box::new(move |drt, shutdown| {
                        async move {
                            follower.relay(drt, shutdown).await.map_err(|error| {
                                backend_error(BackendError::Unknown, format!("{error:#}"))
                            })
                        }
                        .boxed()
                    }))
                }
            })
        }
        .boxed()
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;

    use super::*;

    #[test]
    fn parameters_carry_every_sidecar_setting_into_the_factory_options() {
        let endpoint = GrpcEndpoint::parse("worker.example:50051", "--grpc-endpoint").unwrap();
        let mut expected = TrtllmEngineOptions::new(endpoint.clone(), "org/model".to_string());
        expected.transport = GrpcTransportConfig {
            connections: NonZeroUsize::new(3).unwrap(),
            connect_attempt_timeout: Duration::from_secs(7),
            retry_interval: Duration::from_secs(2),
            startup_deadline: Duration::from_secs(11),
            ..GrpcTransportConfig::default()
        };
        expected.context_length = Some(8192);
        expected.subagent_affinity_auth_key = Some("secret".to_string());
        expected.structural_tag = Some(StructuralTagFlag(None));
        expected.allow_remote_media_urls = false;
        expected.epd_decode = true;
        let rebuilt = TrtllmParameters::from_options(&expected).into_options(endpoint);
        assert_eq!(rebuilt.transport, expected.transport);
        assert_eq!(rebuilt.model_path, "org/model");
        assert_eq!(rebuilt.context_length, Some(8192));
        assert_eq!(
            rebuilt.subagent_affinity_auth_key.as_deref(),
            Some("secret")
        );
        assert_eq!(rebuilt.structural_tag, expected.structural_tag);
        assert!(!rebuilt.allow_remote_media_urls);
        assert!(rebuilt.epd_decode);
    }

    #[test]
    fn registry_parameters_keep_the_engine_defaults() {
        let endpoint = GrpcEndpoint::parse("worker.example:50051", "--grpc-endpoint").unwrap();
        let defaults = TrtllmEngineOptions::new(endpoint.clone(), "org/model".to_string());
        let parameters = EngineParameters::from_json(r#"{"model_path": "org/model"}"#).unwrap();
        let rebuilt = parameters
            .deserialize::<TrtllmParameters>()
            .unwrap()
            .into_options(endpoint);
        assert_eq!(rebuilt.transport, defaults.transport);
        assert_eq!(rebuilt.context_length, defaults.context_length);
        assert_eq!(rebuilt.subagent_affinity_auth_key, None);
        assert_eq!(rebuilt.structural_tag, None);
        // The engine allows remote media URLs unless a host turns them off.
        assert!(defaults.allow_remote_media_urls);
        assert!(rebuilt.allow_remote_media_urls);
        assert!(!rebuilt.epd_decode);
    }

    #[test]
    fn the_registry_refuses_parameters_that_connect_would_refuse() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        let resolve = |json: &str| {
            let parameters = EngineParameters::from_json(json).unwrap();
            registry
                .resolve(EngineHost::Sidecar, ENGINE_TYPE, &parameters)
                .map(|_| ())
        };
        resolve(r#"{"model_path": "org/model"}"#).unwrap();
        // The worker role arrives with the target, so the registry cannot refuse it yet.
        resolve(r#"{"model_path": "org/model", "epd_decode": true}"#).unwrap();
        // It passes serde as a string.
        let error = resolve(r#"{"model_path": "org/model", "subagent_affinity_auth_key": ""}"#)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("subagent-affinity-auth-key must not be empty"),
            "{error}"
        );
        // The sidecar's flag refuses a zero; `validate` refuses it for every other caller.
        let error = resolve(r#"{"model_path": "org/model", "context_length": 0}"#).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("context-length must be greater than zero"),
            "{error}"
        );
    }

    #[test]
    fn trtllm_registers_for_the_sidecar_host_only() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        assert_eq!(
            registry.hosts(ENGINE_TYPE),
            Some(&[EngineHost::Sidecar][..])
        );
    }
}
