// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TensorRT-LLM as an engine plugin: the `trtllm` engine type, for the sidecar host. The
//! TensorRT-LLM sidecar calls [`engine_factory`] with its command line as [`TrtllmParameters`].
//! A multi-node engine's leader builds an engine; a follower builds a node that relays its
//! node-local telemetry. Direct mode is not built for TensorRT-LLM.

use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use dynamo_backend_common::structural_tag::StructuralTagParameter;
use dynamo_backend_common::transport::GrpcTransportParameters;
use futures::FutureExt;
use serde::Deserialize;

use crate::{GrpcEndpoint, TrtllmEngineOptions, TrtllmNode};

/// The engine type TensorRT-LLM registers as.
pub const ENGINE_TYPE: &str = "trtllm";

/// The TensorRT-LLM settings a host passes beyond the engine's address and its worker
/// configuration. The sidecar sets every field from its command line
/// ([`TrtllmParameters::from_options`]). It holds a secret, so it is not `Debug`.
#[derive(Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrtllmParameters {
    #[serde(default)]
    pub transport: GrpcTransportParameters,
    /// Hugging Face model ID or local path for tokenization and templates.
    pub model_path: String,
    #[serde(default)]
    pub context_length: Option<u32>,
    /// Shared secret for signed parent-session routing hints.
    #[serde(default)]
    pub subagent_affinity_auth_key: Option<String>,
    #[serde(default)]
    pub structural_tag: Option<StructuralTagParameter>,
    /// Unset keeps the engine's default, which allows them.
    #[serde(default)]
    pub allow_remote_media_urls: Option<bool>,
}

impl TrtllmParameters {
    /// The parameters that rebuild `options` through the factory: every setting but the engine's
    /// address and the worker configuration, which the target carries.
    pub fn from_options(options: &TrtllmEngineOptions) -> Self {
        Self {
            transport: GrpcTransportParameters::from_config(&options.transport),
            model_path: options.model_path.clone(),
            context_length: options.context_length,
            subagent_affinity_auth_key: options.subagent_affinity_auth_key.clone(),
            structural_tag: options.structural_tag.clone().map(Into::into),
            allow_remote_media_urls: Some(options.allow_remote_media_urls),
        }
    }

    fn into_options(self, endpoint: GrpcEndpoint) -> TrtllmEngineOptions {
        let mut options = TrtllmEngineOptions::new(endpoint, self.model_path);
        self.transport.apply(&mut options.transport);
        options.context_length = self.context_length;
        options.subagent_affinity_auth_key = self.subagent_affinity_auth_key;
        options.structural_tag = self.structural_tag.map(Into::into);
        if let Some(allow) = self.allow_remote_media_urls {
            options.allow_remote_media_urls = allow;
        }
        options
    }
}

/// Register the `trtllm` engine type for the sidecar host.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| Ok(engine_factory(parameters.deserialize()?))),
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
                            follower
                                .relay(drt, shutdown)
                                .await
                                .map_err(|error| DynamoError::msg(format!("{error:#}")))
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

    use dynamo_backend_common::structural_tag::StructuralTagFlag;
    use dynamo_backend_common::transport::GrpcTransportConfig;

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
        };
        expected.context_length = Some(8192);
        expected.subagent_affinity_auth_key = Some("secret".to_string());
        expected.structural_tag = Some(StructuralTagFlag(None));
        expected.allow_remote_media_urls = false;
        let rebuilt = TrtllmParameters::from_options(&expected).into_options(endpoint);
        let (got, want) = (&rebuilt.transport, &expected.transport);
        assert_eq!(got.connections, want.connections);
        assert_eq!(got.connect_attempt_timeout, want.connect_attempt_timeout);
        assert_eq!(got.retry_interval, want.retry_interval);
        assert_eq!(got.startup_deadline, want.startup_deadline);
        assert_eq!(rebuilt.model_path, "org/model");
        assert_eq!(rebuilt.context_length, Some(8192));
        assert_eq!(
            rebuilt.subagent_affinity_auth_key.as_deref(),
            Some("secret")
        );
        assert_eq!(rebuilt.structural_tag, expected.structural_tag);
        assert!(!rebuilt.allow_remote_media_urls);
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
        assert_eq!(
            rebuilt.transport.connections,
            defaults.transport.connections
        );
        assert_eq!(rebuilt.context_length, defaults.context_length);
        assert_eq!(rebuilt.subagent_affinity_auth_key, None);
        assert_eq!(rebuilt.structural_tag, None);
        // The engine allows remote media URLs unless a host turns them off.
        assert!(defaults.allow_remote_media_urls);
        assert!(rebuilt.allow_remote_media_urls);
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
