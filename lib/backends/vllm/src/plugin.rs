// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! vLLM as an engine plugin: the `vllm` engine type, for the sidecar host. The vLLM sidecar calls
//! [`engine_factory`] with its command line as [`VllmParameters`]. Direct mode is not built for
//! vLLM, so a frontend refuses `--direct-backend vllm`.

use std::num::NonZeroU32;
use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use dynamo_backend_common::structural_tag::StructuralTagFlag;
use dynamo_backend_common::transport::GrpcTransportConfig;
use futures::FutureExt;
use serde::Deserialize;

use crate::{GrpcEndpoint, HttpEndpoint, VllmEngine, VllmEngineOptions};

/// The engine type vLLM registers as.
pub const ENGINE_TYPE: &str = "vllm";

/// The vLLM settings a host passes beyond the engine's address and its worker configuration.
/// A field left unset keeps [`VllmEngineOptions::new`]'s default. The sidecar sets every field
/// from its command line ([`VllmParameters::from_options`]).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VllmParameters {
    #[serde(default)]
    pub transport: GrpcTransportConfig,
    /// vLLM's HTTP base URL, for RL compatibility operations.
    pub http_endpoint: Option<String>,
    pub rl_world_size: Option<NonZeroU32>,
    pub structural_tag: Option<StructuralTagFlag>,
    /// The engine's KV-transfer connector; unset keeps `"NixlConnector"`.
    #[serde(default)]
    pub kv_connector: Option<String>,
    /// Host the decode worker uses to reach this pod's Mooncake bootstrap server.
    #[serde(default)]
    pub mooncake_bootstrap_host: Option<String>,
    /// Mooncake bootstrap server port; unset keeps 8998.
    #[serde(default)]
    pub mooncake_bootstrap_port: Option<u16>,
}

impl VllmParameters {
    /// The parameters that rebuild `options` through the factory: every setting but the engine's
    /// address and the worker configuration, which the target carries.
    pub fn from_options(options: &VllmEngineOptions) -> Self {
        // Exhaustive, so a new option fails to compile until it is carried.
        let VllmEngineOptions {
            endpoint: _,
            transport,
            http_endpoint,
            rl_world_size,
            structural_tag,
            kv_connector,
            mooncake_bootstrap_host,
            mooncake_bootstrap_port,
            worker: _,
        } = options;
        Self {
            transport: *transport,
            http_endpoint: http_endpoint
                .as_ref()
                .map(|endpoint| endpoint.as_str().to_string()),
            rl_world_size: *rl_world_size,
            structural_tag: structural_tag.clone(),
            kv_connector: (*kv_connector != "NixlConnector").then_some(kv_connector.clone()),
            mooncake_bootstrap_host: mooncake_bootstrap_host.clone(),
            mooncake_bootstrap_port: (*mooncake_bootstrap_port
                != crate::engine::DEFAULT_MOONCAKE_BOOTSTRAP_PORT)
                .then_some(*mooncake_bootstrap_port),
        }
    }

    fn apply(self, options: &mut VllmEngineOptions) -> Result<(), DynamoError> {
        // Exhaustive, so a new parameter fails to compile until it is applied.
        let Self {
            transport,
            http_endpoint,
            rl_world_size,
            structural_tag,
            kv_connector,
            mooncake_bootstrap_host,
            mooncake_bootstrap_port,
        } = self;
        options.transport = transport;
        options.http_endpoint = http_endpoint
            .map(|endpoint| HttpEndpoint::parse(&endpoint, "--vllm-http-endpoint"))
            .transpose()?;
        options.rl_world_size = rl_world_size;
        options.structural_tag = structural_tag;
        if let Some(kv_connector) = kv_connector {
            options.kv_connector = kv_connector;
        }
        options.mooncake_bootstrap_host = mooncake_bootstrap_host;
        if let Some(port) = mooncake_bootstrap_port {
            options.mooncake_bootstrap_port = port;
        }
        Ok(())
    }

    /// What [`VllmEngineOptions::validate`] refuses, checked when the registry resolves the
    /// parameters and not only at connect. The direct host retries a factory's error on every
    /// probe, so only an error from the provider fails startup.
    fn validate(&self) -> Result<(), DynamoError> {
        let endpoint = GrpcEndpoint::parse(UNRESOLVED_ENGINE_URL, "--grpc-endpoint")?;
        let mut options = VllmEngineOptions::new(endpoint);
        self.clone().apply(&mut options)?;
        options.validate()
    }
}

/// Register the `vllm` engine type for the sidecar host.
///
/// Nothing calls this yet. The vLLM sidecar calls [`engine_factory`] itself, and the shipped
/// registry (`dynamo-engine-plugins`) lists only the engine types a host resolves by name. Add
/// this to it once vLLM lists [`EngineHost::Direct`].
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| {
            let parameters: VllmParameters = parameters.deserialize()?;
            parameters.validate()?;
            Ok(engine_factory(parameters))
        }),
    )
}

/// Build each target with [`VllmEngine::connect`], from what vLLM reports: its model and
/// parsers. vLLM does not report its disaggregation role, so the target's worker settings carry
/// it.
pub fn engine_factory(parameters: VllmParameters) -> EngineFactory {
    Arc::new(move |target: EngineTarget| {
        let parameters = parameters.clone();
        async move {
            let mut options =
                VllmEngineOptions::new(GrpcEndpoint::parse(&target.url, "--grpc-endpoint")?);
            parameters.apply(&mut options)?;
            options.worker = target.worker;
            let (engine, config) = VllmEngine::connect(options).await?;
            Ok(EngineBuild::one(EngineKind::Llm(Arc::new(engine)), config))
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

    fn options() -> VllmEngineOptions {
        let mut options = VllmEngineOptions::new(
            GrpcEndpoint::parse("worker.example:50051", "--grpc-endpoint").unwrap(),
        );
        options.transport = GrpcTransportConfig {
            connections: NonZeroUsize::new(3).unwrap(),
            connect_attempt_timeout: Duration::from_secs(7),
            retry_interval: Duration::from_secs(2),
            startup_deadline: Duration::from_secs(11),
        };
        options.http_endpoint = Some(
            HttpEndpoint::parse("http://worker.example:8000", "--vllm-http-endpoint").unwrap(),
        );
        options.rl_world_size = NonZeroU32::new(8);
        options.structural_tag = Some(StructuralTagFlag(None));
        options.kv_connector = "MooncakeConnector".to_string();
        options.mooncake_bootstrap_host = Some("10.0.0.1".to_string());
        options.mooncake_bootstrap_port = 8999;
        options
    }

    #[test]
    fn parameters_carry_every_sidecar_setting_into_the_factory_options() {
        let expected = options();
        let mut rebuilt = VllmEngineOptions::new(expected.endpoint.clone());
        VllmParameters::from_options(&expected)
            .apply(&mut rebuilt)
            .unwrap();
        assert_eq!(rebuilt.transport, expected.transport);
        assert_eq!(rebuilt.http_endpoint, expected.http_endpoint);
        assert_eq!(rebuilt.rl_world_size, expected.rl_world_size);
        assert_eq!(rebuilt.structural_tag, expected.structural_tag);
        assert_eq!(rebuilt.kv_connector, expected.kv_connector);
        assert_eq!(
            rebuilt.mooncake_bootstrap_host,
            expected.mooncake_bootstrap_host
        );
        assert_eq!(
            rebuilt.mooncake_bootstrap_port,
            expected.mooncake_bootstrap_port
        );
    }

    #[test]
    fn no_parameters_keep_the_defaults() {
        let defaults = VllmEngineOptions::new(options().endpoint);
        let mut rebuilt = VllmEngineOptions::new(options().endpoint);
        let none: VllmParameters = EngineParameters::empty().deserialize().unwrap();
        assert_eq!(none, VllmParameters::default());
        none.apply(&mut rebuilt).unwrap();
        assert_eq!(rebuilt.transport, defaults.transport);
        assert_eq!(rebuilt.http_endpoint, None);
        assert_eq!(rebuilt.rl_world_size, None);
        assert_eq!(rebuilt.structural_tag, None);
        assert_eq!(rebuilt.kv_connector, "NixlConnector");
        assert_eq!(rebuilt.mooncake_bootstrap_host, None);
        assert_eq!(rebuilt.mooncake_bootstrap_port, 8998);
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
        resolve(r#"{"http_endpoint": "http://worker.example:8000"}"#).unwrap();
        // It passes serde as a string, and it is not an HTTP URL.
        let error = resolve(r#"{"http_endpoint": "worker.example"}"#).unwrap_err();
        assert!(
            error.to_string().contains("--vllm-http-endpoint"),
            "{error}"
        );
    }

    #[test]
    fn vllm_registers_for_the_sidecar_host_only() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        assert_eq!(
            registry.hosts(ENGINE_TYPE),
            Some(&[EngineHost::Sidecar][..])
        );
    }
}
