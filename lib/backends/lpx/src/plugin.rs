// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LPX as an engine plugin: the `lpx` engine type, for the sidecar host. The LPX sidecar calls
//! [`engine_factory`] with its command line as [`LpxParameters`]. Direct mode is not built for
//! LPX, so a frontend refuses `--direct-backend lpx`.

use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use dynamo_backend_common::transport::GrpcTransportConfig;
use futures::FutureExt;
use serde::Deserialize;

use crate::{GrpcEndpoint, LpxEngine, LpxEngineOptions};

/// The engine type LPX registers as.
pub const ENGINE_TYPE: &str = "lpx";

/// The LPX settings a host passes beyond the engine's address and its worker configuration.
/// The sidecar sets every field from its command line ([`LpxParameters::from_options`]).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LpxParameters {
    #[serde(default)]
    pub transport: GrpcTransportConfig,
    /// Hugging Face model ID or local path for the tokenizer and chat template: the engine's own
    /// model paths are inside its container.
    pub model_path: String,
    /// The model name the engine must serve.
    pub served_model_name: Option<String>,
}

impl LpxParameters {
    /// The parameters that rebuild `options` through the factory: every setting but the engine's
    /// address and the worker configuration, which the target carries.
    pub fn from_options(options: &LpxEngineOptions) -> Self {
        // Exhaustive, so a new option fails to compile until it is carried.
        let LpxEngineOptions {
            endpoint: _,
            transport,
            model_path,
            served_model_name,
            worker: _,
        } = options;
        Self {
            transport: *transport,
            model_path: model_path.clone(),
            served_model_name: served_model_name.clone(),
        }
    }

    fn into_options(self, endpoint: GrpcEndpoint) -> LpxEngineOptions {
        // Exhaustive, so a new parameter fails to compile until it is applied.
        let Self {
            transport,
            model_path,
            served_model_name,
        } = self;
        let mut options = LpxEngineOptions::new(endpoint, model_path);
        options.transport = transport;
        options.served_model_name = served_model_name;
        options
    }

    /// What [`LpxEngineOptions::validate`] refuses, checked when the registry resolves the
    /// parameters and not only at connect. The direct host retries a factory's error on every
    /// probe, so only an error from the provider fails startup.
    fn validate(&self) -> Result<(), DynamoError> {
        let endpoint = GrpcEndpoint::parse(UNRESOLVED_ENGINE_URL, "--grpc-endpoint")?;
        self.clone().into_options(endpoint).validate()
    }
}

/// Register the `lpx` engine type for the sidecar host.
///
/// Nothing calls this yet. The LPX sidecar calls [`engine_factory`] itself, and the shipped
/// registry (`dynamo-engine-plugins`) lists only the engine types a host resolves by name. Add
/// this to it once LPX lists [`EngineHost::Direct`].
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| {
            let parameters: LpxParameters = parameters.deserialize()?;
            parameters.validate()?;
            Ok(engine_factory(parameters))
        }),
    )
}

/// Build each target with [`LpxEngine::connect`].
pub fn engine_factory(parameters: LpxParameters) -> EngineFactory {
    Arc::new(move |target: EngineTarget| {
        let parameters = parameters.clone();
        async move {
            let endpoint = GrpcEndpoint::parse(&target.url, "--grpc-endpoint")?;
            let mut options = parameters.into_options(endpoint);
            options.worker = target.worker;
            let (engine, config) = LpxEngine::connect(options).await?;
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

    #[test]
    fn parameters_carry_every_sidecar_setting_into_the_factory_options() {
        let endpoint = GrpcEndpoint::parse("worker.example:50051", "--grpc-endpoint").unwrap();
        let mut expected = LpxEngineOptions::new(endpoint.clone(), "org/model");
        expected.transport = GrpcTransportConfig {
            connections: NonZeroUsize::new(3).unwrap(),
            connect_attempt_timeout: Duration::from_secs(7),
            retry_interval: Duration::from_secs(2),
            startup_deadline: Duration::from_secs(11),
            ..GrpcTransportConfig::default()
        };
        expected.served_model_name = Some("served".to_string());
        let rebuilt = LpxParameters::from_options(&expected).into_options(endpoint);
        assert_eq!(rebuilt.transport, expected.transport);
        assert_eq!(rebuilt.model_path, "org/model");
        assert_eq!(rebuilt.served_model_name, expected.served_model_name);
    }

    #[test]
    fn registry_parameters_need_the_model_path() {
        let missing = EngineParameters::from_json("{}").unwrap();
        assert!(missing.deserialize::<LpxParameters>().is_err());
        let given = EngineParameters::from_json(r#"{"model_path": "org/model"}"#).unwrap();
        assert_eq!(
            given.deserialize::<LpxParameters>().unwrap().model_path,
            "org/model"
        );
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
        // It passes serde as a string.
        let error = resolve(r#"{"model_path": " "}"#).unwrap_err();
        assert!(
            error.to_string().contains("model-path must not be empty"),
            "{error}"
        );
    }

    #[test]
    fn lpx_registers_for_the_sidecar_host_only() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        assert_eq!(
            registry.hosts(ENGINE_TYPE),
            Some(&[EngineHost::Sidecar][..])
        );
    }
}
