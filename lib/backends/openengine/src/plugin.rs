// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use dynamo_backend_common::{
    DisaggregationMode, EngineKind,
    error::invalid_argument,
    plugins::*,
    transport::{GrpcEndpoint, GrpcTransportConfig},
};
use futures::FutureExt;
use serde::Deserialize;

use crate::OpenEngine;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub model_path: String,
    #[serde(default)]
    pub transport: GrpcTransportConfig,
}

/// Register the sidecar-only plugin. The binary calls the factory directly.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        "openengine",
        &[EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| {
            let parameters: Parameters = parameters.deserialize()?;
            parameters.validate()?;
            Ok(engine_factory(parameters))
        }),
    )
}

impl Parameters {
    pub fn validate(&self) -> Result<(), DynamoError> {
        if self.model_path.trim().is_empty() {
            return Err(invalid_argument("OpenEngine model path must not be empty"));
        }
        self.transport.validate()
    }
}

pub fn engine_factory(parameters: Parameters) -> EngineFactory {
    Arc::new(move |mut target: EngineTarget| {
        let parameters = parameters.clone();
        async move {
            parameters.validate()?;
            if target.worker.disaggregation_mode != DisaggregationMode::Aggregated {
                return Err(invalid_argument(
                    "the generic OpenEngine sidecar serves aggregated token models only",
                ));
            }
            let endpoint = GrpcEndpoint::parse(&target.url, "--grpc-endpoint")?;
            target.worker.model_name = parameters.model_path;
            let engine = OpenEngine::new(endpoint, parameters.transport);
            engine.prepare().await?;
            let state = engine.connected()?;
            target.worker.enable_local_indexer &= !state.kv_ranks.is_empty();
            target.worker.enable_kv_routing &=
                !state.kv_ranks.is_empty() || !state.load_ranks.is_empty();
            if target.worker.reasoning_parser.is_none() {
                target.worker.reasoning_parser = state.reasoning_parser.clone();
            }
            if target.worker.tool_call_parser.is_none() {
                target.worker.tool_call_parser = state.tool_call_parser.clone();
            }
            Ok(EngineBuild::one(
                EngineKind::Llm(Arc::new(engine)),
                target.worker,
            ))
        }
        .boxed()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;

    #[test]
    fn registers_only_sidecar_and_validates_parameters() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        assert_eq!(
            registry.hosts("openengine"),
            Some([EngineHost::Sidecar].as_slice())
        );
        for json in [
            r#"{}"#,
            r#"{"model_path":" "}"#,
            r#"{"model_path":"org/model","typo":true}"#,
        ] {
            let parameters = EngineParameters::from_json(json).unwrap();
            assert!(matches!(
                registry.resolve(EngineHost::Sidecar, "openengine", &parameters),
                Err(EnginePluginRegistryError::Provider { .. })
            ));
        }
        let parameters = EngineParameters::from_json(r#"{"model_path":"org/model"}"#).unwrap();
        assert!(
            registry
                .resolve(EngineHost::Sidecar, "openengine", &parameters)
                .is_ok()
        );
    }
}
