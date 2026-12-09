// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Triton as an engine plugin: the `triton` engine type, for the sidecar host. The Triton
//! sidecar calls [`engine_factory`] with its command line as [`TritonParameters`]. One Triton
//! server serves several models, so a target builds one raw engine per model. Triton's engines
//! are raw, which direct mode does not serve.

use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use dynamo_backend_common::transport::GrpcTransportParameters;
use futures::FutureExt;
use serde::Deserialize;

use crate::{GrpcEndpoint, HttpEndpoint, TritonEngineOptions};

/// The engine type Triton registers as.
pub const ENGINE_TYPE: &str = "triton";

/// Which of Triton's APIs a target's URL names. Triton serves KServe v2 over gRPC, HTTP or both,
/// and a plaintext gRPC URL looks like an HTTP one, so the parameters say which it is.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TritonProtocol {
    /// The URL is Triton's gRPC endpoint.
    #[default]
    Grpc,
    /// The URL is Triton's HTTP endpoint.
    Http,
    /// The URL is Triton's gRPC endpoint, and requests alternate with this HTTP endpoint.
    Both { http_endpoint: String },
}

/// The Triton settings a host passes beyond the engine's address and its worker configuration.
/// The sidecar sets every field from its command line ([`TritonParameters::from_options`]).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TritonParameters {
    #[serde(default)]
    pub protocol: TritonProtocol,
    #[serde(default)]
    pub transport: GrpcTransportParameters,
    #[serde(default)]
    pub model_names: Vec<String>,
    #[serde(default)]
    pub classify_models: Vec<String>,
    #[serde(default)]
    pub embeddings_models: Vec<String>,
}

impl TritonParameters {
    /// The target URL and the parameters that rebuild `options` through the factory, or `None`
    /// when `options` names no endpoint (`validate` rejects that first).
    pub fn from_options(options: &TritonEngineOptions) -> Option<(String, Self)> {
        let (url, protocol) = match (&options.grpc_endpoint, &options.http_endpoint) {
            (Some(grpc), None) => (grpc.as_str().to_string(), TritonProtocol::Grpc),
            (None, Some(http)) => (http.as_str().to_string(), TritonProtocol::Http),
            (Some(grpc), Some(http)) => (
                grpc.as_str().to_string(),
                TritonProtocol::Both {
                    http_endpoint: http.as_str().to_string(),
                },
            ),
            (None, None) => return None,
        };
        let parameters = Self {
            protocol,
            transport: GrpcTransportParameters::from_config(&options.transport),
            model_names: options.model_names.clone(),
            classify_models: options.classify_models.clone(),
            embeddings_models: options.embeddings_models.clone(),
        };
        Some((url, parameters))
    }

    fn into_options(self, url: &str) -> Result<TritonEngineOptions, DynamoError> {
        let grpc = || GrpcEndpoint::parse(url, "--grpc-endpoint");
        let (grpc_endpoint, http_endpoint) = match self.protocol {
            TritonProtocol::Grpc => (Some(grpc()?), None),
            TritonProtocol::Http => (None, Some(HttpEndpoint::parse(url, "--http-endpoint")?)),
            TritonProtocol::Both { http_endpoint } => (
                Some(grpc()?),
                Some(HttpEndpoint::parse(&http_endpoint, "--http-endpoint")?),
            ),
        };
        let mut transport = dynamo_backend_common::transport::GrpcTransportConfig::default();
        self.transport.apply(&mut transport);
        Ok(TritonEngineOptions {
            grpc_endpoint,
            http_endpoint,
            transport,
            model_names: self.model_names,
            classify_models: self.classify_models,
            embeddings_models: self.embeddings_models,
            worker: WorkerConfig::default(),
        })
    }
}

/// Register the `triton` engine type for the sidecar host.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| Ok(engine_factory(parameters.deserialize()?))),
    )
}

/// Build one raw engine per model Triton serves ([`crate::connect`]), each with its own worker
/// configuration.
pub fn engine_factory(parameters: TritonParameters) -> EngineFactory {
    Arc::new(move |target: EngineTarget| {
        let parameters = parameters.clone();
        async move {
            let mut options = parameters.into_options(&target.url)?;
            options.worker = target.worker;
            let engines = crate::connect(options).await?;
            Ok(EngineBuild::Engines(
                engines
                    .into_iter()
                    .map(|(engine, config)| (EngineKind::Raw(engine), config))
                    .collect(),
            ))
        }
        .boxed()
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use dynamo_backend_common::transport::GrpcTransportConfig;

    use super::*;

    fn options(grpc: bool, http: bool) -> TritonEngineOptions {
        TritonEngineOptions {
            grpc_endpoint: grpc
                .then(|| GrpcEndpoint::parse("triton.example:8001", "--grpc-endpoint").unwrap()),
            http_endpoint: http.then(|| {
                HttpEndpoint::parse("http://triton.example:8000", "--http-endpoint").unwrap()
            }),
            transport: GrpcTransportConfig {
                connections: NonZeroUsize::new(3).unwrap(),
                connect_attempt_timeout: Duration::from_secs(7),
                retry_interval: Duration::from_secs(2),
                startup_deadline: Duration::from_secs(11),
            },
            model_names: vec!["tensor".to_string()],
            classify_models: vec!["classify".to_string()],
            embeddings_models: vec!["embed".to_string()],
            worker: WorkerConfig::default(),
        }
    }

    #[test]
    fn parameters_carry_every_sidecar_setting_for_each_protocol() {
        for (grpc, http) in [(true, false), (false, true), (true, true)] {
            let expected = options(grpc, http);
            let (url, parameters) = TritonParameters::from_options(&expected).unwrap();
            let rebuilt = parameters.into_options(&url).unwrap();
            assert_eq!(rebuilt.grpc_endpoint, expected.grpc_endpoint);
            assert_eq!(rebuilt.http_endpoint, expected.http_endpoint);
            let (got, want) = (&rebuilt.transport, &expected.transport);
            assert_eq!(got.connections, want.connections);
            assert_eq!(got.connect_attempt_timeout, want.connect_attempt_timeout);
            assert_eq!(got.retry_interval, want.retry_interval);
            assert_eq!(got.startup_deadline, want.startup_deadline);
            assert_eq!(rebuilt.model_names, expected.model_names);
            assert_eq!(rebuilt.classify_models, expected.classify_models);
            assert_eq!(rebuilt.embeddings_models, expected.embeddings_models);
        }
        assert!(TritonParameters::from_options(&options(false, false)).is_none());
    }

    #[test]
    fn registry_parameters_reject_an_unknown_key_inside_the_protocol() {
        let protocol = |json: &str| {
            EngineParameters::from_json(json)
                .unwrap()
                .deserialize::<TritonParameters>()
                .map(|parameters| parameters.protocol)
        };
        assert_eq!(
            protocol(r#"{"protocol": {"both": {"http_endpoint": "http://triton.example:8000"}}}"#)
                .unwrap(),
            TritonProtocol::Both {
                http_endpoint: "http://triton.example:8000".to_string()
            }
        );
        assert!(
            protocol(
                r#"{"protocol": {"both": {"http_endpoint": "http://triton.example:8000", "http_endpont": "x"}}}"#
            )
            .is_err()
        );
    }

    #[test]
    fn triton_registers_for_the_sidecar_host_only() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        assert_eq!(
            registry.hosts(ENGINE_TYPE),
            Some(&[EngineHost::Sidecar][..])
        );
    }
}
