// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang as an engine plugin: the `sglang` engine type, for both hosts. A frontend resolves it
//! by name and dials SGLang directly; the SGLang sidecar calls [`engine_factory`] itself with its
//! command line as [`SglangParameters`], so both build the engine the same way.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::plugins::*;
use dynamo_backend_common::structural_tag::StructuralTagFlag;
use dynamo_model_card::local_model::runtime_config::StructuralTagConfig;
use futures::FutureExt;
use serde::Deserialize;

use crate::GrpcEndpoint;
use crate::engine::{BootstrapHostFallback, SglangEngine, SglangEngineOptions};

/// The engine type SGLang registers as.
pub const ENGINE_TYPE: &str = "sglang";

/// The SGLang settings a host passes beyond the engine's address and its worker configuration.
/// A field left unset keeps [`SglangEngineOptions::new`]'s default. The sidecar sets every field
/// from its command line ([`SglangParameters::from_options`]); a direct frontend passes none.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SglangParameters {
    #[serde(default)]
    pub grpc_connections: Option<NonZeroUsize>,
    #[serde(default)]
    pub grpc_connect_attempt_timeout_secs: Option<u64>,
    #[serde(default)]
    pub grpc_retry_interval_secs: Option<u64>,
    #[serde(default)]
    pub grpc_startup_deadline_secs: Option<u64>,
    #[serde(default)]
    pub bootstrap_host: Option<String>,
    #[serde(default)]
    pub native_http_max_event_bytes: Option<NonZeroUsize>,
    #[serde(default)]
    pub structural_tag: Option<StructuralTag>,
}

/// An explicit structural-tag setting: [`StructuralTagFlag`] as a parameter.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructuralTag {
    Disabled,
    Enabled(StructuralTagConfig),
}

impl SglangParameters {
    /// The parameters that rebuild `options` through the factory: every setting but the engine's
    /// address and the worker configuration, which the target carries, and the bootstrap-host
    /// fallback, which follows the host.
    pub fn from_options(options: &SglangEngineOptions) -> Self {
        let transport = &options.transport;
        Self {
            grpc_connections: Some(transport.connections),
            grpc_connect_attempt_timeout_secs: Some(transport.connect_attempt_timeout.as_secs()),
            grpc_retry_interval_secs: Some(transport.retry_interval.as_secs()),
            grpc_startup_deadline_secs: Some(transport.startup_deadline.as_secs()),
            bootstrap_host: options.bootstrap_host.clone(),
            native_http_max_event_bytes: Some(options.native_http_max_event_bytes),
            structural_tag: options.structural_tag.clone().map(|flag| match flag.0 {
                None => StructuralTag::Disabled,
                Some(config) => StructuralTag::Enabled(config),
            }),
        }
    }

    fn apply(self, options: &mut SglangEngineOptions) {
        let transport = &mut options.transport;
        if let Some(connections) = self.grpc_connections {
            transport.connections = connections;
        }
        if let Some(secs) = self.grpc_connect_attempt_timeout_secs {
            transport.connect_attempt_timeout = Duration::from_secs(secs);
        }
        if let Some(secs) = self.grpc_retry_interval_secs {
            transport.retry_interval = Duration::from_secs(secs);
        }
        if let Some(secs) = self.grpc_startup_deadline_secs {
            transport.startup_deadline = Duration::from_secs(secs);
        }
        options.bootstrap_host = self.bootstrap_host;
        if let Some(bytes) = self.native_http_max_event_bytes {
            options.native_http_max_event_bytes = bytes;
        }
        options.structural_tag = self.structural_tag.map(|tag| match tag {
            StructuralTag::Disabled => StructuralTagFlag(None),
            StructuralTag::Enabled(config) => StructuralTagFlag(Some(config)),
        });
    }
}

/// Register the `sglang` engine type for both hosts.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Direct, EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| Ok(engine_factory(parameters.deserialize()?))),
    )
}

/// Build each target with [`SglangEngine::connect`], from what the engine reports: its role,
/// model, parsers, listeners and KV publishers.
///
/// A prefill engine's bootstrap host falls back to this process's address in a sidecar, which
/// runs beside SGLang, and to the host the engine is dialed at from a frontend, whose own address
/// is not SGLang's.
pub fn engine_factory(parameters: SglangParameters) -> EngineFactory {
    Arc::new(move |target: EngineTarget| {
        let parameters = parameters.clone();
        async move {
            let mut options =
                SglangEngineOptions::new(GrpcEndpoint::parse(&target.url, "--engine-url")?);
            parameters.apply(&mut options);
            options.bootstrap_host_fallback = bootstrap_host_fallback(target.host);
            options.worker = target.worker;
            let (engine, config) = SglangEngine::connect(options).await?;
            Ok(EngineBuild::one(EngineKind::Llm(Arc::new(engine)), config))
        }
        .boxed()
    })
}

fn bootstrap_host_fallback(host: EngineHost) -> BootstrapHostFallback {
    match host {
        EngineHost::Direct => BootstrapHostFallback::EndpointHost,
        _ => BootstrapHostFallback::LocalAddress,
    }
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::transport::GrpcTransportConfig;

    use super::*;

    fn options() -> SglangEngineOptions {
        let mut options = SglangEngineOptions::new(
            GrpcEndpoint::parse("worker.example:30001", "--engine-url").unwrap(),
        );
        options.transport = GrpcTransportConfig {
            connections: NonZeroUsize::new(3).unwrap(),
            connect_attempt_timeout: Duration::from_secs(7),
            retry_interval: Duration::from_secs(2),
            startup_deadline: Duration::from_secs(11),
        };
        options.bootstrap_host = Some("prefill.example".to_string());
        options.native_http_max_event_bytes = NonZeroUsize::new(4096).unwrap();
        options.structural_tag = Some(StructuralTagFlag(None));
        options
    }

    #[test]
    fn parameters_carry_every_sidecar_setting_into_the_factory_options() {
        let expected = options();
        let mut rebuilt = SglangEngineOptions::new(expected.endpoint.clone());
        SglangParameters::from_options(&expected).apply(&mut rebuilt);
        let (got, want) = (&rebuilt.transport, &expected.transport);
        assert_eq!(got.connections, want.connections);
        assert_eq!(got.connect_attempt_timeout, want.connect_attempt_timeout);
        assert_eq!(got.retry_interval, want.retry_interval);
        assert_eq!(got.startup_deadline, want.startup_deadline);
        assert_eq!(rebuilt.bootstrap_host, expected.bootstrap_host);
        assert_eq!(
            rebuilt.native_http_max_event_bytes,
            expected.native_http_max_event_bytes
        );
        assert_eq!(rebuilt.structural_tag, expected.structural_tag);
    }

    #[test]
    fn no_parameters_keep_the_defaults() {
        let defaults = SglangEngineOptions::new(options().endpoint);
        let mut rebuilt = SglangEngineOptions::new(options().endpoint);
        SglangParameters::default().apply(&mut rebuilt);
        assert_eq!(
            rebuilt.transport.connections,
            defaults.transport.connections
        );
        assert_eq!(
            rebuilt.native_http_max_event_bytes,
            defaults.native_http_max_event_bytes
        );
        assert_eq!(rebuilt.bootstrap_host, None);
        assert_eq!(rebuilt.structural_tag, None);
    }

    #[test]
    fn registry_parameters_reject_an_unknown_key() {
        let parameters = EngineParameters::from_json(r#"{"bootstrap_hst": "x"}"#).unwrap();
        assert!(parameters.deserialize::<SglangParameters>().is_err());
        let parameters = EngineParameters::from_json(r#"{"bootstrap_host": "x"}"#).unwrap();
        assert_eq!(
            parameters
                .deserialize::<SglangParameters>()
                .unwrap()
                .bootstrap_host,
            Some("x".to_string())
        );
    }

    #[test]
    fn the_bootstrap_host_fallback_follows_the_host() {
        assert_eq!(
            bootstrap_host_fallback(EngineHost::Direct),
            BootstrapHostFallback::EndpointHost
        );
        assert_eq!(
            bootstrap_host_fallback(EngineHost::Sidecar),
            BootstrapHostFallback::LocalAddress
        );
    }
}
