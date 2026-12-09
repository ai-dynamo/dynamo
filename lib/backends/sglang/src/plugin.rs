// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang as an engine plugin: the `sglang` engine type, for both hosts. A frontend resolves it
//! by name and dials SGLang directly; the SGLang sidecar calls [`engine_factory`] itself with its
//! command line as [`SglangParameters`], so both build the engine the same way.

use std::num::NonZeroUsize;
use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use dynamo_backend_common::structural_tag::StructuralTagFlag;
use dynamo_backend_common::transport::GrpcTransportParameters;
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
    pub transport: GrpcTransportParameters,
    pub bootstrap_host: Option<String>,
    pub native_http_max_event_bytes: Option<NonZeroUsize>,
    pub structural_tag: Option<StructuralTagFlag>,
}

impl SglangParameters {
    /// The parameters that rebuild `options` through the factory: every setting but the engine's
    /// address and the worker configuration, which the target carries, and the bootstrap-host
    /// fallback, which follows the host.
    pub fn from_options(options: &SglangEngineOptions) -> Self {
        // Exhaustive, so a new option fails to compile until it is carried.
        let SglangEngineOptions {
            endpoint: _,
            transport,
            bootstrap_host,
            bootstrap_host_fallback: _,
            native_http_max_event_bytes,
            structural_tag,
            worker: _,
        } = options;
        Self {
            transport: GrpcTransportParameters::from_config(transport),
            bootstrap_host: bootstrap_host.clone(),
            native_http_max_event_bytes: Some(*native_http_max_event_bytes),
            structural_tag: structural_tag.clone(),
        }
    }

    fn apply(self, options: &mut SglangEngineOptions) {
        // Exhaustive, so a new parameter fails to compile until it is applied.
        let Self {
            transport,
            bootstrap_host,
            native_http_max_event_bytes,
            structural_tag,
        } = self;
        transport.apply(&mut options.transport);
        options.bootstrap_host = bootstrap_host;
        if let Some(bytes) = native_http_max_event_bytes {
            options.native_http_max_event_bytes = bytes;
        }
        options.structural_tag = structural_tag;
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
    use std::time::Duration;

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
        assert_eq!(rebuilt.transport, expected.transport);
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
        // What a direct frontend passes: the registry's provider deserializes no parameters.
        let none: SglangParameters = EngineParameters::empty().deserialize().unwrap();
        assert_eq!(none, SglangParameters::default());
        none.apply(&mut rebuilt);
        assert_eq!(rebuilt.transport, defaults.transport);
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
