// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang as an engine plugin: the `sglang` engine type, for both hosts. A frontend resolves it
//! by name and dials SGLang directly; the SGLang sidecar calls [`engine_factory`] itself with its
//! command line as [`SglangParameters`], so both build the engine the same way.

use std::num::NonZeroUsize;
use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use dynamo_backend_common::structural_tag::StructuralTagFlag;
use dynamo_backend_common::transport::GrpcTransportConfig;
use futures::FutureExt;
use serde::Deserialize;

use crate::GrpcEndpoint;
use crate::engine::{
    BootstrapHostFallback, SglangEncoderOptions, SglangEngine, SglangEngineOptions,
};
use crate::video::{SglangVideoEngine, SglangVideoOptions};
use dynamo_backend_common::transport::HttpEndpoint;

/// The engine type SGLang registers as.
pub const ENGINE_TYPE: &str = "sglang";

/// The engine type of SGLang's diffusion HTTP server, served as video. It takes no parameters:
/// its read timing comes from the environment ([`crate::VideoTiming::from_env`]).
pub const VIDEO_ENGINE_TYPE: &str = "sglang-video";

/// The SGLang settings a host passes beyond the engine's address and its worker configuration.
/// A field left unset keeps [`SglangEngineOptions::new`]'s default. The sidecar sets every field
/// from its command line ([`SglangParameters::from_options`]); a direct frontend passes none.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SglangParameters {
    #[serde(default)]
    pub transport: GrpcTransportConfig,
    pub bootstrap_host: Option<String>,
    pub native_http_max_event_bytes: Option<NonZeroUsize>,
    pub structural_tag: Option<StructuralTagFlag>,
    /// The model of an encode worker. Only the sidecar sets it: a frontend
    /// hosts no encode worker.
    #[serde(skip)]
    pub encoder: SglangEncoderOptions,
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
            encoder,
            worker: _,
        } = options;
        Self {
            transport: *transport,
            bootstrap_host: bootstrap_host.clone(),
            native_http_max_event_bytes: Some(*native_http_max_event_bytes),
            structural_tag: structural_tag.clone(),
            encoder: encoder.clone(),
        }
    }

    fn apply(self, options: &mut SglangEngineOptions) {
        // Exhaustive, so a new parameter fails to compile until it is applied.
        let Self {
            transport,
            bootstrap_host,
            native_http_max_event_bytes,
            structural_tag,
            encoder,
        } = self;
        options.transport = transport;
        options.bootstrap_host = bootstrap_host;
        if let Some(bytes) = native_http_max_event_bytes {
            options.native_http_max_event_bytes = bytes;
        }
        options.structural_tag = structural_tag;
        options.encoder = encoder;
    }

    /// What [`SglangEngineOptions::validate`] refuses, checked when the registry resolves the
    /// parameters and not only at connect. The direct host retries a factory's error on every
    /// probe, so only an error from the provider fails startup.
    fn validate(&self) -> Result<(), DynamoError> {
        let endpoint = GrpcEndpoint::parse(UNRESOLVED_ENGINE_URL, "--engine-url")?;
        let mut options = SglangEngineOptions::new(endpoint);
        self.clone().apply(&mut options);
        options.validate()
    }
}

/// Register the `sglang` and `sglang-video` engine types for both hosts.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Direct, EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| {
            let parameters: SglangParameters = parameters.deserialize()?;
            parameters.validate()?;
            Ok(engine_factory(parameters))
        }),
    )?;
    registry.register(
        VIDEO_ENGINE_TYPE,
        &[EngineHost::Direct, EngineHost::Sidecar],
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            // What the factory would refuse on every probe fails startup instead.
            crate::VideoTiming::from_env()?;
            Ok(video_engine_factory())
        }),
    )
}

/// Build each target with [`SglangVideoEngine::connect`]: wait until SGLang's diffusion server
/// serves, and register what it reports it serves, as a video model.
pub fn video_engine_factory() -> EngineFactory {
    Arc::new(|target: EngineTarget| {
        async move {
            let endpoint = HttpEndpoint::parse(&target.url, "--engine-url")?;
            let mut options = SglangVideoOptions::from_env(endpoint)?;
            options.worker = target.worker;
            let (engine, config) = SglangVideoEngine::connect(options).await?;
            Ok(EngineBuild::one(EngineKind::Raw(Arc::new(engine)), config))
        }
        .boxed()
    })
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

    use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;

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
            ..GrpcTransportConfig::default()
        };
        options.bootstrap_host = Some("prefill.example".to_string());
        options.native_http_max_event_bytes = NonZeroUsize::new(4096).unwrap();
        options.structural_tag = Some(StructuralTagFlag(None));
        options.encoder = SglangEncoderOptions {
            model_path: Some("native-model".to_string()),
            tokenizer_path: Some("native-tokenizer".to_string()),
            served_model_name: Some("chat-model".to_string()),
            advertise_endpoint: Some("encoder.example:30002".to_string()),
        };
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
        assert_eq!(rebuilt.encoder, expected.encoder);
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
        // A misspelt key, and the encoder's, which only the sidecar sets.
        for json in [
            r#"{"bootstrap_hst": "x"}"#,
            r#"{"encoder": {"model_path": "x"}}"#,
        ] {
            let parameters = EngineParameters::from_json(json).unwrap();
            assert!(
                parameters.deserialize::<SglangParameters>().is_err(),
                "{json}"
            );
        }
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
    fn the_registry_refuses_parameters_that_connect_would_refuse() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        let resolve = |json: &str| {
            let parameters = EngineParameters::from_json(json).unwrap();
            registry
                .resolve(EngineHost::Direct, ENGINE_TYPE, &parameters)
                .map(|_| ())
        };
        resolve(r#"{}"#).unwrap();
        // It passes serde, and the clock cannot represent it.
        let error = resolve(r#"{"transport": {"startup_deadline_secs": 18446744073709551615}}"#)
            .unwrap_err();
        assert!(
            error.to_string().contains("gRPC startup deadline"),
            "{error}"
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
