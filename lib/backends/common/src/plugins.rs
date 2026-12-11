// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine plugin API: the contract and registration for statically linked engine plugins.
//!
//! An engine plugin connects Dynamo to an inference engine that runs in its own process. Its
//! author implements one engine trait ([`LLMEngine`], [`RawEngine`], or the experimental
//! [`ActionEngine`](crate::experimental::actions::ActionEngine)) and registers a named
//! provider with [`EnginePluginRegistry`]. The provider builds an [`EngineFactory`], and every
//! host builds its engines through that one factory:
//!
//! ```text
//!   plugin crate: register(&mut EnginePluginRegistry)
//!                          |
//!               "name" -> EngineProvider(&EngineParameters) -> EngineFactory
//!                                                                  |
//!                                         EngineFactory(EngineTarget) -> EngineBuild
//!                                           |                                   |
//!                       EngineHost::Direct  |                                   |  EngineHost::Sidecar
//!          frontend dials the engine itself (default)        a worker process beside the engine
//!          serve_direct_engines: discovery, routing,         Worker: KV events and indexer, metrics,
//!          in-process dispatch                               admission gate, drain, engine routes
//! ```
//!
//! A plugin crate depends on `dynamo-backend-common` alone, and its registration and factory code
//! imports this module:
//!
//! ```
//! use dynamo_backend_common::plugins::*;
//! ```
//!
//! Its engine implementation imports what the engine trait names from the crate root, and the
//! error constructors from [`crate::error`]. This module re-exports neither.
//!
//! # Stability
//!
//! This module can change in a minor release, and each change is listed in that release's
//! deprecation notes. An engine kind under [`crate::experimental`] has no compatibility promise.
//!
//! # What belongs here
//!
//! - The types a plugin names to register and build its engine. Every item is listed by name.
//! - No type that only a host names: those are in [`host`], and plugin crates do not import it.

pub mod host;

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::future::BoxFuture;
use serde::de::DeserializeOwned;
use thiserror::Error;

// What a plugin's factory builds and returns.
pub use crate::engine::{LLMEngine, RawEngine};
pub use crate::error::{BackendError, DynamoError, ErrorType};
pub use crate::worker::{EngineKind, WorkerConfig};
pub use dynamo_runtime::DistributedRuntime;
pub use tokio_util::sync::CancellationToken;

/// How the engine a plugin builds is hosted. A plugin usually builds the same engine for both;
/// the host tells it which so it can adjust what depends on the process it runs in, such as the
/// address a peer reaches the engine's host at.
///
/// A plugin registers the hosts it supports: the direct host resolves only an engine type that
/// lists [`EngineHost::Direct`], so `--direct-backend` refuses an engine type whose direct mode is
/// not built, and [`EngineHost::Sidecar`] records that the engine's sidecar builds through this
/// factory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngineHost {
    /// The frontend dials the engine and hosts it in-process, with no process beside the engine.
    Direct,
    /// A worker process beside the engine hosts it and serves the request plane.
    Sidecar,
}

impl std::fmt::Display for EngineHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            EngineHost::Direct => "direct",
            EngineHost::Sidecar => "sidecar",
        })
    }
}

/// One engine a host asks a plugin to build.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EngineTarget {
    /// The address of the engine's native API. The plugin parses it.
    ///
    /// The direct host passes the normal form of an `--engine-url`, which the frontend has
    /// already parsed as a plaintext gRPC endpoint: `http://HOST:PORT`, or `unix:///PATH`. An
    /// engine whose native API is anything else, such as TLS or WebSockets, cannot be dialed in
    /// direct mode yet. A sidecar passes the address from its own command line.
    pub url: String,
    /// The host that will run what the plugin builds.
    pub host: EngineHost,
    /// The host's worker settings. The plugin returns them with what the engine reports
    /// filled in: its model, its role and anything else the engine owns.
    pub worker: WorkerConfig,
}

impl EngineTarget {
    pub fn new(url: impl Into<String>, host: EngineHost, worker: WorkerConfig) -> Self {
        Self {
            url: url.into(),
            host,
            worker,
        }
    }
}

/// What a factory builds for one target.
#[non_exhaustive]
pub enum EngineBuild {
    /// The engines the target serves, each with the worker configuration to host it with. Most
    /// engine types build one ([`EngineBuild::one`]); one that serves several models behind one
    /// address builds one per model. The direct host serves exactly one per target.
    Engines(Vec<(EngineKind, WorkerConfig)>),
    /// The target serves nothing itself, such as a follower node of a multi-node engine: the
    /// host runs the task until shutdown instead. The direct host refuses it.
    Node(NodeTask),
}

impl EngineBuild {
    /// One engine and the worker configuration to host it with.
    pub fn one(engine: EngineKind, config: WorkerConfig) -> Self {
        Self::Engines(vec![(engine, config)])
    }
}

/// The work a node that serves no engine runs until `shutdown` is cancelled, given the host's
/// runtime.
pub type NodeTask = Box<
    dyn FnOnce(DistributedRuntime, CancellationToken) -> BoxFuture<'static, Result<(), DynamoError>>
        + Send,
>;

/// Builds the engine that talks to one target, usually by asking the engine what it is.
///
/// The two hosts call it differently, and a factory must hold for both:
/// - The direct host calls it on every probe until the engine serves, and never cancels it or
///   times it out. So it must not cache a failed connection, and it must bound its own startup.
/// - The sidecar host calls it once, and an error ends the process. A shutdown signal during
///   startup drops the future at its current await. So it must be cancel-safe: dropping the
///   future must release what it started.
pub type EngineFactory =
    Arc<dyn Fn(EngineTarget) -> BoxFuture<'static, Result<EngineBuild, DynamoError>> + Send + Sync>;

/// Parses one engine type's parameters and creates its factory. Called once per host, at startup.
pub type EngineProvider =
    Arc<dyn Fn(&EngineParameters) -> Result<EngineFactory, EngineProviderError> + Send + Sync>;

/// Parses one address a host was given for an engine type, such as a frontend's `--engine-url`,
/// and returns its normal form: every spelling of one address has the same normal form, which
/// names the engine and is the [`EngineTarget::url`] its factory receives. Called at startup,
/// before any engine is dialed, so an address it refuses fails startup.
pub type EngineAddressParser = Arc<dyn Fn(&str) -> Result<String, DynamoError> + Send + Sync>;

/// The address parser of an engine dialed at a plaintext gRPC endpoint (`HOST:PORT`,
/// `http://HOST:PORT`, `grpc://HOST:PORT` or `unix:///PATH`): what [`EnginePluginRegistry::register`]
/// gives an engine type that does not name its own.
pub fn grpc_engine_address() -> EngineAddressParser {
    Arc::new(|url: &str| {
        Ok(crate::transport::GrpcEndpoint::parse(url, "--engine-url")?
            .as_str()
            .to_string())
    })
}

/// The operator's settings for one engine type, passed to its provider.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineParameters(serde_json::Value);

impl EngineParameters {
    /// No parameters: an empty mapping, which a struct whose fields all have defaults accepts.
    pub fn empty() -> Self {
        Self(serde_json::Value::Object(serde_json::Map::new()))
    }

    /// Parameters from a JSON object.
    pub fn from_json(json: &str) -> Result<Self, EngineProviderError> {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| EngineProviderError::new(format!("parameters: {error}")))?;
        if !value.is_object() {
            return Err(EngineProviderError::new("parameters must be a JSON object"));
        }
        Ok(Self(value))
    }

    /// Deserialize into a plugin-owned type. Give it `#[serde(deny_unknown_fields)]` so a
    /// mistyped key fails at startup.
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, EngineProviderError> {
        T::deserialize(&self.0).map_err(|error| EngineProviderError::new(error.to_string()))
    }

    /// Reject any parameter, for an engine type that takes none.
    pub fn expect_none(&self) -> Result<(), EngineProviderError> {
        match &self.0 {
            serde_json::Value::Object(map) if map.is_empty() => Ok(()),
            _ => Err(EngineProviderError::new(
                "this engine type takes no parameters",
            )),
        }
    }
}

/// A plugin-owned validation failure while creating an engine factory.
#[derive(Debug, Error)]
#[error("{message}")]
pub struct EngineProviderError {
    message: String,
}

impl EngineProviderError {
    /// Construct an error suitable for user-facing startup diagnostics.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// A provider refuses parameters with the error its engine's `validate` gives.
impl From<DynamoError> for EngineProviderError {
    fn from(error: DynamoError) -> Self {
        Self::new(error.to_string())
    }
}

/// A well-formed engine address for a provider to validate its parameters with, before any
/// target exists. An engine's options need an address, and their `validate` does not dial it.
pub const UNRESOLVED_ENGINE_URL: &str = "http://localhost:1";

/// An error from engine registration or startup resolution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EnginePluginRegistryError {
    #[error("engine type must not be empty")]
    EmptyName,
    #[error("engine type {name:?} is already registered")]
    Duplicate { name: String },
    #[error("engine type {name:?} must support at least one host")]
    NoHosts { name: String },
    #[error("unknown engine type {name:?}; available: {available}")]
    UnknownType { name: String, available: String },
    #[error(
        "engine type {engine_type:?} is not supported in {host} mode; it supports: {supported}"
    )]
    UnsupportedHost {
        engine_type: String,
        host: EngineHost,
        supported: String,
    },
    #[error("invalid parameters for engine type {engine_type:?}: {source}")]
    Provider {
        engine_type: String,
        #[source]
        source: EngineProviderError,
    },
}

/// A startup-only registry of the engine plugins linked into an image.
#[derive(Clone, Default)]
pub struct EnginePluginRegistry {
    engines: BTreeMap<String, Registered>,
}

#[derive(Clone)]
struct Registered {
    hosts: Vec<EngineHost>,
    address: EngineAddressParser,
    provider: EngineProvider,
}

impl EnginePluginRegistry {
    /// Register an engine type and the hosts it supports. List [`EngineHost::Direct`] only once
    /// the engine's direct mode is built and tested. A host listed twice counts once. A name
    /// that is already registered fails rather than replacing it.
    ///
    /// The engine is addressed at a plaintext gRPC endpoint ([`grpc_engine_address`]); an engine
    /// with any other address registers with [`Self::register_with_address`].
    pub fn register(
        &mut self,
        name: impl Into<String>,
        hosts: &[EngineHost],
        provider: EngineProvider,
    ) -> Result<(), EnginePluginRegistryError> {
        self.register_with_address(name, hosts, grpc_engine_address(), provider)
    }

    /// [`Self::register`], for an engine type that parses its own address: one that is not a
    /// plaintext gRPC endpoint, such as an address the host binds and the engine dials.
    pub fn register_with_address(
        &mut self,
        name: impl Into<String>,
        hosts: &[EngineHost],
        address: EngineAddressParser,
        provider: EngineProvider,
    ) -> Result<(), EnginePluginRegistryError> {
        let name = name.into();
        if name.is_empty() {
            return Err(EnginePluginRegistryError::EmptyName);
        }
        if hosts.is_empty() {
            return Err(EnginePluginRegistryError::NoHosts { name });
        }
        if self.engines.contains_key(&name) {
            return Err(EnginePluginRegistryError::Duplicate { name });
        }
        let mut supported = Vec::with_capacity(hosts.len());
        for host in hosts {
            if !supported.contains(host) {
                supported.push(*host);
            }
        }
        self.engines.insert(
            name,
            Registered {
                hosts: supported,
                address,
                provider,
            },
        );
        Ok(())
    }

    /// The registered engine types, in name order.
    pub fn engine_types(&self) -> impl Iterator<Item = &str> {
        self.engines.keys().map(String::as_str)
    }

    /// The hosts the engine type `name` supports, if it is registered.
    pub fn hosts(&self, name: &str) -> Option<&[EngineHost]> {
        self.engines.get(name).map(|engine| engine.hosts.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use futures::FutureExt;

    use super::host::EnginePluginRegistryHostExt;
    use super::*;

    const BOTH: &[EngineHost] = &[EngineHost::Direct, EngineHost::Sidecar];

    fn provider() -> EngineProvider {
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            let factory: EngineFactory = Arc::new(|_target| {
                async { Err(crate::error::invalid_argument("not built in this test")) }.boxed()
            });
            Ok(factory)
        })
    }

    #[test]
    fn an_engine_type_parses_its_own_address_and_defaults_to_a_grpc_endpoint() {
        let mut registry = EnginePluginRegistry::default();
        registry.register("dialed", BOTH, provider()).unwrap();
        registry
            .register_with_address(
                "bound",
                BOTH,
                Arc::new(|url: &str| Ok(url.trim().to_string())),
                provider(),
            )
            .unwrap();

        let dialed = registry.address_parser("dialed").unwrap();
        assert_eq!(
            dialed("grpc://10.0.0.7:30001/").unwrap(),
            dialed("10.0.0.7:30001").unwrap()
        );
        assert!(dialed("tcp://10.0.0.7:30500").is_err());

        let bound = registry.address_parser("bound").unwrap();
        assert_eq!(
            bound(" tcp://10.0.0.7:30500 ").unwrap(),
            "tcp://10.0.0.7:30500"
        );
        assert!(registry.address_parser("unknown").is_none());
    }

    #[test]
    fn registration_rejects_an_empty_or_repeated_name() {
        let mut registry = EnginePluginRegistry::default();
        assert!(matches!(
            registry.register("", BOTH, provider()),
            Err(EnginePluginRegistryError::EmptyName)
        ));
        registry.register("echo", BOTH, provider()).unwrap();
        assert!(matches!(
            registry.register("echo", BOTH, provider()),
            Err(EnginePluginRegistryError::Duplicate { name }) if name == "echo"
        ));
    }

    #[test]
    fn an_unknown_engine_type_lists_the_registered_ones() {
        let mut registry = EnginePluginRegistry::default();
        registry.register("b", BOTH, provider()).unwrap();
        registry.register("a", BOTH, provider()).unwrap();
        let Err(error) = registry.resolve(EngineHost::Direct, "c", &EngineParameters::empty())
        else {
            panic!("an unregistered engine type must not resolve");
        };
        assert_eq!(
            error.to_string(),
            r#"unknown engine type "c"; available: a, b"#
        );
    }

    #[test]
    fn an_unknown_engine_type_in_an_empty_registry_lists_none() {
        let registry = EnginePluginRegistry::default();
        let Err(error) = registry.resolve(EngineHost::Direct, "c", &EngineParameters::empty())
        else {
            panic!("an unregistered engine type must not resolve");
        };
        assert_eq!(
            error.to_string(),
            r#"unknown engine type "c"; available: <none>"#
        );
    }

    #[test]
    fn a_provider_rejects_parameters_at_resolution() {
        let mut registry = EnginePluginRegistry::default();
        registry.register("echo", BOTH, provider()).unwrap();
        assert!(
            registry
                .resolve(EngineHost::Direct, "echo", &EngineParameters::empty())
                .is_ok()
        );
        let parameters = EngineParameters::from_json(r#"{"x": 1}"#).unwrap();
        let Err(error) = registry.resolve(EngineHost::Sidecar, "echo", &parameters) else {
            panic!("an engine type that takes no parameters must reject one");
        };
        assert!(matches!(
            error,
            EnginePluginRegistryError::Provider { ref engine_type, .. } if engine_type == "echo"
        ));
    }

    #[test]
    fn a_host_resolves_only_an_engine_type_that_supports_it() {
        let mut registry = EnginePluginRegistry::default();
        registry
            .register("sidecar-only", &[EngineHost::Sidecar], provider())
            .unwrap();
        assert!(matches!(
            registry.register("nowhere", &[], provider()),
            Err(EnginePluginRegistryError::NoHosts { .. })
        ));
        let parameters = EngineParameters::empty();
        assert!(
            registry
                .resolve(EngineHost::Sidecar, "sidecar-only", &parameters)
                .is_ok()
        );
        let Err(error) = registry.resolve(EngineHost::Direct, "sidecar-only", &parameters) else {
            panic!("direct mode must refuse a sidecar-only engine type");
        };
        assert_eq!(
            error.to_string(),
            r#"engine type "sidecar-only" is not supported in direct mode; it supports: sidecar"#
        );
    }

    #[test]
    fn a_host_listed_twice_is_supported_once() {
        let mut registry = EnginePluginRegistry::default();
        let hosts = [EngineHost::Sidecar, EngineHost::Sidecar];
        registry.register("echo", &hosts, provider()).unwrap();
        assert_eq!(registry.hosts("echo"), Some(&[EngineHost::Sidecar][..]));
        let Err(error) = registry.resolve(EngineHost::Direct, "echo", &EngineParameters::empty())
        else {
            panic!("direct mode must refuse a sidecar-only engine type");
        };
        assert!(
            error.to_string().ends_with("it supports: sidecar"),
            "{error}"
        );
    }

    #[test]
    fn parameters_must_be_an_object() {
        assert!(EngineParameters::from_json("[1]").is_err());
        assert!(EngineParameters::from_json("not json").is_err());
    }
}
