// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The plugin and the target of one `connect`.

use std::time::Duration;

use async_trait::async_trait;

use super::engine_connection::EngineConnection;
use crate::error::DynamoError;
use crate::plugins::{EngineParameters, EngineProviderError};
use crate::worker::WorkerConfig;

/// The value of [`EngineTarget::connect_timeout`] when the caller sets none.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// The process that calls a plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HostKind {
    /// The frontend connects to the engine itself. No process is beside the engine.
    Direct,
    /// A worker process beside the engine connects to it and serves the request plane.
    Sidecar,
}

impl std::fmt::Display for HostKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            HostKind::Direct => "direct",
            HostKind::Sidecar => "sidecar",
        })
    }
}

/// The client of one engine type. A host holds one plugin object for each engine type, for as
/// long as the host runs.
///
/// A plugin implements `connect` and nothing of the loop: the host connects, registers the
/// entries, follows their readiness and the loss of the connection, and connects again.
#[async_trait]
pub trait EnginePlugin: Send + Sync + 'static {
    /// The hosts that the plugin supports. A host refuses a plugin that does not list its kind,
    /// and does not call [`connect`](Self::connect).
    fn hosts(&self) -> &[HostKind];

    /// Check the settings of the operator when the host starts, before the first `connect`.
    /// It does not connect to the engine.
    fn validate(&self, _parameters: &EngineParameters) -> Result<(), EngineProviderError> {
        Ok(())
    }

    /// Connect to the engine of `target` and read what it serves.
    ///
    /// - It returns a whole connection or an error. Nothing half-built crosses the interface.
    /// - An error is normal while the engine starts. The direct host waits and calls `connect`
    ///   again, with backoff. The sidecar host ends its process with the error.
    /// - An error with the class invalid argument is a configuration error: the engine runs
    ///   with something that the plugin does not serve. A restart of the engine can change
    ///   it, so the direct host calls `connect` again with the same backoff.
    /// - The plugin bounds its own wait, for example for an engine that starts.
    ///   [`EngineTarget::connect_timeout`] is a limit for it to read; neither host sets it or
    ///   ends `connect` at it.
    /// - The host can drop the future at an await, for example when it stops. The plugin then
    ///   releases what it started.
    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError>;
}

/// One engine that a host asks a plugin to connect to.
#[derive(Clone)]
#[non_exhaustive]
pub struct EngineTarget {
    /// The addresses of the engine. Most engines have one. The plugin parses them.
    pub addresses: Vec<String>,
    /// The settings of the operator for this engine type.
    pub parameters: EngineParameters,
    /// The worker settings of the operator and the host for this engine type. The plugin can
    /// read them, for example the role, and returns only the facts of the engine, in the
    /// [`Description`](super::Description) of each entry. The host builds the settings that it
    /// registers each entry with from both. The model name, the model input and the structural
    /// tag always come from the entry. The role, the endpoint and the endpoint types come from
    /// the entry when it has them. The parsers of the operator come before those of the entry.
    /// The other settings are those of the operator and the host.
    pub worker: WorkerConfig,
    /// The host that calls.
    pub host: HostKind,
    /// The id that the host gives to this replica. It is the same for each entry of the
    /// connection. Zero means that the host does not know the id when it connects: the sidecar
    /// host gives zero today, because its runtime chooses the id later.
    pub instance_id: u64,
    /// A time limit for the plugin to read: [`DEFAULT_CONNECT_TIMEOUT`] unless the caller sets
    /// it. The hosts do not set it, and do not end `connect` at it.
    pub connect_timeout: Duration,
}

impl EngineTarget {
    /// A target with one address, no parameters and the default time limit.
    pub fn new(address: impl Into<String>, host: HostKind, worker: WorkerConfig) -> Self {
        Self {
            addresses: vec![address.into()],
            parameters: EngineParameters::empty(),
            worker,
            host,
            instance_id: 0,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
        }
    }

    pub fn with_addresses(mut self, addresses: Vec<String>) -> Self {
        self.addresses = addresses;
        self
    }

    pub fn with_parameters(mut self, parameters: EngineParameters) -> Self {
        self.parameters = parameters;
        self
    }

    pub fn with_instance_id(mut self, instance_id: u64) -> Self {
        self.instance_id = instance_id;
        self
    }

    pub fn with_connect_timeout(mut self, connect_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout;
        self
    }

    /// The first address. Empty if the target has no address.
    pub fn url(&self) -> &str {
        self.addresses.first().map(String::as_str).unwrap_or("")
    }
}

impl std::fmt::Debug for EngineTarget {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EngineTarget")
            .field("addresses", &self.addresses)
            .field("parameters", &self.parameters)
            .field("worker", &self.worker)
            .field("host", &self.host)
            .field("instance_id", &self.instance_id)
            .field("connect_timeout", &self.connect_timeout)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_url_is_the_first_address_or_empty() {
        let target = EngineTarget::new("ignored", HostKind::Direct, WorkerConfig::default())
            .with_addresses(vec!["http://a:1".into(), "http://b:2".into()]);
        assert_eq!(target.url(), "http://a:1");
        let empty = target.with_addresses(Vec::new());
        assert_eq!(empty.url(), "");
    }
}
