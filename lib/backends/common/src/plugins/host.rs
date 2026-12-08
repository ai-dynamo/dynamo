// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What only a host names: resolving an engine type, and running its factory in a host.
//! Plugin crates do not import this module.

use std::sync::Arc;

use futures::FutureExt;

use super::{
    EngineFactory, EngineHost, EngineParameters, EnginePluginRegistry, EnginePluginRegistryError,
    EngineTarget, Registered,
};
use crate::direct::{DirectEngineFactory, DirectEngineOptions, DirectEngineSpec};
use crate::worker::WorkerConfig;

mod sealed {
    /// Only the registry implements the host extension, so plugin crates cannot.
    pub trait Sealed {}

    impl Sealed for crate::plugins::EnginePluginRegistry {}
}

/// Startup resolution of a registered engine type, for hosts. Sealed: only
/// [`EnginePluginRegistry`] implements it.
pub trait EnginePluginRegistryHostExt: sealed::Sealed {
    /// The factory the engine type `name` builds with `parameters`, for `host`. An engine type
    /// that does not list `host` is refused.
    fn resolve(
        &self,
        host: EngineHost,
        name: &str,
        parameters: &EngineParameters,
    ) -> Result<EngineFactory, EnginePluginRegistryError>;
}

impl EnginePluginRegistryHostExt for EnginePluginRegistry {
    fn resolve(
        &self,
        host: EngineHost,
        name: &str,
        parameters: &EngineParameters,
    ) -> Result<EngineFactory, EnginePluginRegistryError> {
        let Some(Registered { hosts, provider }) = self.engines.get(name) else {
            return Err(EnginePluginRegistryError::UnknownType {
                name: name.to_string(),
                available: self.engine_types().collect::<Vec<_>>().join(", "),
            });
        };
        if !hosts.contains(&host) {
            return Err(EnginePluginRegistryError::UnsupportedHost {
                engine_type: name.to_string(),
                host,
                supported: hosts
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
            });
        }
        provider(parameters).map_err(|source| EnginePluginRegistryError::Provider {
            engine_type: name.to_string(),
            source,
        })
    }
}

/// The direct-mode factory for a plugin's engines: each listed engine is built as an
/// [`EngineHost::Direct`] target, and the frontend's settings are applied to what it returns.
pub fn direct_engine_factory(
    engine: EngineFactory,
    options: DirectEngineOptions,
) -> DirectEngineFactory {
    Arc::new(move |spec: &DirectEngineSpec| {
        let worker = WorkerConfig {
            namespace: options.namespace.clone(),
            ..WorkerConfig::default()
        };
        let built = engine(EngineTarget::new(
            spec.url.clone(),
            EngineHost::Direct,
            worker,
        ));
        let options = options.clone();
        async move {
            let (kind, mut config) = built.await?;
            options.apply(&mut config);
            Ok((kind, config))
        }
        .boxed()
    })
}
