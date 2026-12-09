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
        let Some(Registered {
            kind,
            hosts,
            provider,
        }) = self.engines.get(name)
        else {
            return Err(EnginePluginRegistryError::UnknownType {
                name: name.to_string(),
                available: if self.engines.is_empty() {
                    "<none>".to_string()
                } else {
                    self.engine_types().collect::<Vec<_>>().join(", ")
                },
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
        let declared_kind = *kind;
        let engine_type = name.to_string();
        let inner = provider(parameters).map_err(|source| EnginePluginRegistryError::Provider {
            engine_type: engine_type.clone(),
            source,
        })?;
        Ok(Arc::new(move |target| {
            let inner = inner.clone();
            let engine_type = engine_type.clone();
            async move {
                let (built, config) = inner(target).await?;
                let actual = built.category();
                if actual != declared_kind {
                    return Err(crate::error::invalid_argument(format!(
                        "engine type {engine_type:?} declared {declared_kind}, but built {actual}"
                    )));
                }
                Ok((built, config))
            }
            .boxed()
        }))
    }
}

/// The direct-mode factory for a plugin's engines: each listed engine is built as an
/// [`EngineHost::Direct`] target, and the frontend's settings are applied to what it returns.
pub fn direct_engine_factory(
    engine: EngineFactory,
    options: DirectEngineOptions,
) -> DirectEngineFactory {
    Arc::new(move |spec: &DirectEngineSpec| {
        let engine = engine.clone();
        let options = options.clone();
        let url = spec.url.clone();
        async move {
            let worker = WorkerConfig {
                namespace: options.namespace.clone(),
                ..WorkerConfig::default()
            };
            let target = EngineTarget::new(url, EngineHost::Direct, worker);
            let (kind, mut config) = engine(target).await?;
            options.apply(&mut config);
            Ok((kind, config))
        }
        .boxed()
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::error::invalid_argument;

    #[test]
    fn the_direct_factory_calls_the_plugin_only_when_its_future_is_polled() {
        let seen = Arc::new(Mutex::new(None));
        let record = seen.clone();
        let engine: EngineFactory = Arc::new(move |target: EngineTarget| {
            *record.lock().unwrap() = Some(target);
            async { Err(invalid_argument("not built in this test")) }.boxed()
        });
        let options = DirectEngineOptions {
            namespace: "serving".to_string(),
            model_path: None,
        };
        let factory = direct_engine_factory(engine, options);

        let build = factory(&DirectEngineSpec {
            url: "http://127.0.0.1:1".to_string(),
        });
        assert!(seen.lock().unwrap().is_none(), "called before the poll");

        assert!(futures::executor::block_on(build).is_err());
        let target = seen.lock().unwrap().take().unwrap();
        assert_eq!(target.url, "http://127.0.0.1:1");
        assert_eq!(target.host, EngineHost::Direct);
        assert_eq!(target.worker.namespace, "serving");
    }
}
