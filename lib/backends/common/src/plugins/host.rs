// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What only a host names: resolving an engine type, and running its factory in a host.
//! Plugin crates do not import this module.

use std::sync::Arc;

use futures::FutureExt;

use super::{
    DynamoError, EngineBuild, EngineFactory, EngineHost, EngineKind, EngineParameters,
    EnginePluginRegistry, EnginePluginRegistryError, EngineTarget, Registered,
};
use crate::direct::{DirectEngineFactory, DirectEngineOptions, DirectEngineSpec};
use crate::error::invalid_argument;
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
        let engine = engine.clone();
        let options = options.clone();
        let url = spec.url.clone();
        async move {
            let worker = WorkerConfig {
                namespace: options.namespace.clone(),
                ..WorkerConfig::default()
            };
            let target = EngineTarget::new(url, EngineHost::Direct, worker);
            let (kind, mut config) = direct_engine(engine(target).await?)?;
            options.apply(&mut config);
            Ok((kind, config))
        }
        .boxed()
    })
}

/// The one engine a direct target serves. The direct host registers one engine per
/// `--engine-url`, so it refuses a target that builds several or none.
fn direct_engine(build: EngineBuild) -> Result<(EngineKind, WorkerConfig), DynamoError> {
    match build {
        EngineBuild::Engines(mut engines) if engines.len() == 1 => Ok(engines.remove(0)),
        EngineBuild::Engines(engines) => Err(invalid_argument(format!(
            "direct mode serves one engine per --engine-url; this target built {}",
            engines.len()
        ))),
        EngineBuild::Node(_) => Err(invalid_argument(
            "this --engine-url is a node that serves no engine, such as a follower of a \
             multi-node engine; list only the engine's leader",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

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

    #[test]
    fn the_direct_host_refuses_a_target_that_builds_no_engine_or_a_node() {
        let Err(error) = direct_engine(EngineBuild::Engines(Vec::new())) else {
            panic!("a target that builds no engine must be refused");
        };
        assert!(error.to_string().contains("built 0"), "{error}");
        let node = EngineBuild::Node(Box::new(|_, _| async { Ok(()) }.boxed()));
        let Err(error) = direct_engine(node) else {
            panic!("a node target must be refused");
        };
        assert!(error.to_string().contains("serves no engine"), "{error}");
    }
}
