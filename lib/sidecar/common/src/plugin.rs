// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A sidecar that builds its engine through the engine's plugin.
//!
//! An engine crate registers its engine type once, with the hosts it supports. A direct-mode
//! frontend resolves it from the registry the Python extension installs. An engine's own sidecar
//! keeps its command line, maps its typed flags to the engine type's parameters
//! ([`EngineParameters::from_serialize`]), and hands them to [`run_target`] with the engine's
//! address and its worker configuration:
//!
//! ```ignore
//! let mut registry = EnginePluginRegistry::default();
//! dynamo_myengine::plugin::register(&mut registry)?;
//! let parameters = EngineParameters::from_serialize(&args.engine_parameters())?;
//! dynamo_sidecar_common::run_target(&registry, "myengine", &parameters, url, worker)
//! ```

use dynamo_backend_common::WorkerConfig;
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;
use dynamo_backend_common::plugins::{
    EngineHost, EngineParameters, EnginePluginRegistry, EngineTarget,
};

use crate::SidecarStartupError;

/// Host the engine type `engine_type` in a worker until shutdown: build it as an
/// [`EngineHost::Sidecar`] target at `url`, with `parameters` and the base worker configuration
/// `worker`. An unknown engine type, one that does not support the sidecar host, and rejected
/// parameters fail before the runtime starts.
pub fn run_target(
    registry: &EnginePluginRegistry,
    engine_type: &str,
    parameters: &EngineParameters,
    url: String,
    worker: WorkerConfig,
) -> anyhow::Result<()> {
    let factory = registry
        .resolve(EngineHost::Sidecar, engine_type, parameters)
        .map_err(|error| SidecarStartupError::from(invalid_argument(error.to_string())))?;
    let runtime = worker.runtime.clone();
    let target = EngineTarget::new(url, EngineHost::Sidecar, worker);
    crate::run_engine((runtime, factory(target)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dynamo_backend_common::plugins::{EngineFactory, EngineProvider};
    use futures::FutureExt;

    use super::*;

    /// An engine type that takes no parameters and must not be built: these runs stop first.
    fn provider() -> EngineProvider {
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            let factory: EngineFactory =
                Arc::new(|_target| async { panic!("startup must fail before the build") }.boxed());
            Ok(factory)
        })
    }

    fn startup_error(hosts: &[EngineHost], engine_type: &str) -> String {
        let mut registry = EnginePluginRegistry::default();
        registry.register("a", hosts, provider()).unwrap();
        let error = run_target(
            &registry,
            engine_type,
            &EngineParameters::empty(),
            "http://127.0.0.1:1".to_string(),
            WorkerConfig::default(),
        )
        .unwrap_err();
        assert!(error.downcast_ref::<SidecarStartupError>().is_some());
        error.to_string()
    }

    #[test]
    fn an_unknown_engine_type_fails_before_the_runtime_starts() {
        let error = startup_error(&[EngineHost::Sidecar], "nope");
        assert!(
            error.contains(r#"unknown engine type "nope"; available: a"#),
            "{error}"
        );
    }

    #[test]
    fn a_direct_only_engine_type_fails_before_the_runtime_starts() {
        let error = startup_error(&[EngineHost::Direct], "a");
        assert!(error.contains("not supported in sidecar mode"), "{error}");
    }
}
